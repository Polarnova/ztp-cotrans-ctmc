"""Prefix-based Pretrained RNA Structure Encoder and Continuous-Time Markov Kinetic Decoder.

Implements the neural-kinetic model described in Section 2 of the report:
  1. Prefix Encoder (RibonanzaBackbone): Evaluates RibonanzaNet independently on truncated 5'
     transcript prefixes (20, 40, ..., L nt) using an exact bilinear factorization of
     Outer_Product_Mean to produce 1D nucleotide embeddings H^(g) [U, ell_g, 256], eighth-layer
     2D pairwise features P^(g) [U, ell_g, ell_g, 64], and auxiliary reactivity predictions.
     Supports both fixed encoder weights and rank-r LoRA adaptation.
  2. Sparse Non-Local Pair Selection (Eq. 1): Projects non-local pairs (j - i >= 4) and selects
     the top J pairs via a smooth tie-invariant cutoff at the (J+1)-st order statistic s_(J+1)^(g).
  3. Continuous-Time Markov Kinetic Decoder (Eqs. 2-3): Maps pooled 1D features and top-J 2D pair
     shifts to stage weights W_{gq} across Stage 1 (aptamer folding) and Stage 2 (strand invasion)
     and double-precision (FP64) K-state rate matrices Q_{gq}(x, z) scaled by ligand concentration z
     and NTP time-scaling factor gamma_N, followed by termination-vs-elongation competition r_a(x)
     and an exact FP64 Beta-Binomial negative log-likelihood on readthrough/terminated counts.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import yaml


def safe_phi1(x: torch.Tensor) -> torch.Tensor:
    """Autograd-safe phi_1(x) = (exp(x) - 1) / x with overflow-safe Taylor branch near x = 0."""
    small = x.abs() < 1e-3
    safe_x = torch.where(small, torch.ones_like(x), x)
    exact = torch.expm1(safe_x) / safe_x
    # Zero argument outside |x| < 1e-3 so x^4 never overflows in backward for huge |x|!
    xs = torch.where(small, x, torch.zeros_like(x))
    xs2 = xs * xs
    taylor = 1.0 + 0.5 * xs + (1.0 / 6.0) * xs2 + (1.0 / 24.0) * (xs2 * xs) + (1.0 / 120.0) * (xs2 * xs2)
    return torch.where(small, taylor, exact)


def safe_logit(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p_c = p.clamp(min=eps, max=1.0 - eps)
    return torch.log(p_c) - torch.log1p(-p_c)


def stochastic_matrix_exp_fp64(mat_arg: torch.Tensor, max_step_norm: float = 2.0) -> torch.Tensor:
    """Stochasticity-preserving FP64 CTMC transition exponential exp(mat_arg) for row-generators.

    For stiff generators (eta = max_a(-Q_aa) > max_step_norm), scales by 2^(-k) so the base
    Pade matrix_exp operates in the non-stiff regime (eta <= 2.0, row-sum error ~ 1e-16),
    renormalizes rows after the base Pade step and each squaring step so row sums stay 1 to
    machine precision (< 1e-15) while preserving exact FP64 autograd derivatives.
    """
    if mat_arg.dtype != torch.float64:
        raise TypeError(f"CTMC exponential requires torch.float64, got {mat_arg.dtype}")
    orig_shape = mat_arg.shape
    k_dim = orig_shape[-1]
    flat = mat_arg.reshape(-1, k_dim, k_dim)
    max_diag = (-flat.diagonal(dim1=-2, dim2=-1)).clamp(min=0.0).amax()

    def _norm_rows(p: torch.Tensor) -> torch.Tensor:
        return p / p.sum(dim=-1, keepdim=True)

    if bool((max_diag <= max_step_norm).item()) if not torch.compiler.is_compiling() else False:
        return _norm_rows(torch.linalg.matrix_exp(flat)).reshape(orig_shape)

    # Uniform power-of-two scaling across batch (differentiable w.r.t. flat!)
    n_sq = int(max(0, math.ceil(math.log2(max(float(max_diag.detach().item()) / max_step_norm, 1.0)))))
    scale = float(2 ** n_sq)
    P = _norm_rows(torch.linalg.matrix_exp(flat / scale))
    for _ in range(n_sq):
        P = _norm_rows(torch.matmul(P, P))
    return P.reshape(orig_shape)


class LoRALinear(nn.Module):
    """Zero-initialized low-rank adapter wrapping a frozen pretrained nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        # Anchored rsLoRA scaling: preserves scale=2.0 at rank=4 (alpha=8) and stabilizes rank=8 at sqrt(2)
        self.scale = (self.alpha / 8.0) * (4.0 / math.sqrt(float(rank)))
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def effective_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        w = self.base.weight + torch.matmul(self.lora_B, self.lora_A) * self.scale
        return w, self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.effective_weight_bias()
        return F.linear(x, w, b)


def _eff_wb(lin_mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(lin_mod, LoRALinear):
        return lin_mod.effective_weight_bias()
    return lin_mod.weight, lin_mod.bias


def _raw_tri_out_unmasked(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    norm_eps: float,
    w5: torch.Tensor,
    b5: torch.Tensor,
    out_nw: torch.Tensor,
    out_nb: torch.Tensor,
    out_neps: float,
    w_out: torch.Tensor,
    b_out: torch.Tensor | None,
) -> torch.Tensor:
    xn = F.layer_norm(x, (64,), norm_w, norm_b, norm_eps)
    lp, rp, lg, rg, og = F.linear(xn, w5, b5).chunk(5, dim=-1)
    left = lp * torch.sigmoid(lg)
    right = rp * torch.sigmoid(rg)
    out = torch.matmul(left.permute(0, 3, 1, 2), right.permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
    out = F.layer_norm(out, (64,), out_nw, out_nb, out_neps) * torch.sigmoid(og)
    return F.linear(out, w_out, b_out)


def _raw_tri_in_unmasked(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    norm_eps: float,
    w5: torch.Tensor,
    b5: torch.Tensor,
    out_nw: torch.Tensor,
    out_nb: torch.Tensor,
    out_neps: float,
    w_out: torch.Tensor,
    b_out: torch.Tensor | None,
) -> torch.Tensor:
    xn = F.layer_norm(x, (64,), norm_w, norm_b, norm_eps)
    lp, rp, lg, rg, og = F.linear(xn, w5, b5).chunk(5, dim=-1)
    left = lp * torch.sigmoid(lg)
    right = rp * torch.sigmoid(rg)
    out = torch.matmul(right.permute(0, 3, 2, 1), left.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    out = F.layer_norm(out, (64,), out_nw, out_nb, out_neps) * torch.sigmoid(og)
    return F.linear(out, w_out, b_out)


_COMPILED_TRI_OUT_UNMASKED = torch.compile(_raw_tri_out_unmasked, dynamic=True)
_COMPILED_TRI_IN_UNMASKED = torch.compile(_raw_tri_in_unmasked, dynamic=True)
torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 32)


class RibonanzaBackbone(nn.Module):
    """Clean wrapper around official pretrained RibonanzaNet (11.30M params, 9 layers).

    - Exact algebraic equivalence (`< 1e-12` in FP64; `~1e-6` FP32 associativity) to `Network.py`
      via factorized `Outer_Product_Mean` (eliminating `[B, L, L, 1024]` intermediate memory).
    - Overrides `.train()` in `frozen` mode so `Network.py`'s hardcoded `attn_dropout=0.1` stays disabled.
    - Fixes in-place `src_mask` mutation and `-1e-9` key-mask bug (`-inf` key mask + zeroed pad reactivity).
    - Extracts Layer-8 attention-input 2D pairwise tensor `P` (`[B, L, L, 64]`), skipping the terminally
      unobservable post-attention pair update on the final layer.
    """

    def __init__(
        self,
        model_dir: Path | str,
        mode: Literal["frozen", "lora", "full", "random_init"] = "frozen",
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        load_pretrained: bool = True,
    ):
        super().__init__()
        model_dir = Path(model_dir)
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        from Network import RibonanzaNet  # type: ignore

        cfg_dict = yaml.safe_load((model_dir / "pairwise.yaml").read_text())
        assert not cfg_dict.get("use_triangular_attention", False), "Wrapper targets pairwise.yaml without tri-attn"
        cfg_dict["dropout"] = 0.0 if mode == "frozen" else cfg_dict.get("dropout", 0.05)

        class _Cfg:
            def __init__(self, d: dict):
                self.__dict__.update(d)

        self.net = RibonanzaNet(_Cfg(cfg_dict))
        if load_pretrained and mode != "random_init":
            sd = torch.load(model_dir / "RibonanzaNet.pt", map_location="cpu", weights_only=True)
            self.net.load_state_dict(sd, strict=True)

        self.mode = mode
        if mode == "frozen":
            for p in self.net.parameters():
                p.requires_grad_(False)
            self.net.eval()
        elif mode == "lora":
            for p in self.net.parameters():
                p.requires_grad_(False)
            self._inject_lora(rank=lora_rank, alpha=lora_alpha)
            self.net.eval()
        elif mode in ("full", "random_init"):
            for p in self.net.parameters():
                p.requires_grad_(True)
            last = self.net.transformer_encoder[-1]
            for dead_mod in (last.outer_product_mean, last.triangle_update_out, last.triangle_update_in, last.pair_transition):
                for p in dead_mod.parameters():
                    p.requires_grad_(False)
        else:
            raise ValueError(f"Unknown backbone mode: {mode}")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode in ("frozen", "lora"):
            self.net.eval()
        return self

    def _inject_lora(self, rank: int, alpha: float) -> None:
        n_layers = len(self.net.transformer_encoder)
        for idx, layer in enumerate(self.net.transformer_encoder):
            attn = layer.self_attn
            attn.w_qs = LoRALinear(attn.w_qs, rank=rank, alpha=alpha)
            attn.w_ks = LoRALinear(attn.w_ks, rank=rank, alpha=alpha)
            attn.w_vs = LoRALinear(attn.w_vs, rank=rank, alpha=alpha)
            attn.fc = LoRALinear(attn.fc, rank=rank, alpha=alpha)
            layer.linear1 = LoRALinear(layer.linear1, rank=rank, alpha=alpha)
            layer.linear2 = LoRALinear(layer.linear2, rank=rank, alpha=alpha)
            if idx < n_layers - 1:
                for tri in (layer.triangle_update_out, layer.triangle_update_in):
                    tri.left_proj = LoRALinear(tri.left_proj, rank=rank, alpha=alpha)
                    tri.right_proj = LoRALinear(tri.right_proj, rank=rank, alpha=alpha)
                    tri.to_out = LoRALinear(tri.to_out, rank=rank, alpha=alpha)

    @staticmethod
    def _fast_outer_product_mean(opm_mod: nn.Module, seq_rep: torch.Tensor) -> torch.Tensor:
        """Exact algebraic factorization of Outer_Product_Mean (`LD/(L+D)` ~ 25.8x fewer contractions at L=134).

        Matches `Network.py`'s `einsum('bid,bjc -> bijcd', a, a)` + `proj_down2`:
          1) T[b, j, k, d] = sum_c a[b, j, c] * W3[k, c, d]
          2) out[b, i, j, k] = sum_d a[b, i, d] * T[b, j, k, d] + bias[k]
        """
        a = opm_mod.proj_down1(seq_rep)  # [B, L, 32]
        d_msa = a.shape[-1]
        d_pair = opm_mod.proj_down2.out_features
        w3 = opm_mod.proj_down2.weight.view(d_pair, d_msa, d_msa)  # [64, 32(c), 32(d)]
        w_flat = w3.permute(1, 0, 2).reshape(d_msa, d_pair * d_msa)
        t_proj = torch.matmul(a, w_flat).view(a.shape[0], a.shape[1], d_pair, d_msa)
        out = torch.einsum("bid,bjkd->bijk", a, t_proj)
        if opm_mod.proj_down2.bias is not None:
            out = out + opm_mod.proj_down2.bias
        return out

    @staticmethod
    def _fast_triangle_update(
        tri_mod: nn.Module,
        x: torch.Tensor,
        pair_mask_3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact algebraic equivalent of `TriangleMultiplicativeModule.forward` optimized for A100 BF16 Tensor Cores.

        Eliminates upstream `Network.py:347`'s `src_mask.float()` FP32 upcast bug (which forced all 16 triangle
        contractions out of BF16 Tensor Cores into strided FP32), skips identity mask multiplies when `all_valid=True`,
        fuses the 3 frozen gate projections (`left_gate`, `right_gate`, `out_gate`) into one GEMM, and dispatches
        channel-batched `torch.matmul` in native dtype (`< 1e-13` FP64 forward & backward equivalence).
        """
        wl, bl = _eff_wb(tri_mod.left_proj)
        wr, br = _eff_wb(tri_mod.right_proj)
        wo, bo = _eff_wb(tri_mod.to_out)
        w5 = torch.cat([wl, wr, tri_mod.left_gate.weight, tri_mod.right_gate.weight, tri_mod.out_gate.weight], dim=0)
        b5 = torch.cat([bl, br, tri_mod.left_gate.bias, tri_mod.right_gate.bias, tri_mod.out_gate.bias], dim=0)
        is_out = tri_mod.mix_einsum_eq == "... i k d, ... j k d -> ... i j d"

        use_compiled = (
            pair_mask_3d is None
            and x.is_cuda
            and (x.dtype in (torch.bfloat16, torch.float16) or bool(torch.backends.cuda.matmul.allow_tf32))
        )
        if use_compiled:
            fn_tri = _COMPILED_TRI_OUT_UNMASKED if is_out else _COMPILED_TRI_IN_UNMASKED
            return fn_tri(
                x,
                tri_mod.norm.weight,
                tri_mod.norm.bias,
                float(tri_mod.norm.eps),
                w5,
                b5,
                tri_mod.to_out_norm.weight,
                tri_mod.to_out_norm.bias,
                float(tri_mod.to_out_norm.eps),
                wo,
                bo,
            )

        xn = tri_mod.norm(x)
        lp, rp, lg, rg, og = F.linear(xn, w5, b5).chunk(5, dim=-1)
        if pair_mask_3d is not None:
            m = pair_mask_3d.to(lp.dtype)
            lp = lp * m
            rp = rp * m
        left = lp * lg.sigmoid()
        right = rp * rg.sigmoid()
        if is_out:
            out = torch.matmul(left.permute(0, 3, 1, 2), right.permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
        else:
            out = torch.matmul(right.permute(0, 3, 2, 1), left.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        out = tri_mod.to_out_norm(out) * og.sigmoid()
        return F.linear(out, wo, bo)

    @staticmethod
    def _fast_self_attn(attn_mod: nn.Module, x: torch.Tensor, pair_bias: torch.Tensor) -> torch.Tensor:
        """Exact algebraic equivalent of `MultiHeadAttention.forward` using fused `F.scaled_dot_product_attention`."""
        sz_b, seq_l, _ = x.shape
        n_head, d_k, d_v = attn_mod.n_head, attn_mod.d_k, attn_mod.d_v
        wq, bq = _eff_wb(attn_mod.w_qs)
        wk, bk = _eff_wb(attn_mod.w_ks)
        wv, bv = _eff_wb(attn_mod.w_vs)
        w_qkv = torch.cat([wq, wk, wv], dim=0)
        b_qkv = None if bq is None else torch.cat([bq, bk, bv], dim=0)
        q, k, v = F.linear(x, w_qkv, b_qkv).chunk(3, dim=-1)
        q = q.view(sz_b, seq_l, n_head, d_k).transpose(1, 2)
        k = k.view(sz_b, seq_l, n_head, d_k).transpose(1, 2)
        v = v.view(sz_b, seq_l, n_head, d_v).transpose(1, 2)
        p_drop = attn_mod.attention.dropout.p if attn_mod.attention.dropout.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=pair_bias.to(q.dtype),
            dropout_p=p_drop,
            scale=1.0 / float(attn_mod.attention.temperature),
        )
        out = out.transpose(1, 2).contiguous().view(sz_b, seq_l, n_head * d_v)
        wfc, bfc = _eff_wb(attn_mod.fc)
        out = attn_mod.dropout(F.linear(out, wfc, bfc))
        return attn_mod.layer_norm(out + x)

    def _compute_relpos(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        res_id = torch.arange(seq_len, device=device).unsqueeze(0)
        bin_values = torch.arange(-8, 9, device=device)
        d = (res_id[:, :, None] - res_id[:, None, :]).clamp(-8, 8)
        d_onehot = (d[..., None] == bin_values).to(dtype)
        return self.net.pos_encoder.linear(d_onehot)

    def _run_single_layer(
        self,
        idx: int,
        n_layers: int,
        src: torch.Tensor,
        pair: torch.Tensor,
        valid_mask: torch.Tensor,
        mask_f: torch.Tensor,
        all_valid: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self.net.transformer_encoder[idx]
        if all_valid:
            src = layer.norm3(src + layer.conv(src.permute(0, 2, 1)).permute(0, 2, 1))
            pair_bias = layer.pairwise2heads(layer.pairwise_norm(pair)).permute(0, 3, 1, 2)
            src2 = self._fast_self_attn(layer.self_attn, src, pair_bias)
            src = layer.norm1(src + layer.dropout1(src2))
            src2 = layer.linear2(layer.dropout(layer.activation(layer.linear1(src))))
            src = layer.norm2(src + layer.dropout2(src2))
            if idx < n_layers - 1:
                pair = pair + self._fast_outer_product_mean(layer.outer_product_mean, src)
                pair = pair + layer.pair_dropout_out(self._fast_triangle_update(layer.triangle_update_out, pair, None))
                pair = pair + layer.pair_dropout_in(self._fast_triangle_update(layer.triangle_update_in, pair, None))
                pair = pair + layer.pair_transition(pair)
        else:
            src = src * mask_f.unsqueeze(-1)
            conv_out = layer.conv(src.permute(0, 2, 1)).permute(0, 2, 1) * mask_f.unsqueeze(-1)
            src = layer.norm3(src + conv_out) * mask_f.unsqueeze(-1)

            pair_bias = layer.pairwise2heads(layer.pairwise_norm(pair)).permute(0, 3, 1, 2)
            # Safe -inf key masking (protecting any hypothetical all-pad row from all -inf softmax NaN)
            has_any_valid = valid_mask.any(dim=-1, keepdim=True)  # [B, 1]
            key_invalid = ((~valid_mask) & has_any_valid)[:, None, None, :]
            pair_bias = pair_bias.masked_fill(key_invalid, -torch.inf)
            src2 = self._fast_self_attn(layer.self_attn, src, pair_bias)
            src = layer.norm1(src + layer.dropout1(src2)) * mask_f.unsqueeze(-1)
            src2 = layer.linear2(layer.dropout(layer.activation(layer.linear1(src))))
            src = layer.norm2(src + layer.dropout2(src2)) * mask_f.unsqueeze(-1)
            if idx < n_layers - 1:
                pair_mask = (mask_f[:, :, None] * mask_f[:, None, :]).unsqueeze(-1)
                pair = (pair + self._fast_outer_product_mean(layer.outer_product_mean, src)) * pair_mask
                pair = pair + layer.pair_dropout_out(self._fast_triangle_update(layer.triangle_update_out, pair, pair_mask)) * pair_mask
                pair = pair + layer.pair_dropout_in(self._fast_triangle_update(layer.triangle_update_in, pair, pair_mask)) * pair_mask
                pair = (pair + layer.pair_transition(pair)) * pair_mask
        return src, pair

    def _run_single_layer_ckpt(
        self,
        idx: int,
        n_layers: int,
        src: torch.Tensor,
        pair: torch.Tensor,
        valid_mask: torch.Tensor,
        mask_f: torch.Tensor,
        all_valid: bool,
        _grad_anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._run_single_layer(idx, n_layers, src, pair, valid_mask, mask_f, all_valid)

    def forward(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        use_checkpoint: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode RNA token batch `[B, L]` -> `(H [B, L, 256], P [B, L, L, 64], R_2a3_dms [B, L, 2])`."""
        bsz, seq_len = tokens.shape
        if valid_mask is None:
            all_valid = True
            valid_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=tokens.device)
        else:
            valid_mask = valid_mask > 0
            all_valid = False

        src = self.net.encoder(tokens).reshape(bsz, seq_len, -1)
        pair = self._fast_outer_product_mean(self.net.outer_product_mean, src) + self._compute_relpos(
            seq_len, tokens.device, src.dtype
        )

        n_layers = len(self.net.transformer_encoder)
        mask_f = valid_mask.to(src.dtype)
        if use_checkpoint is None:
            use_checkpoint = torch.is_grad_enabled() and (self.mode != "frozen")

        if use_checkpoint:
            # Pure C++ reentrant checkpointing with explicit grad_anchor: zero Python SavedTensorHook overhead & < 8 GiB VRAM!
            grad_anchor = torch.zeros((), dtype=src.dtype, device=src.device, requires_grad=True)
            for idx in range(n_layers):
                src, pair = checkpoint(
                    self._run_single_layer_ckpt,
                    idx,
                    n_layers,
                    src,
                    pair,
                    valid_mask,
                    mask_f,
                    all_valid,
                    grad_anchor,
                    use_reentrant=True,
                )
        else:
            for idx in range(n_layers):
                src, pair = self._run_single_layer(idx, n_layers, src, pair, valid_mask, mask_f, all_valid)

        reactivity = self.net.decoder(src)
        if not all_valid:
            reactivity = reactivity.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return src, pair, reactivity


class UniversalKineticDecoder(nn.Module):
    """Universal Prefix CTMC Decoder: Causal Stage Clock + Top-B Sparse 3D Contacts + K-State CTMC.

    Supported topologies (`k_states` in {2, 3, 4}):
      - K = 2 (`irreversible_k2=True`): 1 ligand-gated capture channel (0 -> 1: z * k_cap) + 2 terminal ratios.
      - K = 2 (`irreversible_k2=False`): 2 transient channels (0 -> 1: z * k_on, 1 -> 0: k_off) + 2 terminal ratios.
      - K = 3 (`M <-> U <-> B` reversible misfold trap + ligand binding): 4 transient channels
        (0->1: z*k_on, 1->0: k_off, 0->2: k_trap, 2->0: k_untrap) + 3 terminal ratios.
      - K = 4 (general 4-state graph): 14 transient channels (all 12 basal off-diagonal rates +
        2 ligand-gated binding channels 0->1 and 2->3) + 4 terminal competing-risk ratios.
    """

    def __init__(
        self,
        d_single: int = 256,
        d_pair: int = 64,
        k_states: int = 2,
        n_stages: int = 2,
        top_b: int = 16,
        min_seq_sep: int = 4,
        max_contact_bound: float = 4.0,
        gate_temp: float = 0.5,
        hard_null_threshold: bool = False,
        irreversible_k2: bool = True,
        d_hidden: int = 64,
        max_general_log_rate: float = 8.0,
    ):
        super().__init__()
        assert k_states in (2, 3, 4), f"Unsupported k_states={k_states}"
        assert top_b >= 0, f"top_b must be >= 0, got {top_b}"
        assert gate_temp > 0.0, f"gate_temp must be strictly positive, got {gate_temp}"
        self.d_single = d_single
        self.d_pair = d_pair
        self.k_states = k_states
        self.n_stages = n_stages
        self.top_b = top_b
        self.min_seq_sep = min_seq_sep
        self.gate_temp = gate_temp
        self.hard_null_threshold = hard_null_threshold
        self.irreversible_k2 = irreversible_k2 and (k_states == 2)
        self.max_general_log_rate = max_general_log_rate

        if k_states == 2 and self.irreversible_k2:
            self.transitions = [(0, 1, True)]
        elif k_states == 2:
            self.transitions = [(0, 1, True), (1, 0, False)]
        elif k_states == 3:
            self.transitions = [
                (0, 1, True),   # U -> B (z * k_on)
                (1, 0, False),  # B -> U (k_off)
                (0, 2, False),  # U -> M (k_trap)
                (2, 0, False),  # M -> U (k_untrap)
            ]
        else:
            trans = [(a, b, False) for a in range(4) for b in range(4) if a != b]
            trans.append((0, 1, True))
            trans.append((2, 3, True))
            self.transitions = trans

        self.n_trans = len(self.transitions)
        self.n_total_channels = self.n_stages * self.n_trans + self.k_states

        self.clock_net = nn.Sequential(
            nn.LayerNorm(d_single * 2 + d_pair),
            nn.Linear(d_single * 2 + d_pair, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
        )
        # Initialize clock bias slightly negative (~ -0.8 => softplus ~ 0.37) so sum(d_g * v_g) ~ 1.4 straddles stage 1!
        nn.init.constant_(self.clock_net[-1].bias, -0.8)

        self.single_proj = nn.Linear(d_single, d_hidden // 2)
        pair_in_dim = d_pair + d_hidden + 8
        self.pair_trunk = nn.Sequential(
            nn.LayerNorm(pair_in_dim),
            nn.Linear(pair_in_dim, d_hidden),
            nn.SiLU(),
        )
        self.salience_head = nn.Linear(d_hidden, n_stages + 1)
        self.gate_thresholds = nn.Parameter(torch.full((n_stages + 1,), -0.5))

        self.transient_psi = nn.Linear(d_hidden, n_stages * self.n_trans)
        self.terminal_psi = nn.Linear(d_hidden, k_states)

        self.transient_base = nn.Sequential(
            nn.LayerNorm(d_single * 2),
            nn.Linear(d_single * 2, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, n_stages * self.n_trans),
        )
        self.terminal_base = nn.Sequential(
            nn.LayerNorm(d_single * 2),
            nn.Linear(d_single * 2, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, k_states),
        )
        self.raw_max_bound_transient = nn.Parameter(
            torch.full((n_stages * self.n_trans,), math.log(math.expm1(max_contact_bound)))
        )
        self.raw_max_bound_terminal = nn.Parameter(
            torch.full((k_states,), math.log(math.expm1(max_contact_bound)))
        )

        self.log_gamma_100 = nn.Parameter(torch.tensor(math.log(2.5)))
        self.separate_escape_clock = False
        self.log_gamma_100_esc = nn.Parameter(torch.tensor(math.log(2.5)), requires_grad=False)

    @staticmethod
    def _relsep_features(i_idx: torch.Tensor, j_idx: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        sep = (j_idx - i_idx).to(dtype)
        centers = torch.tensor([4.0, 8.0, 14.0, 22.0, 35.0, 55.0, 85.0, 120.0], device=sep.device, dtype=dtype)
        widths = torch.tensor([3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 25.0, 35.0], device=sep.device, dtype=dtype)
        diff = (sep.unsqueeze(-1) - centers) / widths
        return torch.exp(-0.5 * diff * diff)

    def score_unique_prefix_bucket(
        self,
        H: torch.Tensor,
        P: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        is_terminal: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Zone 2 (FP32 in production; preserves FP64 in reference tests): Score unique prefixes ONCE."""
        work_dtype = (
            torch.float64 if (H.dtype == torch.float64 or self.salience_head.weight.dtype == torch.float64) else torch.float32
        )
        H32 = H.to(work_dtype)
        u_bsz, seq_len, _ = H32.shape
        device = H32.device

        if valid_mask is None:
            vm = torch.ones((u_bsz, seq_len), dtype=torch.bool, device=device)
        else:
            vm = valid_mask > 0
        vm_f = vm.to(work_dtype).unsqueeze(-1)
        has_valid = vm.any(dim=1, keepdim=True)
        denom = vm_f.sum(dim=1).clamp(min=1.0)
        h_mean = (H32 * vm_f).sum(dim=1) / denom
        h_masked_for_max = H32.masked_fill(~vm.unsqueeze(-1), -torch.inf)
        h_max = torch.where(has_valid, h_masked_for_max.max(dim=1).values, torch.zeros_like(h_mean))
        h_summary = torch.cat([h_mean, h_max], dim=-1)

        i_idx, j_idx = torch.triu_indices(seq_len, seq_len, offset=self.min_seq_sep, device=device)
        n_cand = i_idx.numel()

        if n_cand > 0 and self.top_b > 0:
            pair_valid = vm[:, i_idx] & vm[:, j_idx]
            pv_f = pair_valid.to(work_dtype).unsqueeze(-1)
            if P.ndim == 3:
                assert P.shape[1] == n_cand, f"Compact P_cand shape {P.shape} != expected n_cand={n_cand}"
                p_cand = P.to(work_dtype)
            else:
                p_cand = 0.5 * (P[:, i_idx, j_idx, :].to(work_dtype) + P[:, j_idx, i_idx, :].to(work_dtype))
            p_mean = (p_cand * pv_f).sum(dim=1) / pv_f.sum(dim=1).clamp(min=1.0)
        else:
            p_mean = H32.new_zeros((u_bsz, self.d_pair))

        clock_vel = F.softplus(self.clock_net(torch.cat([h_summary, p_mean], dim=-1)).squeeze(-1)) + 1e-4

        # Consistent schema for ultra-short prefixes OR explicit B = 0 base-only 1D ablation (zero NaN grads!)
        if n_cand == 0 or self.top_b == 0:
            out = {"clock_vel": clock_vel}
            empty_ij = torch.empty((u_bsz, 0, 2), dtype=torch.long, device=device)
            if is_terminal:
                out["terminal_log_ratios"] = self.terminal_base(h_summary)
                out["terminal_top_pairs_ij"] = empty_ij
                out["terminal_top_gates"] = H32.new_zeros((u_bsz, 0))
                out["terminal_top_contrib"] = H32.new_zeros((u_bsz, 0, self.k_states))
            else:
                out["transient_log_rates"] = self.transient_base(h_summary).view(u_bsz, self.n_stages, self.n_trans)
                out["top_pairs_ij"] = empty_ij[:, None].expand(-1, self.n_stages, -1, -1)
                out["top_gates"] = H32.new_zeros((u_bsz, self.n_stages, 0))
                out["transient_top_contrib"] = H32.new_zeros((u_bsz, self.n_stages, 0, self.n_trans))
            return out

        h_proj = self.single_proj(H32)
        hi = h_proj[:, i_idx, :]
        hj = h_proj[:, j_idx, :]
        h_pair_sym = torch.cat([0.5 * (hi + hj), (hi - hj).abs()], dim=-1)
        rel_f = self._relsep_features(i_idx, j_idx, dtype=work_dtype).unsqueeze(0).expand(u_bsz, -1, -1)
        z_pair = self.pair_trunk(torch.cat([p_cand, h_pair_sym, rel_f], dim=-1))

        sal_all = self.salience_head(z_pair).masked_fill(~pair_valid.unsqueeze(-1), -torch.inf)
        b_eff = min(self.top_b, n_cand)
        k_ext = min(self.top_b + 1, n_cand)
        has_runner_up = n_cand > self.top_b
        out = {"clock_vel": clock_vel}

        def _lipschitz_topb_gate(sal_vec: torch.Tensor, thresh_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            top_ext_vals, top_ext_idx = torch.topk(sal_vec, k=k_ext, dim=-1)
            top_vals = top_ext_vals[:, :b_eff]
            top_idx = top_ext_idx[:, :b_eff]
            valid_top = torch.gather(pair_valid, 1, top_idx)
            safe_top = torch.where(valid_top, top_vals, torch.zeros_like(top_vals))
            if has_runner_up:
                b1_val = top_ext_vals[:, self.top_b : self.top_b + 1]
                b1_valid = torch.isfinite(b1_val)
                safe_b1 = torch.where(b1_valid, b1_val, torch.zeros_like(b1_val))
                rank_taper = torch.where(
                    b1_valid & valid_top,
                    torch.tanh(F.relu(safe_top - safe_b1) / self.gate_temp),
                    torch.ones_like(safe_top),
                )
            else:
                rank_taper = torch.ones_like(safe_top)

            if self.hard_null_threshold:
                base_g = torch.tanh(F.relu(safe_top - thresh_val) / self.gate_temp)
            else:
                base_g = torch.sigmoid((safe_top - thresh_val) / self.gate_temp)
            gate = torch.where(valid_top, base_g * rank_taper, torch.zeros_like(safe_top))
            return gate, top_idx

        if not is_terminal:
            psi_tr = torch.tanh(self.transient_psi(z_pair)).view(u_bsz, n_cand, self.n_stages, self.n_trans)
            m_tr = F.softplus(self.raw_max_bound_transient).view(1, 1, self.n_stages, self.n_trans)
            contact_sum_stages = []
            saved_ij, saved_gates, saved_contrib = [], [], []
            for s in range(self.n_stages):
                gate_s, top_idx = _lipschitz_topb_gate(sal_all[:, :, s], self.gate_thresholds[s])
                psi_top = torch.gather(
                    psi_tr[:, :, s, :], 1, top_idx.unsqueeze(-1).expand(-1, -1, self.n_trans)
                )
                contrib_s = (m_tr[:, :, s, :] / float(self.top_b)) * (gate_s.unsqueeze(-1) * psi_top)
                contact_sum_stages.append(contrib_s.sum(dim=1))
                saved_ij.append(torch.stack([i_idx[top_idx], j_idx[top_idx]], dim=-1))
                saved_gates.append(gate_s)
                saved_contrib.append(contrib_s)

            delta_tr = torch.stack(contact_sum_stages, dim=1)
            base_tr = self.transient_base(h_summary).view(u_bsz, self.n_stages, self.n_trans)
            out["transient_log_rates"] = base_tr + delta_tr
            out["top_pairs_ij"] = torch.stack(saved_ij, dim=1)
            out["top_gates"] = torch.stack(saved_gates, dim=1)
            out["transient_top_contrib"] = torch.stack(saved_contrib, dim=1)
        else:
            gate_t, top_idx = _lipschitz_topb_gate(sal_all[:, :, self.n_stages], self.gate_thresholds[self.n_stages])
            psi_term = torch.tanh(self.terminal_psi(z_pair))
            psi_top = torch.gather(psi_term, 1, top_idx.unsqueeze(-1).expand(-1, -1, self.k_states))
            m_term = F.softplus(self.raw_max_bound_terminal).view(1, 1, self.k_states)
            contrib_t = (m_term / float(self.top_b)) * (gate_t.unsqueeze(-1) * psi_top)
            base_t = self.terminal_base(h_summary)
            out["terminal_log_ratios"] = base_t + contrib_t.sum(dim=1)
            out["terminal_top_pairs_ij"] = torch.stack([i_idx[top_idx], j_idx[top_idx]], dim=-1)
            out["terminal_top_gates"] = gate_t
            out["terminal_top_contrib"] = contrib_t

        return out

    def compute_stage_weights_fp64(
        self,
        clock_vels: list[torch.Tensor],
        dwells: list[torch.Tensor | float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zone 3 (FP64): Cancellation-free relative-distance partition-of-unity stage weights."""
        g_pre = len(clock_vels)
        assert g_pre == len(dwells)
        bsz = clock_vels[0].shape[0]
        device = clock_vels[0].device

        u_prev = torch.zeros(bsz, dtype=torch.float64, device=device)
        u_list = [u_prev]
        w_list = []

        for g in range(g_pre):
            vel_g = clock_vels[g].to(torch.float64)
            if isinstance(dwells[g], torch.Tensor):
                d_g = dwells[g].to(dtype=torch.float64, device=device)
            else:
                d_g = torch.full((bsz,), float(dwells[g]), dtype=torch.float64, device=device)
            delta_u = (d_g * vel_g).clamp(min=0.0)
            pos_dur = delta_u > 0.0
            safe_du = torch.where(pos_dur, delta_u, torch.ones_like(delta_u))
            zero = torch.zeros_like(delta_u)

            w_g_stages = []
            for s in range(self.n_stages):
                left = torch.minimum(torch.maximum(torch.full_like(u_prev, float(s)) - u_prev, zero), delta_u)
                if s == self.n_stages - 1:
                    right = delta_u
                else:
                    right = torch.minimum(torch.maximum(torch.full_like(u_prev, float(s + 1)) - u_prev, zero), delta_u)
                overlap = (right - left).clamp(min=0.0)
                w_s = torch.where(pos_dur, overlap / safe_du, zero)
                w_g_stages.append(w_s)

            w_g = torch.stack(w_g_stages, dim=-1)
            w_sum = w_g.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            w_g = torch.where(pos_dur.unsqueeze(-1), w_g / w_sum, torch.zeros_like(w_g))
            w_list.append(w_g)

            u_next = u_prev + delta_u
            u_list.append(u_next)
            u_prev = u_next

        return torch.stack(w_list, dim=1), torch.stack(u_list, dim=1)

    def propagate_kinetics_fp64(
        self,
        transient_log_rates: list[torch.Tensor],
        clock_vels: list[torch.Tensor],
        dwells: list[torch.Tensor | float],
        terminal_log_ratios: torch.Tensor,
        z_ligand_mM: torch.Tensor,
        is_slow_ntp: torch.Tensor,
        gamma_override: torch.Tensor | None = None,
        gamma_esc_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Zone 3 (FP64): Propagate transient K-state CTMC across `[N_seq, N_cond]` and apply competing-risk readout."""
        W, u_traj = self.compute_stage_weights_fp64(clock_vels, dwells)
        n_seq = W.shape[0]
        device = W.device

        z64 = z_ligand_mM.to(dtype=torch.float64, device=device)
        if z64.ndim == 1:
            z64 = z64.unsqueeze(0).expand(n_seq, -1)
        n_cond = z64.shape[1]

        slow_b = is_slow_ntp.to(device=device) > 0
        if slow_b.ndim == 1:
            slow_b = slow_b.unsqueeze(0).expand(n_seq, -1)

        gamma_100 = (
            torch.exp(self.log_gamma_100.to(torch.float64).clamp(-10.0, 10.0))
            if gamma_override is None
            else gamma_override.to(torch.float64)
        )
        gamma_tr = torch.where(slow_b, gamma_100, torch.ones_like(z64))
        if self.separate_escape_clock:
            g_esc_val = (
                torch.exp(self.log_gamma_100_esc.to(torch.float64).clamp(-10.0, 10.0))
                if gamma_esc_override is None
                else gamma_esc_override.to(torch.float64)
            )
            gamma_esc = torch.where(slow_b, g_esc_val, torch.ones_like(z64))
        else:
            gamma_esc = gamma_tr if gamma_esc_override is None else torch.where(slow_b, gamma_esc_override.to(torch.float64), torch.ones_like(z64))

        r_term = torch.exp(terminal_log_ratios.to(torch.float64).clamp(min=-25.0, max=25.0))
        s_term = 1.0 / (1.0 + gamma_esc.unsqueeze(-1) * r_term.unsqueeze(1))

        g_pre = len(transient_log_rates)

        # Dual-regime high-precision specialized path for irreversible K = 2
        if self.k_states == 2 and self.irreversible_k2:
            a_int = torch.zeros(n_seq, dtype=torch.float64, device=device)
            p_init2 = torch.zeros((n_seq, n_cond, 2), dtype=torch.float64, device=device)
            p_init2[:, :, 0] = 1.0
            p_traj_list = [p_init2]
            for g in range(g_pre):
                d_g = (
                    dwells[g].to(dtype=torch.float64, device=device)
                    if isinstance(dwells[g], torch.Tensor)
                    else torch.full((n_seq,), float(dwells[g]), dtype=torch.float64, device=device)
                )
                k_gs = torch.exp(
                    transient_log_rates[g].to(torch.float64).squeeze(-1).clamp(min=-25.0, max=self.max_general_log_rate)
                )
                a_int = a_int + d_g * (W[:, g, :] * k_gs).sum(dim=-1)
                exp_g = (gamma_tr * z64 * a_int.unsqueeze(1)).clamp(min=0.0)
                p_traj_list.append(torch.stack([torch.exp(-exp_g), -torch.expm1(-exp_g)], dim=-1))

            exposure = (gamma_tr * z64 * a_int.unsqueeze(1)).clamp(min=0.0)
            p_uncap = torch.exp(-exposure)
            q_cap = -torch.expm1(-exposure)
            p_pre = p_traj_list[-1]
            s0, s1 = s_term.unbind(dim=-1)
            p_rt = torch.where(
                exposure < math.log(2.0),
                s0 + q_cap * (s1 - s0),
                s1 + p_uncap * (s0 - s1),
            )
            return {
                "p_rt": p_rt,
                "p_pre": p_pre,
                "p_traj": torch.stack(p_traj_list, dim=2),
                "s_term": s_term,
                "r_term": r_term,
                "a_integrated": a_int,
                "stage_weights": W,
                "u_traj": u_traj,
            }

        # General chronological K-state CTMC propagation with scaling-and-squaring stiffness control
        p_state = torch.zeros((n_seq, n_cond, self.k_states), dtype=torch.float64, device=device)
        p_state[:, :, 0] = 1.0
        p_traj_list = [p_state]

        for g in range(g_pre):
            d_g = (
                dwells[g].to(dtype=torch.float64, device=device)
                if isinstance(dwells[g], torch.Tensor)
                else torch.full((n_seq,), float(dwells[g]), dtype=torch.float64, device=device)
            )
            rates_g = torch.exp(transient_log_rates[g].to(torch.float64).clamp(min=-25.0, max=self.max_general_log_rate))

            for s in range(self.n_stages):
                tau_gs = gamma_tr * (d_g * W[:, g, s]).unsqueeze(1)
                Q = torch.zeros((n_seq, n_cond, self.k_states, self.k_states), dtype=torch.float64, device=device)
                for ch_idx, (src_a, dst_b, is_lig) in enumerate(self.transitions):
                    k_val = rates_g[:, s, ch_idx].unsqueeze(1)
                    rate_ab = (z64 * k_val) if is_lig else k_val.expand(-1, n_cond)
                    Q[:, :, src_a, dst_b] = Q[:, :, src_a, dst_b] + rate_ab

                row_off_sum = Q.sum(dim=-1)
                diag_idx = torch.arange(self.k_states, device=device)
                Q[:, :, diag_idx, diag_idx] = -row_off_sum

                mat_arg = tau_gs.unsqueeze(-1).unsqueeze(-1) * Q
                P_step = stochastic_matrix_exp_fp64(mat_arg)
                p_state = torch.matmul(p_state.unsqueeze(-2), P_step).squeeze(-2)

            p_traj_list.append(p_state)

        p_rt = (p_state * s_term).sum(dim=-1)
        return {
            "p_rt": p_rt,
            "p_pre": p_state,
            "p_traj": torch.stack(p_traj_list, dim=2),
            "s_term": s_term,
            "r_term": r_term,
            "stage_weights": W,
            "u_traj": u_traj,
        }


class PrefixCTMCModel(nn.Module):
    """End-to-End Universal Prefix CTMC combining RibonanzaBackbone + UniversalKineticDecoder."""

    def __init__(
        self,
        model_dir: Path | str,
        backbone_mode: Literal["frozen", "lora", "full", "random_init"] = "frozen",
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        k_states: int = 2,
        n_stages: int = 2,
        top_b: int = 16,
        hard_null_threshold: bool = False,
        irreversible_k2: bool = True,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = RibonanzaBackbone(
            model_dir=model_dir,
            mode=backbone_mode,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            load_pretrained=load_pretrained,
        )
        self.decoder = UniversalKineticDecoder(
            d_single=256,
            d_pair=64,
            k_states=k_states,
            n_stages=n_stages,
            top_b=top_b,
            hard_null_threshold=hard_null_threshold,
            irreversible_k2=irreversible_k2,
        )

    def forward_prefix_grid(
        self,
        full_tokens: torch.Tensor,
        prefix_lengths: tuple[int, ...] | list[int],
        z_ligand_mM: torch.Tensor,
        is_slow_ntp: torch.Tensor,
        prefix_dedup_groups: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        dwell_scale: float = 20.0,
        use_bf16_trunk: bool = False,
    ) -> dict[str, torch.Tensor | list]:
        assert len(prefix_lengths) >= 2
        g_total = len(prefix_lengths)
        transient_rates = []
        clock_vels = []
        dwells = []
        prefix_diagnostics = []
        terminal_reactivity = None

        amp_enabled = use_bf16_trunk and full_tokens.is_cuda
        for g, ell in enumerate(prefix_lengths):
            is_term = g == (g_total - 1)
            if prefix_dedup_groups is not None:
                uniq_idx, inv_idx = prefix_dedup_groups[g]
                sub_toks = full_tokens[uniq_idx, :ell]
            else:
                sub_toks = full_tokens[:, :ell]
                inv_idx = None

            with torch.autocast(
                device_type="cuda" if full_tokens.is_cuda else "cpu",
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                H_g, P_g, R_g = self.backbone(sub_toks)

            scored = self.decoder.score_unique_prefix_bucket(H_g, P_g, is_terminal=is_term)

            if not is_term:
                vel = scored["clock_vel"][inv_idx] if inv_idx is not None else scored["clock_vel"]
                tr = scored["transient_log_rates"][inv_idx] if inv_idx is not None else scored["transient_log_rates"]
                clock_vels.append(vel)
                transient_rates.append(tr)
                dwells.append(float(prefix_lengths[g + 1] - ell) / dwell_scale)
                prefix_diagnostics.append(scored)
            else:
                term_lr = scored["terminal_log_ratios"][inv_idx] if inv_idx is not None else scored["terminal_log_ratios"]
                terminal_reactivity = R_g[inv_idx] if inv_idx is not None else R_g
                prefix_diagnostics.append(scored)

        kin = self.decoder.propagate_kinetics_fp64(
            transient_log_rates=transient_rates,
            clock_vels=clock_vels,
            dwells=dwells,
            terminal_log_ratios=term_lr,
            z_ligand_mM=z_ligand_mM,
            is_slow_ntp=is_slow_ntp,
        )
        kin["terminal_reactivity"] = terminal_reactivity
        kin["prefix_diagnostics"] = prefix_diagnostics
        return kin


def beta_binomial_nll_fp64(
    bound: torch.Tensor,
    unbound: torch.Tensor,
    p_pred: torch.Tensor,
    log_phi: torch.Tensor,
    reaction_offset: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 Beta-Binomial negative log-likelihood over valid biological-reaction counts (phi in [1, 1e6])."""
    b64 = bound.to(torch.float64)
    u64 = unbound.to(torch.float64)
    n64 = b64 + u64
    valid = (bound >= 0) & (unbound >= 0) & (n64 >= 1.0)

    b_safe = torch.where(valid, b64, torch.zeros_like(b64))
    u_safe = torch.where(valid, u64, torch.zeros_like(u64))
    n_safe = b_safe + u_safe

    logit_p = safe_logit(p_pred.to(torch.float64))
    if reaction_offset is not None:
        logit_p = logit_p + reaction_offset.to(torch.float64)
    mu = torch.sigmoid(logit_p).clamp(min=1e-12, max=1.0 - 1e-12)
    # Clamp log_phi BEFORE exp so extreme values never produce NaN gradients!
    phi = log_phi.to(torch.float64).clamp(min=0.0, max=math.log(1e6)).exp()

    alpha = mu * phi
    beta = (1.0 - mu) * phi

    log_comb = torch.lgamma(n_safe + 1.0) - torch.lgamma(b_safe + 1.0) - torch.lgamma(u_safe + 1.0)
    log_beta_num = torch.lgamma(b_safe + alpha) + torch.lgamma(u_safe + beta) - torch.lgamma(n_safe + phi)
    log_beta_den = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(phi)
    ll = log_comb + log_beta_num - log_beta_den

    nll = torch.where(valid, -ll, torch.zeros_like(ll))
    denom = valid.to(torch.float64).sum().clamp(min=1.0)
    return nll.sum() / denom, valid.sum()


def chen_student_t_nll_fp64(
    log_ts_obs: torch.Tensor,
    p_pred_z0: torch.Tensor,
    delta_chen: torch.Tensor,
    log_sigma_chen: torch.Tensor,
    df: float = 4.0,
) -> torch.Tensor:
    """Normalized Student-t_nu observation NLL for Chen 2013 log(TS) (handles TS < 1 cleanly)."""
    y = log_ts_obs.to(torch.float64)
    logit_c = safe_logit(p_pred_z0.to(torch.float64)) + delta_chen.to(torch.float64)
    mu_log_ts = F.softplus(-logit_c)
    log_sigma = log_sigma_chen.to(torch.float64).clamp(min=math.log(1e-3), max=math.log(10.0))
    sigma = log_sigma.exp()
    z = (y - mu_log_ts) / sigma
    nu = float(df)
    const = 0.5 * math.log(nu * math.pi) + math.lgamma(0.5 * nu) - math.lgamma(0.5 * (nu + 1.0))
    nll = const + log_sigma + 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)
    return nll.mean()
