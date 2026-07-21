"""
Autoresearch pretraining script. Single-GPU, single-file.
Cherry-picked and simplified from nanochat.
Usage: uv run train.py
"""

import os
import sys
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
# Windows MAX_PATH (260 char) workaround: torch.compile's fused-kernel filenames are
# very long, so keep the inductor/triton cache roots short to stay under the limit.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", r"E:\tc\ind")
os.environ.setdefault("TRITON_CACHE_DIR", r"E:\tc\tri")

import gc
import math
import time
import random
import bisect
import collections
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

def sdpa_attention(q, k, v, window_size, causal=True):
    """Causal (optionally sliding-window) attention via PyTorch SDPA.
    q: [B,T,Hq,D], k/v: [B,T,Hkv,D]. causal=False -> full bidirectional (MLM)."""
    B, T, Hq, D = q.shape
    w = window_size[0]  # window_size=(left, right); these layers always use right=0
    q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # -> [B,H,T,D]
    enable_gqa = q.shape[2] != k.shape[2]
    if not causal:
        # GPT-BERT masked-LM pass: every position attends to every position.
        attn_mask, is_causal = None, False
    elif w >= T - 1:
        # full causal window: use the flash fast path, no explicit mask needed
        attn_mask, is_causal = None, True
    else:
        # banded sliding window: query i attends to keys in [i-w, i]
        idx = torch.arange(T, device=q.device)
        attn_mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= idx[:, None] - w)
        is_causal = False
    y = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask,
                                       is_causal=is_causal, enable_gqa=enable_gqa)
    return y.transpose(1, 2)  # -> [B,T,Hq,D]

from prepare import MAX_SEQ_LEN, MAX_EPOCHS, Tokenizer, make_dataloader, evaluate_bpb

# Epoch-budget override (underfitting probes): stretches every progress-based
# schedule (LR/WD/SLW/MTP) over the new budget. prepare.py stays read-only.
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", MAX_EPOCHS))

# GPT Model

@dataclass
class GPTConfig:
    sequence_len: int = 256
    vocab_size: int = 8192
    n_layer: int = 10
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 384
    window_pattern: str = "SSSL"
    block_passes: int = 1  # weight-tied passes over the block stack (looped depth)


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included).
    VALUE_EMBEDS=0 (env) ablates ResFormer value residuals entirely (-16.8M params @ 50M)."""
    if os.environ.get("VALUE_EMBEDS", "1") == "0":
        return False
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, causal=True):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)

        y = sdpa_attention(q, k, v, window_size, causal)
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # SwiGLU: SiLU(gate) * up. Hidden ~= 8/3 * n_embd keeps params ~= the old
        # 4x ReLU^2 MLP (3*hidden ~= 8*n_embd), so this is a QUALITY change, not a
        # capacity change (capacity hurts in the underfit regime).
        hidden = (8 * config.n_embd // 3 // 64) * 64  # 1344 for n_embd=512
        self.c_fc = nn.Linear(config.n_embd, 2 * hidden, bias=False)  # gate + up
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        gate, up = self.c_fc(x).chunk(2, dim=-1)
        x = F.silu(gate) * up
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size, causal=True):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, causal)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # MTP: light per-offset projections; head j logits = lm_head(norm(mtp_proj[j-1](x))).
        # Empty (no params) when MTP is off -> model is byte-identical to the STP baseline.
        self.mtp_proj = nn.ModuleList(
            [nn.Linear(config.n_embd, config.n_embd, bias=False) for _ in range(MTP_K - 1)]
            if (MTP_ENABLE and MTP_K > 1) else []
        )
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        # Delta AttnRes x looped depth probe (DELTA_ROUTE=1): routes each sublayer
        # over the token embedding and every prior sublayer delta across passes,
        # giving pass-2 sublayers access to pass-1 outputs. One query per sublayer
        # application (2L*passes). Off = exact baseline (None, no params).
        self.attn_res_q = (
            nn.Parameter(torch.zeros(2 * config.n_layer * config.block_passes, config.n_embd))
            if DELTA_ROUTE else None
        )
        # Value embeddings
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        # Rotary embeddings
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        # MTP projections start as identity: each t+k head begins as a copy of the
        # t+1 predictor (lm_head(norm(x))) and specializes to the further offset.
        for proj in self.mtp_proj:
            torch.nn.init.eye_(proj.weight)
        # Transformer blocks
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        # Per-layer scalars
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        if self.attn_res_q is not None:
            self.attn_res_q.zero_()  # uniform routing at init (paper, no gate)
        # Value embeddings
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)
        # Gate weights init to zero (sigmoid(0)=0.5, scaled by 2 -> 1.0 = neutral)
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        # Cast embeddings to bf16
        self.transformer.wte.to(dtype=torch.bfloat16)
        for ve in self.value_embeds.values():
            ve.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def estimate_flops(self):
        """Estimated FLOPs per token (forward + backward)."""
        nparams = sum(p.numel() for p in self.parameters())
        value_embeds_numel = sum(ve.weight.numel() for ve in self.value_embeds.values())
        nparams_exclude = (self.transformer.wte.weight.numel() + value_embeds_numel +
                          self.resid_lambdas.numel() + self.x0_lambdas.numel() +
                          (self.attn_res_q.numel() if self.attn_res_q is not None else 0))
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * (nparams - nparams_exclude) + attn_flops

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = (self.resid_lambdas.numel() + self.x0_lambdas.numel() +
                   (self.attn_res_q.numel() if self.attn_res_q is not None else 0))
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        return {
            'wte': wte, 'value_embeds': value_embeds, 'lm_head': lm_head,
            'transformer_matrices': transformer_matrices, 'scalars': scalars, 'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
        model_dim = self.config.n_embd
        # MTP projection matrices join the Muon-optimized matrix group (grouped by
        # shape below); empty when MTP is off. Keeps the param-count assert balanced.
        matrix_params = list(self.transformer.h.parameters()) + list(self.mtp_proj.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        delta_params = [self.attn_res_q] if self.attn_res_q is not None else []
        assert len(list(self.parameters())) == (len(matrix_params) + len(embedding_params) +
            len(lm_head_params) + len(value_embeds_params) + len(resid_params) +
            len(x0_params) + len(delta_params))
        # Scale LR ∝ 1/√dmodel (tuned at 768 dim)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=VE_WEIGHT_DECAY),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        if delta_params:
            param_groups.append(dict(kind='adamw', params=delta_params, lr=scalar_lr * 0.1,
                                     betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0))
        param_groups = [g for g in param_groups if g['params']]  # VE ablation leaves an empty group
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    @torch.compiler.disable
    def route_append(self, state, v):
        """Register a new depth source, scored against all sublayer queries.
        Runs eager: variable stack lengths under compile caused long per-stage
        inductor recompiles."""
        state["v"].append(v)
        state["logits"].append(torch.einsum('sd,btd->sbt', self.attn_res_q.float(), norm(v).float()))

    @staticmethod
    @torch.compiler.disable
    def route_mix(state, residual, s):
        """Softmax attention over depth sources (row s), mixed into the residual.
        Feeds only the sublayer input; the stream update itself ignores it."""
        logits = torch.stack([lg[s] for lg in state["logits"]])  # [k, B, T] fp32
        w = logits.softmax(0).to(residual.dtype)
        mix = w[0, ..., None] * state["v"][0]
        for j in range(1, len(state["v"])):
            mix = mix + w[j, ..., None] * state["v"][j]
        return residual + mix

    def forward(self, idx, targets=None, reduction='mean', mtp_weight=0.0, causal=True):
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = self.transformer.wte(idx)
        x = norm(x)
        x0 = x
        route = None
        if self.attn_res_q is not None:
            route = {"v": [], "logits": []}  # emb + every sublayer delta, across passes
            self.route_append(route, x0)
        s = 0
        for _ in range(self.config.block_passes):  # weight-tied passes; 1 = baseline
            for i, block in enumerate(self.transformer.h):
                ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
                base = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
                if route is None:
                    x = block(base, ve, cos_sin, self.window_sizes[i], causal)
                else:
                    # Routed mix feeds only the sublayer input (x = base + out); it is
                    # not carried into the residual stream. Carrying it (x = h + out)
                    # was tried and discarded: the zero-init norm-amplified deltas
                    # destabilized training.
                    h = self.route_mix(route, base, s); s += 1
                    a = block.attn(norm(h), ve, cos_sin, self.window_sizes[i], causal)
                    x = base + a
                    self.route_append(route, a)
                    h = self.route_mix(route, x, s); s += 1
                    m = block.mlp(norm(h))
                    x = x + m
                    self.route_append(route, m)
        x = norm(x)

        softcap = 15
        logits = self.lm_head(x)
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=reduction)
            # MTP auxiliary heads: predict t+1+j from the same final hidden x, scaled
            # by mtp_weight (schedule-gated; 0.0 disables). Targets shift left by j and
            # the last j positions become ignore_index (no cross-row look-ahead).
            if MTP_ENABLE and mtp_weight != 0:
                for j, proj in enumerate(self.mtp_proj, start=1):
                    tj = torch.full_like(targets, -1)
                    tj[:, :-j] = targets[:, j:]
                    lj = self.lm_head(norm(proj(x))).float()
                    lj = softcap * torch.tanh(lj / softcap)
                    aux = F.cross_entropy(lj.view(-1, lj.size(-1)), tj.view(-1),
                                          ignore_index=-1, reduction=reduction)
                    loss = loss + mtp_weight * aux
            return loss
        return logits

# Optimizer (MuonAdamW, single GPU only)

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)

@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    # Polar express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    # NorMuon variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for 2D matrix params, AdamW for others."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group):
        for p in group['params']:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p, grad, state['exp_avg'], state['exp_avg_sq'],
                            self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                            self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)

    def _step_muon(self, group):
        params = group['params']
        if not params:
            return
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        # A param may have no grad this step (e.g. MTP projections during a phase
        # where the aux loss is gated off); treat a missing grad as zero -> zero
        # Newton-Schulz update for that param, leaving it effectively frozen.
        stacked_grads = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in params])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        muon_step_fused(stacked_grads, stacked_params,
                        state["momentum_buffer"], state["second_momentum_buffer"],
                        self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                        self._muon_beta2_t, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)

# Hyperparameters (edit these directly, no CLI flags needed)

# Model architecture
ASPECT_RATIO = int(os.environ.get("ASPECT_RATIO", "64"))  # model_dim = depth*ASPECT_RATIO (env-overridable for size sweep; 80 -> n_embd 640)
HEAD_DIM = 128          # target head dimension for attention
WINDOW_PATTERN = "L"    # all full-causal: routes every layer through SDPA flash (no banded mask)

# Optimization
TOTAL_BATCH_SIZE = 2**19 # ~524K tokens per optimizer step
EMBEDDING_LR = 0.6      # learning rate for token embeddings (Adam)
UNEMBEDDING_LR = 0.004  # learning rate for lm_head (Adam)
MATRIX_LR = float(os.environ.get("MATRIX_LR", "0.10"))  # Muon LR for matrices (env-overridable; retune for larger n_embd which under-trains at fixed budget)
SCALAR_LR = 0.5         # learning rate for per-layer scalars (Adam)
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "0.2"))  # Muon WD (env-overridable; a larger model overfits 10M words -> wants MORE reg)
VE_WEIGHT_DECAY = 0.1   # decoupled AdamW weight decay on value embeddings (per-token memorization table; was 0.0)
ADAM_BETAS = (0.8, 0.95) # Adam beta1, beta2
WARMUP_RATIO = float(os.environ.get("WARMUP_RATIO", "0.0"))  # LR warmup frac (env; >0 slows early word acquisition -> spreads it into the AoA measurement window)
WARMDOWN_RATIO = float(os.environ.get("WARMDOWN_RATIO", "0.5"))  # fraction of total training for LR warmdown
FINAL_LR_FRAC = float(os.environ.get("FINAL_LR_FRAC", "0.0"))    # final LR as fraction of initial (LR floor)

# Model size
DEPTH = int(os.environ.get("DEPTH", "8"))  # transformer layers (env-overridable for depth-scaling; model_dim = DEPTH*ASPECT_RATIO so hold ASPECT_RATIO to widen, lower it to isolate depth at fixed width)
# Looped depth (weight-tied, universal-transformer style): run the whole block
# stack BLOCK_PASSES times per forward, so effective depth is BLOCK_PASSES*DEPTH
# at unchanged parameter count. 1 = baseline. P=2 is the main result: val_bpb
# improves by 0.004 to 0.007 and the benchmark average by ~0.6 over two seeds,
# at zero extra parameters; P=3 lands within noise of P=2.
BLOCK_PASSES = int(os.environ.get("BLOCK_PASSES", "2"))
# Delta AttnRes routing: route each sublayer input over the embedding and all
# prior sublayer deltas, including across passes. Tested and discarded: neutral
# to negative on val_bpb and the benchmarks (see paper Section 5).
DELTA_ROUTE = os.environ.get("DELTA_ROUTE", "0") == "1"
# Curriculum learning (CURRICULUM=1): easy-to-hard document ordering at an
# identical token budget (see curriculum_dataloader), difficulty scored by
# unigram surprisal and doc length. Tested and discarded: regressed val_bpb.
CURRICULUM = os.environ.get("CURRICULUM", "0") == "1"
CURRICULUM_C0 = 0.1    # initial unlocked fraction of the difficulty-sorted corpus
CURRICULUM_FRAC = 0.5  # fraction of training at which competence reaches 1.0
# Fast dataloader (FAST_LOADER=1, default): pretokenized doc cache + length-
# bucketed best-fit packing. Produces bit-identical batches to
# prepare.make_dataloader (see fast_dataloader docstring), much faster: the
# baseline loader burned ~5s of GPU-idle Python per step scanning a 1000-doc
# buffer. FAST_LOADER=0 falls back to the original loader.
FAST_LOADER = os.environ.get("FAST_LOADER", "1") == "1"
DEVICE_BATCH_SIZE = int(os.environ.get("DEVICE_BATCH_SIZE", "16"))  # per-device batch (env-overridable; lower if OOM, e.g. 70M+MLM bidirectional)

# Sequence Length Warmup (SLW): train on short contexts early, ramp to MAX_SEQ_LEN.
# Each [DEVICE_BATCH_SIZE, MAX_SEQ_LEN] microbatch is reshaped to [.., T] so tokens/
# step, epochs and budget are identical; only the attention context window shrinks.
SLW_ENABLE = True
SLW_START = 256          # initial context length (power of 2 dividing MAX_SEQ_LEN)
SLW_WARMUP_FRAC = 0.5    # ramp SLW_START -> MAX_SEQ_LEN over the first this fraction of training
SEQ_CAP = int(os.environ.get("SEQ_CAP", str(MAX_SEQ_LEN)))  # cap TRAINING context (env; 512/256 trains short, eval still 2048)

# Multi-Token Prediction (MTP): auxiliary heads predict t+2..t+K from the final
# hidden state (Gloeckle 2024 / DeepSeek-V3). Head 0 (lm_head, t+1) is unchanged,
# so val_bpb and inference stay comparable to the non-MTP baseline. Extra heads
# are light (one projection plus the shared lm_head) and dropped at inference.
MTP_ENABLE = True
MTP_K = 2         # predict t+1 (head 0) through t+K; K=2 is the tuned optimum
MTP_WEIGHT = 0.3  # weight on each auxiliary CE term; tuned optimum (inverted-U)

# GPT-BERT hybrid (Charpentier & Samuel 2024): train a fraction of microbatches
# as a shifted masked-LM with bidirectional attention, predicting the masked
# token at position t from position t-1's hidden state, so the same lm_head
# serves both objectives. Masked positions use a reserved [MASK] token. The
# eval metric (evaluate_bpb) is causal-only, so MLM is a pure auxiliary signal.
MLM_ENABLE = True
MLM_PROB = float(os.environ.get("MLM_PROB", "0.15"))  # fraction of microbatches trained as masked-LM; tuned optimum
MLM_MASK_RATIO = 0.30  # fraction of tokens masked within an MLM microbatch

# Age-of-Acquisition (AoA) milestone checkpointing. When AOA_DUMP=1, snapshot
# the raw (pre-SWA) weights at each BabyLM words-seen milestone so the
# babylm-eval AoA_word benchmark can track word surprisal across training.
# Off by default, with zero effect on normal runs.
AOA_DUMP = os.environ.get("AOA_DUMP") == "1"
AOA_MILESTONES = list(range(1, 10)) + list(range(10, 101, 10))  # 1..9M, then 10..100M

# Setup: tokenizer, model, optimizer, dataloader

t_start = time.time()
SEED = int(os.environ.get("SEED", "42"))      # env-overridable for seed-variance runs
RUN_TAG = os.environ.get("RUN_TAG", "")       # namespaces checkpoint + AoA dump dir per sweep config
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
print(f"Run config: SEED={SEED} MLM_PROB={MLM_PROB} MLM_ENABLE={MLM_ENABLE} "
      f"DEPTH={DEPTH} ASPECT_RATIO={ASPECT_RATIO} MATRIX_LR={MATRIX_LR} WEIGHT_DECAY={WEIGHT_DECAY} "
      f"SEQ_CAP={int(os.environ.get('SEQ_CAP', str(MAX_SEQ_LEN)))} WARMUP_RATIO={WARMUP_RATIO} DEVICE_BATCH_SIZE={DEVICE_BATCH_SIZE} "
      f"BLOCK_PASSES={BLOCK_PASSES} DELTA_ROUTE={DELTA_ROUTE} CURRICULUM={CURRICULUM} "
      f"FAST_LOADER={FAST_LOADER} RUN_TAG={RUN_TAG!r} AOA_DUMP={os.environ.get('AOA_DUMP') == '1'}")
torch.set_float32_matmul_precision("high")
device = torch.device("cuda")
autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
# Ampere BF16 tensor-core peak (RTX 3060, FP32 accumulate), used for MFU reporting.
AMPERE_BF16_PEAK_FLOPS = 25.5e12

tokenizer = Tokenizer.from_directory()
vocab_size = tokenizer.get_vocab_size()
print(f"Vocab size: {vocab_size:,}")

# GPT-BERT [MASK]: reuse a reserved special token (never appears in data, so its
# embedding is free to specialize as the mask vector). reserved_0 is BOS; use _1.
MASK_ID = tokenizer.special_tokens["<|reserved_1|>"]
mlm_rng = random.Random(1234 + SEED)  # host-side coin (seed-dependent so seed-variance runs differ)

def build_model_config(depth):
    base_dim = depth * ASPECT_RATIO
    model_dim = ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
    num_heads = model_dim // HEAD_DIM
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=WINDOW_PATTERN, block_passes=BLOCK_PASSES,
    )

config = build_model_config(DEPTH)
print(f"Model config: {asdict(config)}")

with torch.device("meta"):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()

param_counts = model.num_scaling_params()
print("Parameter counts:")
for key, value in param_counts.items():
    print(f"  {key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print(f"Estimated FLOPs per token: {num_flops_per_token:e}")

tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

optimizer = model.setup_optimizer(
    unembedding_lr=UNEMBEDDING_LR,
    embedding_lr=EMBEDDING_LR,
    scalar_lr=SCALAR_LR,
    adam_betas=ADAM_BETAS,
    matrix_lr=MATRIX_LR,
    weight_decay=WEIGHT_DECAY,
)

# Raise dynamo's recompile limit: GPT-BERT's causal/MLM variants across the SLW
# context lengths, plus DELTA_ROUTE's per-block graph breaks, exceed the default
# limit of 8 specializations. Past the limit dynamo falls back to eager and
# steps run about 10x slower.
torch._dynamo.config.recompile_limit = 512
model = torch.compile(model, dynamic=False)

class _BestFitBuffer:
    """Length-bucketed doc buffer that reproduces make_dataloader's best-fit
    selection exactly (earliest-inserted doc of the largest length that fits)
    via FIFO buckets and bisect over sorted lengths, in O(log n) instead of an
    O(1000) linear scan per placed doc."""

    def __init__(self):
        self.buckets = {}   # length -> deque of docs, insertion order
        self.lengths = []   # sorted lengths currently present
        self.count = 0

    def add(self, doc):
        length = len(doc)
        bucket = self.buckets.get(length)
        if bucket is None:
            self.buckets[length] = bucket = collections.deque()
            bisect.insort(self.lengths, length)
        bucket.append(doc)
        self.count += 1

    def _pop(self, length):
        bucket = self.buckets[length]
        doc = bucket.popleft()
        if not bucket:
            del self.buckets[length]
            del self.lengths[bisect.bisect_left(self.lengths, length)]
        self.count -= 1
        return doc

    def take_fit(self, remaining):
        """Earliest-inserted doc of the largest length <= remaining, else None."""
        i = bisect.bisect_right(self.lengths, remaining) - 1
        return self._pop(self.lengths[i]) if i >= 0 else None

    def take_shortest(self):
        return self._pop(self.lengths[0])


def _pretok_rowgroups(tokenizer):
    """Tokenize the train split once, cached per parquet row group so that
    prepare._document_batches' refill chunking (128 docs, resetting at row-
    group boundaries) can be replicated exactly, so buffer states, and hence
    batches, stay bit-identical to the original loader."""
    import pickle
    import numpy as np
    import pyarrow.parquet as pq
    from prepare import CACHE_DIR, DATA_DIR, VAL_FILENAME, list_parquet_files
    cache_path = os.path.join(CACHE_DIR, "pretok_v1.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    print("FastLoader: tokenizing corpus (one-time, cached)...")
    bos = tokenizer.get_bos_token_id()
    val_path = os.path.join(DATA_DIR, VAL_FILENAME)
    rowgroups = []
    for path in list_parquet_files():
        if path == val_path:
            continue
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            texts = pf.read_row_group(rg).column("text").to_pylist()
            rowgroups.append([np.asarray(ids, dtype=np.int16)
                              for ids in tokenizer.encode(texts, prepend=bos)])
    with open(cache_path, "wb") as f:
        pickle.dump(rowgroups, f)
    print(f"FastLoader: cached {sum(map(len, rowgroups)):,} docs "
          f"({len(rowgroups)} row groups) to {cache_path}")
    return rowgroups


def fast_dataloader(tokenizer, B, T, buffer_size=1000, tokenizer_batch_size=128):
    """Drop-in replacement for prepare.make_dataloader(split="train") emitting
    BIT-IDENTICAL batches: same doc stream (sorted shards, row-group order,
    128-doc refill chunks), same best-fit/crop selection (_BestFitBuffer),
    same epoch accounting. Only the implementation is faster: docs are
    pretokenized (no per-epoch Morfessor cost, ~26-57s/epoch) and selection
    is bucketed (the 1000-doc scan measured ~5s of GPU-idle CPU per step)."""
    rowgroups = _pretok_rowgroups(tokenizer)

    def chunk_stream():
        epoch = 1
        while True:
            for rg in rowgroups:
                for i in range(0, len(rg), tokenizer_batch_size):
                    yield rg[i:i + tokenizer_batch_size], epoch
            epoch += 1

    chunks = chunk_stream()
    row_capacity = T + 1
    buf = _BestFitBuffer()
    epoch = 1

    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=True)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device="cuda")
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                while buf.count < buffer_size:
                    chunk, epoch = next(chunks)
                    for d in chunk:
                        buf.add(d)
                remaining = row_capacity - pos
                doc = buf.take_fit(remaining)
                if doc is not None:
                    row_buffer[row_idx, pos:pos + len(doc)] = torch.from_numpy(doc.astype("int64"))
                    pos += len(doc)
                else:
                    doc = buf.take_shortest()
                    row_buffer[row_idx, pos:pos + remaining] = torch.from_numpy(doc[:remaining].astype("int64"))
                    pos += remaining
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        yield inputs, targets, epoch


def _curriculum_docs(tokenizer):
    """Tokenize and difficulty-score every training document once (cached on
    disk). Difficulty = 0.7*z(mean unigram surprisal) + 0.3*z(log token length).
    Returns {"docs": BOS-prepended token arrays sorted easy to hard,
    "total_tokens": corpus token count}."""
    import pickle
    import numpy as np
    import pyarrow.parquet as pq
    from prepare import CACHE_DIR, DATA_DIR, VAL_FILENAME, list_parquet_files
    cache_path = os.path.join(CACHE_DIR, "curriculum_v1.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    print("Curriculum: tokenizing + scoring corpus (one-time, cached)...")
    val_path = os.path.join(DATA_DIR, VAL_FILENAME)
    texts = []
    for path in list_parquet_files():
        if path == val_path:
            continue
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            texts.extend(pf.read_row_group(rg).column("text").to_pylist())
    bos = tokenizer.get_bos_token_id()
    docs = []
    for i in range(0, len(texts), 512):
        docs.extend(np.asarray(ids, dtype=np.int16)
                    for ids in tokenizer.encode(texts[i:i + 512], prepend=bos))
    counts = np.bincount(np.concatenate(docs).astype(np.int64),
                         minlength=tokenizer.get_vocab_size())
    surprisal = -np.log2(np.maximum(counts, 1) / counts.sum())
    mean_surp = np.array([surprisal[d[1:].astype(np.int64)].mean() for d in docs])
    lengths = np.array([len(d) for d in docs], dtype=np.float64)
    z = lambda v: (v - v.mean()) / v.std()
    score = 0.7 * z(mean_surp) + 0.3 * z(np.log(lengths))
    order = np.argsort(score, kind="stable")
    data = {"docs": [docs[i] for i in order], "total_tokens": int(lengths.sum())}
    with open(cache_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Curriculum: scored {len(docs):,} docs, {data['total_tokens']:,} tokens, "
          f"cached to {cache_path}")
    return data


def curriculum_dataloader(tokenizer, B, T):
    """Same packing as prepare.make_dataloader, but documents arrive competence-
    ordered instead of shuffled: at progress p, only the easiest
    c(p) = min(1, sqrt(min(1, p/CURRICULUM_FRAC)*(1-c0^2)+c0^2)) fraction of the
    difficulty-sorted corpus is sampled, in shuffled without-replacement cycles
    (Platanios et al. 2019)."""
    data = _curriculum_docs(tokenizer)
    docs, total_tokens = data["docs"], data["total_tokens"]
    n = len(docs)
    c0 = CURRICULUM_C0
    rng = random.Random(SEED)
    consumed = 0
    cycle = []
    buf = _BestFitBuffer()
    buffer_size = 1000
    row_capacity = T + 1

    def refill_buffer():
        p = consumed / (total_tokens * MAX_EPOCHS)
        c = min(1.0, math.sqrt(min(1.0, p / CURRICULUM_FRAC) * (1 - c0 * c0) + c0 * c0))
        k = max(1, int(c * n))
        while buf.count < buffer_size:
            if not cycle:
                cycle.extend(range(k))
                rng.shuffle(cycle)
            buf.add(docs[cycle.pop()])

    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=True)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device="cuda")
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                refill_buffer()
                remaining = row_capacity - pos
                doc = buf.take_fit(remaining)
                if doc is not None:
                    row_buffer[row_idx, pos:pos + len(doc)] = torch.from_numpy(doc.astype("int64"))
                    consumed += len(doc)
                    pos += len(doc)
                else:
                    doc = buf.take_shortest()
                    row_buffer[row_idx, pos:pos + remaining] = torch.from_numpy(doc[:remaining].astype("int64"))
                    consumed += len(doc)  # cropped doc counts fully, matching baseline epoch semantics
                    pos += remaining
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        yield inputs, targets, consumed // total_tokens + 1


if CURRICULUM:
    train_loader = curriculum_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN)
elif FAST_LOADER:
    train_loader = fast_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN)
else:
    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
x, y, epoch = next(train_loader)  # prefetch first batch

print(f"Max epochs: {MAX_EPOCHS}")
print(f"Gradient accumulation steps: {grad_accum_steps}")

# Schedules (all based on progress = epochs_completed / MAX_EPOCHS)

def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

def get_muon_momentum(step):
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95

def get_weight_decay(progress):
    # Constant weight decay (was WEIGHT_DECAY*(1-progress), which removed
    # regularization in the back half exactly where the val curve overfits).
    return WEIGHT_DECAY

def slw_seq_len(progress):
    # Sequence Length Warmup: context length doubles from SLW_START to MAX_SEQ_LEN
    # across [0, SLW_WARMUP_FRAC] of training, then stays at full length. SEQ_CAP
    # (env, default MAX_SEQ_LEN) caps the training context shorter than 2048. BabyLM
    # docs are short, so a 512/256 cap trims cross-doc packing (and attention memory).
    # Eval is always MAX_SEQ_LEN (prepare.py, fixed), so this is a train/eval mismatch
    # the model must generalize over.
    if not SLW_ENABLE or progress >= SLW_WARMUP_FRAC:
        return min(MAX_SEQ_LEN, SEQ_CAP)
    n_stages = int(math.log2(MAX_SEQ_LEN // SLW_START)) + 1
    stage = min(int(progress / SLW_WARMUP_FRAC * n_stages), n_stages - 1)
    return min(SLW_START * (2 ** stage), MAX_SEQ_LEN, SEQ_CAP)

def mtp_weight_sched(progress):
    # MTP aux-loss weight: on throughout training when enabled.
    return MTP_WEIGHT if MTP_ENABLE else 0.0

# Training loop

t_start_training = time.time()
smooth_train_loss = 0
total_training_time = 0
step = 0
train_loss = torch.tensor(9.0, device=device)  # fallback if a step is all-MLM microbatches

# SWA (Stochastic Weight Averaging): uniformly average the weights over the
# back half of training and evaluate that average as the final model, since
# the val curve bottoms mid-training then overfits. RMSNorm has no running
# stats, so no recalibration pass is needed after averaging.
SWA_START = 0.6  # begin averaging once progress >= this fraction of training; tuned optimum
swa_params = [torch.zeros_like(p, dtype=torch.float32) for p in model.parameters()]
swa_count = 0

# AoA milestone tracking (only active when AOA_DUMP=1).
aoa_saved = set()
if AOA_DUMP:
    aoa_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints",
                           f"aoa_steps_{RUN_TAG}" if RUN_TAG else "aoa_steps")
    os.makedirs(aoa_dir, exist_ok=True)
    print(f"AoA dump ON -> milestones {AOA_MILESTONES} (M words) into {aoa_dir}")

# Epoch tracking for progress-based schedules. `epoch` is the epoch of the next
# (prefetched) batch; it rolls over to MAX_EPOCHS+1 once the corpus has been seen
# MAX_EPOCHS times. steps_per_epoch is learned after the first epoch completes and
# is exact thereafter (the data order is deterministic).
current_epoch = epoch
epoch_start_step = 0
steps_per_epoch = None
progress = 0.0  # updated each step; also drives the SLW schedule (uses prev step's value)

while True:
    torch.cuda.synchronize()
    t0 = time.time()
    seq_len = slw_seq_len(progress)  # current SLW context length (full once progress >= SLW_WARMUP_FRAC)
    mtp_w = mtp_weight_sched(progress)  # current MTP aux-loss weight (0.0 = off this step)
    for micro_step in range(grad_accum_steps):
        # SLW: split each [B, MAX_SEQ_LEN] microbatch into shorter [.., seq_len] contexts
        # (same tokens, shorter attention window). Targets stay correctly next-token aligned.
        xb, yb = (x.view(-1, seq_len), y.view(-1, seq_len)) if seq_len < MAX_SEQ_LEN else (x, y)
        do_mlm = MLM_ENABLE and mlm_rng.random() < MLM_PROB
        if do_mlm:
            # Shifted masked-LM microbatch: mask ~MLM_MASK_RATIO of input positions with
            # [MASK], predict each masked token t from position t-1 (target shifted left by
            # one), with bidirectional attention. yb[t-1] == original token at position t.
            m = torch.rand(xb.shape, device=xb.device) < MLM_MASK_RATIO
            xb_m = torch.where(m, MASK_ID, xb)
            tgt = torch.full_like(yb, -1)
            tgt[:, :-1] = torch.where(m[:, 1:], yb[:, :-1], -1)
            with autocast_ctx:
                loss = model(xb_m, tgt, mtp_weight=0.0, causal=False)
        else:
            with autocast_ctx:
                loss = model(xb, yb, mtp_weight=mtp_w)
            train_loss = loss.detach()  # only log causal loss (MLM loss is a different scale)
        loss = loss / grad_accum_steps
        loss.backward()
        x, y, epoch = next(train_loader)

    # Detect epoch rollover (epoch is the epoch of the next, prefetched batch)
    epoch_rolled = epoch != current_epoch
    if epoch_rolled:
        if steps_per_epoch is None:
            steps_per_epoch = step - epoch_start_step
        current_epoch = epoch
        epoch_start_step = step

    # Progress through training as a fraction of MAX_EPOCHS (drives LR/WD schedules).
    # During the first epoch the length is unknown, so the in-epoch fraction stays 0.
    frac_in_epoch = 0.0 if steps_per_epoch is None else min((step - epoch_start_step) / steps_per_epoch, 1.0)
    progress = min((epoch - 1 + frac_in_epoch) / MAX_EPOCHS, 1.0)
    lrm = get_lr_multiplier(progress)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(progress)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    optimizer.step()
    model.zero_grad(set_to_none=True)

    train_loss_f = train_loss.item()

    # Fast fail: abort if loss is exploding or NaN
    if math.isnan(train_loss_f) or train_loss_f > 100:
        print("FAIL")
        exit(1)

    torch.cuda.synchronize()
    t1 = time.time()
    dt = t1 - t0

    if step > 10:
        total_training_time += dt

    # Logging
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
    pct_done = 100 * progress
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
    mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / AMPERE_BF16_PEAK_FLOPS

    print(f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.1f}% | epoch: {epoch}/{MAX_EPOCHS}    ", end="", flush=True)

    # GC management (Python's GC causes ~500ms stalls)
    if step == 0:
        gc.collect()
        gc.freeze()
        gc.disable()
    elif (step + 1) % 5000 == 0:
        gc.collect()

    # Periodic validation: eval val_bpb at each epoch boundary for a train/val
    # curve. Runs outside the timed region so training_seconds/MFU/peak_vram
    # stay clean; evaluate_bpb uses a separate val loader and doesn't touch the
    # train iterator, so training stays deterministic.
    if epoch_rolled and epoch <= MAX_EPOCHS:
        model.eval()
        with autocast_ctx:
            val_bpb_check = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)
        model.train()
        print(f"\nval @ epoch {epoch - 1}: val_bpb={val_bpb_check:.6f} | train_loss={debiased_smooth_loss:.6f}")

    # SWA: accumulate weight snapshots over the back half (outside the timed region).
    if progress >= SWA_START:
        with torch.no_grad():
            for swa, p in zip(swa_params, model.parameters()):
                swa.add_(p)
        swa_count += 1

    # AoA: snapshot raw weights at each words-seen milestone (outside timed region).
    # words_M = (full epochs done + fraction of current epoch) * 10M words/epoch.
    # steps_per_epoch is exact after epoch 1; during epoch 1 use a ~49 estimate.
    if AOA_DUMP:
        spe = steps_per_epoch if steps_per_epoch is not None else 49
        words_M = (current_epoch - 1 + min((step - epoch_start_step + 1) / spe, 1.0)) * 10.0
        for wc in AOA_MILESTONES:
            if wc not in aoa_saved and words_M >= wc:
                aoa_saved.add(wc)
                raw = getattr(model, "_orig_mod", model)
                torch.save({"model_state_dict": raw.state_dict(), "config": asdict(config),
                            "vocab_size": vocab_size, "words_M": wc},
                           os.path.join(aoa_dir, f"chck_{wc}M.pt"))
                print(f"\n[AoA] saved chck_{wc}M at step {step} (words~{words_M:.2f}M)")

    step += 1

    # Stop once the corpus has been seen MAX_EPOCHS times (the next batch would be
    # the start of epoch MAX_EPOCHS+1).
    if epoch > MAX_EPOCHS:
        break

print()  # newline after \r training log

total_tokens = step * TOTAL_BATCH_SIZE

# Final eval. First eval the raw final weights (for comparison), then load the SWA
# average and use THAT as the official metric (captures the flatter back-half minimum).
model.eval()
with autocast_ctx:
    val_bpb_raw = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)
print(f"val_bpb_raw:      {val_bpb_raw:.6f}  (final weights, pre-SWA)")

if swa_count > 0:
    with torch.no_grad():
        for swa, p in zip(swa_params, model.parameters()):
            p.copy_(swa / swa_count)

with autocast_ctx:
    val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)

# Final summary
t_end = time.time()
startup_time = t_start_training - t_start
steady_state_mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE * (step - 10) / total_training_time / AMPERE_BF16_PEAK_FLOPS if total_training_time > 0 else 0
peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

print("---")
print(f"val_bpb:          {val_bpb:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"mfu_percent:      {steady_state_mfu:.2f}")
print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
print(f"num_steps:        {step}")
print(f"epochs:           {MAX_EPOCHS}")
print(f"num_params_M:     {num_params / 1e6:.1f}")
print(f"depth:            {DEPTH}")

# Save checkpoint (state_dict + config + metadata), tagged by git commit hash.
# HF/babylm-eval export is handled separately from this raw checkpoint.
import subprocess
try:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
    ).decode().strip()
except Exception:
    commit = "nocommit"

ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")  # repo-local (gitignored)
os.makedirs(ckpt_dir, exist_ok=True)
raw_model = getattr(model, "_orig_mod", model)  # unwrap torch.compile
checkpoint = {
    "model_state_dict": raw_model.state_dict(),
    "config": asdict(config),
    "depth": DEPTH,
    "vocab_size": vocab_size,
    "val_bpb": val_bpb,
    "commit": commit,
}
ckpt_path = os.path.join(ckpt_dir, f"{commit}_{RUN_TAG}.pt" if RUN_TAG else f"{commit}.pt")
torch.save(checkpoint, ckpt_path)
print(f"checkpoint:       {ckpt_path}")

# Archive this run's log, tagged by the same git commit as the checkpoint.
# The launcher convention is `uv run train.py > run.log 2>&1`, so run.log is
# the live scratch log that gets overwritten each run. Copy it to a durable
# per-commit location, keyed by `commit` rather than HEAD-at-archive-time so
# it always matches the run that produced it.
repo_dir = os.path.dirname(os.path.abspath(__file__))
src_log = os.path.join(repo_dir, "run.log")
if commit != "nocommit" and os.path.exists(src_log):
    import shutil
    log_dir = os.path.join(repo_dir, "logs")  # repo-local (gitignored)
    os.makedirs(log_dir, exist_ok=True)
    dst_log = os.path.join(log_dir, f"{commit}.log")
    sys.stdout.flush()  # ensure the final summary lines are in run.log before copying
    shutil.copyfile(src_log, dst_log)
    print(f"log archived:     {dst_log}")
