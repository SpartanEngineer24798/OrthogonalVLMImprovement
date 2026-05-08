from __future__ import annotations
"""
Selector or Gated-selector pipeline that LOOKS UP precomputed VLM results.

What this does
--------------
* Runs the cross-attn selector (DINOv3 patch-token extractor + selector).
* If a gating model is bundled in the checkpoint, it will use the learned gate
  probability + threshold to decide whether to intervene (use selector's bucket)
  or fall back to the baseline (no-resize/original bucket).
* Chooses a resize bucket (in MPX) for each sample.
* Instead of calling the VLM, it looks up the corresponding precomputed
  VLM inference record from a provided JSONL (one line per (image, bucket)).
* Computes metrics and deltas vs a *baseline* drawn from the same JSONL
  (the line where the image was **not** resized; i.e., `was_resized == false`,
  or equivalently `resized_mpx_bucket == original_mpx_bucket`).

Why
---
This is useful when you have already run the full Screenspot benchmark for all
bucket sizes offline, and now you want to evaluate a newly trained selector
(or a gated selector trained by train_with_gating.py) without re-running any VLM calls.

Compatibility
-------------
This script is **drop-in compatible** with the previous `pipeline_lookup.py` CLI.
Just pass `--best_pt` to either:
* a selector-only checkpoint (old behavior), OR
* a **gated** bundle produced by `train_with_gating.py` (a dict with
  `selector_state`, `gate_state`, and `results.gate_threshold`).

If a gate is found in the checkpoint, we will enable gating automatically.
Otherwise we run in selector-only mode.

CLI (unchanged)
---------------
python pipeline_lookup.py \
  --image_path /path/to/images_root \
  --test_json /path/to/test.jsonl \
  --test_name screenspot_dev \
  --dataset_name screenspot_v2 \
  --best_pt /path/to/fold_00_complete.pt  # or fold_00_best.pt (selector-only) \
  --mpx_buckets 1,2,4,6,8 \
  --precomputed_jsonl /path/to/full_screenspot_all_buckets.jsonl \
  [--selector-num-heads 6] [--cache-dir /tmp/dino_cache] [--output_dir out]

Outputs
-------
* Per-item JSONL:  selector_results_<test_name>.jsonl
* Summary JSON:    selector_summary_<test_name>.json

Notes
-----
* Requires CUDA (for DINO + selector/gate forward). No VLM required/loaded.
* If a lookup for the chosen bucket is missing, the code falls back to the
  nearest bucket by absolute difference and logs a warning.
* Baseline comes from the same precompute JSONL as the record with
  `was_resized == false` (preferred) or the entry where
  `resized_mpx_bucket == original_mpx_bucket`.
"""

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T

# -----------------------------------------------------------------------------
# Utilities shared with your benchmark codebase (lighter import set)
# -----------------------------------------------------------------------------
from benchmark_selector import (
    ensure_dir,
    convert_bbox_format,
    get_dataset_adapter,
)

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig()
logger = logging.getLogger("pipeline_selector_lookup")
logger.setLevel(logging.INFO)

# ---- PyTorch 2.6 safe-load compatibility -------------------------------------
# Some training runs pickle a training Config as __main__.Config into the checkpoint.
# Define a stub and allowlist it so the safe loader can deserialize.
try:
    from torch.serialization import add_safe_globals
    class Config:  # placeholder for training-time config
        pass
    add_safe_globals([Config])
except Exception:
    pass

# -----------------------------------------------------------------------------
# Determinism / single‑GPU safety
# -----------------------------------------------------------------------------
def _sanitize_cuda_env_for_single_gpu():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    lr = os.environ.get("LOCAL_RANK")
    if lr is not None:
        try:
            if int(lr) != 0:
                os.environ["LOCAL_RANK"] = "0"
        except Exception:
            os.environ["LOCAL_RANK"] = "0"

_sanitize_cuda_env_for_single_gpu()

# -----------------------------------------------------------------------------
# Dataset row representation
# -----------------------------------------------------------------------------
@dataclass
class SampleRow:
    image_id: str
    instruction: str
    image_path: str
    orig_w: int
    orig_h: int
    gt_xyxy_original: List[float]

# -----------------------------------------------------------------------------
# DINOv3 PATCH‑TOKEN EXTRACTOR (keeps aspect; sizes to multiples of patch size)
# -----------------------------------------------------------------------------
class Dinov3PatchExtractor(nn.Module):
    """
    Produces DINO tokens (including CLS at index 0) for a single image.
    Smart‑resizes H,W to multiples of the ViT patch size while staying close to
    the original scale/aspect (mirrors training).
    """

    def __init__(self, model_id: str, device: torch.device, freeze: bool = True):
        super().__init__()
        self.device = device
        from transformers import AutoImageProcessor, AutoModel

        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)

        # discover embed dim and (if available) patch size
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            out = self.model(pixel_values=dummy, return_dict=True)
        self.embed_dim = int(out.last_hidden_state.shape[-1])

        self.mean = torch.tensor(self.proc.image_mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(self.proc.image_std, dtype=torch.float32).view(3, 1, 1)
        self.to_tensor = T.ToTensor()
        self.patch_size = int(getattr(getattr(self.model, "config", object()), "patch_size", 16))

    # -------- smart‑resize to multiples of patch size (keeps aspect/scale) -----
    @staticmethod
    def _smart_size(H: int, W: int, ps: int, r: int = 4) -> Tuple[int, int]:
        mH0, mW0 = max(1, round(H / ps)), max(1, round(W / ps))
        best = None
        for mH in range(max(1, mH0 - r), mH0 + r + 1):
            for mW in range(max(1, mW0 - r), mW0 + r + 1):
                Ht, Wt = mH * ps, mW * ps
                sH, sW = Ht / max(1e-6, H), Wt / max(1e-6, W)
                J = 2.0 * abs(sH - sW) + abs(sH - 1.0) + abs(sW - 1.0)
                cand = (J, Ht, Wt)
                if best is None or cand < best:
                    best = cand
        return int(best[1]), int(best[2])  # type: ignore

    def forward_tokens_one(self, im: Image.Image) -> Dict[str, Any]:
        if im.mode != "RGB":
            im = im.convert("RGB")
        t = self.to_tensor(im)
        t = (t - self.mean) / self.std
        H, W = t.shape[1], t.shape[2]
        Ht, Wt = self._smart_size(H, W, self.patch_size)
        t = T.functional.resize(t, [Ht, Wt], antialias=True).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(pixel_values=t, return_dict=True)
        toks = out.last_hidden_state[0]  # [1+N, D] (CLS first)
        nH, nW = Ht // self.patch_size, Wt // self.patch_size
        return {"tokens": toks, "grid_hw": (nH, nW), "image_hw": (Ht, Wt), "patch_size": self.patch_size}

# -----------------------------------------------------------------------------
# CROSS‑ATTN SELECTOR (matches the train‑time module), extended to return extras
# -----------------------------------------------------------------------------
class MultiheadCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, attn_dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(attn_dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, Q, D = q.shape
        N = kv.shape[1]
        H = self.num_heads
        dh = self.d_head

        qh = self.q_proj(q).view(B, Q, H, dh).transpose(1, 2)  # [B,H,Q,dh]
        kh = self.k_proj(kv).view(B, N, H, dh).transpose(1, 2)  # [B,H,N,dh]
        vh = self.v_proj(kv).view(B, N, H, dh).transpose(1, 2)  # [B,H,N,dh]

        attn = torch.matmul(qh, kh.transpose(-2, -1)) / (dh ** 0.5)  # [B,H,Q,N]
        if key_padding_mask is not None:
            mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)  # [B,1,1,N]  True=valid → keep
            attn = attn.masked_fill(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, vh)  # [B,H,Q,dh]
        out = out.transpose(1, 2).contiguous().view(B, Q, D)
        return self.out_proj(out)

class CrossAttnDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0, attn_dropout: float = 0.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = MultiheadCrossAttention(d_model, num_heads, attn_dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_model))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        q = q + self.drop1(self.cross_attn(self.norm1(q), kv, key_padding_mask))
        q = q + self.drop2(self.mlp(self.norm2(q)))
        return q

class CrossAttnMultiQueryClassifier(nn.Module):
    """
    Q learnable queries attend over patch tokens; per-query class scores are
    pooled via logsumexp to produce final logits for K classes.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        depth: int,
        num_queries: int,
        mlp_ratio: float = 4.0,
        attn_dropout: float = 0.0,
        dropout: float = 0.1,
        num_classes: int = 5,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.query_embed = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [CrossAttnDecoderBlock(d_model, num_heads, mlp_ratio, attn_dropout, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, num_classes)  # per-query class scores

    @staticmethod
    def _pool_logsumexp(S: torch.Tensor) -> torch.Tensor:
        # S: [B,Q,K] → [B,K]
        return torch.logsumexp(S, dim=1)

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor, return_extras: bool = False):
        # patch_tokens: [B, N, D] (CLS removed)
        B, N, D = patch_tokens.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()  # [B,Q,D]
        x = patch_tokens
        for blk in self.blocks:
            q = blk(q, x, key_padding_mask)  # [B,Q,D]
        q = self.norm(q)
        S = self.readout(q)  # [B,Q,K]
        logits = self._pool_logsumexp(S)  # [B,K]
        if return_extras:
            return logits, {"query_features": q, "query_logits": S}
        return logits

# -----------------------------------------------------------------------------
# Gating modules (mirror training implementations)
# -----------------------------------------------------------------------------
class DisagreementGate(nn.Module):
    def __init__(self, num_queries: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, query_logits: torch.Tensor) -> torch.Tensor:
        # query_logits: [B,Q,K]
        probs = torch.sigmoid(query_logits)
        class_var = probs.var(dim=1).mean(dim=1, keepdim=True)
        mean_probs = probs.mean(dim=1)
        entropy = -(mean_probs * mean_probs.clamp(min=1e-7).log() + (1-mean_probs) * (1-mean_probs).clamp(min=1e-7).log()).sum(dim=1, keepdim=True)
        top_choices = query_logits.argmax(dim=2)
        mode_agreement = (top_choices == top_choices.mode(dim=1).values.unsqueeze(1)).float().mean(dim=1, keepdim=True)
        max_probs = probs.max(dim=2).values
        conf_std = max_probs.std(dim=1, keepdim=True)
        conf_ratio = conf_std / max_probs.mean(dim=1, keepdim=True).clamp(min=1e-7)
        metrics = torch.cat([class_var, entropy, 1-mode_agreement, conf_std, conf_ratio], dim=1)
        return self.gate(metrics).sigmoid().squeeze(1)

class CLSGate(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 128):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 1)
        )

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        return self.gate(cls_token).sigmoid().squeeze(1)

class VotingGate(nn.Module):
    def __init__(self, d_model: int, num_queries: int = 64):
        super().__init__()
        self.voter = nn.Linear(d_model, 1)
        self.aggregator = nn.Sequential(
            nn.Linear(num_queries, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, query_features: torch.Tensor) -> torch.Tensor:
        # query_features: [B,Q,D]
        votes = self.voter(query_features).sigmoid()
        return self.aggregator(votes.squeeze(-1)).sigmoid().squeeze(1)

class QueryGate(nn.Module):
    def __init__(self, d_model: int, num_heads: int, depth: int, num_gate_queries: int = 8):
        super().__init__()
        self.gate_queries = nn.Parameter(torch.randn(num_gate_queries, d_model) * 0.02)
        self.gate_blocks = nn.ModuleList([
            CrossAttnDecoderBlock(d_model, num_heads, 4.0, 0.0, 0.1)
        for _ in range(depth)])
        self.gate_pool = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1)
        )

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        B = patch_tokens.shape[0]
        q = self.gate_queries.unsqueeze(0).expand(B, -1, -1)
        for blk in self.gate_blocks:
            q = blk(q, patch_tokens, key_padding_mask)
        gate_logits = self.gate_pool(q).squeeze(-1)
        return gate_logits.mean(dim=1).sigmoid()

# -----------------------------------------------------------------------------
# Selector / Gate loaders
# -----------------------------------------------------------------------------
@torch.no_grad()
def _infer_model_hparams_from_sd(sd: Dict[str, torch.Tensor], d_model: int, num_heads_hint: Optional[int]) -> Tuple[int,int,int]:
    """Infer (depth, num_queries, num_heads) from state dict and hints."""
    depth = 0
    for k in sd.keys():
        if k.startswith("blocks."):
            try:
                i = int(k.split(".")[1])
                depth = max(depth, i + 1)
            except Exception:
                pass
    num_queries = int(sd["query_embed"].shape[0]) if "query_embed" in sd else 64
    nh = num_heads_hint or 6
    if d_model % nh != 0:
        for cand in (8, 4, 3, 2, 1):
            if d_model % cand == 0:
                nh = cand
                break
        logger.warning(f"Adjusted num_heads to {nh} to divide d_model={d_model}.")
    return depth, num_queries, nh

@torch.no_grad()
def load_selector_from_best_pt(best_pt_path: str, d_model: int, num_heads_hint: Optional[int], num_buckets: int, device: torch.device
) -> Tuple[CrossAttnMultiQueryClassifier, Optional[Dict[str, Any]]]:
    """
    Loads selector. If the checkpoint is a 'gated bundle' (contains selector_state),
    we return the selector and also the raw bundle object to allow gate loading.
    """
    blob = torch.load(best_pt_path, map_location="cpu")

    # detect format
    if isinstance(blob, dict) and "selector_state" in blob:
        sd = blob["selector_state"]
        bundle = blob
    else:
        sd = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
        bundle = None

    # infer architecture
    if "query_embed" not in sd or ("readout.weight" not in sd and "readout.bias" not in sd):
        raise RuntimeError("Checkpoint does not look like a selector (missing query_embed/readout).")
    num_classes = int(sd.get("readout.weight", torch.empty(0, d_model)).shape[0] or sd["readout.bias"].shape[0])
    depth, num_queries, nh = _infer_model_hparams_from_sd(sd, d_model, num_heads_hint)

    model = CrossAttnMultiQueryClassifier(
        d_model=d_model,
        num_heads=nh,
        depth=max(1, depth),
        num_queries=num_queries,
        num_classes=num_classes,
        mlp_ratio=4.0,
        attn_dropout=0.0,
        dropout=0.1,
    ).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        logger.warning(f"Missing selector keys: {sorted(missing)[:6]}{'...' if len(missing)>6 else ''}")
    if unexpected:
        logger.warning(f"Unexpected selector keys: {sorted(unexpected)[:6]}{'...' if len(unexpected)>6 else ''}")
    if num_classes != num_buckets:
        raise ValueError(
            f"Bucket count mismatch: checkpoint has {num_classes} classes, but --mpx_buckets has {num_buckets}. Make them match."
        )
    model.eval()
    return model, bundle

@torch.no_grad()
def _detect_gating_method_from_state(sd: Dict[str, torch.Tensor], d_model: int) -> str:
    if "gate_queries" in sd:
        return "queries"
    if "voter.weight" in sd or "aggregator.0.weight" in sd:
        return "voting"
    # disambiguate cls vs disagreement by first layer in_features
    for k, v in sd.items():
        if k.endswith("0.weight") and v.dim() == 2:
            in_features = v.shape[1]
            if in_features == 5:
                return "disagreement"
            if in_features == d_model:
                return "cls"
    # default
    return "disagreement"

@torch.no_grad()
def load_gate_from_bundle(bundle: Dict[str, Any], d_model: int, selector_model: CrossAttnMultiQueryClassifier, device: torch.device
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Builds the gate module and returns (gate, meta) where meta has {'gating_method','threshold'}"""
    gate_sd = bundle.get("gate_state", None)
    if gate_sd is None:
        raise RuntimeError("Bundle has no gate_state; cannot enable gating.")
    # resolve gating method
    gating_method = None
    cfg = bundle.get("config")
    if cfg is not None:
        # dataclass or namespace-like
        gating_method = getattr(cfg, "gating", None)
        gating_method = getattr(cfg, "gating_method", gating_method)
    if not gating_method:
        gating_method = _detect_gating_method_from_state(gate_sd, d_model)

    # Build gate model matching method
    if gating_method == "disagreement":
        gate = DisagreementGate(num_queries=selector_model.num_queries)
    elif gating_method == "cls":
        gate = CLSGate(d_model=d_model)
    elif gating_method == "voting":
        gate = VotingGate(d_model=d_model, num_queries=selector_model.num_queries)
    elif gating_method == "queries":
        # infer #heads and depth from selector
        depth = len(getattr(selector_model, "blocks", [])) or 1
        num_heads = getattr(selector_model, "num_heads", 6)
        # infer number of gate queries if present in SD
        ng = int(gate_sd.get("gate_queries", torch.empty(0, d_model)).shape[0]) if isinstance(gate_sd, dict) else 8
        gate = QueryGate(d_model=d_model, num_heads=num_heads, depth=depth, num_gate_queries=ng)
    else:
        raise ValueError(f"Unknown gating method: {gating_method}")

    gate = gate.to(device)
    missing, unexpected = gate.load_state_dict(gate_sd, strict=False)
    if missing:
        logger.warning(f"Missing gate keys: {sorted(missing)[:6]}{'...' if len(missing)>6 else ''}")
    if unexpected:
        logger.warning(f"Unexpected gate keys: {sorted(unexpected)[:6]}{'...' if len(unexpected)>6 else ''}")
    gate.eval()

    # threshold
    tau = None
    res = bundle.get("results") or {}
    if isinstance(res, dict):
        tau = res.get("gate_threshold", None)
    if tau is None:
        # fallback to sidecar meta near original gate_path
        gate_path = res.get("gate_path")
        if gate_path:
            meta_path = os.path.splitext(gate_path)[0] + ".meta.json"
            if os.path.exists(meta_path):
                try:
                    meta = json.load(open(meta_path, "r", encoding="utf-8"))
                    tau = float(meta.get("gate_threshold", 0.5))
                except Exception:
                    tau = 0.5
    if tau is None:
        logger.warning("Gate threshold not found in bundle; defaulting to 0.5")
        tau = 0.5

    return gate, {"gating_method": gating_method, "threshold": float(tau)}

# -----------------------------------------------------------------------------
# Helper: dataset construction (reuses adapters from your benchmark code)
# -----------------------------------------------------------------------------

def _build_rows(adapter, dataset_name: str, image_root: str, test_json: str) -> List[SampleRow]:
    raw = adapter.load_dataset(test_json)
    rows: List[SampleRow] = []
    for item in raw:
        try:
            img_path = adapter.get_image_path(item, image_root)
            instr = adapter.get_instruction(item)
            gt, fmt = adapter.get_ground_truth(item)
            iid = adapter.get_item_id(item)
            if not instr:
                continue
            with Image.open(img_path) as im:
                w, h = im.size
            gt_xyxy = convert_bbox_format(gt, fmt, "xyxy", w, h)
            if not (gt_xyxy[2] > gt_xyxy[0] and gt_xyxy[3] > gt_xyxy[1]):
                continue
            rows.append(SampleRow(iid, instr, img_path, w, h, [float(v) for v in gt_xyxy]))
        except Exception as e:
            logger.warning(f"Skipping sample due to error: {e}")
    return rows

# -----------------------------------------------------------------------------
# Percentile helper for summaries
# -----------------------------------------------------------------------------

def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    k = (len(vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return vals[int(k)]
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return d0 + d1

# -----------------------------------------------------------------------------
# Precomputed lookup utilities
# -----------------------------------------------------------------------------

def _floatish(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _boolish(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        lx = x.strip().lower()
        if lx in {"true", "1", "yes"}:
            return True
        if lx in {"false", "0", "no"}:
            return False
    return None


def _from_precomp_latency(rec: Dict[str, Any]) -> float:
    return float(rec.get("model_latency_s", rec.get("latency_s", 0.0)) or 0.0)


def _from_precomp_success(rec: Dict[str, Any]) -> bool:
    val = rec.get("success")
    if val is None:
        val = rec.get("pred_result")
    b = _boolish(val)
    return bool(b) if b is not None else False


def _from_precomp_bucket(rec: Dict[str, Any], key: str) -> Optional[float]:
    v = rec.get(key)
    return _floatish(v)


def _canonical_key(image_id: str, instruction: str) -> Tuple[str, str]:
    return (str(image_id), str(instruction).strip())


class PrecomputedIndex:
    """Index precomputed (image, instruction, bucket) → record.

    Also keeps track of baseline per (image, instruction): the record that
    corresponds to "no resize".
    """

    def __init__(self, path: str):
        self.by_key_bucket: Dict[Tuple[str, str], Dict[float, Dict[str, Any]]] = defaultdict(dict)
        self.baseline: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._load(path)

    def _load(self, path: str):
        n = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                iid = str(rec.get("image_id"))
                ins = str(rec.get("instruction", ""))
                key = _canonical_key(iid, ins)
                # bucket mapping
                rb = _from_precomp_bucket(rec, "resized_mpx_bucket")
                if rb is not None:
                    self.by_key_bucket[key][float(rb)] = rec
                # baseline pick (prefer was_resized == False)
                is_baseline = False
                wr = rec.get("was_resized")
                if _boolish(wr) is False:
                    is_baseline = True
                else:
                    ob = _from_precomp_bucket(rec, "original_mpx_bucket")
                    if ob is not None and rb is not None and float(ob) == float(rb):
                        is_baseline = True
                if is_baseline and key not in self.baseline:
                    self.baseline[key] = rec
                n += 1
        logger.info(f"Loaded {n} precomputed lines from {path}.")

    def get_for_bucket(self, image_id: str, instruction: str, target_bucket: float) -> Optional[Dict[str, Any]]:
        key = _canonical_key(image_id, instruction)
        bucket_map = self.by_key_bucket.get(key)
        if not bucket_map:
            return None
        # exact
        if target_bucket in bucket_map:
            return bucket_map[target_bucket]
        # nearest fallback
        buckets = sorted(bucket_map.keys())
        if not buckets:
            return None
        nearest = min(buckets, key=lambda b: abs(b - target_bucket))
        if abs(nearest - target_bucket) > 1e-3:
            logger.warning(
                f"No exact precompute for bucket={target_bucket} on {image_id}; using nearest={nearest}."
            )
        return bucket_map[nearest]

    def get_baseline(self, image_id: str, instruction: str) -> Optional[Dict[str, Any]]:
        return self.baseline.get(_canonical_key(image_id, instruction))

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # Dataset
    p.add_argument("--image_path", type=str, required=True)
    p.add_argument("--test_json", type=str, required=True)
    p.add_argument("--test_name", type=str, required=True)
    p.add_argument(
        "--dataset_name",
        type=str,
        default="screenspot",
        choices=["screenspot", "screenspot_v2", "screenspot_pro"],
    )
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--benchmark_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)

    # Buckets / selector
    p.add_argument(
        "--mpx_buckets",
        type=str,
        default="1,2,4,6,8",
        help="Comma-separated MPX buckets. MUST match training buckets.",
    )
    p.add_argument("--best_pt", type=str, required=True, help="Path to best.pt (selector) or complete gated bundle.")

    # Backbone + preprocessing
    p.add_argument("--dinov3_id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument(
        "--selector-num-heads",
        type=int,
        default=None,
        help="Override the number of attention heads used at train time (default=6).",
    )

    # Caching (optional; good for repeated evals)
    p.add_argument("--cache_dir", type=str, default=None, help="Directory to cache DINO tokens (optional).")

    # Precomputed JSONL with all buckets
    p.add_argument(
        "--precomputed_jsonl",
        type=str,
        required=True,
        help="Path to JSONL that contains per-(image, bucket) full VLM inference outputs across all buckets.",
    )

    return p


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = build_argparser().parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Please run on a machine with an available CUDA device.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    bucket_list = [float(x) for x in args.mpx_buckets.split(",") if x.strip()]
    num_buckets = len(bucket_list)

    # Output dirs
    out_dir = ensure_dir(args.output_dir) if args.output_dir else ensure_dir(os.path.join("runs", "infer"))
    run_dir = ensure_dir(os.path.join(out_dir, f"selector_run_{args.test_name}"))
    per_item_path = os.path.join(run_dir, f"selector_results_{args.test_name}.jsonl")
    summary_path = os.path.join(run_dir, f"selector_summary_{args.test_name}.json")

    # Dataset
    adapter = get_dataset_adapter(args.dataset_name)
    rows = _build_rows(adapter, args.dataset_name, args.image_path, args.test_json)
    if not rows:
        logger.warning("No valid samples to process.")
        return

    # Device
    device = torch.device("cuda")

    # DINO + selector (and maybe gate)
    extractor = Dinov3PatchExtractor(args.dinov3_id, device=device, freeze=True)
    selector, bundle = load_selector_from_best_pt(
        args.best_pt,
        d_model=extractor.embed_dim,
        num_heads_hint=args.selector_num_heads,
        num_buckets=num_buckets,
        device=device,
    )

    gate = None
    gate_meta = None
    if bundle is not None and "gate_state" in bundle:
        try:
            gate, gate_meta = load_gate_from_bundle(bundle, extractor.embed_dim, selector, device)
            logger.info(f"✅ Gating enabled (method={gate_meta['gating_method']}, threshold={gate_meta['threshold']:.4f})")
        except Exception as e:
            logger.warning(f"Gating bundle detected but failed to load gate: {e}. Proceeding without gating.")

    # Optional very simple on-disk token cache (single-image granularity)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _tokens_from_image_path(path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (patch_tokens[B=1,N,D], key_padding_mask[B=1,N], cls_token[B=1,D]) on device."""
        if cache_dir:
            key = cache_dir / (Path(path).stem + ".pt")
            if key.exists():
                obj = torch.load(key, map_location="cpu")
                toks = obj["tokens"]  # [1+N,D]
            else:
                with Image.open(path) as im:
                    out = extractor.forward_tokens_one(im)
                toks = out["tokens"].detach().cpu()
                torch.save({"tokens": toks}, key)
        else:
            with Image.open(path) as im:
                out = extractor.forward_tokens_one(im)
            toks = out["tokens"].detach().cpu()
        # split CLS + patches
        cls = toks[0, :].unsqueeze(0).to(device)          # [1,D]
        ptoks = toks[1:, :].unsqueeze(0).to(device)       # [1,N,D]
        mask = torch.ones(1, ptoks.shape[1], dtype=torch.bool, device=device)
        return ptoks, mask, cls

    # Load precomputed index
    precomp = PrecomputedIndex(args.precomputed_jsonl)

    # Metrics accumulators
    per_item_lat_feat: List[float] = []
    per_item_lat_sel: List[float] = []
    per_item_lat_model: List[float] = []
    per_item_lat_e2e: List[float] = []
    successes = 0

    # Baseline accumulators
    per_item_lat_baseline_model: List[float] = []
    model_deltas_vs_baseline: List[float] = []  # (chosen - baseline)
    e2e_deltas_vs_baseline: List[float] = []  # (feat+sel+chosen) - (baseline only)
    successes_base = 0

    # Iterate
    with open(per_item_path, "w", encoding="utf-8") as out_f:
        for r in rows:
            # 1) DINO features (patch tokens)
            t_feat0 = time.perf_counter()
            ptoks, key_mask, cls = _tokens_from_image_path(r.image_path)
            feat_secs = time.perf_counter() - t_feat0
            per_item_lat_feat.append(feat_secs)

            # 2) Selector (and maybe gate) inference
            t_sel0 = time.perf_counter()
            if gate is None:
                logits = selector(ptoks, key_mask)  # [1,K]
                extras = None
                gate_prob = None
                use_selector = True
            else:
                # Need extras for some gating methods
                logits, extras = selector(ptoks, key_mask, return_extras=True)
                gm = gate_meta["gating_method"]
                if gm == "disagreement":
                    gate_prob = gate(extras["query_logits"])
                elif gm == "cls":
                    gate_prob = gate(cls)
                elif gm == "voting":
                    gate_prob = gate(extras["query_features"])
                elif gm == "queries":
                    gate_prob = gate(ptoks, key_mask)
                else:
                    gate_prob = torch.tensor([1.0], device=device)
                # decide
                tau = float(gate_meta["threshold"])
                use_selector = bool((gate_prob.flatten() > tau).item())
            sel_secs = time.perf_counter() - t_sel0
            per_item_lat_sel.append(sel_secs)

            # 3) Choose bucket and look up precomputed record
            # selector choice (argmax of logits)
            logits_cpu = logits.detach().cpu()
            sel_idx = int(torch.argmax(logits_cpu[0]).item())
            sel_bucket = float(bucket_list[sel_idx])

            # baseline record (no-resize)
            base_rec = precomp.get_baseline(r.image_id, r.instruction)
            if base_rec is None:
                logger.warning(f"No baseline precompute for key=({r.image_id}, {r.instruction}). Skipping.")
                continue
            base_bucket = float(_from_precomp_bucket(base_rec, "original_mpx_bucket") or _from_precomp_bucket(base_rec, "resized_mpx_bucket") or 0.0)

            # final chosen record
            if gate is None or use_selector:
                chosen_rec = precomp.get_for_bucket(r.image_id, r.instruction, sel_bucket)
                chosen_bucket = sel_bucket
                chosen_by = "selector"
            else:
                chosen_rec = base_rec
                chosen_bucket = base_bucket
                chosen_by = "baseline"

            if chosen_rec is None:
                logger.warning(f"No precompute available for chosen bucket {chosen_bucket} on {r.image_id}. Falling back to baseline.")
                chosen_rec = base_rec
                chosen_bucket = base_bucket
                chosen_by = "baseline"

            # 4) Success + latency accounting
            model_latency = _from_precomp_latency(chosen_rec)
            baseline_latency = _from_precomp_latency(base_rec)
            per_item_lat_model.append(model_latency)
            per_item_lat_baseline_model.append(baseline_latency)

            e2e = feat_secs + sel_secs + model_latency
            per_item_lat_e2e.append(e2e)
            e2e_deltas_vs_baseline.append(e2e - baseline_latency)
            model_deltas_vs_baseline.append(model_latency - baseline_latency)

            ok = _from_precomp_success(chosen_rec)
            base_ok = _from_precomp_success(base_rec)
            successes += 1 if ok else 0
            successes_base += 1 if base_ok else 0

            # 5) Emit per-item record
            rec_out = {
                "image_id": r.image_id,
                "instruction": r.instruction,
                "chosen_bucket": chosen_bucket,
                "chosen_by": chosen_by,
                "selector_bucket": sel_bucket,
                "baseline_bucket": base_bucket,
                "success": bool(ok),
                "baseline_success": bool(base_ok),
                "selector_feature_time_s": float(feat_secs),
                "selector_inference_time_s": float(sel_secs),
                "model_time_s": float(model_latency),
                "end_to_end_time_s": float(e2e),
            }
            if gate is not None:
                rec_out.update({
                    "gate_method": gate_meta["gating_method"],
                    "gate_threshold": float(gate_meta["threshold"]),
                    "gate_prob": float(gate_prob.flatten().item() if gate_prob is not None else 1.0),
                    "gate_use_selector": bool(use_selector),
                })

            out_f.write(json.dumps(rec_out) + "\n")

    # Summary
    n_items = len(rows)
    acc = successes / max(1, n_items)
    base_acc = successes_base / max(1, n_items)
    summary = {
        "n_items": n_items,
        "acc": acc,
        "baseline_acc": base_acc,
        "acc_delta_vs_baseline": acc - base_acc,
        "selector_feature_latency_s_p50": percentile(per_item_lat_feat, 50),
        "selector_feature_latency_s_p90": percentile(per_item_lat_feat, 90),
        "selector_inference_latency_s_p50": percentile(per_item_lat_sel, 50),
        "selector_inference_latency_s_p90": percentile(per_item_lat_sel, 90),
        "model_latency_s_p50": percentile(per_item_lat_model, 50),
        "model_latency_s_p90": percentile(per_item_lat_model, 90),
        "baseline_model_latency_s_p50": percentile(per_item_lat_baseline_model, 50),
        "baseline_model_latency_s_p90": percentile(per_item_lat_baseline_model, 90),
        "model_latency_delta_vs_baseline_s_p50": percentile(model_deltas_vs_baseline, 50),
        "model_latency_delta_vs_baseline_s_p90": percentile(model_deltas_vs_baseline, 90),
        "end_to_end_latency_s_p50": percentile(per_item_lat_e2e, 50),
        "end_to_end_latency_s_p90": percentile(per_item_lat_e2e, 90),
        "end_to_end_latency_delta_vs_baseline_s_p50": percentile(e2e_deltas_vs_baseline, 50),
        "end_to_end_latency_delta_vs_baseline_s_p90": percentile(e2e_deltas_vs_baseline, 90),
    }
    # If gating, include realized intervention rate
    if gate is not None:
        # approximate from per-item records is expensive here; we can recompute quickly by reading the per-item file
        try:
            use_sel = 0
            tot = 0
            with open(per_item_path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    if "gate_use_selector" in obj:
                        tot += 1
                        if obj["gate_use_selector"]:
                            use_sel += 1
            if tot > 0:
                summary["gate_intervention_rate_realized"] = use_sel / tot
        except Exception:
            pass

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Wrote per-item results to: {per_item_path}")
    logger.info(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()
