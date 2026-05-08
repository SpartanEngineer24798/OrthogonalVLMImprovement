from __future__ import annotations
"""
train_v3.py — non-backwards-compatible training script (v3)

Key changes versus v2:
  • Optional DINOv3 fine-tuning: --backbone-train {none,full,last_n}
  • Partial unfreeze of the *last N* transformer blocks: --backbone-last-n N
  • When the backbone is being modified (full or last_n), *all feature caching is disabled*.
  • Robust batching for variable-sized images: each image is smart-resized to the
    nearest multiple of the patch size, tokens are padded with a key-padding mask.

This file intentionally changes flags and some behaviors.
"""

import argparse, json, os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import re
import math

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torchvision.transforms as T
from tqdm.auto import tqdm

# ----------------------------- Buckets ----------------------------------------
BUCKETS = [1, 2, 4, 6, 8]
BUCKET_TO_IDX = {b: i for i, b in enumerate(BUCKETS)}
NUM_CLASSES = len(BUCKETS)

# ----------------------------- Config (v3) ------------------------------------
@dataclass
class Config:
    # data
    pairs_file: Optional[str]
    jsonl: Optional[str]
    images: Optional[str]

    # model / backbone
    dinov3_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    backbone_train: str = "none"        # none | full | last_n
    backbone_last_n: int = 2             # only used if backbone_train == "last_n"

    # cross-attn head (classifier)
    num_queries: int = 32
    d_model: Optional[int] = None        # populated from backbone
    num_heads: int = 6
    depth: int = 1
    mlp_ratio: float = 4.0
    attn_dropout: float = 0.0
    dropout: float = 0.1
    pool: str = "logsumexp"              # logsumexp | mean

    # optimization
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    backbone_lr: Optional[float] = None  # if None, uses lr
    weight_decay: float = 0.0
    optimizer: str = "adamw"             # adamw | sgd
    momentum: float = 0.9
    num_workers: int = 4
    amp: bool = True

    # k-folds & selection
    k_folds: int = 5
    no_shuffle_folds: bool = False
    seed: int = 1337
    monitor: str = "val_correct_rate"
    mode: str = "max"

    # early stopping
    early_stop_patience: int = 3

    # losses
    ranking_weight: float = 0.0
    latency_tiebreak_strength: float = 0.0

    # misc
    device: str = "cuda"
    out_dir: str = "runs_v3"
    save_name: str = "best.pt"
    print_every: int = 50

    # performance knobs
    amp: bool = True                       # mixed precision on/off
    # choose autocast dtype: bf16 (Hopper-safe) or fp16 (with grad scaler)
    amp_dtype: str = "bf16"                # "bf16" | "fp16"
    compile_head: bool = True              # torch.compile the cross-attn head
    fused_optim: bool = True               # try fused AdamW if available
    # OOM handling for rare monster batches
    oom_micro_batches: int = 2             # split current batch into N micro-batches on OOM
    oom_enable_checkpoint_retry: bool = True  # enable head checkpointing only on OOM retry
    # note: we intentionally avoid CPU-heavy pipeline tweaks per user request

    # caching (v3: only used when backbone_train == "none")
    use_cache: bool = True
    precompute_cache: bool = False
    cache_dir: Optional[str] = None
    cache_fp16: bool = True

# ----------------------------- Data -------------------------------------------
class MultiLabelJsonlDataset(data.Dataset):
    """
    Same schema as v2.
    Returns: (img_path, target, mask, oracle_idx, canonical_idx)
    """
    def __init__(self,
                 pairs: List[Tuple[str, str]],
                 latency_tiebreak_strength: float = 0.0):
        self.samples: List[Tuple[str, np.ndarray, np.ndarray, Optional[int], Optional[int]]] = []
        for jsonl_path, images_root in pairs:
            root = Path(images_root)
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("is_hard", False):
                        continue
                    rel = obj.get("image", obj.get("img_path"))
                    if rel is None:
                        continue
                    img_path = str(root / rel)
                    correct = obj.get("correct_dim_buckets")
                    optimal = obj.get("optimal_dim_bucket")
                    if correct is None and optimal is not None:
                        correct = [optimal]
                    if correct is None:
                        continue

                    y = np.zeros(NUM_CLASSES, dtype=np.float32)
                    valid_set = set()
                    for c in correct:
                        try:
                            b = int(c)
                        except Exception:
                            continue
                        if b in BUCKET_TO_IDX:
                            y[BUCKET_TO_IDX[b]] = 1.0
                            valid_set.add(b)
                    if not valid_set:
                        continue

                    lam = float(latency_tiebreak_strength)
                    y_scores = y.copy()
                    if lam > 0 and len(valid_set) > 0:
                        smallest = min(valid_set)
                        y_scores[BUCKET_TO_IDX[smallest]] = min(1.0, y_scores[BUCKET_TO_IDX[smallest]] + lam)

                    m = np.ones_like(y_scores, dtype=np.float32)
                    oracle_idx = int(np.argmax(y_scores))
                    canonical_idx = None
                    if optimal is not None and int(optimal) in BUCKET_TO_IDX:
                        canonical_idx = BUCKET_TO_IDX[int(optimal)]

                    self.samples.append((img_path, y_scores, m, oracle_idx, canonical_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y, m, oracle_idx, canonical_idx = self.samples[idx]
        return path, torch.tensor(y), torch.tensor(m), oracle_idx, canonical_idx

def collate_keep_paths(batch):
    paths, ys, ms, o_idx, c_idx = zip(*batch)
    ys = torch.stack(list(ys), 0).float()
    ms = torch.stack(list(ms), 0).float()
    o_idx = torch.tensor([int(x) for x in o_idx], dtype=torch.long)
    c_idx_t = [(-1 if x is None else int(x)) for x in c_idx]
    return list(paths), ys, ms, o_idx, c_idx_t

# ----------------------------- Backbone (patch tokens) ------------------------
class Dinov3PatchExtractor(nn.Module):
    """
    Produces patch tokens (no CLS) and a key-padding mask for variable-sized images.
    Supports optional fine-tuning (full or last-N blocks) of the DINO backbone.
    """
    def __init__(self, model_id: str, device: str = "cuda",
                 train_mode: str = "none", last_n: int = 0):
        super().__init__()
        self.device = torch.device(device)
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.train_mode = train_mode  # none | full | last_n
        self.last_n = max(0, int(last_n))

        # mean/std buffers for normalization
        self.register_buffer("_mean", torch.tensor(self.proc.image_mean, dtype=torch.float32).view(3, 1, 1), persistent=False)
        self.register_buffer("_std",  torch.tensor(self.proc.image_std,  dtype=torch.float32).view(3, 1, 1), persistent=False)
        self.to_tensor = T.ToTensor()

        # probe to get hidden size
        with torch.no_grad():
            out = self.model(pixel_values=torch.zeros(1, 3, 224, 224, device=self.device), return_dict=True)
        self.embed_dim = int(out.last_hidden_state.shape[-1])

        self.patch_size = int(getattr(getattr(self.model, "config", object()), "patch_size", 16))

        # Set trainability policy
        self._configure_trainability()

    # ---- trainability helpers ----
    def _configure_trainability(self):
        # Freeze everything by default
        for p in self.model.parameters():
            p.requires_grad_(False)

        if self.train_mode == "none":
            self.model.eval()
            return

        if self.train_mode == "full":
            for p in self.model.parameters():
                p.requires_grad_(True)
            self.model.train()
            return

        if self.train_mode == "last_n":
            enabled = self._enable_last_n_blocks(self.last_n)
            if not enabled:
                # Fallback: if we couldn't detect blocks, unfreeze everything
                for p in self.model.parameters():
                    p.requires_grad_(True)
            self.model.train()
            return

        # Unknown mode → treat as none
        self.model.eval()

    def _enable_last_n_blocks(self, n: int) -> bool:
        """Enable gradients for the last-N transformer blocks using regex over param names.
        Returns True if any blocks were detected and enabled.
        """
        if n <= 0:
            return False
        name_param = list(self.model.named_parameters())
        # Collect all block indices we can detect
        pat = re.compile(r"(encoder\.layer|vit\.encoder\.layer|layers|blocks|block)\.(\d+)\.")
        idxs = []
        for name, _ in name_param:
            m = pat.search(name)
            if m:
                idxs.append(int(m.group(2)))
        if not idxs:
            return False
        total = max(idxs) + 1
        threshold = max(0, total - n)

        # Unfreeze parameters from the last-N blocks
        enabled_any = False
        for name, p in name_param:
            m = pat.search(name)
            if m:
                bi = int(m.group(2))
                if bi >= threshold:
                    p.requires_grad_(True)
                    enabled_any = True

        # Also unfreeze final norms if present
        norm_pat = re.compile(r"(post_layernorm|final_layer_norm|norm|layernorm|ln)")
        for name, p in name_param:
            if norm_pat.search(name) and pat.search(name) is None:
                p.requires_grad_(True)
        return enabled_any

    # ---- preprocessing & tokenization ----
    def _to_norm_tensor(self, im: Image.Image) -> torch.Tensor:
        t = self.to_tensor(im)
        return (t - self._mean) / self._std

    @staticmethod
    def _smart_resize_size(H: int, W: int, ps: int, search_radius: int = 4) -> Tuple[int, int]:
        mH0 = max(1, round(H / ps))
        mW0 = max(1, round(W / ps))
        best = None
        for mH in range(max(1, mH0 - search_radius), mH0 + search_radius + 1):
            for mW in range(max(1, mW0 - search_radius), mW0 + search_radius + 1):
                Ht = mH * ps
                Wt = mW * ps
                sH = Ht / max(1e-6, H)
                sW = Wt / max(1e-6, W)
                J = 2.0 * abs(sH - sW) + abs(sH - 1.0) + abs(sW - 1.0)
                cand = (J, Ht, Wt)
                if (best is None) or (cand < best):
                    best = cand
        _, Ht, Wt = best
        return int(Ht), int(Wt)

    def _preprocess_one(self, im: Image.Image) -> Tuple[torch.Tensor, Tuple[int,int]]:
        t = self._to_norm_tensor(im)
        H, W = t.shape[1], t.shape[2]
        Ht, Wt = self._smart_resize_size(H, W, self.patch_size)
        t = T.functional.resize(t, [Ht, Wt], antialias=True)
        return t, (Ht, Wt)

    def tokens_from_paths(self, paths: List[str], use_grad: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute patch tokens for a list of image paths.
        Returns (kv [B,Nmax,D], key_padding_mask [B,Nmax]).
        CLS is dropped; only patch tokens are returned.
        """
        toks_list: List[torch.Tensor] = []
        for p in paths:
            with Image.open(p) as im:
                im = im.convert("RGB")
                px, _ = self._preprocess_one(im)
            px = px.unsqueeze(0).to(self.device)  # [1,3,H,W]
            with torch.set_grad_enabled(use_grad):
                out = self.model(pixel_values=px, return_dict=True)
                tokens = out.last_hidden_state[0, 1:, :]  # drop CLS → [N,D]
            toks_list.append(tokens)

        D = self.embed_dim
        Nmax = max(t.shape[0] for t in toks_list)
        B = len(toks_list)
        kv = torch.zeros(B, Nmax, D, device=self.device, dtype=toks_list[0].dtype)
        mask = torch.zeros(B, Nmax, device=self.device, dtype=torch.bool)
        for i, t in enumerate(toks_list):
            n = t.shape[0]
            kv[i, :n, :] = t
            mask[i, :n] = True
        return kv, mask

# ----------------------------- Minimal Cache (v3) -----------------------------
class DinoTokenDiskCache:
    """A minimal on-disk cache used *only* when the backbone is frozen (train_mode=none).
    Stores CLS+patch tokens, but returns patch tokens on read.
    """
    def __init__(self, extractor: Dinov3PatchExtractor, cache_dir: Optional[str], fp16: bool):
        self.ext = extractor
        base = cache_dir or str(Path("runs_v3") / "features_cache" / "dinov3")
        self.cache_dir = Path(base); self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fp16 = bool(fp16)
        self.model_id = self.ext.model.name_or_path if hasattr(self.ext.model, "name_or_path") else "dinov3"

    def _key_for(self, img_path: str) -> Path:
        import hashlib
        m = hashlib.sha1()
        parts = [self.model_id, str(self.ext.patch_size)]
        m.update("||".join(parts).encode("utf-8"))
        m.update(b"||"); m.update(img_path.encode("utf-8"))
        return self.cache_dir / (m.hexdigest() + ".pt")

    def get_or_build(self, img_path: str) -> Dict[str, Any]:
        dst = self._key_for(img_path)
        if dst.exists():
            return torch.load(dst, map_location="cpu")
        with torch.no_grad():
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                px, _ = self.ext._preprocess_one(im)
            out = self.ext.model(pixel_values=px.unsqueeze(0).to(self.ext.device), return_dict=True)
            toks = out.last_hidden_state[0].detach().cpu()
        if self.fp16:
            toks = toks.half()
        obj = {"tokens": toks, "patch_size": int(self.ext.patch_size)}
        torch.save(obj, dst)
        return obj

    def batch_from_paths(self, paths: List[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        items = [self.get_or_build(p) for p in paths]
        dtype = torch.float16 if self.fp16 else torch.float32
        seqs = [it["tokens"][1:, :].to(device=device, dtype=dtype) for it in items]  # drop CLS
        D = int(seqs[0].shape[-1]); Nmax = max(s.shape[0] for s in seqs)
        B = len(seqs)
        out = torch.zeros(B, Nmax, D, dtype=dtype, device=device)
        mask = torch.zeros(B, Nmax, dtype=torch.bool, device=device)
        for i, s in enumerate(seqs):
            n = s.shape[0]
            out[i, :n, :] = s
            mask[i, :n] = True
        return out, mask

# ----------------------------- Cross-Attention Blocks -------------------------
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

    @staticmethod
    def _sdp_enabled():
        return True  # keep Flash/mem-efficient via global sdp settings in main()

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, Q, D = q.shape; N = kv.shape[1]; H = self.num_heads; dh = self.d_head
        qh = self.q_proj(q).view(B, Q, H, dh).transpose(1, 2)
        kh = self.k_proj(kv).view(B, N, H, dh).transpose(1, 2)
        vh = self.v_proj(kv).view(B, N, H, dh).transpose(1, 2)
        attn_mask = None
        if key_padding_mask is not None:
            # True = padded positions -> mask out for attention
            attn_mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)  # [B,1,1,N]

        drop_p = self.attn_drop.p
        # Prefer Flash / mem-efficient kernels to avoid materializing [B,H,Q,N] logits
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_mem_efficient=True, enable_math=False):
            out = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )  # [B,H,Q,dh]
        out = out.transpose(1, 2).contiguous().view(B, Q, D)
        return self.out_proj(out)

class CrossAttnDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0,
                 attn_dropout: float = 0.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = MultiheadCrossAttention(d_model, num_heads, attn_dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_model)
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        q = q + self.drop1(self.cross_attn(self.norm1(q), kv, key_padding_mask))
        q = q + self.drop2(self.mlp(self.norm2(q)))
        return q

class CrossAttnMultiQueryClassifier(nn.Module):
    def __init__(self, d_model: int, num_heads: int, depth: int, num_queries: int,
                 mlp_ratio: float, attn_dropout: float, dropout: float,
                 num_classes: int, pool: str = "logsumexp"):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.pool = pool
        self.query_embed = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            CrossAttnDecoderBlock(d_model, num_heads, mlp_ratio, attn_dropout, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, num_classes)

        # runtime toggles
        self.use_checkpoint = False  # enabled only for OOM retries
        self._ckpt_fn = torch.utils.checkpoint.checkpoint
        self._ckpt_use_reentrant = False  # PyTorch 2.0+ non-reentrant recommended

    def _pool(self, S: torch.Tensor) -> torch.Tensor:
        if self.pool == "mean":
            return S.mean(dim=1)
        if self.pool == "max":
            return S.max(dim=1).values
        return torch.logsumexp(S, dim=1)

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = patch_tokens.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()
        x = patch_tokens
        if self.use_checkpoint:
            # checkpoint each block only during OOM retries
            for blk in self.blocks:
                def _f(q_):
                    return blk(q_, x, key_padding_mask)
                q = self._ckpt_fn(_f, q, use_reentrant=self._ckpt_use_reentrant)
        else:
            for blk in self.blocks:
                q = blk(q, x, key_padding_mask)
        q = self.norm(q)
        S = self.readout(q)
        logits = self._pool(S)
        return logits

# ----------------------------- Losses & Metrics -------------------------------
def bce_masked_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom

@torch.no_grad()
def evaluate(logits, targets, mask, oracle_idx, canonical_idx=None):
    device = logits.device
    buckets = torch.tensor(BUCKETS, device=device, dtype=torch.float32)
    masked = logits.masked_fill(mask <= 0, float('-inf'))
    chosen = masked.argmax(dim=1)
    valid = (targets > 0)
    is_valid_choice = valid.gather(1, chosen.unsqueeze(1)).squeeze(1)
    correct_rate = is_valid_choice.float().mean().item()
    valid_bucket_vals = torch.where(valid, buckets, float('inf'))
    smallest_valid_idx = valid_bucket_vals.argmin(dim=1)
    best_bucket = (chosen == smallest_valid_idx) & is_valid_choice
    best_bucket_rate = best_bucket.float().mean().item()
    suboptimal_valid_rate = (is_valid_choice & (chosen != smallest_valid_idx)).float().mean().item()
    invalid_rate = (~is_valid_choice).float().mean().item()
    chosen_b = buckets[chosen]
    min_valid_b = valid_bucket_vals.min(dim=1).values
    ratio_mask = is_valid_choice & (min_valid_b > 0)
    latency_over_min_correct = ((chosen_b[ratio_mask] / min_valid_b[ratio_mask]).mean().item() if ratio_mask.any() else 0.0)
    acc_vs_oracle = (chosen == oracle_idx.to(device)).float().mean().item()
    out = {
        "val_correct_rate": correct_rate,
        "val_best_bucket_rate": best_bucket_rate,
        "val_suboptimal_valid_rate": suboptimal_valid_rate,
        "val_invalid_rate": invalid_rate,
        "val_latency_over_min_correct": latency_over_min_correct,
        "val_acc_vs_oracle": acc_vs_oracle,
    }
    if canonical_idx is not None:
        ci = canonical_idx.to(device)
        mask_can = (ci >= 0)
        if mask_can.any():
            out["val_top1_canonical"] = (chosen[mask_can] == ci[mask_can]).float().mean().item()
    return out

# ----------------------------- Utilities --------------------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def read_pairs(pairs_file: Optional[str], jsonl: Optional[str], images: Optional[str]) -> List[Tuple[str, str]]:
    if pairs_file:
        lines = [l.strip() for l in Path(pairs_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) % 2 != 0:
            raise ValueError("pairs-file must contain pairs of lines: jsonl then images_root.")
        return [(lines[i], lines[i+1]) for i in range(0, len(lines), 2)]
    if jsonl and images:
        return [(jsonl, images)]
    raise ValueError("Provide either --pairs-file OR --jsonl + --images")

# ----------------------------- Train/Eval loop --------------------------------

def run_fold(fold_id: int,
             train_ds, val_ds,
             cfg: Config,
             extractor: Dinov3PatchExtractor,
             device: torch.device,
             out_dir: Path) -> Dict[str, Any]:
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_keep_paths
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_keep_paths
    )

    d_model = extractor.embed_dim
    head = CrossAttnMultiQueryClassifier(
        d_model=d_model, num_heads=cfg.num_heads, depth=cfg.depth, num_queries=cfg.num_queries,
        mlp_ratio=cfg.mlp_ratio, attn_dropout=cfg.attn_dropout, dropout=cfg.dropout,
        num_classes=NUM_CLASSES, pool=cfg.pool
    ).to(device)

    # ----- optimizer (include backbone params if trainable) -----
    params_head = [p for p in head.parameters() if p.requires_grad]
    train_backbone = (cfg.backbone_train != "none")
    if train_backbone:
        params_backbone = [p for p in extractor.model.parameters() if p.requires_grad]
        lr_backbone = cfg.backbone_lr if cfg.backbone_lr is not None else cfg.lr
        param_groups = [
            {"params": params_head, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": params_backbone, "lr": lr_backbone, "weight_decay": cfg.weight_decay},
        ]
    else:
        param_groups = [{"params": params_head, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]

    if cfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(param_groups, momentum=cfg.momentum)
    else:
        # Try fused AdamW for faster step on CUDA; fall back gracefully
        adamw_kwargs = {}
        if cfg.fused_optim:
            try:
                adamw_kwargs["fused"] = True
            except Exception:
                adamw_kwargs = {}
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)

    use_fp16 = (cfg.amp and str(cfg.amp_dtype).lower() == "fp16")
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_fp16)

    if cfg.compile_head:
        try:
            head = torch.compile(head, mode="reduce-overhead", fullgraph=False)
        except Exception as e:
            print(f"[warn] torch.compile(head) skipped: {e}")

    # Minimal cache (only if backbone frozen)
    cache = None
    if (not train_backbone) and cfg.use_cache:
        cache = DinoTokenDiskCache(extractor, cfg.cache_dir, cfg.cache_fp16)

    best_metric = -float("inf") if cfg.mode == "max" else float("inf")
    best_epoch = -1
    no_improve = 0
    best_path = out_dir / f"fold_{fold_id:02d}_{cfg.save_name}"

    print(f"[fold {fold_id}] epochs={cfg.epochs}, train_batches={len(train_loader)}, val_batches={len(val_loader)}")

    for epoch in range(1, cfg.epochs + 1):
        # ---- train ----
        head.train()
        extractor.model.train(train_backbone)
        train_bar = tqdm(total=len(train_loader), desc=f"fold {fold_id} | epoch {epoch} [train]", leave=False)
        for it, (paths, y, m, _, _) in enumerate(train_loader, 1):
            def _train_step(paths_, y_, m_, use_ckpt=False, micro_batches: int = 1):
                head.use_checkpoint = bool(use_ckpt)
                # gradient accumulation over micro-batches for THIS step only
                total = len(paths_)
                mb = max(1, int(micro_batches))
                chunk_sz = math.ceil(total / mb)
                # choose autocast dtype
                amp_dtype = torch.bfloat16 if str(cfg.amp_dtype).lower() == "bf16" else torch.float16
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                for s in range(0, total, chunk_sz):
                    e = min(total, s + chunk_sz)
                    sub_paths = paths_[s:e]
                    with torch.amp.autocast("cuda", enabled=cfg.amp, dtype=amp_dtype):
                        if cache is not None:
                            kv, key_mask = cache.batch_from_paths(sub_paths, device)
                        else:
                            kv, key_mask = extractor.tokens_from_paths(sub_paths, use_grad=train_backbone)
                        logits = head(kv, key_mask)
                        yy = y_[s:e].to(device); mm = m_[s:e].to(device)
                        loss = bce_masked_with_logits(logits, yy, mm)
                        # normalize by number of micro-batches to keep effective batch the same
                        loss = loss / math.ceil(total / chunk_sz)
                    if use_fp16:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    accum_loss += float(loss.detach().cpu())  # for display
                # optimizer step
                if use_fp16:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                head.use_checkpoint = False
                return accum_loss

            try:
                # Fast path: single shot, no checkpoint, full batch
                _ = _train_step(paths, y, m, use_ckpt=False, micro_batches=1)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                print(f"[OOM] step it={it}: retrying with micro-batches={cfg.oom_micro_batches} (no ckpt)...")
                torch.cuda.empty_cache()
                try:
                    _ = _train_step(paths, y, m, use_ckpt=False, micro_batches=cfg.oom_micro_batches)
                except RuntimeError as e2:
                    if "out of memory" not in str(e2).lower() or not cfg.oom_enable_checkpoint_retry:
                        raise
                    print(f"[OOM] step it={it}: retrying with micro-batches={cfg.oom_micro_batches} + checkpointing head...")
                    torch.cuda.empty_cache()
                    _ = _train_step(paths, y, m, use_ckpt=True, micro_batches=cfg.oom_micro_batches)
            if it % max(1, cfg.print_every) == 0:
                # note: loss printed is last micro-batch-averaged loss for display
                print(f"  epoch {epoch:03d} it {it:04d}: (step done)")
            # keep UI responsive
            train_bar.set_postfix({})
            train_bar.update(1)
        train_bar.close()

        # ---- validate ----
        head.eval()
        extractor.model.eval()
        all_logits, all_targets, all_masks, all_oracle, all_canonical = [], [], [], [], []
        amp_dtype = torch.bfloat16 if str(cfg.amp_dtype).lower() == "bf16" else torch.float16
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=cfg.amp, dtype=amp_dtype):
            val_bar = tqdm(total=len(val_loader), desc=f"fold {fold_id} | epoch {epoch} [val]", leave=False)
            for (paths, y, m, o_idx, c_idx) in val_loader:
                if cache is not None:
                    kv, key_mask = cache.batch_from_paths(paths, device)
                else:
                    kv, key_mask = extractor.tokens_from_paths(paths, use_grad=False)
                logits = head(kv, key_mask)
                all_logits.append(logits.detach().clone())
                all_targets.append(y.to(device))
                all_masks.append(m.to(device))
                all_oracle += [int(x) for x in o_idx]
                all_canonical += [(-1 if x is None else int(x)) for x in c_idx]
                val_bar.update(1)
            val_bar.close()

        logits_cat = torch.cat(all_logits, 0)
        targets_cat = torch.cat(all_targets, 0)
        masks_cat = torch.cat(all_masks, 0)
        oracle_idx = torch.tensor(all_oracle, dtype=torch.long)
        canonical_idx = torch.tensor(all_canonical, dtype=torch.long)
        canonical_idx[canonical_idx < 0] = -1

        metrics = evaluate(logits_cat, targets_cat, masks_cat, oracle_idx, canonical_idx)
        metric_val = float(metrics.get(cfg.monitor, 0.0))
        improved = (metric_val > best_metric) if cfg.mode == "max" else (metric_val < best_metric)
        if improved:
            best_metric = metric_val
            best_epoch = epoch
            torch.save(
                {
                    "head": head.state_dict(),
                    "backbone": extractor.model.state_dict(),
                    "metrics": metrics,
                    "config": {
                        "dinov3_id": getattr(getattr(extractor, "model", object()), "name_or_path", cfg.dinov3_id),
                        "cfg": cfg.__dict__,
                    },
                },
                best_path,
            )
            no_improve = 0
        else:
            no_improve += 1

        mdisp = " ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        print(f"  [epoch {epoch}] {mdisp} best_epoch={best_epoch}")

        if no_improve >= cfg.early_stop_patience:
            print(f"  [early-stop] No improvement in {cfg.early_stop_patience} epochs; stopping at epoch {epoch}.")
            break

    # Restore the best checkpoint (head + backbone) for reporting and downstream use
    ckpt = torch.load(best_path, map_location=device)
    head.load_state_dict(ckpt["head"])
    _ = extractor.model.load_state_dict(ckpt["backbone"], strict=False)

    return {"fold": fold_id, "best_epoch": best_epoch, "best_path": str(best_path), **metrics}

# ----------------------------- CLI -------------------------------------------

def parse_args() -> Config:
    p = argparse.ArgumentParser(description="v3 training script (non-backwards-compatible)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pairs-file", type=str)
    g.add_argument("--jsonl", type=str)
    p.add_argument("--images", type=str)

    # backbone control
    p.add_argument("--dinov3-id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--backbone-train", type=str, default="none", choices=["none", "full", "last_n"],
                   help="Whether to fine-tune the backbone; enables grads & disables caching if not 'none'.")
    p.add_argument("--backbone-last-n", type=int, default=2, help="When --backbone-train=last_n, how many final blocks to unfreeze")

    # head architecture
    p.add_argument("--num-queries", type=int, default=32)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--attn-dropout", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--pool", type=str, default="logsumexp", choices=["logsumexp", "mean"])  # fewer options on purpose

    # optimization
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--amp-dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--compile-head", action="store_true", default=True)
    p.add_argument("--fused-optim", action="store_true", default=True)
    p.add_argument("--oom-micro-batches", type=int, default=2)
    p.add_argument("--oom-enable-checkpoint-retry", action="store_true", default=True)

    # folds & selection
    p.add_argument("--k-folds", type=int, default=5)
    p.add_argument("--no-shuffle-folds", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--monitor", type=str, default="val_correct_rate",
                   choices=[
                       "val_correct_rate",
                       "val_best_bucket_rate",
                       "val_suboptimal_valid_rate",
                       "val_invalid_rate",
                       "val_latency_over_min_correct",
                       "val_acc_vs_oracle",
                       "val_top1_canonical",
                   ])
    p.add_argument("--mode", type=str, default="max", choices=["max", "min"])
    p.add_argument("--early-stop-patience", type=int, default=3)

    # misc
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="runs_v3")
    p.add_argument("--save-name", type=str, default="best.pt")
    p.add_argument("--print-every", type=int, default=50)

    # caching (only used when backbone-train == none)
    p.add_argument("--use-cache", action="store_true", default=True)
    p.add_argument("--precompute-cache", action="store_true", default=False)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--cache-fp16", action="store_true", default=True)

    args = p.parse_args()
    return Config(
        pairs_file=args.pairs_file, jsonl=args.jsonl, images=args.images,
        dinov3_id=args.dinov3_id, backbone_train=args.backbone_train, backbone_last_n=args.backbone_last_n,
        num_queries=args.num_queries, num_heads=args.num_heads, depth=args.depth, mlp_ratio=args.mlp_ratio,
        attn_dropout=args.attn_dropout, dropout=args.dropout, pool=args.pool,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay, optimizer=args.optimizer, momentum=args.momentum, num_workers=args.num_workers, amp=args.amp,
        k_folds=args.k_folds, no_shuffle_folds=args.no_shuffle_folds, seed=args.seed,
        monitor=args.monitor, mode=args.mode, early_stop_patience=args.early_stop_patience,
        ranking_weight=0.0, latency_tiebreak_strength=0.0,
        device=args.device, out_dir=args.out_dir, save_name=args.save_name, print_every=args.print_every,
        use_cache=args.use_cache, precompute_cache=args.precompute_cache, cache_dir=args.cache_dir, cache_fp16=args.cache_fp16,
    )

# ----------------------------- Main -------------------------------------------

def main(cfg: Config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but not available.")
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    device = torch.device(cfg.device)
    set_seed(cfg.seed)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.sdp_kernel(enable_flash=True, enable_mem_efficient=True, enable_math=False)
    except Exception:
        pass

    # data
    pairs = read_pairs(cfg.pairs_file, cfg.jsonl, cfg.images)
    base = MultiLabelJsonlDataset(pairs, latency_tiebreak_strength=cfg.latency_tiebreak_strength)

    idxs = np.arange(len(base))
    if not cfg.no_shuffle_folds:
        rng = np.random.default_rng(cfg.seed); rng.shuffle(idxs)
    folds = np.array_split(idxs, cfg.k_folds)

    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # backbone extractor
    extractor = Dinov3PatchExtractor(
        cfg.dinov3_id, device=cfg.device, train_mode=cfg.backbone_train, last_n=cfg.backbone_last_n
    )

    # precompute cache when backbone is frozen only
    if cfg.backbone_train == "none" and cfg.use_cache and cfg.precompute_cache:
        cache = DinoTokenDiskCache(extractor, cfg.cache_dir, cfg.cache_fp16)
        print("[precompute] Building/validating feature cache (backbone frozen)...")
        for i in tqdm(range(len(base)), desc="precompute", leave=False):
            pth, *_ = base[i]
            cache.get_or_build(pth)

    per_fold: List[Dict[str, Any]] = []
    for k in range(cfg.k_folds):
        val_idx = folds[k]
        train_idx = np.concatenate([folds[i] for i in range(cfg.k_folds) if i != k])
        train_ds = data.Subset(base, train_idx)
        val_ds   = data.Subset(base, val_idx)
        res = run_fold(k, train_ds, val_ds, cfg, extractor, device, out_dir)
        per_fold.append(res)

    keys = [
        "val_correct_rate",
        "val_best_bucket_rate",
        "val_suboptimal_valid_rate",
        "val_invalid_rate",
        "val_latency_over_min_correct",
        "val_acc_vs_oracle",
        "val_top1_canonical",
    ]
    summary = {"k_folds": cfg.k_folds, "folds": per_fold}
    for k in keys:
        vals = [r[k] for r in per_fold if k in r]
        if vals:
            summary[f"final_mean_{k}"] = float(np.mean(vals))
            summary[f"final_std_{k}"]  = float(np.std(vals))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Training Summary (v3) ===")
    print(f"Output directory: {out_dir}")
    for r in per_fold:
        disp = " ".join([f"{k}={r.get(k, float('nan')):.4f}" for k in keys if k in r])
        print(f" Fold {r['fold']}: {disp}  best_model={r['best_path']}")
    for k in keys:
        mean_key = f"final_mean_{k}"; std_key = f"final_std_{k}"
        if mean_key in summary:
            print(f" {k}: {summary[mean_key]:.4f} (± {summary[std_key]:.4f})")

if __name__ == "__main__":
    main(parse_args())
