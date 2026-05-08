from __future__ import annotations
import argparse, json, os, io, hashlib, math, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torchvision.transforms as T
from tqdm.auto import tqdm

# Optional Weights & Biases
try:
    import wandb  # type: ignore
except Exception:  # pragma: no cover
    wandb = None  # type: ignore

# ----------------------------- Buckets ----------------------------------------
BUCKETS = [1, 2, 4, 6, 8]
BUCKET_TO_IDX = {b: i for i, b in enumerate(BUCKETS)}
NUM_CLASSES = len(BUCKETS)


# ----------------------------- Config -----------------------------------------
@dataclass
class Config:
    # data
    pairs_file: Optional[str]
    jsonl: Optional[str]
    images: Optional[str]

    # model / backbone
    dinov3_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    freeze_backbone: bool = True
    num_queries: int = 32             # decoupled: queries ≠ classes is OK
    d_model: int = 384                # ViT-S hidden dim (set at runtime from backbone if possible)
    num_heads: int = 6
    depth: int = 1                    # # of cross-attn decoder blocks
    mlp_ratio: float = 4.0
    attn_dropout: float = 0.0
    dropout: float = 0.1

    # optimization
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adamw"         # adamw | sgd
    momentum: float = 0.9
    num_workers: int = 4
    amp: bool = True

    # k-folds & selection
    k_folds: int = 5
    no_shuffle_folds: bool = False
    seed: int = 1337
    monitor: str = "val_correct_rate"
    mode: str = "max"                # maximize metric

    # early stopping
    early_stop_patience: int = 3

    # losses
    ranking_weight: float = 0.0       # disabled: unordered multi-label
    latency_tiebreak_strength: float = 0.0  # disabled: unordered multi-label

    # misc
    pool: str = "logsumexp"
    device: str = "cuda"
    out_dir: str = "runs_multiquery_pool"
    save_name: str = "best.pt"
    print_every: int = 50

    # wandb
    use_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_group: Optional[str] = None
    wandb_tags: Optional[str] = None   # comma-separated
    wandb_mode: Optional[str] = None   # 'online', 'offline', or 'disabled'

    # caching / preprocessing
    precompute_cache: bool = True
    cache_dir: Optional[str] = None  # default = <out_dir>/features_cache/dinov3
    cache_fp16: bool = True
    cache_rebuild: bool = False      # if True, ignore existing cache and rebuild
    cache_strict_mtime: bool = True  # include file mtime in cache key
    cache_on_miss: bool = True       # if False, raise when cache missing

# ----------------------------- Data -------------------------------------------
class MultiLabelJsonlDataset(data.Dataset):
    """
    Builds multi-label targets (multiple valid buckets), plus an optional small score bump
    for the smallest valid bucket (disabled by default here).
    Expected JSONL schema per line:
      - "image" or "img_path": relative path inside images root
      - "correct_dim_buckets": list of ints from BUCKETS (e.g., [1,6])
      - optional: "optimal_dim_bucket": int
      - optional: "is_hard": bool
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
    Returns patch tokens (no CLS) and a key-padding mask for valid patches
    when batching images of different sizes (no-resize; smart resize to multiples of patch size).
    """
    def __init__(self, model_id: str, device: str = "cuda", freeze: bool = True):
        super().__init__()
        self.device = torch.device(device)
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)

        dummy = torch.zeros(1, 3, 224, 224, device=self.device)
        with torch.no_grad():
            out = self.model(pixel_values=dummy, return_dict=True)
        self.embed_dim = int(out.last_hidden_state.shape[-1])

        self.mean = torch.tensor(self.proc.image_mean, dtype=torch.float32).view(3, 1, 1)
        self.std  = torch.tensor(self.proc.image_std,  dtype=torch.float32).view(3, 1, 1)
        self.to_tensor = T.ToTensor()

        self.patch_size = int(getattr(getattr(self.model, "config", object()), "patch_size", 16))

    def _to_norm_tensor(self, im: Image.Image) -> torch.Tensor:
        t = self.to_tensor(im)
        t = (t - self.mean) / self.std
        return t

    @staticmethod
    def _nearest_multiple(x: int, m: int) -> int:
        return int(round(x / m) * m)

    def _smart_resize_size(self, H: int, W: int, ps: int, search_radius: int = 4) -> Tuple[int, int]:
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

    def preprocess_pixels_one(self, im: Image.Image) -> Tuple[torch.Tensor, Tuple[int,int]]:
        t = self._to_norm_tensor(im)
        H, W = t.shape[1], t.shape[2]
        ps = self.patch_size
        Ht, Wt = self._smart_resize_size(H, W, ps)
        t = T.functional.resize(t, [Ht, Wt], antialias=True)
        return t, (Ht, Wt)

    def forward_tokens_one(self, im: Image.Image) -> Dict[str, Any]:
        x, (Ht, Wt) = self.preprocess_pixels_one(im)
        x = x.unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(pixel_values=x, return_dict=True)
        toks = out.last_hidden_state[0]   # [1+N, D], CLS at index 0
        ps = self.patch_size
        nH, nW = Ht // ps, Wt // ps
        return {
            "tokens": toks,               # [1+N, D], CLS first
            "grid_hw": (nH, nW),
            "image_hw": (Ht, Wt),
            "patch_size": ps,
        }

    def forward_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=pixel_values.to(self.device), return_dict=True)
        x = out.last_hidden_state[:, 1:, :]
        return x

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

    def forward(self,
                q: torch.Tensor,          # [B, Q, D]
                kv: torch.Tensor,         # [B, N, D]
                key_padding_mask: Optional[torch.Tensor] = None  # [B, N] (True=valid)
                ) -> torch.Tensor:        # -> [B, Q, D]
        B, Q, D = q.shape
        N = kv.shape[1]
        H = self.num_heads
        dh = self.d_head

        qh = self.q_proj(q).view(B, Q, H, dh).transpose(1, 2)        # [B,H,Q,dh]
        kh = self.k_proj(kv).view(B, N, H, dh).transpose(1, 2)       # [B,H,N,dh]
        vh = self.v_proj(kv).view(B, N, H, dh).transpose(1, 2)       # [B,H,N,dh]

        attn = torch.matmul(qh, kh.transpose(-2, -1)) / (dh ** 0.5)  # [B,H,Q,N]
        if key_padding_mask is not None:
            mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)     # [B,1,1,N]
            attn = attn.masked_fill(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, vh)                                 # [B,H,Q,dh]
        out = out.transpose(1, 2).contiguous().view(B, Q, D)         # [B,Q,D]
        return self.out_proj(out)                                    # [B,Q,D]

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
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        q = q + self.drop1(self.cross_attn(self.norm1(q), kv, key_padding_mask))
        q = q + self.drop2(self.mlp(self.norm2(q)))
        return q

class CrossAttnMultiQueryClassifier(nn.Module):
    """
    Decoupled design: Q learnable queries (e.g., 32) attend over patch tokens.
    Per-query class scores (Linear D→K) are pooled across queries via LogSumExp
    to produce final logits for K classes (multi-label friendly).
    """
    def __init__(self, d_model: int, num_heads: int, depth: int, num_queries: int,
                 mlp_ratio: float, attn_dropout: float, dropout: float,
                 num_classes: int, pool: str = "logsumexp"):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.pool = pool

        # Learnable queries
        self.query_embed = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)

        # Cross-attn decoder stack
        self.blocks = nn.ModuleList([
            CrossAttnDecoderBlock(d_model, num_heads, mlp_ratio, attn_dropout, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Per-query class scores
        self.readout = nn.Linear(d_model, num_classes)

    def _pool(self, S: torch.Tensor) -> torch.Tensor:
        """S: [B,Q,K] → logits: [B,K]"""
        if self.pool == "mean":
            return S.mean(dim=1)
        if self.pool == "max":
            return S.max(dim=1).values
        # default: logsumexp (smooth-max / soft-OR)
        return torch.logsumexp(S, dim=1)

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """
        patch_tokens: [B, N, D]
        key_padding_mask: [B, N] (True=valid, False=pad)
        returns logits: [B, K]
        """
        B, N, D = patch_tokens.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()  # [B,Q,D]
        x = patch_tokens
        for blk in self.blocks:
            q = blk(q, x, key_padding_mask)   # [B,Q,D]
        q = self.norm(q)                      # [B,Q,D]
        S = self.readout(q)                   # [B,Q,K]
        logits = self._pool(S)                # [B,K]
        return logits

# ----------------------------- Losses & Metrics -------------------------------
def bce_masked_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # logits/targets/mask: [B, K]
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom

@torch.no_grad()
def evaluate(logits, targets, mask, oracle_idx, canonical_idx=None):
    device = logits.device
    buckets = torch.tensor(BUCKETS, device=device, dtype=torch.float32)  # [K]

    # For argmax-based metrics
    masked = logits.masked_fill(mask <= 0, float('-inf'))
    chosen = masked.argmax(dim=1)  # [N]

    valid = (targets > 0)  # [N,K]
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
    latency_over_min_correct = ((chosen_b[ratio_mask] / min_valid_b[ratio_mask]).mean().item()
                                if ratio_mask.any() else 0.0)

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

# Lightweight train-time metrics (batch-wise).
@torch.no_grad()
def train_metrics_from_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    """
    Compute:
      - correct_rate: argmax is among any valid buckets
      - best_bucket_rate (top-1): argmax equals the *smallest* valid bucket
    """
    device = logits.device
    buckets = torch.tensor(BUCKETS, device=device, dtype=torch.float32)  # [K]
    masked = logits.masked_fill(mask <= 0, float('-inf'))
    chosen = masked.argmax(dim=1)  # [N]
    valid = (targets > 0)          # [N,K]
    is_valid_choice = valid.gather(1, chosen.unsqueeze(1)).squeeze(1)
    correct_rate = is_valid_choice.float().mean().item()
    valid_bucket_vals = torch.where(valid, buckets, float('inf'))
    smallest_valid_idx = valid_bucket_vals.argmin(dim=1)
    best_bucket = (chosen == smallest_valid_idx) & is_valid_choice
    best_bucket_rate = best_bucket.float().mean().item()
    return {"train_correct_rate": float(correct_rate), "train_best_bucket_rate": float(best_bucket_rate)}


# ----------------------------- Utilities --------------------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _safe_stat_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except Exception:
        return 0.0

def read_pairs(pairs_file: Optional[str], jsonl: Optional[str], images: Optional[str]) -> List[Tuple[str, str]]:
    if pairs_file:
        lines = [l.strip() for l in Path(pairs_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) % 2 != 0:
            raise ValueError("pairs-file must contain pairs of lines: jsonl then images_root.")
        return [(lines[i], lines[i+1]) for i in range(0, len(lines), 2)]
    if jsonl and images:
        return [(jsonl, images)]
    raise ValueError("Provide either --pairs-file OR --jsonl + --images")

# ----------------------------- Feature Cache ----------------------------------
class DinoTokenCache:
    """
    On-demand feature store for DINO tokens (incl. CLS).
    Each item saved as: {
        'tokens': FloatTensor [1+N, D],
        'grid_hw': (nH,nW),
        'image_hw': (H,W),
        'patch_size': ps,
        'model_id': str,
        'dtype': 'fp16'|'fp32'
    }
    """
    def __init__(self, extractor: Dinov3PatchExtractor, cfg: Config):
        self.ext = extractor
        self.cfg = cfg
        base = cfg.cache_dir or str(Path(cfg.out_dir) / "features_cache" / "dinov3")
        self.cache_dir = Path(base)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fp16 = bool(cfg.cache_fp16)
        self.rebuild = bool(cfg.cache_rebuild)
        self.strict_mtime = bool(cfg.cache_strict_mtime)
        self.model_id = cfg.dinov3_id

    def _key_for(self, img_path: str) -> Path:
        m = hashlib.sha1()
        parts = [self.model_id, str(self.ext.patch_size)]
        if self.strict_mtime:
            parts.append(str(_safe_stat_mtime(img_path)))
        m.update("||".join(parts).encode("utf-8"))
        m.update(b"||")
        m.update(img_path.encode("utf-8"))
        fname = m.hexdigest() + ".pt"
        return self.cache_dir / fname

    def get_or_build(self, img_path: str) -> Dict[str, Any]:
        dst = self._key_for(img_path)
        if (not self.rebuild) and dst.exists():
            return torch.load(dst, map_location="cpu")
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            out = self.ext.forward_tokens_one(im)
        toks = out["tokens"].detach().cpu()
        if self.fp16:
            toks = toks.to(torch.float16)
        out_to_save = {
            "tokens": toks, "grid_hw": out["grid_hw"], "image_hw": out["image_hw"],
            "patch_size": out["patch_size"], "model_id": self.model_id,
            "dtype": "fp16" if self.fp16 else "fp32"
        }
        torch.save(out_to_save, dst)
        return out_to_save

    def batch_from_paths(self, paths: List[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        items = [self.get_or_build(p) for p in paths]
        seqs = []
        for it in items:
            t = it["tokens"]  # [1+N, D], CLS first
            seqs.append(t[1:, :].to(torch.float32))  # drop CLS for cross-attn
        D = int(seqs[0].shape[-1])
        Nmax = max(s.shape[0] for s in seqs)
        out = torch.zeros(len(seqs), Nmax, D, dtype=torch.float32)
        mask = torch.zeros(len(seqs), Nmax, dtype=torch.bool)
        for i, s in enumerate(seqs):
            n = s.shape[0]
            out[i, :n, :] = s
            mask[i, :n] = True
        return out.to(device), mask.to(device)

# ----------------------------- Train/Eval loop --------------------------------
@torch.no_grad()
def _train_metrics_from_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    """
    Minimal per-step metrics for W&B:
      - train/correct_rate: argmax is any valid bucket
      - train/best_bucket_rate: argmax equals the smallest valid bucket
    """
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
    return {
        "train/correct_rate": float(correct_rate),
        "train/best_bucket_rate": float(best_bucket_rate),
    }

def run_fold(fold_id: int,
             train_ds, val_ds,
             cfg: Config,
             extractor: Dinov3PatchExtractor,
             device: torch.device,
             out_dir: Path) -> Dict[str, Any]:
    def _wb_log(data: Dict[str, Any]):
        if getattr(cfg, 'use_wandb', False) and (wandb is not None) and (getattr(wandb, 'run', None) is not None):
            wandb.log(data)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True,
        collate_fn=collate_keep_paths
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
        collate_fn=collate_keep_paths
    )

    d_model = extractor.embed_dim
    model = CrossAttnMultiQueryClassifier(
        d_model=d_model,
        num_heads=cfg.num_heads,
        depth=cfg.depth,
        num_queries=cfg.num_queries,
        mlp_ratio=cfg.mlp_ratio,
        attn_dropout=cfg.attn_dropout,
        dropout=cfg.dropout,
        num_classes=NUM_CLASSES,
        pool=cfg.pool,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.amp)
    cache = DinoTokenCache(extractor, cfg)

    best_metric = -float("inf")
    best_epoch = -1
    no_improve = 0
    best_path = out_dir / f"fold_{fold_id:02d}_{cfg.save_name}"

    global_step = 0
    print(f"[fold {fold_id}] epochs={cfg.epochs}, train_batches={len(train_loader)}, val_batches={len(val_loader)}")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_bar = tqdm(total=len(train_loader), desc=f"fold {fold_id} | epoch {epoch} [train]", leave=False)
        for it, (paths, y, m, _, _) in enumerate(train_loader, 1):
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                kv, key_mask = cache.batch_from_paths(paths, device)
                logits = model(kv, key_mask)        # [B,K]
                y = y.to(device); m = m.to(device)
                loss = bce_masked_with_logits(logits, y, m)  # BCE-with-logits on pooled class logits
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tm = _train_metrics_from_logits(logits.detach(), y, m)
            if it % max(1, cfg.print_every) == 0:
                print(f"  epoch {epoch:03d} it {it:04d}: "
                      f"loss {loss.item():.4f} "
                      f"train_correct={tm['train/correct_rate']:.4f} "
                      f"train_best={tm['train/best_bucket_rate']:.4f}")
            _wb_log({'train/loss': float(loss.item()), **tm})
            train_bar.set_postfix({"loss": float(loss.detach().cpu())})
            train_bar.update(1)
            global_step += 1
        train_bar.close()

        # ----- validation -----
        model.eval()
        all_logits, all_targets, all_masks, all_oracle, all_canonical = [], [], [], [], []
        with torch.no_grad():
            val_bar = tqdm(total=len(val_loader), desc=f"fold {fold_id} | epoch {epoch} [val]", leave=False)
            for (paths, y, m, o_idx, c_idx) in val_loader:
                kv, key_mask = cache.batch_from_paths(paths, device)
                logits = model(kv, key_mask)  # [B,K]

                all_logits.append(logits)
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
        with torch.no_grad():
            val_loss = float(bce_masked_with_logits(logits_cat, targets_cat, masks_cat).item())
        metric_val = float(metrics.get(cfg.monitor, 0.0))
        improved = metric_val > best_metric if cfg.mode == "max" else metric_val < best_metric
        if improved:
            best_metric = metric_val
            best_epoch = epoch
            torch.save({"state_dict": model.state_dict(), "metrics": metrics}, best_path)
            no_improve = 0
        else:
            no_improve += 1

        mdisp = " ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        print(f"  [epoch {epoch}] {mdisp} best_epoch={best_epoch}")
        _wb_log({
            'val/correct_rate': float(metrics.get('val_correct_rate', 0.0)),
            'val/best_bucket_rate': float(metrics.get('val_best_bucket_rate', 0.0)),
            'val/loss': float(val_loss),
        })
 

        if no_improve >= cfg.early_stop_patience:
            print(f"  [early-stop] No improvement in {cfg.early_stop_patience} epochs; stopping at epoch {epoch}.")
            break

    model.load_state_dict(torch.load(best_path)["state_dict"])  # type: ignore
    return {"fold": fold_id, "best_epoch": best_epoch, "best_path": str(best_path), **metrics}

# ----------------------------- Main -------------------------------------------
def parse_args() -> Config:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pairs-file", type=str)
    g.add_argument("--jsonl", type=str)
    p.add_argument("--images", type=str)
    p.add_argument("--pool", type=str, default="logsumexp",
                   choices=["logsumexp", "mean"], help="Pooling over queries")

    p.add_argument("--dinov3-id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--freeze-backbone", action="store_true", default=True)
    p.add_argument("--num-queries", type=int, default=32)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--attn-dropout", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", default=True)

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
    p.add_argument("--ranking-weight", type=float, default=0.0)
    p.add_argument("--latency-tiebreak-strength", type=float, default=0.0)

    p.add_argument("--precompute-cache", action="store_true", default=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--cache-fp16", action="store_true", default=True)
    p.add_argument("--cache-rebuild", action="store_true", default=False)
    p.add_argument("--cache-strict-mtime", action="store_true", default=True)
    p.add_argument("--cache-on-miss", action="store_true", default=True)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="runs_multiquery_pool")
    p.add_argument("--save-name", type=str, default="best.pt")
    p.add_argument("--print-every", type=int, default=50)

    # W&B
    p.add_argument('--wandb', dest='use_wandb', action='store_true', default=True)
    p.add_argument('--wandb-project', type=str, default=None)
    p.add_argument('--wandb-run-name', type=str, default=None)
    p.add_argument('--wandb-group', type=str, default=None)
    p.add_argument('--wandb-tags', type=str, default=None, help='Comma-separated tags')
    p.add_argument('--wandb-mode', type=str, default=None, choices=['online','offline','disabled'])

    args = p.parse_args()
    return Config(
        pairs_file=args.pairs_file, jsonl=args.jsonl, images=args.images,
        dinov3_id=args.dinov3_id, freeze_backbone=args.freeze_backbone,
        num_queries=args.num_queries, num_heads=args.num_heads, depth=args.depth, mlp_ratio=args.mlp_ratio,
        attn_dropout=args.attn_dropout, dropout=args.dropout,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
        optimizer=args.optimizer, momentum=args.momentum, num_workers=args.num_workers, amp=args.amp,
        k_folds=args.k_folds, no_shuffle_folds=args.no_shuffle_folds, seed=args.seed,
        monitor=args.monitor, mode=args.mode,
        early_stop_patience=args.early_stop_patience,
        ranking_weight=args.ranking_weight, latency_tiebreak_strength=args.latency_tiebreak_strength,
        precompute_cache=args.precompute_cache, cache_dir=args.cache_dir, cache_fp16=args.cache_fp16,
        cache_rebuild=args.cache_rebuild, cache_strict_mtime=args.cache_strict_mtime,
        cache_on_miss=args.cache_on_miss,
        device=args.device, pool=args.pool, out_dir=args.out_dir, save_name=args.save_name, print_every=args.print_every,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_group=args.wandb_group,
        wandb_tags=args.wandb_tags,
        wandb_mode=args.wandb_mode
    )

def main(cfg: Config):
    started_wandb = False
    if getattr(cfg, 'use_wandb', False) and (wandb is not None):
        tags = [t.strip() for t in (cfg.wandb_tags or '').split(',') if t and t.strip()]
        if getattr(wandb, 'run', None) is None and cfg.wandb_project:
            wandb.init(project=cfg.wandb_project,
                       name=cfg.wandb_run_name,
                       group=cfg.wandb_group,
                       mode=(cfg.wandb_mode or 'online'),
                       tags=tags,
                       config=asdict(cfg))
            started_wandb = True
        elif getattr(wandb, 'run', None) is not None:
            try:
                wandb.config.update(asdict(cfg), allow_val_change=True)
            except Exception:
                pass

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
    except Exception:
        pass

    # data
    if cfg.pairs_file:
        with open(cfg.pairs_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        if len(lines) % 2 != 0:
            raise ValueError("pairs-file must contain pairs of lines: jsonl then images_root.")
        pairs = [(lines[i], lines[i+1]) for i in range(0, len(lines), 2)]
    else:
        if not (cfg.jsonl and cfg.images):
            raise ValueError("Provide either --pairs-file OR --jsonl + --images")
        pairs = [(cfg.jsonl, cfg.images)]

    base = MultiLabelJsonlDataset(pairs, latency_tiebreak_strength=cfg.latency_tiebreak_strength)

    idxs = np.arange(len(base))
    if not cfg.no_shuffle_folds:
        rng = np.random.default_rng(cfg.seed); rng.shuffle(idxs)
    folds = np.array_split(idxs, cfg.k_folds)

    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    extractor = Dinov3PatchExtractor(cfg.dinov3_id, device=cfg.device, freeze=cfg.freeze_backbone)
    if cfg.precompute_cache:
        cache = DinoTokenCache(extractor, cfg)
        print("[precompute] Building/validating feature cache...")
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

    # summarize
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

    print("\n=== Training Summary ===")
    print(f"Output directory: {out_dir}")
    for r in per_fold:
        disp = " ".join([f"{k}={r.get(k, float('nan')):.4f}" for k in keys if k in r])
        print(f" Fold {r['fold']}: {disp}  best_model={r['best_path']}")
    for k in keys:
        mean_key = f"final_mean_{k}"; std_key = f"final_std_{k}"
        if mean_key in summary:
            print(f" {k}: {summary[mean_key]:.4f} (± {summary[std_key]:.4f})")
    if started_wandb and (wandb is not None):
        try:
            wandb.finish()
        except Exception:
            pass

if __name__ == "__main__":
    main(parse_args())
