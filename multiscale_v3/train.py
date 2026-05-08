# train_cross_attn_selector.py
from __future__ import annotations
import argparse, json, os, io, hashlib, math, time
from dataclasses import dataclass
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
    num_queries: int = 5             # one per bucket
    d_model: int = 384               # ViT-S hidden dim (set at runtime from backbone if possible)
    num_heads: int = 6
    depth: int = 1                   # # of cross-attn decoder blocks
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
    ranking_weight: float = 0.25
    latency_tiebreak_strength: float = 0.2

    # misc
    device: str = "cuda"
    out_dir: str = "runs_cross_attn"
    save_name: str = "best.pt"
    print_every: int = 50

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
    Builds multi-label targets (multiple valid buckets), plus a slight score bump
    for the smallest valid bucket (to encode the latency tie-break preference).
    """
    def __init__(self,
                 pairs: List[Tuple[str, str]],
                 latency_tiebreak_strength: float = 0.2):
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
        # We return the path instead of PIL.Image; tokenization happens via cache
        return path, torch.tensor(y), torch.tensor(m), oracle_idx, canonical_idx

def collate_keep_paths(batch):
    paths, ys, ms, o_idx, c_idx = zip(*batch)
    ys = torch.stack(list(ys), 0).float()
    ms = torch.stack(list(ms), 0).float()
    o_idx = torch.tensor([int(x) for x in o_idx], dtype=torch.long)
    return list(paths), ys, ms, o_idx, list(c_idx)

# ----------------------------- Backbone (patch tokens) ------------------------
class Dinov3PatchExtractor(nn.Module):
    """
    Returns patch tokens (no CLS) and a key-padding mask for valid patches
    when batching images of different sizes (no-resize).

    Mask logic:
      - We pad each image to the next multiple of patch_size (on bottom/right).
      - Then we pad within the batch to the max HxW.
      - Tokens from padded areas are marked invalid (mask=False) for cross-attn.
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

        # Discover dims/patch size
        dummy = torch.zeros(1, 3, 224, 224, device=self.device)
        with torch.no_grad():
            out = self.model(pixel_values=dummy, return_dict=True)
        self.embed_dim = int(out.last_hidden_state.shape[-1])

        # Pull means/std for normalization
        self.mean = torch.tensor(self.proc.image_mean, dtype=torch.float32).view(3, 1, 1)
        self.std  = torch.tensor(self.proc.image_std,  dtype=torch.float32).view(3, 1, 1)
        self.to_tensor = T.ToTensor()

        # Patch size from config if present; otherwise assume 16
        self.patch_size = int(getattr(getattr(self.model, "config", object()), "patch_size", 16))

    def _to_norm_tensor(self, im: Image.Image) -> torch.Tensor:
        t = self.to_tensor(im)                 # [3,H,W] in [0,1]
        t = (t - self.mean) / self.std
        return t

    # ---------------- smart_resize ----------------
    @staticmethod
    def _nearest_multiple(x: int, m: int) -> int:
        return int(round(x / m) * m)

    def _smart_resize_size(self, H: int, W: int, ps: int, search_radius: int = 4) -> Tuple[int, int]:
        """
        Qwen-style heuristic:
          - target sizes are multiples of patch_size
          - keep aspect ratio as much as possible
          - keep scale close to 1 as much as possible
        We search small neighborhoods of multiples and pick the pair minimizing:
            J = 2*|sH - sW| + |sH-1| + |sW-1|
        where sH = H'/H, sW = W'/W.
        """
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
        """
        Returns a single normalized tensor resized to (H',W') that are
        multiples of patch_size and close to the original size/aspect.
        """
        t = self._to_norm_tensor(im)   # [3,H,W]
        H, W = t.shape[1], t.shape[2]
        ps = self.patch_size
        Ht, Wt = self._smart_resize_size(H, W, ps)
        t = T.functional.resize(t, [Ht, Wt], antialias=True)
        return t, (Ht, Wt)

    def forward_tokens_one(self, im: Image.Image) -> Dict[str, Any]:
        """
        Run DINO on a single image and return tokens (incl. CLS) and meta.
        """
        x, (Ht, Wt) = self.preprocess_pixels_one(im)
        x = x.unsqueeze(0).to(self.device)  # [1,3,Ht,Wt]
        with torch.no_grad():
            out = self.model(pixel_values=x, return_dict=True)
        toks = out.last_hidden_state[0]   # [1+N, D] (incl CLS at index 0)
        ps = self.patch_size
        nH, nW = Ht // ps, Wt // ps
        return {
            "tokens": toks,               # [1+N, D], CLS first
            "grid_hw": (nH, nW),
            "image_hw": (Ht, Wt),
            "patch_size": ps,
        }

    # (kept for backward-compat if ever needed)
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
            # True=valid → 0; False=pad → -inf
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
        # Cross-attention
        q = q + self.drop1(self.cross_attn(self.norm1(q), kv, key_padding_mask))
        # MLP
        q = q + self.drop2(self.mlp(self.norm2(q)))
        return q

class CrossAttnSelector(nn.Module):
    """
    5 learnable queries (one per bucket). Each query looks over patch tokens.
    Per-query linear head -> 5 logits.
    """
    def __init__(self, d_model: int, num_heads: int, depth: int, num_queries: int, mlp_ratio: float,
                 attn_dropout: float, dropout: float, num_classes: int):
        super().__init__()
        assert num_queries == num_classes, "Using one query per bucket."
        self.d_model = d_model
        self.num_queries = num_queries

        # Learned queries tied to bucket order BUCKETS
        self.query_embed = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            CrossAttnDecoderBlock(d_model, num_heads, mlp_ratio, attn_dropout, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)
        # 1 logit per query → 5 logits total
        self.head = nn.Linear(d_model, 1)

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """
        patch_tokens: [B, N, D]
        key_padding_mask: [B, N] (True=valid, False=pad)
        returns logits: [B, 5]
        """
        B, N, D = patch_tokens.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()  # [B,Q,D]
        x = patch_tokens
        for blk in self.blocks:
            q = blk(q, x, key_padding_mask)   # [B,Q,D]
        q = self.norm(q)                       # [B,Q,D]
        logits = self.head(q).squeeze(-1)      # [B,Q]
        return logits

# ----------------------------- Losses & Metrics -------------------------------
def bce_masked_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom

def pairwise_ranking_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    B, K = logits.shape
    total = logits.new_tensor(0.0)
    count = 0
    for b in range(B):
        valid = mask[b] > 0.5
        if valid.sum() < 2:
            continue
        t = targets[b][valid]
        g = logits[b][valid]
        t_i, t_j = t.unsqueeze(1), t.unsqueeze(0)
        g_i, g_j = g.unsqueeze(1), g.unsqueeze(0)
        cond = (t_i - t_j) > 1e-4
        if cond.any():
            diff = g_i - g_j
            loss_ij = (margin - diff).clamp_min(0.0)
            total = total + loss_ij[cond].mean()
            count += 1
    return total / count if count > 0 else logits.new_tensor(0.0)

@torch.no_grad()
def evaluate(logits, targets, mask, oracle_idx, canonical_idx=None):
    device = logits.device
    buckets = torch.tensor(BUCKETS, device=device, dtype=torch.float32)  # [K]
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

def make_kfold_splits(n: int, k: int, seed: int, shuffle: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
    idxs = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idxs)
    folds = np.array_split(idxs, k)
    out = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((train, val))
    return out

# ----------------------------- Train/Eval loop --------------------------------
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
        # compute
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
        """
        Load cached tokens for each path, drop CLS for cross-attn, pad to max length,
        and build key_padding_mask (True for valid tokens).
        Returns:
           patch_tokens: [B, Nmax, D]
           key_padding_mask: [B, Nmax]  (bool)
        """
        items = [self.get_or_build(p) for p in paths]
        seqs = []
        for it in items:
            t = it["tokens"]  # [1+N, D], CLS first
            seqs.append(t[1:, :].to(torch.float32))  # drop CLS here for cross-attn
        D = int(seqs[0].shape[-1])
        Nmax = max(s.shape[0] for s in seqs)
        out = torch.zeros(len(seqs), Nmax, D, dtype=torch.float32)
        mask = torch.zeros(len(seqs), Nmax, dtype=torch.bool)
        for i, s in enumerate(seqs):
            n = s.shape[0]
            out[i, :n, :] = s
            mask[i, :n] = True
        return out.to(device), mask.to(device)

def run_fold(fold_id: int,
             train_ds, val_ds,
             cfg: Config,
             extractor: Dinov3PatchExtractor,
             device: torch.device,
             out_dir: Path) -> Dict[str, Any]:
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
    model = CrossAttnSelector(
        d_model=d_model,
        num_heads=cfg.num_heads,
        depth=cfg.depth,
        num_queries=cfg.num_queries,
        mlp_ratio=cfg.mlp_ratio,
        attn_dropout=cfg.attn_dropout,
        dropout=cfg.dropout,
        num_classes=NUM_CLASSES,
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

    print(f"[fold {fold_id}] epochs={cfg.epochs}, train_batches={len(train_loader)}, val_batches={len(val_loader)}")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_bar = tqdm(total=len(train_loader), desc=f"fold {fold_id} | epoch {epoch} [train]", leave=False)
        for it, (paths, y, m, _, _) in enumerate(train_loader, 1):
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                kv, key_mask = cache.batch_from_paths(paths, device)
                logits = model(kv, key_mask)
                y = y.to(device); m = m.to(device)
                loss = bce_masked_with_logits(logits, y, m) + cfg.ranking_weight * pairwise_ranking_loss(logits, y, m)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if it % max(1, cfg.print_every) == 0:
                print(f"  epoch {epoch:03d} it {it:04d}: loss {loss.item():.4f}")
            train_bar.set_postfix({"loss": float(loss.detach().cpu())})
            train_bar.update(1)
        train_bar.close()

        # ----- validation -----
        model.eval()
        all_logits, all_targets, all_masks, all_oracle, all_canonical = [], [], [], [], []
        with torch.no_grad():
            val_bar = tqdm(total=len(val_loader), desc=f"fold {fold_id} | epoch {epoch} [val]", leave=False)
            for (paths, y, m, o_idx, c_idx) in val_loader:
                kv, key_mask = cache.batch_from_paths(paths, device)
                logits = model(kv, key_mask)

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

        if no_improve >= cfg.early_stop_patience:
            print(f"  [early-stop] No improvement in {cfg.early_stop_patience} epochs; stopping at epoch {epoch}.")
            break

    # load best for final report
    model.load_state_dict(torch.load(best_path)["state_dict"])  # type: ignore
    return {"fold": fold_id, "best_epoch": best_epoch, "best_path": str(best_path), **metrics}

# ----------------------------- Main -------------------------------------------
def parse_args() -> Config:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pairs-file", type=str)
    g.add_argument("--jsonl", type=str)
    p.add_argument("--images", type=str)

    p.add_argument("--dinov3-id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--freeze-backbone", action="store_true", default=True)
    p.add_argument("--num-queries", type=int, default=5)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--attn-dropout", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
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
    p.add_argument("--ranking-weight", type=float, default=0.25)
    p.add_argument("--latency-tiebreak-strength", type=float, default=0.2)

    # caching / preprocessing
    p.add_argument("--precompute-cache", action="store_true", default=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--cache-fp16", action="store_true", default=True)
    p.add_argument("--cache-rebuild", action="store_true", default=False)
    p.add_argument("--cache-strict-mtime", action="store_true", default=True)
    p.add_argument("--cache-on-miss", action="store_true", default=True)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="runs_cross_attn")
    p.add_argument("--save-name", type=str, default="best.pt")
    p.add_argument("--print-every", type=int, default=50)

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
        device=args.device, out_dir=args.out_dir, save_name=args.save_name, print_every=args.print_every,
    )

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

if __name__ == "__main__":
    main(parse_args())

'''
What to monitor / selection

--monitor (default val_correct_rate):

If you care most about “pick the smallest valid bucket”, use val_best_bucket_rate.

If you want to be conservative (avoid wrong picks), watch val_invalid_rate (then set --mode min).

--mode (max|min) must match your monitor.

Loss shaping (controls “prefer smallest”)

--latency-tiebreak-strength (default 0.2): boosts the smallest valid bucket in the soft targets. Turn up (e.g., 0.3–0.5) to more strongly bias toward the smallest.

--ranking-weight (default 0.25): weight on the pairwise ranking term that pushes smaller-valid > larger-valid. Increase a bit if you see the model often choose larger-but-valid buckets.

Architecture capacity (decoder)

--depth (default 1): number of cross-attention decoder blocks (stacked). 1 is usually enough; try 2 if you see underfitting.

--num-heads (default 6 for D=384): keep divisors of the DINO hidden size. 6 or 8 are fine; don’t overthink it.

--num-queries (fixed at 5): one per bucket. (Stick with this for this design.)

--dropout / --attn-dropout: if you overfit, bump dropout to 0.2–0.3. Keep attn-dropout small (0–0.1).

Optimization & schedule

--epochs: because you checkpoint the best epoch, you can set this moderately high (e.g., 20–40) without overfitting fears. If you add early stopping later, you can push higher safely.

--lr (default 1e-3): good when backbone is frozen. If you ever unfreeze, use param groups and much smaller LR for the backbone (e.g., head: 1e-3, backbone: 1e-5), or just drop the global LR substantially.

--weight-decay: try 0.01 if you see overfitting.

--batch-size: with variable tokens, memory is set by the largest image in the batch. If you see OOMs, lower this or use grad accumulation.

Data / batching behavior

Smart-resize (always-on): good for fidelity. Beware very large originals → many tokens → spikes in memory/latency. If that happens, consider (later) adding a max-long-side clamp before smart-resize.

Bucketing by size? With token caching, the gains are small; random mixing usually generalizes better. If training is unstable, use loose bins (e.g., small/medium/large) rather than strict bucketing.

Hard examples: the dataset currently skips is_hard=True. If you want robustness, include them or oversample them (would require a small dataset change).

Caching

--precompute-cache (default on): builds/reuses DINO token cache so training never re-encodes images—keep it on.

--cache-fp16 (default on): reduces disk, faster I/O. The code upcasts to fp32 when batching, so it’s safe.

--cache-rebuild: flip to recompute if you change the backbone or preprocessing logic.

--cache-strict-mtime: keeps cache keys sensitive to source image changes. Good default.

Cross-val & reporting

--k-folds (default 5): 3–5 is typical. If you’re iterating fast, use 3 to speed up, then 5 for final numbers.

Inspect best_epoch per fold in the logs: if it clusters early, you can reduce --epochs; if it’s late, you might increase epochs or add early stopping.

Regularization & calibration

If class imbalance is heavy (e.g., tons of bucket-1), consider per-class weights in BCE or balanced sampling (small code changes).

For deployment with a “pick smallest ≥ τ” rule, do temperature scaling or per-class threshold calibration on a held-out set to balance val_best_bucket_rate vs val_invalid_rate.
'''