from __future__ import annotations
import argparse, json, os, hashlib, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
from PIL import Image
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torchvision.transforms as T
from tqdm.auto import tqdm

try:
    import wandb
except Exception:
    wandb = None

@dataclass
class Config:
    pairs_file: Optional[str]              # alternating lines: <jsonl>, <images_root>
    jsonl: Optional[str]
    images: Optional[str]
    text_field: str = "full_label"         # use same text field as original code
    buckets: List[int] = None              # filled in parse_args

    dinov3_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    text_model_id: str = "distilbert-base-uncased"
    freeze_img_backbone: bool = True
    freeze_text_backbone: bool = True

    d_model: int = 256                     # common feature dim after projection

    num_queries: int = 64
    num_heads: int = 8
    depth: int = 1
    mlp_ratio: float = 4.0
    attn_dropout: float = 0.0
    dropout: float = 0.1

    pool: str = "mean"

    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.0
    optimizer: str = "adamw"
    momentum: float = 0.9
    num_workers: int = 8
    amp: bool = True

    seed: int = 1337
    val_ratio: float = 0.1

    precompute_cache: bool = True
    cache_dir: Optional[str] = None
    cache_fp16: bool = True
    cache_rebuild: bool = False
    cache_on_miss: bool = True

    device: str = "cuda"
    out_dir: str = "runs"
    save_name: str = "best.pt"
    print_every: int = 100
    early_stop_patience: int = 5

    # logging
    wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: Optional[List[str]] = None
    wandb_mode: Optional[str] = None

    # losses (fixed SCE + optional ranking aux)
    ranking_weight: float = 0.0  # >0 to bias to smallest valid bucket

class JsonlImageTextDataset(data.Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], buckets: List[int], text_field: str):
        super().__init__()
        self.samples: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        self.buckets = [int(b) for b in buckets]
        self.bucket_to_idx = {b: i for i, b in enumerate(self.buckets)}
        self.num_classes = len(self.buckets)
        self._warned_missing = set()

        def _resolve_path(root: Path, rel: str) -> Optional[str]:
            exts = (".png", ".jpg", ".jpeg", ".webp")
            p_rel = Path(rel)
            cand = []
            if p_rel.is_absolute():
                cand.append(p_rel)
            cand.extend([root / p_rel, root / "images" / p_rel])
            if p_rel.suffix == "":
                base1 = root / p_rel; base2 = root / "images" / p_rel
                for ext in exts:
                    cand.append(base1.with_suffix(ext)); cand.append(base2.with_suffix(ext))
            for c in cand:
                try:
                    if c.is_file(): return str(c)
                except Exception: pass
            key = f"{root}::{rel}"
            if key not in self._warned_missing:
                print(f"[dataset] WARN: missing image rel='{rel}' under root='{root}'")
                self._warned_missing.add(key)
            return None

        kept = 0
        for jsonl_path, images_root in pairs:
            root = Path(images_root)
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s: continue
                    obj = json.loads(s)
                    if obj.get("is_hard", False):
                        continue
                    rel = obj.get("img_path")
                    if not rel: continue
                    img_path = _resolve_path(root, rel)
                    if img_path is None: continue

                    text = obj.get(text_field, None)
                    if not isinstance(text, str):
                        continue
                    correct = obj.get("correct_dim_buckets")
                    optimal = obj.get("optimal_dim_bucket")
                    if correct is None and optimal is not None: correct = [optimal]
                    if not correct: continue

                    y = np.zeros(self.num_classes, dtype=np.float32)
                    valid = False
                    for c in correct:
                        try: b = int(c)
                        except Exception: continue
                        if b in self.bucket_to_idx:
                            y[self.bucket_to_idx[b]] = 1.0
                            valid = True
                    if not valid: continue
                    m = np.ones_like(y, dtype=np.float32)  # class mask
                    self.samples.append((img_path, text, y, m))
                    kept += 1
        print(f"[dataset] loaded {kept} samples from {len(pairs)} pair(s)")

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx: int):
        img_path, text, y, m = self.samples[idx]
        return img_path, text, torch.tensor(y), torch.tensor(m)

def collate_keep_raw(batch):
    img_paths, texts, ys, ms = zip(*batch)
    ys = torch.stack(list(ys), 0).float()
    ms = torch.stack(list(ms), 0).float()
    return list(img_paths), list(texts), ys, ms

# ============================ Backbones / Extractors ===========================

class DinoV3PatchExtractor(nn.Module):
    """
    Returns patch tokens including CLS at index 0 (kept in cache), but we drop CLS at runtime.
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
        t = self.to_tensor(im); return (t - self.mean) / self.std

    def _smart_resize_size(self, H: int, W: int, ps: int, search_radius: int = 4) -> Tuple[int, int]:
        mH0 = max(1, round(H / ps)); mW0 = max(1, round(W / ps))
        best = None
        for mH in range(max(1, mH0 - search_radius), mH0 + search_radius + 1):
            for mW in range(max(1, mW0 - search_radius), mW0 + search_radius + 1):
                Ht = mH * ps; Wt = mW * ps
                sH = Ht / max(1e-6, H); sW = Wt / max(1e-6, W)
                J = 2.0 * abs(sH - sW) + abs(sH - 1.0) + abs(sW - 1.0)
                cand = (J, Ht, Wt)
                if (best is None) or (cand < best): best = cand
        _, Ht, Wt = best; return int(Ht), int(Wt)

    def preprocess_pixels_one(self, im: Image.Image) -> Tuple[torch.Tensor, Tuple[int,int]]:
        t = self._to_norm_tensor(im)
        H, W = t.shape[1], t.shape[2]; ps = self.patch_size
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
            "tokens": toks,               # keep CLS in cache
            "grid_hw": (nH, nW),
            "image_hw": (Ht, Wt),
            "patch_size": ps,
        }

class HFTextTokenExtractor(nn.Module):
    """Original-style text extractor: returns token embeddings + attention mask."""
    def __init__(self, model_id: str, device: str = "cuda", freeze: bool = True):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel
        self.model_id = model_id
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)
        with torch.no_grad():
            enc = self.tok(["hello"], padding=True, truncation=False, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**enc, return_dict=True)
            self.hidden_size = int(out.last_hidden_state.shape[-1])

    @torch.no_grad()
    def batch_tokens(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok(texts, padding=True, truncation=False, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc, return_dict=True)
        toks = out.last_hidden_state                   # [B, T, H]
        mask = enc["attention_mask"].to(torch.bool)    # [B, T]
        return toks, mask

# ============================ Caches ===========================================

class DinoTokenCache:
    """
    Feature store for DINO tokens (incl. CLS). Cache key ignores file mtime.
    Saved dict:
      - tokens: FloatTensor [1+N, D] (CLS first)
      - grid_hw, image_hw, patch_size, model_id, dtype
    """
    def __init__(self, extractor: DinoV3PatchExtractor, cfg: Config):
        self.ext = extractor
        self.cfg = cfg
        base = cfg.cache_dir or str(Path(cfg.out_dir) / "features_cache" / "image")
        self.cache_dir = Path(base)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fp16 = bool(cfg.cache_fp16)
        self.rebuild = bool(cfg.cache_rebuild)
        self.model_id = cfg.dinov3_id

    def _key_for(self, img_path: str) -> Path:
        # Ignore mtime (reusable cache)
        m = hashlib.sha1()
        parts = [self.model_id, str(self.ext.patch_size)]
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
        if self.fp16: toks = toks.to(torch.float16)
        out_to_save = {
            "tokens": toks,
            "grid_hw": out["grid_hw"],
            "image_hw": out["image_hw"],
            "patch_size": out["patch_size"],
            "model_id": self.model_id,
            "dtype": "fp16" if self.fp16 else "fp32"
        }
        torch.save(out_to_save, dst)
        return out_to_save

    def batch_from_paths(self, paths: List[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        items = [self.get_or_build(p) for p in paths]
        seqs = []
        for it in items:
            t = it["tokens"]  # [1+N, D], CLS first
            seqs.append(t[1:, :].to(torch.float32))  # drop CLS at runtime
        D = int(seqs[0].shape[-1])
        Nmax = max(s.shape[0] for s in seqs)
        out = torch.zeros(len(seqs), Nmax, D, dtype=torch.float32)
        mask = torch.zeros(len(seqs), Nmax, dtype=torch.bool)
        for i, s in enumerate(seqs):
            n = s.shape[0]
            out[i, :n, :] = s
            mask[i, :n] = True
        return out.to(device), mask.to(device)

class TextTokenCache:
    """Cache for text token embeddings & masks keyed by (text, model_id)."""
    def __init__(self, extractor: HFTextTokenExtractor, cfg: Config):
        self.ext = extractor
        base = cfg.cache_dir or str(Path(cfg.out_dir) / "features_cache" / "text")
        self.cache_dir = Path(base)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fp16 = bool(cfg.cache_fp16)
        self.rebuild = bool(cfg.cache_rebuild)
        self.model_id = extractor.model_id

    def _key_for(self, text: str) -> Path:
        m = hashlib.sha1()
        m.update(self.model_id.encode("utf-8"))
        m.update(b"||"); m.update(text.encode("utf-8"))
        return self.cache_dir / (m.hexdigest() + ".pt")

    def get_or_build(self, text: str) -> Dict[str, Any]:
        dst = self._key_for(text)
        if (not self.rebuild) and dst.exists():
            return torch.load(dst, map_location="cpu")
        toks, mask = self.ext.batch_tokens([text])
        toks = toks[0].detach().cpu()
        mask = mask[0].detach().cpu()
        if self.fp16: toks = toks.to(torch.float16)
        out = {"tokens": toks, "mask": mask}
        torch.save(out, dst)
        return out

    def batch_from_texts(self, texts: List[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        items = [self.get_or_build(t) for t in texts]
        seqs = [it["tokens"].to(torch.float32) for it in items]
        masks = [it["mask"].to(torch.bool) for it in items]
        H = int(seqs[0].shape[-1])
        Tmax = max(s.shape[0] for s in seqs)
        out = torch.zeros(len(seqs), Tmax, H, dtype=torch.float32)
        mask = torch.zeros(len(seqs), Tmax, dtype=torch.bool)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            n = s.shape[0]
            out[i, :n, :] = s
            mask[i, :n] = m[:n]
        return out.to(device), mask.to(device)

class CrossAttnDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0,
                 attn_dropout: float = 0.0, dropout: float = 0.1):
        super().__init__()
        self.ln_q  = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=attn_dropout, batch_first=True)
        hidden = int(d_model * float(mlp_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        x_key_padding = None
        if key_padding_mask is not None:
            x_key_padding = (~key_padding_mask).to(torch.bool).contiguous()  # [B, L]

        qn  = self.ln_q(q)
        kvn = self.ln_kv(kv)

        with torch.autocast(device_type=str(q.device.type), enabled=False):
            qn = qn.float()
            kvn = kvn.float()
            attn_out, _ = self.attn(
                qn, kvn, kvn,
                key_padding_mask=x_key_padding,
                need_weights=False
            )

        y = q + attn_out
        y = y + self.ffn(self.ln_out(y))
        return y

class MMQueriesClassifier(nn.Module):
    def __init__(self, img_in: int, txt_in: int, d_model: int, num_heads: int, depth: int,
                 mlp_ratio: float, attn_dropout: float, dropout: float, num_queries: int, num_classes: int):
        super().__init__()
        self.img_proj = nn.Linear(img_in, d_model)
        self.txt_proj = nn.Linear(txt_in, d_model)
        # stack of cross-attn blocks (wiring mirrored to qwen head)
        self.blocks = nn.ModuleList([
            CrossAttnDecoderBlock(d_model, num_heads, mlp_ratio, attn_dropout, dropout)
            for _ in range(max(1, depth))
        ])
        self.query_embed = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        # Qwen-style MLP readout: LN -> Linear -> GELU -> Dropout -> Linear
        hid = max(128, d_model)  # mimic Qwen default; could be made a cfg if desired
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, num_classes),
        )
        self.num_queries = num_queries

    def forward(self,
                img_tok: torch.Tensor, img_mask: torch.Tensor,
                txt_tok: torch.Tensor, txt_mask: torch.Tensor) -> torch.Tensor:
        # Project modalities to shared D
        xi = self.img_proj(img_tok)  # [B, Ni, D]
        xt = self.txt_proj(txt_tok)  # [B, Nt, D]
        # Concat KV and masks
        kv = torch.cat([xi, xt], dim=1)               # [B, Ni+Nt, D]
        key_mask = torch.cat([img_mask, txt_mask], 1) # [B, Ni+Nt] (True=valid)
        # Queries
        B, _, D = kv.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()
        for blk in self.blocks:
            q = blk(q, kv, key_mask)                  # [B, Q, D]
        S = self.head(q)                              # [B, Q, K]
        logits = S.mean(dim=1)                        # mean pool over queries (per spec)
        return logits

# ============================ Losses & Metrics =================================

def set_cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Set cross-entropy for multi-positive labels with single-choice decoding.
    'mask' zeros-out unavailable classes.
    """
    logits = logits.masked_fill(mask <= 0, float('-inf'))
    pos_mask = (targets > 0)
    has_pos = pos_mask.any(dim=1)
    if has_pos.any():
        lse_all = torch.logsumexp(logits[has_pos], dim=1)
        lse_pos = torch.logsumexp(
            logits[has_pos].masked_fill(~pos_mask[has_pos], float('-inf')),
            dim=1
        )
        loss_pos = -(lse_pos - lse_all).mean()
    else:
        loss_pos = torch.tensor(0.0, device=logits.device)
    if (~has_pos).any():
        neg_logits = logits[~has_pos]
        loss_neg = F.softplus(neg_logits).mean()
    else:
        loss_neg = torch.tensor(0.0, device=logits.device)
    return loss_pos + loss_neg

def ranking_aux_loss_smallest(logits: torch.Tensor, targets: torch.Tensor, buckets: List[int]) -> torch.Tensor:
    """
    Encourage the model to favor the *smallest* valid bucket among positives.
    For each sample with >=2 positives, hinge/logistic on (l_small - l_other).
    """
    device = logits.device
    K = logits.shape[-1]
    b = torch.tensor(buckets, device=device)
    pos = (targets > 0)  # [B,K]
    B = logits.shape[0]
    losses = []
    for i in range(B):
        idx = torch.nonzero(pos[i], as_tuple=False).flatten()
        if idx.numel() <= 1: continue
        # choose smallest bucket index by bucket value:
        smallest_pos_idx = idx[torch.argmin(b[idx])]
        # pairwise margins against other positives
        diffs = logits[i, smallest_pos_idx] - logits[i, idx]  # includes zero for self; harmless
        # logistic penalty on negatives of diffs
        # We want diffs to be >= 0 -> minimize softplus(-diffs)
        pen = F.softplus(-diffs).mean()
        losses.append(pen)
    if not losses:
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).mean()

@torch.no_grad()
def evaluate_minimal(logits, targets, mask, *, buckets: List[int]) -> Dict[str, float]:
    device = logits.device
    buckets_t = torch.tensor(buckets, device=device, dtype=torch.float32)
    masked = logits.masked_fill(mask <= 0, float('-inf'))
    chosen = masked.argmax(dim=1)  # [N]
    valid = (targets > 0)
    is_valid_choice = valid.gather(1, chosen.unsqueeze(1)).squeeze(1)
    correct_rate = is_valid_choice.float().mean().item()
    valid_bucket_vals = torch.where(valid, buckets_t, float('inf'))
    smallest_valid_idx = valid_bucket_vals.argmin(dim=1)
    best_bucket = (chosen == smallest_valid_idx) & is_valid_choice
    best_bucket_rate = best_bucket.float().mean().item()
    return {"val_correct_rate": correct_rate, "val_best_bucket_rate": best_bucket_rate}

# ============================ Train/Eval =======================================

def set_seed(seed: int):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def read_pairs(pairs_file: Optional[str], jsonl: Optional[str], images: Optional[str]) -> List[Tuple[str, str]]:
    if pairs_file:
        lines = [l.strip() for l in Path(pairs_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) % 2 != 0:
            raise ValueError("pairs-file must contain pairs of lines: jsonl then images_root.")
        return [(lines[i], lines[i+1]) for i in range(0, len(lines), 2)]
    if jsonl and images:
        return [(jsonl, images)]
    raise ValueError("Provide either --pairs-file OR --jsonl + --images")

def train(cfg: Config):
    if not torch.cuda.is_available() and cfg.device == "cuda":
        raise RuntimeError("CUDA requested but not available.")
    device = torch.device(cfg.device)
    set_seed(cfg.seed)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    pairs = read_pairs(cfg.pairs_file, cfg.jsonl, cfg.images)
    ds = JsonlImageTextDataset(pairs, buckets=cfg.buckets, text_field=cfg.text_field)

    idxs = np.arange(len(ds))
    rng = np.random.default_rng(cfg.seed); rng.shuffle(idxs)
    split = int(len(ds) * (1.0 - cfg.val_ratio))
    train_idx, val_idx = idxs[:split], idxs[split:]
    train_ds = data.Subset(ds, train_idx)
    val_ds   = data.Subset(ds, val_idx)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True,
        collate_fn=collate_keep_raw
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
        collate_fn=collate_keep_raw
    )

    # backbones & caches
    img_ext = DinoV3PatchExtractor(cfg.dinov3_id, device=cfg.device, freeze=cfg.freeze_img_backbone)
    txt_ext = HFTextTokenExtractor(cfg.text_model_id, device=cfg.device, freeze=cfg.freeze_text_backbone)
    img_cache = DinoTokenCache(img_ext, cfg)
    txt_cache = TextTokenCache(txt_ext, cfg)

    if cfg.precompute_cache:
        print("[precompute] Building/validating image cache...")
        for i in tqdm(range(len(ds)), desc="precompute(image)", leave=False):
            p, *_ = ds[i]
            img_cache.get_or_build(p)
        print("[precompute] Building/validating text cache...")
        for i in tqdm(range(len(ds)), desc="precompute(text)", leave=False):
            _, t, *_ = ds[i]
            txt_cache.get_or_build(t or "")

    # model
    model = MMQueriesClassifier(
        img_in=img_ext.embed_dim,
        txt_in=txt_ext.hidden_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        depth=cfg.depth,
        mlp_ratio=cfg.mlp_ratio,
        attn_dropout=cfg.attn_dropout,
        dropout=cfg.dropout,
        num_queries=cfg.num_queries,
        num_classes=len(cfg.buckets),
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.amp)

    # W&B (simple)
    use_wb = bool(cfg.wandb and (wandb is not None) and cfg.wandb_project)
    if use_wb and getattr(wandb, 'run', None) is None:
        wandb.init(project=cfg.wandb_project, name=cfg.wandb_run_name,
                   tags=cfg.wandb_tags, mode=(cfg.wandb_mode or 'online'), config=asdict(cfg))

    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    best_metric = -float("inf")
    best_epoch = -1
    best_path = out_dir / cfg.save_name
    no_improve = 0

    print(f"[train] epochs={cfg.epochs}  train_batches={len(train_loader)}  val_batches={len(val_loader)}")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        bar = tqdm(total=len(train_loader), desc=f"epoch {epoch} [train]", leave=False)
        for it, (img_paths, texts, y, m) in enumerate(train_loader, 1):
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                img_tok, img_mask = img_cache.batch_from_paths(img_paths, device)
                txt_tok, txt_mask = txt_cache.batch_from_texts(texts, device)
                logits = model(img_tok, img_mask, txt_tok, txt_mask)
                y = y.to(device); m = m.to(device)
                loss = set_cross_entropy_loss(logits, y, m)
                if cfg.ranking_weight > 0.0:
                    rloss = ranking_aux_loss_smallest(logits, y, cfg.buckets)
                    loss = loss + float(cfg.ranking_weight) * rloss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if it % max(1, cfg.print_every) == 0:
                print(f"  epoch {epoch:03d}  it {it:04d}  loss {loss.item():.4f}")
                if use_wb:
                    wandb.log({"train/loss": float(loss.detach().cpu()), "epoch": epoch})
            bar.set_postfix({"loss": float(loss.detach().cpu())})
            bar.update(1)
        bar.close()

        # ----- validation -----
        model.eval()
        all_logits, all_targets, all_masks = [], [], []
        with torch.no_grad():
            vbar = tqdm(total=len(val_loader), desc=f"epoch {epoch} [val]", leave=False)
            for (img_paths, texts, y, m) in val_loader:
                img_tok, img_mask = img_cache.batch_from_paths(img_paths, device)
                txt_tok, txt_mask = txt_cache.batch_from_texts(texts, device)
                logits = model(img_tok, img_mask, txt_tok, txt_mask)
                all_logits.append(logits)
                all_targets.append(y.to(device))
                all_masks.append(m.to(device))
                vbar.update(1)
            vbar.close()

        logits_cat = torch.cat(all_logits, 0)
        targets_cat = torch.cat(all_targets, 0)
        masks_cat = torch.cat(all_masks, 0)
        metrics = evaluate_minimal(logits_cat, targets_cat, masks_cat, buckets=cfg.buckets)
        metric_val = float(metrics.get("val_correct_rate", 0.0))
        improved = metric_val > best_metric
        if improved:
            best_metric = metric_val
            best_epoch = epoch
            # Minimal artifact: only what's needed for inference
            ckpt = {
                "state_dict": model.state_dict(),
                "buckets": cfg.buckets,
                "cfg_min": {
                    "d_model": cfg.d_model,
                    "num_heads": cfg.num_heads,
                    "depth": cfg.depth,
                    "mlp_ratio": cfg.mlp_ratio,
                    "num_queries": cfg.num_queries,
                    "num_classes": len(cfg.buckets),
                },
                "backbone_ids": {
                    "image": cfg.dinov3_id,
                    "text": cfg.text_model_id
                },
                "metrics": metrics,
            }
            torch.save(ckpt, best_path)
            no_improve = 0
        else:
            no_improve += 1

        print(f"  [epoch {epoch}] val_correct_rate={metrics['val_correct_rate']:.4f} "
              f"val_best_bucket_rate={metrics['val_best_bucket_rate']:.4f}  best_epoch={best_epoch}")
        if use_wb:
            wandb.log({
                "val/val_correct_rate": metrics["val_correct_rate"],
                "val/val_best_bucket_rate": metrics["val_best_bucket_rate"],
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_correct_rate": best_metric
            })
        if cfg.early_stop_patience and no_improve >= int(cfg.early_stop_patience):
            print(f"[early-stop] No improvement for {no_improve} epoch(s). "
                  f"Stopping at epoch {epoch}. Best @ epoch {best_epoch} "
                  f"(val_correct_rate={best_metric:.4f}).")
            break

    print(f"\n[done] best @ epoch {best_epoch}  val_correct_rate={best_metric:.4f}")
    print(f"Model saved to: {best_path}")

    # summary file (minimal)
    summary = {
        "best_epoch": best_epoch,
        "best_val_correct_rate": best_metric,
        "best_path": str(best_path),
        "buckets": cfg.buckets,
    }
    (Path(cfg.out_dir) / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if use_wb:
        try: wandb.finish()
        except Exception: pass

# ============================ CLI =============================================

def parse_args() -> Config:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pairs-file", type=str)
    g.add_argument("--jsonl", type=str)
    p.add_argument("--images", type=str)

    p.add_argument("--text-field", type=str, default="full_label",
                   help="JSONL key for full label text (original behavior).")
    p.add_argument("--buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated bucket values, e.g. '1,2,4,6,8'")

    # backbones
    p.add_argument("--dinov3-id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--text-model-id", type=str, default="distilbert-base-uncased")
    p.add_argument("--freeze-img-backbone", action="store_true", default=True)
    p.add_argument("--freeze-text-backbone", action="store_true", default=True)

    # shared / attention
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-queries", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--attn-dropout", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)

    # optimization
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--early-stop-patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--amp", action="store_true", default=True)

    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--val-ratio", type=float, default=0.1)

    # caching
    p.add_argument("--precompute-cache", action="store_true", default=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--cache-fp16", action="store_true", default=True)
    p.add_argument("--cache-rebuild", action="store_true", default=False)
    p.add_argument("--cache-on-miss", action="store_true", default=True)

    # misc
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="runs_mmq")
    p.add_argument("--save-name", type=str, default="best.pt")
    p.add_argument("--print-every", type=int, default=100)

    # wandb (simple)
    p.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--wandb-tags", type=str, default=None)
    p.add_argument("--wandb-mode", type=str, default=None, choices=['online','offline','disabled'])

    # losses
    p.add_argument("--ranking-weight", type=float, default=0.0,
                   help="Aux loss weight to bias toward smallest valid bucket (0 to disable).")

    args = p.parse_args()

    def _parse_buckets(s: str) -> List[int]:
        out, seen = [], set()
        for tok in s.split(","):
            tok = tok.strip()
            if not tok: continue
            v = int(tok)
            if v not in seen: seen.add(v); out.append(v)
        if not out: raise ValueError("Empty --buckets.")
        return out

    tags_list = None
    if args.wandb_tags:
        toks = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
        if toks: tags_list = toks

    return Config(
        pairs_file=args.pairs_file, jsonl=args.jsonl, images=args.images,
        text_field=args.text_field,
        buckets=_parse_buckets(args.buckets),
        dinov3_id=args.dinov3_id, text_model_id=args.text_model_id,
        freeze_img_backbone=args.freeze_img_backbone, freeze_text_backbone=args.freeze_text_backbone,
        d_model=args.d_model, num_queries=args.num_queries, num_heads=args.num_heads,
        depth=args.depth, mlp_ratio=args.mlp_ratio, attn_dropout=args.attn_dropout, dropout=args.dropout,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
        optimizer=args.optimizer, momentum=args.momentum, num_workers=args.num_workers, amp=args.amp,
        seed=args.seed, val_ratio=args.val_ratio,
        precompute_cache=args.precompute_cache, cache_dir=args.cache_dir, cache_fp16=args.cache_fp16,
        cache_rebuild=args.cache_rebuild, cache_on_miss=args.cache_on_miss,
        device=args.device, out_dir=args.out_dir, save_name=args.save_name,
        print_every=args.print_every,
        wandb=bool(args.wandb), wandb_project=args.wandb_project, wandb_run_name=args.wandb_run_name,
        wandb_tags=tags_list, wandb_mode=args.wandb_mode,
        ranking_weight=args.ranking_weight, early_stop_patience=args.early_stop_patience,
    )

def main():
    cfg = parse_args()
    train(cfg)

if __name__ == "__main__":
    main()
