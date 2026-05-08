from __future__ import annotations
import argparse, json, os, hashlib
from dataclasses import dataclass, asdict, field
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

import warnings
warnings.filterwarnings("ignore")

try:
    import wandb
except Exception:
    wandb = None

@dataclass
class Config:
    pairs_file: Optional[str]
    jsonl: Optional[str]
    images: Optional[str]
    buckets: List[int] = field(default_factory=lambda: [1, 2, 4, 6, 8])
    
    dinov3_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    freeze_backbone: bool = True
    num_queries: int = 64
    d_model: int = 158
    num_heads: int = 6
    depth: int = 1
    mlp_ratio: float = 4.0
    attn_dropout: float = 0.0
    dropout: float = 0.1
    
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adamw"
    momentum: float = 0.9
    num_workers: int = 4
    amp: bool = True
    
    k_folds: int = 5
    no_shuffle_folds: bool = False
    seed: int = 1337
    val_ratio: float = 0.2
    monitor: str = "val_correct_rate"
    early_stop_patience: int = 3
    
    latency_tiebreak_strength: float = 0.0
    pool: str = "logsumexp"
    device: str = "cuda"
    out_dir: str = "runs_multiquery_pool"
    save_name: str = "best.pt"
    print_every: int = 100
    
    use_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_group: Optional[str] = None
    wandb_tags: Optional[str] = None
    wandb_mode: Optional[str] = None
    
    precompute_cache: bool = True
    cache_dir: Optional[str] = None
    cache_fp16: bool = True
    cache_rebuild: bool = False
    cache_strict_mtime: bool = True
    cache_on_miss: bool = True
    
    # Gating parameters
    gating: bool = False
    gating_method: str = "disagreement"
    gate_epochs: int = 20
    gate_lr: float = 3e-4
    gate_weight_decay: float = 1e-2
    gate_num_queries: int = 8
    gate_early_stop_patience: int = 4

class MultiLabelJsonlDataset(data.Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], buckets: List[int], latency_tiebreak_strength: float = 0.0):
        self.samples: List[Tuple[str, np.ndarray, np.ndarray, Optional[int], Optional[int]]] = []
        self._warned_missing: set[str] = set()
        self.buckets = [int(b) for b in buckets]
        self.bucket_to_idx = {b: i for i, b in enumerate(self.buckets)}
        self.num_classes = len(self.buckets)
        
        def _resolve_path(root: Path, rel: str) -> Optional[str]:
            p1 = root / rel
            if p1.is_file():
                return str(p1)
            p2 = root / "images" / rel
            if p2.is_file():
                return str(p2)
            key = f"{root}::{rel}"
            if key not in self._warned_missing:
                print(f"[dataset] WARNING: missing image for rel='{rel}' under root='{root}'")
                self._warned_missing.add(key)
            return None
        
        for jsonl_path, images_root in pairs:
            root = Path(images_root)
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    
                    if obj.get("is_hard", False):
                        continue
                    
                    rel = obj.get("source_image_path")
                    if not rel:
                        continue
                    img_path = _resolve_path(root, rel)
                    if img_path is None:
                        continue
                    
                    correct = obj.get("correct_dim_buckets")
                    optimal = obj.get("optimal_dim_bucket")
                    if correct is None and optimal is not None:
                        correct = [optimal]
                    if not correct:
                        continue
                    
                    y = np.zeros(self.num_classes, dtype=np.float32)
                    valid_set = set()
                    for c in correct:
                        try:
                            b = int(c)
                        except Exception:
                            continue
                        if b in self.bucket_to_idx:
                            y[self.bucket_to_idx[b]] = 1.0
                            valid_set.add(b)
                    if not valid_set:
                        continue
                    
                    lam = float(latency_tiebreak_strength)
                    y_scores = y.copy()
                    if lam > 0 and len(valid_set) > 0:
                        smallest = min(valid_set)
                        y_scores[self.bucket_to_idx[smallest]] = min(1.0, y_scores[self.bucket_to_idx[smallest]] + lam)
                    
                    m = np.ones_like(y_scores, dtype=np.float32)
                    oracle_idx = int(np.argmax(y_scores))
                    canonical_idx = None
                    if optimal is not None and int(optimal) in self.bucket_to_idx:
                        canonical_idx = self.bucket_to_idx[int(optimal)]
                    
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

class Dinov3PatchExtractor(nn.Module):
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
        self.std = torch.tensor(self.proc.image_std, dtype=torch.float32).view(3, 1, 1)
        self.to_tensor = T.ToTensor()
        self.patch_size = int(getattr(getattr(self.model, "config", object()), "patch_size", 16))
    
    def _to_norm_tensor(self, im: Image.Image) -> torch.Tensor:
        t = self.to_tensor(im)
        t = (t - self.mean) / self.std
        return t
    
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
    
    def preprocess_pixels_one(self, im: Image.Image) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        t = self._to_norm_tensor(im)
        H, W = t.shape[1], t.shape[2]
        ps = self.patch_size
        Ht, Wt = self._smart_resize_size(H, W, ps)
        t = T.functional.resize(t, [Ht, Wt], antialias=True)
        return t, (Ht, Wt), (H, W)
    
    def forward_tokens_one(self, im: Image.Image) -> Dict[str, Any]:
        x, (Ht, Wt), (H, W) = self.preprocess_pixels_one(im)
        x = x.unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(pixel_values=x, return_dict=True)
        toks = out.last_hidden_state[0]
        ps = self.patch_size
        nH, nW = Ht // ps, Wt // ps
        return {
            "tokens": toks,
            "grid_hw": (nH, nW),
            "image_hw": (Ht, Wt),
            "patch_size": ps,
            "orig_hw": (H, W),
        }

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
        
        qh = self.q_proj(q).view(B, Q, H, dh).transpose(1, 2)
        kh = self.k_proj(kv).view(B, N, H, dh).transpose(1, 2)
        vh = self.v_proj(kv).view(B, N, H, dh).transpose(1, 2)
        
        attn = torch.matmul(qh, kh.transpose(-2, -1)) / (dh ** 0.5)
        if key_padding_mask is not None:
            mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, vh)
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
    
    def _pool(self, S: torch.Tensor) -> torch.Tensor:
        if self.pool == "mean":
            return S.mean(dim=1)
        elif self.pool == "max":
            return S.max(dim=1)[0]
        return torch.logsumexp(S, dim=1)
    
    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor, return_extras: bool = False):
        B, N, D = patch_tokens.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()
        x = patch_tokens
        for blk in self.blocks:
            q = blk(q, x, key_padding_mask)
        q = self.norm(q)
        S = self.readout(q)
        logits = self._pool(S)
        
        if return_extras:
            return logits, {"query_features": q, "query_logits": S}
        return logits

# Gating modules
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
        votes = self.voter(query_features).sigmoid()
        return self.aggregator(votes.squeeze(-1)).sigmoid().squeeze(1)

class QueryGate(nn.Module):
    def __init__(self, d_model: int, num_heads: int, depth: int, num_gate_queries: int = 8):
        super().__init__()
        self.gate_queries = nn.Parameter(torch.randn(num_gate_queries, d_model) * 0.02)
        self.gate_blocks = nn.ModuleList([
            CrossAttnDecoderBlock(d_model, num_heads, 4.0, 0.0, 0.1)
            for _ in range(depth)
        ])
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

class GatedSelector(nn.Module):
    def __init__(self, selector: nn.Module, gate: nn.Module, gating_method: str):
        super().__init__()
        self.selector = selector
        self.gate = gate
        self.gating_method = gating_method
    
    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor, 
                cls_token: Optional[torch.Tensor] = None, return_gate_prob: bool = False):
        logits, extras = self.selector(patch_tokens, key_padding_mask, return_extras=True)
        
        if self.gating_method == "disagreement":
            gate_prob = self.gate(extras["query_logits"])
        elif self.gating_method == "cls":
            gate_prob = self.gate(cls_token)
        elif self.gating_method == "voting":
            gate_prob = self.gate(extras["query_features"])
        elif self.gating_method == "queries":
            gate_prob = self.gate(patch_tokens, key_padding_mask)
        
        if return_gate_prob:
            return logits, gate_prob
        return logits

def bce_masked_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom

@torch.no_grad()
def evaluate(logits, targets, mask, oracle_idx, canonical_idx=None, *, buckets: List[int]):
    device = logits.device
    buckets_t = torch.tensor(buckets, device=device, dtype=torch.float32)
    
    masked = logits.masked_fill(mask <= 0, float('-inf'))
    chosen = masked.argmax(dim=1)
    
    valid = (targets > 0)
    is_valid_choice = valid.gather(1, chosen.unsqueeze(1)).squeeze(1)
    correct_rate = is_valid_choice.float().mean().item()
    
    valid_bucket_vals = torch.where(valid, buckets_t, float('inf'))
    smallest_valid_idx = valid_bucket_vals.argmin(dim=1)
    best_bucket = (chosen == smallest_valid_idx) & is_valid_choice
    best_bucket_rate = best_bucket.float().mean().item()
    
    suboptimal_valid_rate = (is_valid_choice & (chosen != smallest_valid_idx)).float().mean().item()
    invalid_rate = (~is_valid_choice).float().mean().item()
    
    chosen_b = buckets_t[chosen]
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

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _safe_stat_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except Exception:
        return 0.0

class DinoTokenCache:
    def __init__(self, extractor: Dinov3PatchExtractor, cfg: Config):
        self.ext = extractor
        self.cfg = cfg
        base = cfg.cache_dir or str(Path(cfg.out_dir) / "features_cache")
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
        if "orig_hw" in out: out_to_save["orig_hw"] = out["orig_hw"]
        torch.save(out_to_save, dst)
        return out_to_save
    
    def batch_from_paths(self, paths: List[str], device: torch.device, return_cls: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        items = [self.get_or_build(p) for p in paths]
        patch_seqs = []
        cls_tokens = []
        for it in items:
            t = it["tokens"]
            cls_tokens.append(t[0, :].to(torch.float32))
            patch_seqs.append(t[1:, :].to(torch.float32))
        
        D = int(patch_seqs[0].shape[-1])
        Nmax = max(s.shape[0] for s in patch_seqs)
        patches = torch.zeros(len(patch_seqs), Nmax, D, dtype=torch.float32)
        mask = torch.zeros(len(patch_seqs), Nmax, dtype=torch.bool)
        for i, s in enumerate(patch_seqs):
            n = s.shape[0]
            patches[i, :n, :] = s
            mask[i, :n] = True
        
        if return_cls:
            cls = torch.stack(cls_tokens, 0).to(device)
            return patches.to(device), mask.to(device), cls
        return patches.to(device), mask.to(device), None

    @torch.no_grad()
    def orig_bucket_idx_for_paths(self, paths: List[str], buckets: List[int]) -> torch.LongTensor:
        """
        Compute, per image, the 'original-dimension' bucket index without using the
        dimension as a model input signal. Uses cached orig_hw if available, else
        reads from the image file (cache has been flushed per user note).
        Policy: map mpx to the largest bucket <= mpx; if none, use the smallest bucket.
        """
        idxs: List[int] = []
        for p in paths:
            item = self.get_or_build(p)
            if "orig_hw" in item and item["orig_hw"] is not None:
                H, W = int(item["orig_hw"][0]), int(item["orig_hw"][1])
            else:
                # Fallback: open image to read true dimensions
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    W, H = im.size
            mpx = (H * W) / 1e6
            # choose floor bucket (largest <= mpx), else smallest
            best = None
            for b in buckets:
                if b <= mpx and (best is None or b > best):
                    best = b
            if best is None:
                best = min(buckets)
            idxs.append(buckets.index(best))
        return torch.tensor(idxs, dtype=torch.long)


# ----------------------------
# Threshold selection utilities
# ----------------------------
@torch.no_grad()
def _choose_gate_threshold(
    probs: torch.Tensor,                 # (N,) gate probabilities on validation set
    selector_correct: torch.Tensor,      # (N,) bool: selector's choice is valid?
    baseline_correct: torch.Tensor,      # (N,) bool: original-bucket (no-resize) is valid?
    target_rate: Optional[float] = None  # desired mean(prob > tau); if None, maximize accuracy
) -> Tuple[float, float, float]:
    """
    Returns (tau, best_acc, intervention_rate) chosen on validation data.
    If target_rate is given, picks tau as the quantile achieving that rate.
    Otherwise, searches over unique scores to maximize correctness of the final decision.
    """
    device = probs.device
    probs = probs.flatten()
    selector_correct = selector_correct.flatten().to(torch.bool)
    baseline_correct = baseline_correct.flatten().to(torch.bool)

    if target_rate is not None:
        # Clamp to [0,1] and use quantile to hit the budget
        tr = float(max(0.0, min(1.0, target_rate)))
        tau = torch.quantile(probs, 1.0 - tr).item()
        use_selector = probs > tau
        acc = torch.where(use_selector, selector_correct, baseline_correct).float().mean().item()
        rate = use_selector.float().mean().item()
        return tau, acc, rate

    thresholds = torch.unique(probs).sort().values  # (T,)
    use_selector = probs.unsqueeze(1) > thresholds.unsqueeze(0)  # (N,T)
    acc = torch.where(use_selector, selector_correct.unsqueeze(1), baseline_correct.unsqueeze(1)).float().mean(dim=0)  # (T,)
    best_idx = int(torch.argmax(acc).item())
    rate = use_selector.float().mean(dim=0)[best_idx].item()
    return thresholds[best_idx].item(), acc[best_idx].item(), rate

@torch.no_grad()
def _train_metrics_from_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, *, buckets: list[int]) -> Dict[str, float]:
    device = logits.device
    buckets_t = torch.tensor(buckets, device=device, dtype=torch.float32)
    masked = logits.masked_fill(mask <= 0, float('-inf'))
    chosen = masked.argmax(dim=1)
    valid = (targets > 0)
    is_valid_choice = valid.gather(1, chosen.unsqueeze(1)).squeeze(1)
    correct_rate = is_valid_choice.float().mean().item()
    valid_bucket_vals = torch.where(valid, buckets_t, float('inf'))
    smallest_valid_idx = valid_bucket_vals.argmin(dim=1)
    best_bucket = (chosen == smallest_valid_idx) & is_valid_choice
    best_bucket_rate = best_bucket.float().mean().item()
    return {
        "train/correct_rate": float(correct_rate),
        "train/best_bucket_rate": float(best_bucket_rate),
    }

def run_fold_with_gating(fold_id: int, train_ds, val_ds, cfg: Config, extractor: Dinov3PatchExtractor,
                        device: torch.device, out_dir: Path) -> Dict[str, Any]:
    print(f"\n[Gating Mode] Training selector first, then gate using {cfg.gating_method} method")
    
    # Stage 1: Train selector
    print(f"\n--- Stage 1: Training Selector (fold {fold_id}) ---")
    selector_path = out_dir / f"fold_{fold_id:02d}_selector.pt"
    
    d_model = extractor.embed_dim
    selector = CrossAttnMultiQueryClassifier(
        d_model=d_model, num_heads=cfg.num_heads, depth=cfg.depth,
        num_queries=cfg.num_queries, mlp_ratio=cfg.mlp_ratio,
        attn_dropout=cfg.attn_dropout, dropout=cfg.dropout,
        num_classes=len(cfg.buckets), pool=cfg.pool
    ).to(device)
    
    train_loader = data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                  num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_keep_paths)
    val_loader = data.DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                                num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_keep_paths)
    
    if cfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(selector.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(selector.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.amp)
    cache = DinoTokenCache(extractor, cfg)
    
    best_metric = -float("inf")
    best_epoch = -1
    no_improve = 0
    
    for epoch in range(1, cfg.epochs + 1):
        selector.train()
        for paths, y, m, _, _ in tqdm(train_loader, desc=f"Selector epoch {epoch}", leave=False):
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                kv, key_mask, _ = cache.batch_from_paths(paths, device)
                logits = selector(kv, key_mask)
                y = y.to(device); m = m.to(device)
                loss = bce_masked_with_logits(logits, y, m)
            
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        
        selector.eval()
        all_logits, all_targets, all_masks, all_oracle = [], [], [], []
        with torch.no_grad():
            for paths, y, m, o_idx, _ in val_loader:
                kv, key_mask, _ = cache.batch_from_paths(paths, device)
                logits = selector(kv, key_mask)
                all_logits.append(logits)
                all_targets.append(y.to(device))
                all_masks.append(m.to(device))
                all_oracle += [int(x) for x in o_idx]
        
        logits_cat = torch.cat(all_logits, 0)
        targets_cat = torch.cat(all_targets, 0)
        masks_cat = torch.cat(all_masks, 0)
        oracle_idx = torch.tensor(all_oracle, dtype=torch.long)
        
        metrics = evaluate(logits_cat, targets_cat, masks_cat, oracle_idx, None, buckets=cfg.buckets)
        metric_val = metrics.get(cfg.monitor, 0.0)
        
        if metric_val > best_metric:
            best_metric = metric_val
            best_epoch = epoch
            torch.save(selector.state_dict(), selector_path)
            no_improve = 0
        else:
            no_improve += 1
        
        print(f"  Selector epoch {epoch}: {cfg.monitor}={metric_val:.4f} (best: {best_metric:.4f})")
        
        if no_improve >= cfg.early_stop_patience:
            print(f"  Early stopping selector at epoch {epoch}")
            break
    
    selector.load_state_dict(torch.load(selector_path))
    selector_metrics = metrics
    
    # Stage 2: Train gate
    print(f"\n--- Stage 2: Training Gate (fold {fold_id}) ---")
        
    # Create gate based on method
    if cfg.gating_method == "disagreement":
        gate = DisagreementGate(num_queries=cfg.num_queries)
    elif cfg.gating_method == "cls":
        gate = CLSGate(d_model=d_model)
    elif cfg.gating_method == "voting":
        gate = VotingGate(d_model=d_model, num_queries=cfg.num_queries)
    elif cfg.gating_method == "queries":
        gate = QueryGate(d_model=d_model, num_heads=cfg.num_heads, depth=cfg.depth, num_gate_queries=cfg.gate_num_queries)
    gate = gate.to(device)
    
    # Freeze selector
    for param in selector.parameters():
        param.requires_grad = False
    selector.eval()
    
    gate_optimizer = torch.optim.AdamW(gate.parameters(), lr=cfg.gate_lr, weight_decay=cfg.gate_weight_decay)
    
    best_gate_acc = 0.0
    best_gate_epoch = -1
    no_improve = 0
    gate_path = out_dir / f"fold_{fold_id:02d}_gate.pt"
    
    for epoch in range(1, cfg.gate_epochs + 1):
        gate.train()
        gate_correct = 0
        gate_total = 0
        
        for paths, y, m, _, _ in tqdm(train_loader, desc=f"Gate epoch {epoch}", leave=False):
            kv, key_mask, cls = cache.batch_from_paths(paths, device, return_cls=(cfg.gating_method == "cls"))

            orig_idx = cache.orig_bucket_idx_for_paths(paths, cfg.buckets).to(device)
            
            # Get selector prediction
            with torch.no_grad():
                logits, extras = selector(kv, key_mask, return_extras=True)
                selector_pred = logits.argmax(dim=1)
            
            # Compute ground truth: should we intervene?
            y = y.to(device)
            valid = (y > 0)
            
            # Baseline is correct if the baseline bucket is valid
            baseline_correct = valid.gather(1, orig_idx.unsqueeze(1)).squeeze(1)
            
            # Selector is correct if chosen bucket is valid
            selector_correct = valid.gather(1, selector_pred.unsqueeze(1)).squeeze(1)
            
            # We should intervene when selector helps (correct when baseline isn't)
            should_intervene = selector_correct & ~baseline_correct
            
            # Get gate prediction
            if cfg.gating_method == "disagreement":
                gate_pred = gate(extras["query_logits"])
            elif cfg.gating_method == "cls":
                gate_pred = gate(cls)
            elif cfg.gating_method == "voting":
                gate_pred = gate(extras["query_features"])
            elif cfg.gating_method == "queries":
                gate_pred = gate(kv, key_mask)
            
            gate_loss = F.binary_cross_entropy(gate_pred, should_intervene.float())
            
            gate_optimizer.zero_grad()
            gate_loss.backward()
            gate_optimizer.step()
            
            # Track accuracy
            gate_decision = (gate_pred > 0.5)
            gate_correct += (gate_decision == should_intervene).sum().item()
            gate_total += len(paths)
        
        # Validation
        gate.eval()
        val_gate_correct = 0
        val_gate_total = 0
        
        with torch.no_grad():
            for paths, y, m, _, _ in val_loader:
                kv, key_mask, cls = cache.batch_from_paths(paths, device, return_cls=(cfg.gating_method == "cls"))

                orig_idx = cache.orig_bucket_idx_for_paths(paths, cfg.buckets).to(device)
                
                logits, extras = selector(kv, key_mask, return_extras=True)
                selector_pred = logits.argmax(dim=1)
                
                y = y.to(device)
                valid = (y > 0)
                baseline_correct = valid.gather(1, orig_idx.unsqueeze(1)).squeeze(1)
                selector_correct = valid.gather(1, selector_pred.unsqueeze(1)).squeeze(1)
                should_intervene = selector_correct & ~baseline_correct
                
                if cfg.gating_method == "disagreement":
                    gate_pred = gate(extras["query_logits"])
                elif cfg.gating_method == "cls":
                    gate_pred = gate(cls)
                elif cfg.gating_method == "voting":
                    gate_pred = gate(extras["query_features"])
                elif cfg.gating_method == "queries":
                    gate_pred = gate(kv, key_mask)
                
                gate_decision = (gate_pred > 0.5)
                val_gate_correct += (gate_decision == should_intervene).sum().item()
                val_gate_total += len(paths)
        
        val_gate_acc = val_gate_correct / max(1, val_gate_total)
        print(f"  Gate epoch {epoch}: train_acc={gate_correct/max(1, gate_total):.4f}, val_acc={val_gate_acc:.4f}")
        
        # ---- Early stopping on validation accuracy ----
        if val_gate_acc > best_gate_acc:
            best_gate_acc = val_gate_acc
            best_gate_epoch = epoch
            torch.save(gate.state_dict(), gate_path)
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= cfg.gate_early_stop_patience:
            print(f"  [early-stop:gate] No improvement in {cfg.gate_early_stop_patience} epochs; "
                  f"stopping at epoch {epoch}. Best val_acc={best_gate_acc:.4f} "
                  f"(epoch {best_gate_epoch}).")
            break
    
    # Stage 3: Evaluate complete system
    print(f"\n--- Stage 3: Evaluating Complete System (fold {fold_id}) ---")
    
    gate.load_state_dict(torch.load(gate_path))
    gated_model = GatedSelector(selector, gate, cfg.gating_method)
    gated_model.eval()
    
    # Evaluate without gate (selector only)
    all_logits = []
    all_targets = []
    all_masks = []
    all_oracle = []
    
    with torch.no_grad():
        for paths, y, m, o_idx, _ in val_loader:
            kv, key_mask, _ = cache.batch_from_paths(paths, device)
            logits = selector(kv, key_mask)
            all_logits.append(logits)
            all_targets.append(y.to(device))
            all_masks.append(m.to(device))
            all_oracle += [int(x) for x in o_idx]
    
    logits_cat = torch.cat(all_logits, 0)
    targets_cat = torch.cat(all_targets, 0)
    masks_cat = torch.cat(all_masks, 0)
    oracle_idx = torch.tensor(all_oracle, dtype=torch.long)
    
    no_gate_metrics = evaluate(logits_cat, targets_cat, masks_cat, oracle_idx, None, buckets=cfg.buckets)
    
    # Eval with gate
    all_probs = []
    all_selector_correct = []
    all_baseline_correct = []
    all_selector_pred = []
    all_orig_idx = []
    
    with torch.no_grad():
        for paths, y, m, _, _ in val_loader:
            kv, key_mask, cls = cache.batch_from_paths(paths, device, return_cls=(cfg.gating_method == "cls"))
            logits, gate_probs = gated_model(kv, key_mask, cls, return_gate_prob=True)  # gate_probs in [0,1]

            selector_pred = logits.argmax(dim=1)  # (B,)
            orig_idx = cache.orig_bucket_idx_for_paths(paths, cfg.buckets).to(device)   # (B,)

            yy = y.to(device)
            valid = (yy > 0)  # (B, num_buckets)
            selector_correct = valid.gather(1, selector_pred.unsqueeze(1)).squeeze(1)   # (B,)
            baseline_correct = valid.gather(1, orig_idx.unsqueeze(1)).squeeze(1)        # (B,)

            all_probs.append(gate_probs.detach())
            all_selector_correct.append(selector_correct.detach())
            all_baseline_correct.append(baseline_correct.detach())
            all_selector_pred.append(selector_pred.detach())
            all_orig_idx.append(orig_idx.detach())

    probs = torch.cat(all_probs, 0)                       # (N,)
    selector_correct = torch.cat(all_selector_correct, 0) # (N,)
    baseline_correct = torch.cat(all_baseline_correct, 0) # (N,)
    selector_pred_all = torch.cat(all_selector_pred, 0)   # (N,)
    orig_idx_all = torch.cat(all_orig_idx, 0)             # (N,)

    # Pick threshold tau on validation set
    tau, best_acc, best_rate = _choose_gate_threshold(
        probs, selector_correct, baseline_correct,
    )
    print(f"[Gate] Chosen threshold tau={tau:.4f} (val gated-correct={best_acc:.4f}, intervention rate={best_rate:.4f})")

    # Save for downstream inference convenience next to the gate weights
    try:
        meta_path = os.path.splitext(gate_path)[0] + ".meta.json"
        with open(meta_path, "w") as f:
            json.dump({"gate_threshold": float(tau),
                       "gate_intervention_rate": float(best_rate)}, f, indent=2)
        print(f"[Gate] Wrote threshold metadata to {meta_path}")
    except Exception as e:
        print(f"[Gate] Warning: failed to write threshold metadata: {e}")
    
    # Compute final predictions with learned threshold
    use_selector_all = (probs > tau)
    final_preds = torch.where(use_selector_all, selector_pred_all, orig_idx_all)
    baseline_correct = baseline_correct  # already computed above
    
    # Compute gated metrics
    valid = (targets_cat > 0)
    is_valid_choice = valid.gather(1, final_preds.unsqueeze(1)).squeeze(1)
    gated_correct_rate = is_valid_choice.float().mean().item()
    realized_intervention_rate = use_selector_all.float().mean().item()

    # Baseline performance
    baseline_rate = baseline_correct.float().mean().item()
    
    results = {
        "fold": fold_id,
        "baseline_correct_rate": baseline_rate,
        "selector_only_correct_rate": no_gate_metrics["val_correct_rate"],
        "gate_accuracy": best_gate_acc,
        "gated_correct_rate": gated_correct_rate,
        "gate_threshold": float(tau),
        "gate_intervention_rate": float(realized_intervention_rate),
        "improvement_over_baseline": gated_correct_rate - baseline_rate,
        "gate_path": str(gate_path),
        "selector_path": str(selector_path),
    }
    
    print(f"\n  Results for fold {fold_id}:")
    print(f"    Baseline: {baseline_rate:.4f}")
    print(f"    Selector only: {no_gate_metrics['val_correct_rate']:.4f}")
    print(f"    Gate accuracy: {best_gate_acc:.4f}")
    print(f"    Gated system: {gated_correct_rate:.4f}")
    print(f"    Improvement: {gated_correct_rate - baseline_rate:.4f}")
    
    # Save complete model
    final_path = out_dir / f"fold_{fold_id:02d}_complete.pt"
    torch.save({
        "selector_state": selector.state_dict(),
        "gate_state": gate.state_dict(),
        "config": cfg,
        "results": results
    }, final_path)
    results["best_path"] = str(final_path)
    
    return results

def run_fold(fold_id: int, train_ds, val_ds, cfg: Config, extractor: Dinov3PatchExtractor,
             device: torch.device, out_dir: Path) -> Dict[str, Any]:
    if cfg.gating:
        return run_fold_with_gating(fold_id, train_ds, val_ds, cfg, extractor, device, out_dir)
    
    # Original training code (no gating)
    train_loader = data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                  num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_keep_paths)
    val_loader = data.DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                                num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_keep_paths)
    
    d_model = extractor.embed_dim
    model = CrossAttnMultiQueryClassifier(
        d_model=d_model, num_heads=cfg.num_heads, depth=cfg.depth,
        num_queries=cfg.num_queries, mlp_ratio=cfg.mlp_ratio,
        attn_dropout=cfg.attn_dropout, dropout=cfg.dropout,
        num_classes=len(cfg.buckets), pool=cfg.pool
    ).to(device)
    
    if cfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.amp)
    cache = DinoTokenCache(extractor, cfg)
    
    best_metric = -float("inf")
    best_epoch = -1
    no_improve = 0
    best_path = out_dir / f"fold_{fold_id:02d}_{cfg.save_name}"
    
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_bar = tqdm(total=len(train_loader), desc=f"fold {fold_id} | epoch {epoch} [train]", leave=False)
        for it, (paths, y, m, _, _) in enumerate(train_loader, 1):
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                kv, key_mask, _ = cache.batch_from_paths(paths, device)
                logits = model(kv, key_mask)
                y = y.to(device); m = m.to(device)
                loss = bce_masked_with_logits(logits, y, m)
            
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            tm = _train_metrics_from_logits(logits.detach(), y, m, buckets=cfg.buckets)
            if it % max(1, cfg.print_every) == 0:
                print(f"  epoch {epoch:03d} it {it:04d}: loss {loss.item():.4f} "
                      f"train_correct={tm['train/correct_rate']:.4f} "
                      f"train_best={tm['train/best_bucket_rate']:.4f}")
            train_bar.set_postfix({"loss": float(loss.detach().cpu())})
            train_bar.update(1)
        train_bar.close()
        
        model.eval()
        all_logits, all_targets, all_masks, all_oracle, all_canonical = [], [], [], [], []
        with torch.no_grad():
            val_bar = tqdm(total=len(val_loader), desc=f"fold {fold_id} | epoch {epoch} [val]", leave=False)
            for (paths, y, m, o_idx, c_idx) in val_loader:
                kv, key_mask, _ = cache.batch_from_paths(paths, device)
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
        
        metrics = evaluate(logits_cat, targets_cat, masks_cat, oracle_idx, canonical_idx, buckets=cfg.buckets)
        metric_val = float(metrics.get(cfg.monitor, 0.0))
        improved = metric_val > best_metric
        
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
    
    model.load_state_dict(torch.load(best_path)["state_dict"])
    return {"fold": fold_id, "best_epoch": best_epoch, "best_path": str(best_path), **metrics}

def parse_args() -> Config:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pairs-file", type=str)
    g.add_argument("--jsonl", type=str)
    p.add_argument("--images", type=str)
    p.add_argument("--pool", type=str, default="logsumexp", choices=["logsumexp", "mean", "max"])
    p.add_argument("--buckets", type=str, default="1,2,4,6,8")
    
    p.add_argument("--dinov3-id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--freeze-backbone", action="store_true", default=True)
    p.add_argument("--num-queries", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--attn-dropout", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)
    
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--amp", action="store_true", default=True)
    
    p.add_argument("--k-folds", type=int, default=5)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--no-shuffle-folds", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--monitor", type=str, default="val_correct_rate",
                   choices=["val_correct_rate", "val_best_bucket_rate", "val_suboptimal_valid_rate", "val_latency_over_min_correct"])
    p.add_argument("--early-stop-patience", type=int, default=5)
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
    p.add_argument("--print-every", type=int, default=100)
    
    p.add_argument('--wandb', dest='use_wandb', action='store_true', default=True)
    p.add_argument('--wandb-project', type=str, default=None)
    p.add_argument('--wandb-run-name', type=str, default=None)
    p.add_argument('--wandb-group', type=str, default=None)
    p.add_argument('--wandb-tags', type=str, default=None)
    p.add_argument('--wandb-mode', type=str, default=None, choices=['online','offline','disabled'])
    
    # Gating arguments
    p.add_argument("--gating", action="store_true", help="Enable gating mechanism")
    p.add_argument("--gating-method", type=str, default="disagreement",
                   choices=["disagreement", "cls", "voting", "queries"],
                   help="Gating method to use")
    p.add_argument("--gate-epochs", type=int, default=20, help="Number of epochs to train gate")
    p.add_argument("--gate-lr", type=float, default=1e-4, help="Learning rate for gate")
    p.add_argument("--gate-weight-decay", type=float, default=1e-2, help="AdamW weight decay for gate")
    p.add_argument("--gate-early-stop-patience", type=int, default=4,
                   help="Early stopping patience (epochs without val_acc improvement) for gate training")
    p.add_argument("--gate-num-queries", type=int, default=8, help="Number of queries for 'queries' gating method")
    
    def _parse_buckets(s: str) -> List[int]:
        vals = []
        for tok in s.split(","):
            tok = tok.strip()
            if not tok:
                continue
            vals.append(int(tok))
        if not vals:
            raise ValueError("Empty --buckets list.")
        seen = set(); out=[]
        for v in vals:
            if v not in seen:
                seen.add(v); out.append(v)
        return out
    
    args = p.parse_args()
    
    buckets = _parse_buckets(args.buckets)
    
    config_dict = {
        'pairs_file': args.pairs_file, 'jsonl': args.jsonl, 'images': args.images, 'buckets': buckets,
        'dinov3_id': args.dinov3_id, 'freeze_backbone': args.freeze_backbone,
        'num_queries': args.num_queries, 'num_heads': args.num_heads, 'depth': args.depth, 'mlp_ratio': args.mlp_ratio,
        'attn_dropout': args.attn_dropout, 'dropout': args.dropout,
        'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr, 'weight_decay': args.weight_decay,
        'optimizer': args.optimizer, 'momentum': args.momentum, 'num_workers': args.num_workers, 'amp': args.amp,
        'k_folds': args.k_folds, 'no_shuffle_folds': args.no_shuffle_folds, 'seed': args.seed, 'val_ratio': args.val_ratio,
        'monitor': args.monitor, 'early_stop_patience': args.early_stop_patience,
        'latency_tiebreak_strength': args.latency_tiebreak_strength,
        'precompute_cache': args.precompute_cache, 'cache_dir': args.cache_dir, 'cache_fp16': args.cache_fp16,
        'cache_rebuild': args.cache_rebuild, 'cache_strict_mtime': args.cache_strict_mtime, 'cache_on_miss': args.cache_on_miss,
        'device': args.device, 'pool': args.pool, 'out_dir': args.out_dir, 'save_name': args.save_name, 'print_every': args.print_every,
        'use_wandb': args.use_wandb, 'wandb_project': args.wandb_project, 'wandb_run_name': args.wandb_run_name,
        'wandb_group': args.wandb_group, 'wandb_tags': args.wandb_tags, 'wandb_mode': args.wandb_mode,
        'gating': args.gating, 'gating_method': args.gating_method,
        'gate_epochs': args.gate_epochs, 'gate_lr': args.gate_lr,
        'gate_weight_decay': args.gate_weight_decay, 'gate_num_queries': args.gate_num_queries,
        'gate_early_stop_patience': args.gate_early_stop_patience
    }
    
    return Config(**config_dict)

def main(cfg: Config):
    started_wandb = False
    if cfg.use_wandb and wandb is not None:
        tags = [t.strip() for t in (cfg.wandb_tags or '').split(',') if t and t.strip()]
        if hasattr(wandb, 'run') and wandb.run is None and cfg.wandb_project:
            wandb.init(project=cfg.wandb_project, name=cfg.wandb_run_name,
                      group=cfg.wandb_group, mode=(cfg.wandb_mode or 'online'),
                      tags=tags, config=asdict(cfg))
            started_wandb = True
        elif hasattr(wandb, 'run') and wandb.run is not None:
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
    
    base = MultiLabelJsonlDataset(pairs, buckets=cfg.buckets, latency_tiebreak_strength=cfg.latency_tiebreak_strength)
    
    idxs = np.arange(len(base))
    if not cfg.no_shuffle_folds:
        rng = np.random.default_rng(cfg.seed); rng.shuffle(idxs)
    
    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    
    extractor = Dinov3PatchExtractor(cfg.dinov3_id, device=cfg.device, freeze=cfg.freeze_backbone)
    if cfg.precompute_cache:
        cache = DinoTokenCache(extractor, cfg)
        print("[precompute] Building/validating feature cache...")
        for i in tqdm(range(len(base)), desc="precompute", leave=False):
            pth, *_ = base[i]
            cache.get_or_build(pth)
    
    per_fold: List[Dict[str, Any]] = []
    if cfg.k_folds <= 1:
        split = int(len(idxs) * (1.0 - cfg.val_ratio))
        train_idx, val_idx = idxs[:split], idxs[split:]
        train_ds = data.Subset(base, train_idx)
        val_ds = data.Subset(base, val_idx)
        res = run_fold(0, train_ds, val_ds, cfg, extractor, device, out_dir)
        per_fold.append(res)
    else:
        folds = np.array_split(idxs, cfg.k_folds)
        for k in range(cfg.k_folds):
            val_idx = folds[k]
            train_idx = np.concatenate([folds[i] for i in range(cfg.k_folds) if i != k])
            train_ds = data.Subset(base, train_idx)
            val_ds = data.Subset(base, val_idx)
            res = run_fold(k, train_ds, val_ds, cfg, extractor, device, out_dir)
            per_fold.append(res)
    
    # Summarize
    if cfg.gating:
        keys = ["baseline_correct_rate", "selector_only_correct_rate", "gate_accuracy",
                "gated_correct_rate", "improvement_over_baseline"]
    else:
        keys = ["val_correct_rate", "val_best_bucket_rate", "val_suboptimal_valid_rate",
                "val_invalid_rate", "val_latency_over_min_correct", "val_acc_vs_oracle", "val_top1_canonical"]
    
    summary = {"k_folds": cfg.k_folds, "folds": per_fold}
    for k in keys:
        vals = [r[k] for r in per_fold if k in r]
        if vals:
            summary[f"final_mean_{k}"] = float(np.mean(vals))
            summary[f"final_std_{k}"] = float(np.std(vals))
    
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
    
    if started_wandb and wandb is not None:
        try:
            wandb.finish()
        except Exception:
            pass

if __name__ == "__main__":
    main(parse_args())
