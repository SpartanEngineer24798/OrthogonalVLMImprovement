from __future__ import annotations

import argparse, json, os, hashlib, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from tqdm.auto import tqdm

from transformers import AutoProcessor, Qwen2_5_VLModel
from qwen_vl_utils import process_vision_info


@dataclass
class Config:
    # --- data ---
    pairs_file: Optional[str]              # file with alternating lines: <jsonl>, <images_root>
    jsonl: Optional[str]                   # or pass a single (jsonl, images_root)
    images: Optional[str]
    text_field: str = "full_label"         # use only the FULL label string

    # class space (dimension buckets)
    buckets: List[int] = None              # filled in parse_args

    # --- Qwen front-end ---
    qwen_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    # always frozen

    # shared representation
    d_model: Optional[int] = None          # None => use Qwen hidden size directly; else compress to this
    dropout: float = 0.1

    # attention head
    num_queries: int = 64                  # default Q (adjustable)
    num_heads: int = 8                     # MHA heads in the small attention head
    mlp_hidden: int = 0                    # 0 => auto (max(128, d_model or hidden))
    attn_layers: int = 1                   # number of cross-attn blocks in the head (keep small)

    # --- optimization ---
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.0
    optimizer: str = "adamw"               # adamw | sgd
    momentum: float = 0.9
    num_workers: int = 8
    amp: bool = True

    # split
    seed: int = 1337
    val_ratio: float = 0.1

    # caching (pre-transformer embeddings)
    cache_dir: Optional[str] = None
    cache_fp16: bool = True
    cache_rebuild: bool = False
    cache_strict_mtime: bool = True        # include file mtime in cache key
    cache_text: bool = True                # (kept for parity; has no effect here)

    # misc
    device: str = "cuda"
    out_dir: str = "runs_mm"
    save_name: str = "best.pt"
    print_every: int = 100

    # early stopping
    early_stop_patience: int = 5
    early_stop_min_delta: float = 0.0

    save_summary: bool = True
    # loss fixed to "sce" (set cross-entropy) for multi-hot; no BCE option

    wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: Optional[List[str]] = None



class JsonlImageTextDataset(data.Dataset):
    def __init__(self,
                 pairs: List[Tuple[str, str]],
                 buckets: List[int],
                 text_field: str):
        super().__init__()
        self.samples: List[Tuple[str, str, np.ndarray, np.ndarray, Optional[int], Optional[int]]] = []
        self.buckets = [int(b) for b in buckets]
        self.bucket_to_idx = {b: i for i, b in enumerate(self.buckets)}
        self.num_classes = len(self.buckets)
        self._warned_missing = set()

        def _resolve_path(root: Path, rel: str) -> Optional[str]:
            exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
            p_rel = Path(rel)
            candidates = []

            if p_rel.is_absolute():
                candidates.append(p_rel)

            candidates.append(root / p_rel)
            candidates.append(root / "images" / p_rel)

            if p_rel.suffix == "":
                base1 = root / p_rel
                base2 = root / "images" / p_rel
                for ext in exts:
                    candidates.append(base1.with_suffix(ext))
                    candidates.append(base2.with_suffix(ext))
                parent1 = base1.parent
                parent2 = base2.parent
                stem = p_rel.name
                for ext in exts:
                    if parent1.is_dir():
                        candidates.append(parent1 / f"{stem}{ext}")
                    if parent2.is_dir():
                        candidates.append(parent2 / f"{stem}{ext}")

            for c in candidates:
                try:
                    if c.is_file():
                        return str(c)
                except Exception:
                    pass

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
                    if not s:
                        continue
                    obj = json.loads(s)

                    if obj.get("is_hard", False):
                        continue

                    rel = obj.get("img_path")
                    if not rel:
                        continue
                    img_path = _resolve_path(root, rel)
                    if img_path is None:
                        continue

                    text = obj.get(text_field, None)
                    if not isinstance(text, str) or not text.strip():
                        continue

                    correct = obj.get("correct_dim_buckets")
                    optimal = obj.get("optimal_dim_bucket")
                    if correct is None and optimal is not None:
                        correct = [optimal]
                    if not correct:
                        continue

                    y = np.zeros(self.num_classes, dtype=np.float32)
                    valid = set()
                    for c in correct:
                        try:
                            b = int(c)
                        except Exception:
                            continue
                        if b in self.bucket_to_idx:
                            y[self.bucket_to_idx[b]] = 1.0
                            valid.add(b)
                    if not valid:
                        continue

                    m = np.ones_like(y, dtype=np.float32)
                    oracle_idx = int(np.argmax(y))
                    canonical_idx = None
                    if optimal is not None and int(optimal) in self.bucket_to_idx:
                        canonical_idx = self.bucket_to_idx[int(optimal)]

                    self.samples.append((img_path, text, y, m, oracle_idx, canonical_idx))
                    kept += 1

        print(f"[dataset] loaded {kept} usable samples from {len(pairs)} pair(s)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, text, y, m, oracle_idx, canonical_idx = self.samples[idx]
        return img_path, text, torch.tensor(y), torch.tensor(m), oracle_idx, canonical_idx


def collate_keep_raw(batch):
    img_paths, texts, ys, ms, o_idx, c_idx = zip(*batch)
    ys = torch.stack(list(ys), 0).float()
    ms = torch.stack(list(ms), 0).float()
    o_idx = torch.tensor([int(x) for x in o_idx], dtype=torch.long)
    c_idx_t = [(-1 if x is None else int(x)) for x in c_idx]
    return list(img_paths), list(texts), ys, ms, o_idx, c_idx_t


def _safe_stat_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except Exception:
        return 0.0

def _file_uri(p: str) -> str:
    return "file://" + str(Path(p).resolve())


class QwenFrontEnd:
    def __init__(self, model_id: str, device: str = "cuda"):
        self.device = torch.device(device)
        # Processor (handles dynamic resolution & templates)
        self.proc = AutoProcessor.from_pretrained(model_id)
        # Bare model (no LM head) — we only need embeddings (hidden_states[0])
        # Keep dtype "auto"; set eval and freeze
        self.model = Qwen2_5_VLModel.from_pretrained(model_id, torch_dtype="auto").to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Detect hidden size
        try:
            hs = int(getattr(self.model.config, "hidden_size"))
        except Exception:
            # Fallback by a dummy forward with a tiny text-only prompt
            dummy_msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
            text = self.proc.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=False)
            inputs = self.proc(text=[text], padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**inputs, output_hidden_states=True, return_dict=True)
            hs = int(out.hidden_states[0].shape[-1])
        self.hidden_size = hs

    @torch.no_grad()
    def embed_one(self, image_path: str, text: str) -> Dict[str, torch.Tensor]:
        msg = [{
            "role": "user",
            "content": [
                {"type": "image", "image": _file_uri(image_path)},
                {"type": "text", "text": text},
            ],
        }]
        prompt = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        img_inp, vid_inp = process_vision_info(msg)
        enc = self.proc(
            text=[prompt],
            images=img_inp,
            videos=vid_inp,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        out = self.model(**enc, output_hidden_states=True, return_dict=True)
        emb0 = out.hidden_states[0][0]                 # [L, H]
        mask = enc["attention_mask"][0].to(torch.bool) # [L]
        return {"tokens": emb0.detach().cpu(), "mask": mask.detach().cpu()}

    @torch.no_grad()
    def batch_embed(self, image_paths: List[str], texts: List[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        msgs = [{
            "role": "user",
            "content": [
                {"type": "image", "image": _file_uri(ip)},
                {"type": "text", "text": t},
            ],
        } for ip, t in zip(image_paths, texts)]

        prompts = [
            self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in msgs
        ]
        img_inp, vid_inp = process_vision_info(msgs)
        enc = self.proc(
            text=prompts,
            images=img_inp,
            videos=vid_inp,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        out = self.model(**enc, output_hidden_states=True, return_dict=True)
        emb0 = out.hidden_states[0]                   # [B, L, H]
        mask = enc["attention_mask"].to(torch.bool)   # [B, L]
        return emb0.to(device), mask.to(device)

class QwenTokenCache:
    def __init__(self, frontend: QwenFrontEnd, cfg: Config):
        self.fe = frontend
        base = cfg.cache_dir or str(Path(cfg.out_dir) / "qwen_cache")
        self.dir = Path(base); self.dir.mkdir(parents=True, exist_ok=True)
        self.fp16 = bool(cfg.cache_fp16)
        self.rebuild = bool(cfg.cache_rebuild)
        self.strict_mtime = bool(cfg.cache_strict_mtime)

        self.model_id = getattr(self.fe.model.config, "_name_or_path", "qwen2.5-vl")

    def _key_path(self, image_path: str, text: str) -> Path:
        m = hashlib.sha1()
        parts = [self.model_id]
        if self.strict_mtime:
            parts.append(str(_safe_stat_mtime(image_path)))
        m.update(("||".join(parts)).encode("utf-8"))
        m.update(b"||")
        m.update(os.path.abspath(image_path).encode("utf-8"))
        m.update(b"||")
        m.update(text.encode("utf-8"))
        return self.dir / (m.hexdigest() + ".pt")

    def get_or_build(self, image_path: str, text: str) -> Dict[str, Any]:
        dst = self._key_path(image_path, text)
        if (not self.rebuild) and dst.exists():
            return torch.load(dst, map_location="cpu")
        out = self.fe.embed_one(image_path, text)
        toks = out["tokens"].to(torch.float16 if self.fp16 else torch.float32).contiguous()
        mask = out["mask"]
        save_obj = {"tokens": toks, "mask": mask}
        torch.save(save_obj, dst)
        return save_obj

    def batch(self, image_paths: List[str], texts: List[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        items = [self.get_or_build(p, t) for p, t in zip(image_paths, texts)]
        # Ensure all per-item tensors are on the target device and desired dtype.
        seqs = [it["tokens"].to(device=device, dtype=torch.float32, non_blocking=True) for it in items]  # list of [Li, H]
        masks = [it["mask"].to(device=device, dtype=torch.bool, non_blocking=True) for it in items]      # list of [Li]

        H = int(seqs[0].shape[-1])
        Lmax = max(s.shape[0] for s in seqs)
        B = len(seqs)
        # Allocate the batched tensors directly on the GPU.
        toks = torch.zeros(B, Lmax, H, dtype=torch.float32, device=device)
        msk  = torch.zeros(B, Lmax, dtype=torch.bool, device=device)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            L = s.shape[0]
            toks[i, :L, :] = s
            msk[i, :L] = m[:L]
        return toks, msk

class QueryAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, q: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        qn = self.ln_q(q)
        xn = self.ln_kv(x)
        x_key_padding = ~mask  # MultiheadAttention expects True = pad
        attn_out, _ = self.attn(qn, xn, xn, key_padding_mask=x_key_padding, need_weights=False)
        y = q + attn_out
        y = y + self.ffn(self.ln_out(y))
        return y


class QwenQueryHeadClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, *,
                 d_model: Optional[int], num_queries: int, num_heads: int,
                 dropout: float, mlp_hidden: int, attn_layers: int):
        super().__init__()
        self.use_proj = d_model is not None
        D = d_model if d_model is not None else input_dim
        self.project = nn.Identity() if not self.use_proj else nn.Linear(input_dim, D)

        # learnable queries
        self.queries = nn.Parameter(torch.randn(num_queries, D) * 0.02)

        # stack of cross-attn blocks
        self.blocks = nn.ModuleList([QueryAttentionBlock(D, num_heads, dropout) for _ in range(max(1, attn_layers))])

        hid = (max(128, D) if mlp_hidden <= 0 else mlp_hidden)
        self.head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, num_classes),
        )

    def forward(self, tokens: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        # tokens: [B, L, H_in]; tok_mask: [B, L] (True=valid)
        z = self.project(tokens)  # [B, L, D]
        B = z.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # [B, Q, D]
        for blk in self.blocks:
            q = blk(q, z, tok_mask)
        per_query_logits = self.head(q)        # [B, Q, num_classes]

        logits = per_query_logits.mean(dim=1)  # [B, num_classes]

        return logits

def set_cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # identical to your original SCE implementation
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
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(idxs)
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

    qfe = QwenFrontEnd(cfg.qwen_id, device=cfg.device)
    input_dim = qfe.hidden_size  # H

    # head
    head = QwenQueryHeadClassifier(
        input_dim=input_dim,
        num_classes=len(cfg.buckets),
        d_model=cfg.d_model,
        num_queries=cfg.num_queries,
        num_heads=cfg.num_heads,
        dropout=cfg.dropout,
        mlp_hidden=cfg.mlp_hidden,
        attn_layers=cfg.attn_layers
    ).to(device)

    cache = QwenTokenCache(qfe, cfg)

    wb = None
    if cfg.wandb:
        try:
            import wandb as _wandb
            wb = _wandb
            wb.init(
                project=cfg.wandb_project or "mm_default",
                name=cfg.wandb_run_name,
                config=asdict(cfg),
                tags=cfg.wandb_tags or None,
                save_code=False,
            )
            wb.watch(head, log="gradients", log_freq=max(100, cfg.print_every))
        except ModuleNotFoundError:
            print("[wandb] WARN: wandb not installed; continuing without logging.")
            wb = None

    params = [p for p in head.parameters() if p.requires_grad]
    if cfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.amp)
    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    best_metric = -float("inf")
    best_epoch = -1
    best_metrics_blob = None
    best_path = out_dir / cfg.save_name

    print(f"[train] epochs={cfg.epochs}  train_batches={len(train_loader)}  val_batches={len(val_loader)}")
    global_step = 0
    no_improve = 0
    for epoch in range(1, cfg.epochs + 1):
        head.train()
        bar = tqdm(total=len(train_loader), desc=f"epoch {epoch} [train]", leave=False)
        for it, (img_paths, texts, y, m, _, _) in enumerate(train_loader, 1):
            # ---- get (pre-transformer) tokens from cache ----
            with torch.no_grad():
                tok, tok_mask = cache.batch(img_paths, texts, device)
                # Alternative (no cache, batched): tok, tok_mask = qfe.batch_embed(img_paths, texts, device)

            with torch.amp.autocast("cuda", enabled=cfg.amp):
                logits = head(tok, tok_mask)
                y = y.to(device); m = m.to(device)
                loss = set_cross_entropy_loss(logits, y, m)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if it % max(1, cfg.print_every) == 0:
                print(f"  epoch {epoch:03d}  it {it:04d}  loss {loss.item():.4f}")
                if wb is not None:
                    wb.log({"train/loss": float(loss.detach().cpu()),
                            "epoch": epoch}, step=it + (epoch-1)*len(train_loader))
            bar.set_postfix({"loss": float(loss.detach().cpu())})
            bar.update(1)
            global_step += 1
        bar.close()

        head.eval()
        all_logits, all_targets, all_masks, all_oracle, all_canonical = [], [], [], [], []
        with torch.no_grad():
            vbar = tqdm(total=len(val_loader), desc=f"epoch {epoch} [val]", leave=False)
            for (img_paths, texts, y, m, o_idx, c_idx) in val_loader:
                tok, tok_mask = cache.batch(img_paths, texts, device)
                logits = head(tok, tok_mask)
                all_logits.append(logits)
                all_targets.append(y.to(device))
                all_masks.append(m.to(device))
                all_oracle += [int(x) for x in o_idx]
                all_canonical += [(-1 if x is None else int(x)) for x in c_idx]
                vbar.update(1)
            vbar.close()

        logits_cat = torch.cat(all_logits, 0)
        targets_cat = torch.cat(all_targets, 0)
        masks_cat = torch.cat(all_masks, 0)
        oracle_idx = torch.tensor(all_oracle, dtype=torch.long)
        canonical_idx = torch.tensor(all_canonical, dtype=torch.long)
        canonical_idx[canonical_idx < 0] = -1

        metrics = evaluate(logits_cat, targets_cat, masks_cat, oracle_idx, canonical_idx, buckets=cfg.buckets)
        metric_val = float(metrics.get("val_correct_rate", 0.0))
        improved = metric_val > (best_metric + cfg.early_stop_min_delta)
        if improved:
            best_metric = metric_val
            best_epoch = epoch
            best_metrics_blob = dict(metrics)
            torch.save({"state_dict": head.state_dict(), "cfg": asdict(cfg), "metrics": best_metrics_blob}, best_path)
            if wb is not None:
                try:
                    art = wb.Artifact("model-best", type="model")
                    art.add_file(str(best_path))
                    wb.log_artifact(art)
                except Exception as e:
                    print(f"[wandb] WARN: failed to log artifact: {e}")
            no_improve = 0

        disp = " ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        print(f"  [epoch {epoch}] {disp}  best_epoch={best_epoch}")
        if wb is not None:
            wb.log({f"val/{k}": v for k, v in metrics.items()} | {
                "val/epoch": epoch,
                "val/best_epoch": best_epoch,
                "val/best_correct_rate": best_metric
            }, step=epoch)

        if (not improved) and cfg.early_stop_patience > 0:
            no_improve += 1
            if no_improve >= cfg.early_stop_patience:
                print(f"[early-stop] No improvement >= {cfg.early_stop_min_delta:.4g} "
                      f"for {no_improve} epoch(s). Stopping at epoch {epoch}.")
                if wb is not None:
                    wb.run.summary["early_stopped_at"] = epoch
                break

    print(f"\n[done] best @ epoch {best_epoch}  val_correct_rate={best_metric:.4f}")
    print(f"Head saved to: {best_path}")

    if cfg.save_summary:
        summary = {
            "best_epoch": best_epoch,
            "best_val_correct_rate": best_metric,
            "best_metrics": best_metrics_blob,
            "last_epoch_finished": epoch,
            "config": asdict(cfg),
        }
        try:
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[summary] Wrote {out_dir / 'summary.json'}")
        except Exception as e:
            print(f"[summary] WARN: failed to write summary.json: {e}")
        if wb is not None:
            try:
                wb.run.summary.update({
                    "best_epoch": best_epoch,
                    "best_val_correct_rate": best_metric,
                })
            except Exception:
                pass

def _parse_buckets(s: str) -> List[int]:
    out, seen = [], set()
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v not in seen:
            seen.add(v); out.append(v)
    if not out:
        raise ValueError("Empty --buckets.")
    return out

def parse_args() -> Config:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pairs-file", type=str)
    g.add_argument("--jsonl", type=str)
    p.add_argument("--images", type=str)

    p.add_argument("--text-field", type=str, default="full_label",
                   help="JSONL key for full label text.")

    p.add_argument("--buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated bucket values, e.g. '1,2,4,6,8'")

    # Qwen front-end
    p.add_argument("--qwen-id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")

    # representation / head
    p.add_argument("--d-model", type=str, default="None",
                   help="None (default) to skip projection; or integer (e.g., 256) to compress.")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num-queries", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--mlp-hidden", type=int, default=0)
    p.add_argument("--attn-layers", type=int, default=1)

    # optimization
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--amp", action="store_true", default=True)

    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--val-ratio", type=float, default=0.1)

    # cache
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--cache-fp16", action="store_true", default=True)
    p.add_argument("--cache-rebuild", action="store_true", default=False)
    p.add_argument("--cache-strict-mtime", action="store_true", default=True)
    p.add_argument("--cache-text", action="store_true", default=True)

    # misc
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="runs_mm")
    p.add_argument("--save-name", type=str, default="best.pt")
    p.add_argument("--print-every", type=int, default=100)

    # early stopping
    p.add_argument("--early-stop-patience", type=int, default=5)
    p.add_argument("--early-stop-min-delta", type=float, default=0.0)
    p.add_argument("--save-summary", action="store_true", default=True)

    # W&B
    p.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--wandb-project", type=str, default=None, help="W&B project name")
    p.add_argument("--wandb-run-name", type=str, default=None, help="W&B run name")
    p.add_argument("--wandb-tags", type=str, default="", help="Comma-separated W&B tags")

    args = p.parse_args()

    tags_list = None
    if args.wandb_tags:
        toks = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
        if toks:
            tags_list = toks

    # parse d_model
    d_model: Optional[int]
    if args.d_model.strip().lower() == "none":
        d_model = None
    else:
        d_model = int(args.d_model)

    return Config(
        pairs_file=args.pairs_file, jsonl=args.jsonl, images=args.images,
        text_field=args.text_field,
        buckets=_parse_buckets(args.buckets),
        qwen_id=args.qwen_id,
        d_model=d_model, dropout=args.dropout,
        num_queries=args.num_queries, num_heads=args.num_heads,
        mlp_hidden=args.mlp_hidden, attn_layers=args.attn_layers,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
        optimizer=args.optimizer, momentum=args.momentum, num_workers=args.num_workers, amp=args.amp,
        seed=args.seed, val_ratio=args.val_ratio,
        cache_dir=args.cache_dir, cache_fp16=args.cache_fp16, cache_rebuild=args.cache_rebuild,
        cache_strict_mtime=args.cache_strict_mtime, cache_text=args.cache_text,
        device=args.device, out_dir=args.out_dir, save_name=args.save_name,
        print_every=args.print_every,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        save_summary=bool(args.save_summary),
        wandb=bool(args.wandb), wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name, wandb_tags=tags_list
    )

def main():
    cfg = parse_args()
    train(cfg)

if __name__ == "__main__":
    main()