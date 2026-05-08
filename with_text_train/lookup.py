# pipeline_lookup.py
from __future__ import annotations

import argparse
import json
import logging
import os
import time
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import transforms as T

logging.basicConfig()
logger = logging.getLogger("pipeline_lookup_mm")
logger.setLevel(logging.INFO)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def convert_bbox_format(bbox: List[float], from_format: str, to_format: str, img_width: int, img_height: int) -> List[float]:
    if from_format == "ratio_xyxy":
        x1, y1, x2, y2 = bbox
        abs_bbox = [x1 * img_width, y1 * img_height, x2 * img_width, y2 * img_height]
    elif from_format == "ratio_xywh":
        x, y, w, h = bbox
        abs_bbox = [x * img_width, y * img_height, (x + w) * img_width, (y + h) * img_height]
    elif from_format == "xywh":
        x, y, w, h = bbox
        abs_bbox = [x, y, x + w, y + h]
    elif from_format == "xyxy":
        abs_bbox = bbox
    else:
        raise ValueError(f"Unknown from_format: {from_format}")

    if to_format == "xyxy":
        return abs_bbox
    elif to_format == "xywh":
        x1, y1, x2, y2 = abs_bbox
        return [x1, y1, x2 - x1, y2 - y1]
    elif to_format == "ratio_xyxy":
        x1, y1, x2, y2 = abs_bbox
        return [x1 / img_width, y1 / img_height, x2 / img_width, y2 / img_height]
    elif to_format == "ratio_xywh":
        x1, y1, x2, y2 = abs_bbox
        return [x1 / img_width, y1 / img_height, (x2 - x1) / img_width, (y2 - y1) / img_height]
    else:
        raise ValueError(f"Unknown to_format: {to_format}")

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

@dataclass
class SampleRow:
    image_id: str
    instruction: str
    image_path: str
    orig_w: int
    orig_h: int

class DinoV3PatchExtractor(nn.Module):
    def __init__(self, model_id: str, device: torch.device, freeze: bool = True):
        super().__init__()
        self.device = device
        from transformers import AutoImageProcessor, AutoModel

        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            out = self.model(pixel_values=dummy, return_dict=True)
        self.embed_dim = int(out.last_hidden_state.shape[-1])

        self.mean = torch.tensor(self.proc.image_mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(self.proc.image_std, dtype=torch.float32).view(3, 1, 1)
        self.to_tensor = T.ToTensor()
        self.patch_size = int(getattr(getattr(self.model, "config", object()), "patch_size", 16))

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

    @torch.no_grad()
    def forward_tokens_one(self, im: Image.Image) -> Dict[str, Any]:
        if im.mode != "RGB":
            im = im.convert("RGB")
        t = self.to_tensor(im)
        t = (t - self.mean) / self.std
        H, W = t.shape[1], t.shape[2]
        Ht, Wt = self._smart_size(H, W, self.patch_size)
        t = T.functional.resize(t, [Ht, Wt], antialias=True).unsqueeze(0).to(self.device)
        out = self.model(pixel_values=t, return_dict=True)
        toks = out.last_hidden_state[0]  # [1+N, D] (CLS first)
        nH, nW = Ht // self.patch_size, Wt // self.patch_size
        return {"tokens": toks, "grid_hw": (nH, nW), "image_hw": (Ht, Wt), "patch_size": self.patch_size}

class HFTextTokenExtractor(nn.Module):
    def __init__(self, model_id: str, device: torch.device, freeze: bool = True):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel
        self.model_id = model_id
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)

        with torch.no_grad():
            enc = self.tok(["hello"], padding=True, truncation=False, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**enc, return_dict=True)
            self.hidden_size = int(out.last_hidden_state.shape[-1])

    @torch.no_grad()
    def tokens_and_mask(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok([text], padding=True, truncation=False, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc, return_dict=True)
        toks = out.last_hidden_state[0]                 # [T, H]
        mask = enc["attention_mask"][0].to(torch.bool)  # [T]
        return toks, mask

def _safe_stat_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except Exception:
        return 0.0

class TokenCache:
    def __init__(
        self,
        base_dir: Path,
        img_ext: Optional[DinoV3PatchExtractor],
        txt_ext: Optional[HFTextTokenExtractor],
        *,
        fp16: bool = True,
        strict_mtime: bool = True,
        rebuild: bool = False,
        device: torch.device,
    ):
        self.img_ext = img_ext
        self.txt_ext = txt_ext
        self.img_dir = base_dir / "image"
        self.txt_dir = base_dir / "text"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.txt_dir.mkdir(parents=True, exist_ok=True)
        self.fp16 = fp16
        self.strict_mtime = strict_mtime
        self.rebuild = rebuild
        self.device = device

    def _img_key(self, img_path: str) -> Path:
        # Keyed by extractor "type+patch" + (optional) file mtime + abs path
        m = hashlib.sha1()
        parts = [
            getattr(getattr(self.img_ext, "model", object()), "__class__", type("X", (), {})).__name__
            if self.img_ext is not None else "None",
            str(getattr(self.img_ext, "patch_size", 16)),
        ]
        if self.strict_mtime:
            parts.append(str(_safe_stat_mtime(img_path)))
        m.update(("||".join(parts) + "||" + img_path).encode("utf-8"))
        return self.img_dir / (m.hexdigest() + ".pt")

    def _txt_key(self, text: str) -> Path:
        m = hashlib.sha1()
        model_id = getattr(self.txt_ext, "model_id", "unknown")
        m.update((model_id + "||" + text).encode("utf-8"))
        return self.txt_dir / (m.hexdigest() + ".pt")

    def image_tokens(self, img_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        dst = self._img_key(img_path)
        if (not self.rebuild) and dst.exists():
            obj = torch.load(dst, map_location="cpu")
            toks = obj["tokens"]  # [1+N, D] saved
        else:
            if self.img_ext is None:
                raise RuntimeError("Image extractor not initialized.")
            with Image.open(img_path) as im:
                out = self.img_ext.forward_tokens_one(im)
            toks = out["tokens"].detach().cpu()
            torch.save({"tokens": toks.to(torch.float16)}, dst)
        ptoks = toks[1:, :].to(torch.float32).unsqueeze(0).to(self.device)
        mask = torch.ones(1, ptoks.shape[1], dtype=torch.bool, device=self.device)
        return ptoks, mask

    def text_tokens(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        dst = self._txt_key(text)
        if (not self.rebuild) and dst.exists():
            obj = torch.load(dst, map_location="cpu")
            toks = obj["tokens"]  # [T,H]
            mask = obj["mask"]    # [T]
        else:
            if self.txt_ext is None:
                raise RuntimeError("Text extractor not initialized.")
            toks, mask = self.txt_ext.tokens_and_mask(text)
            toks = toks.detach().cpu()
            mask = mask.detach().cpu()
            torch.save({"tokens": toks.to(torch.float16), "mask": mask}, dst)
        ttoks = toks.to(torch.float32).unsqueeze(0).to(self.device)
        tmask = mask.to(torch.bool).unsqueeze(0).to(self.device)
        return ttoks, tmask

class FusionConcat(nn.Module):
    def __init__(self, img_in: int, txt_in: int, d_model: int, fusion: str, dropout: float,
                 num_classes: int, mlp_hidden: int = 0):
        super().__init__()
        self.fusion = fusion
        self.img_proj = nn.Linear(img_in, d_model)
        self.txt_proj = nn.Linear(txt_in, d_model)
        self.use_ln = fusion in ("concat_ln", "concat_lemb")
        self.ln = nn.LayerNorm(d_model) if self.use_ln else nn.Identity()
        self.use_lemb = (fusion == "concat_lemb")
        if self.use_lemb:
            self.mod_embed = nn.Parameter(torch.randn(2, d_model) * 0.02)  # [e_img, e_txt]
        hidden = (max(128, d_model) if mlp_hidden <= 0 else mlp_hidden)
        self.head = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        maskf = mask.float()
        denom = maskf.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (x * maskf.unsqueeze(-1)).sum(dim=1) / denom

    def forward(self,
                img_tok: torch.Tensor, img_mask: torch.Tensor,
                txt_tok: torch.Tensor, txt_mask: torch.Tensor) -> torch.Tensor:
        xi = self.img_proj(img_tok)  # [B, Ni, D]
        xt = self.txt_proj(txt_tok)  # [B, T,  D]
        if self.use_lemb:
            ei, et = self.mod_embed[0], self.mod_embed[1]
            xi = xi + ei.view(1, 1, -1)
            xt = xt + et.view(1, 1, -1)
        x = torch.cat([xi, xt], dim=1)
        m = torch.cat([img_mask, txt_mask], dim=1)
        x = self.ln(x)
        pooled = self._masked_mean(x, m)    # [B, D]
        logits = self.head(pooled)          # [B, K]
        return logits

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
            mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)  # [B,1,1,N] True=valid → keep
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
    def __init__(
        self, d_model: int, num_heads: int, depth: int, num_queries: int,
        mlp_ratio: float = 4.0, attn_dropout: float = 0.0, dropout: float = 0.1, num_classes: int = 5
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
        return torch.logsumexp(S, dim=1)  # [B,Q,K] -> [B,K]

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = patch_tokens.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()
        x = patch_tokens
        for blk in self.blocks:
            q = blk(q, x, key_padding_mask)
        q = self.norm(q)
        S = self.readout(q)
        logits = self._pool_logsumexp(S)
        return logits

@torch.no_grad()
def _infer_head_hidden(sd: Dict[str, torch.Tensor]) -> int:
    # Look for the first linear in head: "head.0.weight": [hidden, d_model]
    for k, v in sd.items():
        if k.endswith("head.0.weight") and v.ndim == 2:
            return int(v.shape[0])
    # Fallback (rare): try to infer from bias
    for k, v in sd.items():
        if k.endswith("head.0.bias") and v.ndim == 1:
            return int(v.shape[0])
    # Default if not found
    return 256

@torch.no_grad()
def load_model_adaptive(
    best_pt_path: str,
    device: torch.device,
    *,
    expect_num_classes: int,
) -> Tuple[nn.Module, Dict[str, Any], str]:
    blob = torch.load(best_pt_path, map_location="cpu")
    sd: Dict[str, torch.Tensor] = blob.get("state_dict", blob)
    cfg = blob.get("cfg", {}) or {}

    keys = set(sd.keys())
    is_fusion = any(k.startswith("img_proj.") for k in keys) and any(k.startswith("txt_proj.") for k in keys)
    if is_fusion:
        img_in = int(sd["img_proj.weight"].shape[1])
        txt_in = int(sd["txt_proj.weight"].shape[1])
        d_model = int(sd["img_proj.weight"].shape[0])
        # Detect fusion flavor
        if "mod_embed" in sd:
            fusion = "concat_lemb"
        elif any(k.startswith("ln.") for k in keys):
            fusion = "concat_ln"
        else:
            fusion = "concat"
        hidden = _infer_head_hidden(sd)
        # Find num_classes from last linear in head (usually "head.3.weight")
        num_classes = None
        for name in ("head.3.weight", "head.2.weight", "head.1.weight"):
            if name in sd:
                num_classes = int(sd[name].shape[0])
                break
        if num_classes is None:
            # Try any linear at the end
            tail = [k for k in keys if k.endswith("weight") and k.startswith("head.")]
            num_classes = int(max((sd[k].shape[0] for k in tail), default=expect_num_classes))
        if num_classes != expect_num_classes:
            logger.warning(f"Checkpoint has {num_classes} classes but CLI expects {expect_num_classes}. Proceeding anyway.")
        dropout = float(cfg.get("dropout", 0.1))
        model = FusionConcat(
            img_in=img_in, txt_in=txt_in, d_model=d_model,
            fusion=fusion, dropout=dropout, num_classes=num_classes, mlp_hidden=hidden
        ).to(device)
        missing, unexpected = model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            logger.warning(f"[FusionConcat] missing={len(missing)} unexpected={len(unexpected)}")
        model.eval()
        meta = {"cfg": cfg, "img_in": img_in, "txt_in": txt_in, "d_model": d_model, "fusion": fusion, "num_classes": num_classes}
        return model, meta, "fusion"

    depth = 0
    for k in keys:
        if k.startswith("blocks."):
            try:
                i = int(k.split(".")[1])
                depth = max(depth, i + 1)
            except Exception:
                pass
    if "query_embed" not in sd:
        raise RuntimeError("Unknown checkpoint architecture: cannot find FusionConcat or legacy selector keys.")
    num_queries = int(sd["query_embed"].shape[0])
    # Infer d_model from query_embed or readout
    d_model = int(sd["query_embed"].shape[1])
    # Infer classes
    if "readout.weight" in sd:
        num_classes = int(sd["readout.weight"].shape[0])
    elif "readout.bias" in sd:
        num_classes = int(sd["readout.bias"].shape[0])
    else:
        num_classes = expect_num_classes
    if num_classes != expect_num_classes:
        logger.warning(f"[Legacy] checkpoint classes={num_classes}, CLI expects {expect_num_classes}. Proceeding.")
    # num_heads: try common divisors
    for nh in (6, 8, 4, 3, 2, 1, 12):
        if d_model % nh == 0:
            num_heads = nh
            break
    else:
        num_heads = 6
    model = CrossAttnMultiQueryClassifier(
        d_model=d_model, num_heads=num_heads, depth=max(1, depth),
        num_queries=num_queries, num_classes=num_classes
    ).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        logger.warning(f"[Legacy] missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    meta = {"cfg": cfg, "d_model": d_model, "num_queries": num_queries, "num_classes": num_classes}
    return model, meta, "crossattn"

def _build_rows_from_precomp(image_root: Optional[str], precomputed_jsonl: str) -> List[SampleRow]:
    pre = PrecomputedIndex(precomputed_jsonl)
    rows: List[SampleRow] = []
    if not image_root:
        raise ValueError("image_root is required when using precomputed_jsonl")
    root = Path(image_root)

    for (iid, ins), bucket_map in pre.by_key_bucket.items():
        img_path = root / str(iid)
        if not img_path.is_file():
            logger.warning(f"Skipping {iid} — cannot resolve image path at {img_path}")
            continue

        try:
            with Image.open(str(img_path)) as im:
                w, h = im.size
        except Exception as e:
            logger.warning(f"Skipping {iid} — cannot open image: {e}")
            continue

        rows.append(SampleRow(str(iid), str(ins), str(img_path), int(w), int(h)))
    return rows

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
                rb = _from_precomp_bucket(rec, "resized_mpx_bucket")
                if rb is not None:
                    # (c) tolerate int/float semantics
                    self.by_key_bucket[key][float(rb)] = rec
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
            logger.warning(f"No exact precompute for bucket={target_bucket} on {image_id}; using nearest={nearest}.")
        return bucket_map[nearest]

    def get_baseline(self, image_id: str, instruction: str) -> Optional[Dict[str, Any]]:
        return self.baseline.get(_canonical_key(image_id, instruction))

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--image_root", type=str, default=None, help="Optional root to resolve image paths")
    p.add_argument("--precomputed_jsonl", type=str, required=True,
                   help="JSONL containing per-(image,instruction,bucket) VLM outputs across all buckets.")
    p.add_argument("--test_name", type=str, required=True)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)

    # Checkpoint
    p.add_argument("--best_pt", type=str, required=True, help="Path to best.pt saved by the train script")

    # Backbone hints (overridden by checkpoint cfg when available)
    p.add_argument("--dinov3_id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--text_model_id", type=str, default="distilbert-base-uncased")

    # Caching
    p.add_argument("--cache_dir", type=str, default=None, help="Directory to cache tokens (image + text).")
    p.add_argument("--cache_fp16", action="store_true", default=True)
    p.add_argument("--cache_rebuild", action="store_true", default=False)
    p.add_argument("--cache_strict_mtime", action="store_true", default=True)

    return p

def main():
    args = build_argparser().parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Please run on a machine with an available CUDA device.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    bucket_vals = [float(x) for x in "1,2,4,6,8".split(",")]  # enforce fixed set
    num_buckets = len(bucket_vals)

    # Output dirs
    out_root = ensure_dir(args.output_dir) if args.output_dir else ensure_dir(os.path.join("runs", "infer"))
    run_dir = ensure_dir(os.path.join(out_root, f"run_{args.test_name}"))
    per_item_path = os.path.join(run_dir, f"results_{args.test_name}.jsonl")
    summary_path = os.path.join(run_dir, f"summary_{args.test_name}.json")

    rows = _build_rows_from_precomp(args.image_root, args.precomputed_jsonl)
    if not rows:
        logger.warning("No valid samples to process.")
        return
    logger.info(f"Loaded {len(rows)} items.")

    # Device
    device = torch.device("cuda")

    # Load model adaptively
    model, meta, arch_kind = load_model_adaptive(args.best_pt, device, expect_num_classes=num_buckets)
    cfg = meta.get("cfg", {}) or {}

    # Backbones (prefer checkpoint cfg when present)
    dinov3_id = cfg.get("dinov3_id", args.dinov3_id)
    text_model_id = cfg.get("text_model_id", args.text_model_id)

    # Extractors (text extractor only needed for FusionConcat)
    extractor = DinoV3PatchExtractor(dinov3_id, device=device, freeze=True)
    text_extractor = HFTextTokenExtractor(text_model_id, device=device, freeze=True) if arch_kind == "fusion" else None

    # Cache (e)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (Path(run_dir) / "token_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = TokenCache(
        cache_dir,
        img_ext=extractor,
        txt_ext=text_extractor,
        fp16=bool(args.cache_fp16),
        strict_mtime=bool(args.cache_strict_mtime),
        rebuild=bool(args.cache_rebuild),
        device=device,
    )

    # Precomputed index
    precomp = PrecomputedIndex(args.precomputed_jsonl)

    # Metrics accumulators
    per_item_lat_feat: List[float] = []      # (d) feature time = image (+ text if used)
    per_item_lat_sel: List[float] = []       # selector forward
    per_item_lat_model: List[float] = []     # VLM latency looked up
    per_item_lat_e2e: List[float] = []       # feature + selector + VLM
    successes = 0

    # Baseline accumulators
    per_item_lat_baseline_model: List[float] = []
    model_deltas_vs_baseline: List[float] = []  # (chosen - baseline)
    e2e_deltas_vs_baseline: List[float] = []    # (feat+sel+chosen) - (baseline only)
    successes_base = 0

    # Iterate
    with open(per_item_path, "w", encoding="utf-8") as out_f:
        for r in rows:
            # 1) Features with caching (d): time the WHOLE feature extraction (img + text if applicable)
            t0 = time.perf_counter()
            ptoks, key_mask = cache.image_tokens(r.image_path)  # [1,N,Dimg], [1,N]
            if arch_kind == "fusion":
                ttoks, tmask = cache.text_tokens(r.instruction)  # [1,T,Htxt], [1,T]
            t_feat = time.perf_counter() - t0
            per_item_lat_feat.append(t_feat)

            # 2) Selector forward
            t1 = time.perf_counter()
            with torch.no_grad():
                if arch_kind == "fusion":
                    logits = model(ptoks, key_mask, ttoks, tmask)  # [1,K]
                else:
                    logits = model(ptoks, key_mask)                # [1,K]
                idx = int(torch.argmax(logits, dim=-1)[0].item())
                probs = torch.softmax(logits.float(), dim=-1)[0].tolist()
            t_sel = time.perf_counter() - t1
            per_item_lat_sel.append(t_sel)

            # Guard index
            if idx < 0 or idx >= len(bucket_vals):
                logger.warning(f"Predicted index {idx} out of range; clipping.")
                idx = max(0, min(idx, len(bucket_vals) - 1))
            chosen_bucket = float(bucket_vals[idx])

            # 3) Lookup chosen record and baseline
            chosen_rec = precomp.get_for_bucket(r.image_id, r.instruction, chosen_bucket)
            if chosen_rec is None:
                logger.warning(f"Missing precomputed record for image={r.image_id}, bucket={chosen_bucket}. Skipping.")
                continue
            base_rec = precomp.get_baseline(r.image_id, r.instruction) or chosen_rec

            # 4) Extract metrics
            model_secs = _from_precomp_latency(chosen_rec)
            success = _from_precomp_success(chosen_rec)
            baseline_model_secs = _from_precomp_latency(base_rec)
            baseline_success = _from_precomp_success(base_rec)

            e2e_secs = t_feat + t_sel + model_secs

            per_item_lat_model.append(model_secs)
            per_item_lat_e2e.append(e2e_secs)
            per_item_lat_baseline_model.append(baseline_model_secs)
            successes += int(success)
            successes_base += int(baseline_success)

            # Deltas vs baseline
            model_delta = model_secs - baseline_model_secs
            e2e_delta = e2e_secs - baseline_model_secs  # baseline has no selector/feature cost
            model_deltas_vs_baseline.append(model_delta)
            e2e_deltas_vs_baseline.append(e2e_delta)

            # Output record
            rec_out = {
                "image_id": r.image_id,
                "instruction": r.instruction,
                "original_image_size": chosen_rec.get("original_image_size", [r.orig_w, r.orig_h]),
                "selector_feature_latency_s": t_feat,
                "selector_inference_latency_s": t_sel,
                "model_latency_s": model_secs,
                "end_to_end_latency_s": e2e_secs,
                "selected_bucket_mpx": chosen_bucket,
                "selected_index": idx,
                "selector_probs": probs,
                "was_resized": bool(_boolish(chosen_rec.get("was_resized")) is True),
                "success": success,
                "baseline_model_latency_s": baseline_model_secs,
                "baseline_end_to_end_latency_s": baseline_model_secs,     # no selector cost for baseline
                "baseline_success": baseline_success,
                "model_latency_delta_vs_baseline_s": model_delta,
                "end_to_end_latency_delta_vs_baseline_s": e2e_delta,
                "accuracy_delta_vs_baseline": int(success) - int(baseline_success),
                "pred_point_model_pixels": chosen_rec.get("pred_point_model_pixels"),
                "raw_model_output": chosen_rec.get("raw_model_output", ""),
                "selector_feature_type": "dinov3+text" if arch_kind == "fusion" else "dinov3_patch_tokens",
            }
            out_f.write(json.dumps(rec_out) + "\n")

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
        "arch_kind": arch_kind,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Wrote per-item results to: {per_item_path}")
    logger.info(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()
