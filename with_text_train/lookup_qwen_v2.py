from __future__ import annotations

import argparse, json, os, sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

try:
    from train_qwen25vl_tokens import (
        QwenFrontEnd,
        QwenTokenCache,
        QwenQueryHeadClassifier,
    )
except Exception as e:
    raise RuntimeError(
        "lookup_qwen_tokens.py must be placed alongside train_qwen25vl_tokens.py (or add it to PYTHONPATH).\n"
        f"Import error: {e}"
    )

@dataclass(frozen=True)
class Pair:
    image_id: str
    instruction: str

def _normalize_text(t: Optional[str]) -> str:
    # Conservative normalization to avoid accidental mismatches
    return (t or "").strip()

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def resolve_image_path(images_root: Path, rel: str) -> Optional[Path]:
    p = images_root / rel
    return p if p.exists() else None

def load_checkpoint(best_pt: Path) -> Dict[str, Any]:
    ckpt = torch.load(str(best_pt), map_location="cpu")
    if not isinstance(ckpt, dict):
        raise RuntimeError("Checkpoint is not a dict.")
    if "state_dict" not in ckpt or "cfg" not in ckpt:
        raise RuntimeError("Checkpoint missing required keys: 'state_dict' and 'cfg'.")
    return ckpt

def dict_to_ns(d: Dict[str, Any]):
    # simple attribute access for cfg-like dict
    class _NS:
        pass
    o = _NS()
    for k, v in d.items():
        setattr(o, k, v)
    return o

def load_precomputed_index(jsonl_path: Path, text_field: str) -> Tuple[Dict[Pair, Dict[float, dict]], List[Pair]]:
    """Build an index: (image_id, instruction) -> {bucket_value: json_row}."""
    index: Dict[Pair, Dict[float, dict]] = defaultdict(dict)
    unique_pairs: List[Pair] = []
    seen = set()

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            image_id = obj.get("image_id")
            if not image_id:
                continue
            instr = _normalize_text(obj.get(text_field))
            if instr == "":
                continue

            # Prefer resized bucket, fallback to original
            b = obj.get("resized_mpx_bucket")
            if b is None:
                b = obj.get("original_mpx_bucket")
            try:
                b = float(b)
            except Exception:
                continue

            pair = Pair(image_id=image_id, instruction=instr)
            if pair not in seen:
                unique_pairs.append(pair)
                seen.add(pair)
            index[pair][b] = obj

    return index, unique_pairs

def build_frontend_and_head(ckpt: Dict[str, Any], device: torch.device, overrides: Optional[argparse.Namespace] = None):
    cfgd: Dict[str, Any] = ckpt["cfg"]
    state_dict = ckpt["state_dict"]

    qwen_id = cfgd.get("qwen_id", "Qwen/Qwen2.5-VL-3B-Instruct")
    fe = QwenFrontEnd(qwen_id, device=str(device))

    buckets = cfgd.get("buckets")
    if not buckets:
        raise RuntimeError("No 'buckets' in cfg; cannot map class indices to bucket values.")
    buckets_f = [float(b) for b in buckets]

    d_model      = cfgd.get("d_model", None)
    num_queries  = int(cfgd.get("num_queries", 8))
    num_heads    = int(cfgd.get("num_heads", 8))
    dropout      = float(cfgd.get("dropout", 0.0))
    mlp_hidden   = int(cfgd.get("mlp_hidden", 0))
    attn_layers  = int(cfgd.get("attn_layers", 1))

    head = QwenQueryHeadClassifier(
        input_dim=int(fe.hidden_size),
        num_classes=len(buckets_f),
        d_model=d_model,
        num_queries=num_queries,
        num_heads=num_heads,
        dropout=dropout,
        mlp_hidden=mlp_hidden,
        attn_layers=attn_layers,
    ).to(device)

    missing, unexpected = head.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[warn] Missing keys when loading head: {missing}")
    if unexpected:
        print(f"[warn] Unexpected keys when loading head: {unexpected}")

    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)

    cfg_like_dict = {
        "out_dir": cfgd.get("out_dir", "runs_mm"),
        "cache_dir": cfgd.get("cache_dir", None),
        "cache_fp16": bool(cfgd.get("cache_fp16", True)),
        "cache_rebuild": bool(cfgd.get("cache_rebuild", False)),
        "cache_strict_mtime": bool(cfgd.get("cache_strict_mtime", False)),
    }
    # …with CLI overrides (only when provided)
    if overrides is not None:
        if getattr(overrides, "cache_dir", None) is not None:
            cfg_like_dict["cache_dir"] = overrides.cache_dir
        # For booleans, only override when the user specified the flag
        if getattr(overrides, "cache_fp16", None) is not None:
            cfg_like_dict["cache_fp16"] = bool(overrides.cache_fp16)
        if getattr(overrides, "cache_rebuild", None) is not None:
            cfg_like_dict["cache_rebuild"] = bool(overrides.cache_rebuild)
        if getattr(overrides, "cache_strict_mtime", None) is not None:
            cfg_like_dict["cache_strict_mtime"] = bool(overrides.cache_strict_mtime)

    cfg_like = dict_to_ns(cfg_like_dict)
    tok_cache = QwenTokenCache(fe, cfg_like)

    return fe, head, buckets_f, tok_cache

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Selector-only bucket lookup (Qwen tokens, no VLM gen)")
    p.add_argument("--best_pt", dest="best_pt", type=str, required=True, help="Checkpoint saved by train_qwen25vl_tokens.py")
    p.add_argument("--image_root", dest="images", type=str, required=True, help="Root directory to resolve image_id paths")
    p.add_argument("--precomputed_jsonl", dest="precomp_jsonl", type=str, required=True, help="JSONL with precomputed outcomes")
    p.add_argument("--text-field", type=str, default="instruction", help="JSONL key for the instruction text")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out_dir", type=str, default="runs/infer_qwen")

    p.add_argument("--cache_dir", type=str, default=None,
                   help="Directory to store/reuse cached Qwen tokens (defaults to cfg.cache_dir or <out_dir>/qwen_cache).")

    p.add_argument("--cache_fp16", dest="cache_fp16", action="store_const", const=True, default=None,
                   help="Cache tokens in float16 (smaller, faster IO).")
    p.add_argument("--no-cache_fp16", dest="cache_fp16", action="store_const", const=False,
                   help="Cache tokens in float32.")
    p.add_argument("--cache_rebuild", dest="cache_rebuild", action="store_const", const=True, default=None,
                   help="Force rebuild cached tokens even if present.")
    p.add_argument("--no-cache_rebuild", dest="cache_rebuild", action="store_const", const=False,
                   help="Do not rebuild cached tokens (default).")
    p.add_argument("--cache_strict_mtime", dest="cache_strict_mtime", action="store_const", const=True, default=None,
                   help="Include image file mtime in cache key (refresh when files change).")
    p.add_argument("--no-cache_strict_mtime", dest="cache_strict_mtime", action="store_const", const=False,
                   help="Do not include image mtime in cache key.")

    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)

    best_pt = Path(args.best_pt)
    images_root = Path(args.images)
    precomp_path = Path(args.precomp_jsonl)

    out_root = ensure_dir(Path(args.out_dir))
    per_item_path = out_root / "per_item.jsonl"
    summary_path  = out_root / "summary.json"

    index, pairs = load_precomputed_index(precomp_path, text_field=args.text_field)
    if not pairs:
        raise RuntimeError("No valid (image, instruction) pairs found in precomp JSONL.")

    ckpt = load_checkpoint(best_pt)
    fe, head, buckets_f, tok_cache = build_frontend_and_head(ckpt, device, overrides=args)

    batch_size = max(1, int(args.batch_size))
    total = 0
    scored = 0
    correct = 0

    with per_item_path.open("w", encoding="utf-8") as out_f:
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]

            img_paths: List[str] = []
            texts: List[str] = []
            keep: List[Pair] = []

            for pair in batch:
                img_p = resolve_image_path(images_root, pair.image_id)
                if img_p is None:
                    # skip if file missing
                    continue
                img_paths.append(str(img_p))
                texts.append(pair.instruction)
                keep.append(pair)

            total += len(batch)
            if not keep:
                continue

            with torch.no_grad():
                toks, msk = tok_cache.batch(img_paths, texts, device=device)
                logits = head(toks, msk)  # [B, num_classes]
                logits_list = [row.tolist() for row in logits.detach().float().cpu()]

                pred_idxs = logits.argmax(dim=1).detach().cpu().tolist()

            for pair, logits_row, idx in zip(keep, logits_list, pred_idxs):
                pred_bucket = buckets_f[idx]
                pred_map = index.get(pair, {})
                row = pred_map.get(float(pred_bucket))
                found = row is not None
                succ_bool = bool(row.get("pred_result")) if found else False

                scored += 1 if found else 0
                correct += 1 if (found and succ_bool) else 0

                rec = {
                    "image_id": pair.image_id,
                    "instruction": pair.instruction,
                    "pred_bucket": pred_bucket,
                    "found": found,
                    "success": succ_bool if found else None,
                    "logits": logits_row,
                }
                out_f.write(json.dumps(rec) + "\n")

    coverage = scored / max(1, len(pairs))
    accuracy = (correct / max(1, scored)) if scored > 0 else 0.0

    summary = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "ckpt_path": str(best_pt),
        "images_root": str(images_root),
        "precomp_jsonl": str(precomp_path),
        "n_items": len(pairs),
        "scored": scored,
        "coverage": coverage,
        "accuracy": accuracy,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "n_items": len(pairs),
        "scored": scored,
        "coverage": round(coverage, 6),
        "accuracy": round(accuracy, 6),
        "out_dir": str(out_root),
    }, indent=2))

if __name__ == "__main__":
    main()
