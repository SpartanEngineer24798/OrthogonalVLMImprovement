from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch

try:
    from train_with_text import (
        MMQueriesClassifier,
        DinoV3PatchExtractor,
        HFTextTokenExtractor,
        DinoTokenCache,
        TextTokenCache,
    )
except Exception as e:
    raise RuntimeError(
        "lookup_v2.py must be placed alongside train_with_text.py (or add it to PYTHONPATH).\n"
        f"Import error: {e}"
    )

@dataclass(frozen=True)
class _CacheCfg:
    cache_dir: Optional[str]
    out_dir: str
    cache_fp16: bool
    cache_rebuild: bool
    dinov3_id: str 


@dataclass(frozen=True)
class Pair:
    image_id: str
    instruction: str

BUCKETS: List[float] = [1.0, 2.0, 4.0, 6.0, 8.0]
BUCKET_TO_IDX: Dict[float, int] = {b: i for i, b in enumerate(BUCKETS)}

def _normalize_text(t: Optional[str]) -> str:
    return (t or "").strip()


def load_precomputed_index(jsonl_path: Path, text_field: str) -> Tuple[Dict[Pair, Dict[float, dict]], List[Pair]]:
    """Builds an index: (image_id, instruction) -> {bucket_value: json_row}.

    Returns a tuple of (index, unique_pairs_list).
    """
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
            instr = _normalize_text(obj.get(text_field))
            if not image_id or instr is None:
                continue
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


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_image_path(images_root: Path, rel: str) -> Optional[Path]:
    p = images_root / rel
    return p if p.exists() else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Selector-only bucket lookup (no VLM inference)")
    p.add_argument("--best-pt", type=str, required=True)
    p.add_argument("--images", type=str, required=True)
    p.add_argument("--precomp-jsonl", type=str, required=True)
    p.add_argument("--text-field", type=str, default="instruction")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output-dir", type=str, default="runs/infer_v2")
    p.add_argument("--test-name", type=str, default=None)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--cache-fp16", action="store_true", default=True)
    p.add_argument("--cache-rebuild", action="store_true", default=False)
    return p.parse_args()


def load_checkpoint(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise RuntimeError("checkpoint is not a dict")
    for k in ("state_dict", "buckets", "cfg_min", "backbone_ids"):
        if k not in ckpt:
            raise RuntimeError(f"checkpoint missing key: {k}")
    return ckpt


def build_selector_from_ckpt(ckpt: dict, device: torch.device) -> Tuple[torch.nn.Module, dict, str, str]:
    buckets = [float(x) for x in ckpt["buckets"]]
    if [float(x) for x in BUCKETS] != [float(x) for x in buckets]:
        raise RuntimeError(
            f"Fixed buckets mismatch. Expected {BUCKETS}, got {buckets}.\n"
            "Retrain or export a checkpoint with the fixed bucket set."
        )

    cfg_min = ckpt["cfg_min"]
    if int(cfg_min.get("num_classes", -1)) != len(BUCKETS):
        raise RuntimeError(
            f"cfg_min.num_classes={cfg_min.get('num_classes')} inconsistent with buckets={len(BUCKETS)}"
        )

    bb = ckpt["backbone_ids"]
    dinov3_id = bb.get("image")
    text_model_id = bb.get("text")
    if not dinov3_id or not text_model_id:
        raise RuntimeError("backbone_ids.image/text missing in checkpoint")

    img_ext = DinoV3PatchExtractor(dinov3_id, device=str(device), freeze=True)
    txt_ext = HFTextTokenExtractor(text_model_id, device=str(device), freeze=True)

    model = MMQueriesClassifier(
        img_in=img_ext.embed_dim,
        txt_in=txt_ext.hidden_size,
        d_model=int(cfg_min["d_model"]),
        num_heads=int(cfg_min["num_heads"]),
        depth=int(cfg_min["depth"]),
        mlp_ratio=float(cfg_min["mlp_ratio"]),
        attn_dropout=float(cfg_min.get("attn_dropout", 0.0)),
        dropout=float(cfg_min.get("dropout", 0.1)),
        num_queries=int(cfg_min["num_queries"]),
        num_classes=len(BUCKETS),
    ).to(device)

    state = ckpt["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch. missing={missing}, unexpected={unexpected}")

    model.eval()
    return model, cfg_min, dinov3_id, text_model_id


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for lookup_v2 (no CPU path). Enable a GPU.")
    device = torch.device("cuda")

    best_pt = Path(args.best_pt)
    images_root = Path(args.images)
    precomp_path = Path(args.precomp_jsonl)

    test_name = (
        args.test_name
        or f"{best_pt.stem}-v2"
    )

    out_root = ensure_dir(Path(args.output_dir))
    run_dir = ensure_dir(out_root / f"run_{test_name}")
    per_item_path = run_dir / f"results_{test_name}.jsonl"
    summary_path = run_dir / f"summary_{test_name}.json"

    index, pairs = load_precomputed_index(precomp_path, text_field=args.text_field)
    if not pairs:
        raise RuntimeError("No valid (image, instruction) pairs found in precomp JSONL.")

    ckpt = load_checkpoint(best_pt)
    model, cfg_min, dinov3_id, text_model_id = build_selector_from_ckpt(ckpt, device)

    img_ext = DinoV3PatchExtractor(dinov3_id, device=str(device), freeze=True)
    txt_ext = HFTextTokenExtractor(text_model_id, device=str(device), freeze=True)

    cache_cfg = _CacheCfg(
        cache_dir=args.cache_dir,
        out_dir=args.output_dir,
        cache_fp16=bool(args.cache_fp16),
        cache_rebuild=bool(args.cache_rebuild),
        dinov3_id=dinov3_id,
    )

    img_cache = DinoTokenCache(img_ext, cache_cfg)
    txt_cache = TextTokenCache(txt_ext, cache_cfg)

    batch_size = max(1, int(args.batch_size))
    total = 0
    scored = 0
    correct = 0

    per_item_path.parent.mkdir(parents=True, exist_ok=True)
    out_f = per_item_path.open("w", encoding="utf-8")

    def flush_record(pair: Pair, pred_bucket: float, found: bool, success: Optional[bool], logits_row: Optional[List[float]]):
        rec = {
            "image_id": pair.image_id,
            "instruction": pair.instruction,
            "pred_bucket": pred_bucket,
            "found": bool(found),
            "success": (bool(success) if success is not None else None),
            "logits": logits_row,
        }
        out_f.write(json.dumps(rec) + "\n")

    for i in range(0, len(pairs), batch_size):
        batch_pairs = pairs[i : i + batch_size]
        img_paths: List[str] = []
        texts: List[str] = []
        valid_mask: List[bool] = []
        for pair in batch_pairs:
            p = resolve_image_path(images_root, pair.image_id)
            if p is None:
                valid_mask.append(False)
                img_paths.append("")
                texts.append("")
            else:
                valid_mask.append(True)
                img_paths.append(str(p))
                texts.append(pair.instruction)

        total += len(batch_pairs)

        if any(valid_mask):
            img_tok, img_mask = img_cache.batch_from_paths([p for p, ok in zip(img_paths, valid_mask) if ok], device)
            txt_tok, txt_mask = txt_cache.batch_from_texts([t for t, ok in zip(texts, valid_mask) if ok], device)

            with torch.no_grad():
                logits_valid = model(img_tok, img_mask, txt_tok, txt_mask)  # [Bv, K]
                pred_idx_valid = logits_valid.argmax(dim=1).tolist()
                logits_valid_list = logits_valid.tolist()
        else:
            logits_valid_list = []
            pred_idx_valid = []

        v_iter = iter(zip(pred_idx_valid, logits_valid_list))
        for ok, pair in zip(valid_mask, batch_pairs):
            if not ok:
                flush_record(pair, pred_bucket=float("nan"), found=False, success=None, logits_row=None)
                continue
            pred_idx, logits_row = next(v_iter)
            pred_bucket = BUCKETS[pred_idx]

            rec_map = index.get(pair, {})
            rec = rec_map.get(float(pred_bucket))
            if rec is None:
                flush_record(pair, pred_bucket=pred_bucket, found=False, success=None, logits_row=logits_row)
                continue

            succ = rec.get("pred_result")
            succ_bool = bool(succ)
            scored += 1
            if succ_bool:
                correct += 1
            flush_record(pair, pred_bucket=pred_bucket, found=True, success=succ_bool, logits_row=logits_row)

    out_f.close()

    coverage = scored / max(1, total)
    accuracy = correct / max(1, scored)

    summary = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "test_name": test_name,
        "ckpt_path": str(best_pt),
        "images_root": str(images_root),
        "precomp_jsonl": str(precomp_path),
        "buckets": BUCKETS,
        "dinov3_id": dinov3_id,
        "text_model_id": text_model_id,
        "cfg_min": cfg_min,
        "n_items": total,
        "scored": scored,
        "coverage": coverage,
        "accuracy": accuracy,
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "n_items": total,
        "scored": scored,
        "coverage": round(coverage, 6),
        "accuracy": round(accuracy, 6),
        "run_dir": str(run_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
