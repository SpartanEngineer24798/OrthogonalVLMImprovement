#!/usr/bin/env python3
"""
Rebuild visualizations from prediction_results_*.jsonl.

Rules:
- If was_resized == True:
    open _tmp_resized/<basename>_<resized_mpx_bucket>mpx.<ext>
    (e.g., web_y5xkl0_0_8.0mpx.png)
- If was_resized == False:
    require --image_root and open <image_root>/<image_id>
    (image_id may include subdirs like data/web_y5xkl0_0.png)
- Save to _viz with a sanitized flat filename:
    SAFE_ITEM_ID__<bucket>mpx__ok|fail.png
"""

import argparse
import json
import os
import re
import sys
from glob import glob
from typing import List, Tuple, Optional

from PIL import Image, ImageDraw

def _safe_stub(s: str) -> str:
    s = os.path.basename(str(s))
    s = re.sub(r"[\\/\s]+", "_", s)
    s = re.sub(r"[^\w.\-]+", "_", s)
    return s

def _draw_x(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, color: Tuple[int,int,int], width: int = 4):
    half = size // 2
    draw.line((x - half, y - half, x + half, y + half), fill=color, width=width)
    draw.line((x - half, y + half, x + half, y - half), fill=color, width=width)

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def _open_from_tmp_resized(item_id: str, bucket: float, tmp_resized_dir: str) -> Optional[str]:
    """
    Look for the *exact* file saved by resize_to_mpx():
      <tmp_resized>/<basename>_<bucket>mpx.<ext>
    where <bucket> is the float string from results (e.g., "8.0").
    """
    base = os.path.basename(item_id)
    stem, _ext = os.path.splitext(base)
    pattern = os.path.join(tmp_resized_dir, f"{stem}_{bucket}mpx.*")
    matches = sorted(glob(pattern))
    return matches[0] if matches else None

def _open_from_image_root(item_id: str, image_root: str) -> Optional[str]:
    path = os.path.join(image_root, item_id)  # keep subdirs
    if os.path.isfile(path):
        return path
    # fallback to basename only
    base = os.path.basename(item_id)
    path2 = os.path.join(image_root, base)
    return path2 if os.path.isfile(path2) else None

def _save_viz(out_dir: str,
              out_stub: str,
              src_image_path: str,
              model_w: int,
              model_h: int,
              pred_xy: Tuple[int,int],
              gt_xyxy: List[int]) -> str:
    _ensure_dir(out_dir)
    im = Image.open(src_image_path).convert("RGB")
    if im.size != (model_w, model_h):
        im = im.resize((model_w, model_h), resample=Image.BILINEAR)

    draw = ImageDraw.Draw(im)
    x1, y1, x2, y2 = [int(v) for v in gt_xyxy]
    draw.rectangle((x1, y1, x2, y2), outline=(0,255,0), width=4)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    _draw_x(draw, cx, cy, size=18, color=(0,255,0), width=5)
    _draw_x(draw, int(pred_xy[0]), int(pred_xy[1]), size=22, color=(255,0,0), width=6)

    out_path = os.path.join(out_dir, f"{out_stub}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    im.save(out_path)
    return out_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_jsonl", "-r", required=True, help="Path to prediction_results_*.jsonl")
    ap.add_argument("--tmp_resized_dir", "-t", required=True, help="Path to the _tmp_resized directory")
    ap.add_argument("--viz_dir", "-v", required=True, help="Path to the _viz directory (output)")
    ap.add_argument("--image_root", "-i", default=None,
                    help="Required if some records have was_resized==False; "
                         "root to original image files (e.g., /.../data/ssv2_data)")
    ap.add_argument("--limit", type=int, default=None, help="(Optional) process at most N lines")
    args = ap.parse_args()

    total = saved = skipped = failed = 0

    with open(args.results_jsonl, "r") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            if args.limit is not None and total > args.limit:
                break

            try:
                rec = json.loads(line)
            except Exception as e:
                print(f"[WARN] bad JSON: {e}", file=sys.stderr)
                failed += 1
                continue

            item_id = rec.get("image_id", "unknown")
            was_resized = bool(rec.get("was_resized", False))
            bucket = rec.get("resized_mpx_bucket", None)
            model_w, model_h = rec.get("resized_image_size", [0,0])
            gt_xyxy_model = rec.get("gt_bbox_model", [0,0,0,0])
            pred_xy_model = rec.get("parsed_model_answer_model", [0,0])
            success = bool(rec.get("success", False))

            # must-have fields
            if bucket is None or model_w <= 0 or model_h <= 0:
                skipped += 1
                continue

            # 1) if resized: must find in _tmp_resized
            src_path = None
            if was_resized:
                src_path = _open_from_tmp_resized(item_id, float(bucket), args.tmp_resized_dir)
                if not src_path:
                    print(f"[WARN] no tmp_resized file for {item_id} @ {bucket}mpx", file=sys.stderr)
                    skipped += 1
                    continue
            else:
                # 2) not resized: must use image_root
                if not args.image_root:
                    print(f"[WARN] was_resized==False but --image_root not provided; skipping {item_id}", file=sys.stderr)
                    skipped += 1
                    continue
                src_path = _open_from_image_root(item_id, args.image_root)
                if not src_path:
                    print(f"[WARN] cannot find original image for {item_id} under {args.image_root}", file=sys.stderr)
                    skipped += 1
                    continue

            safe_id = _safe_stub(item_id)
            out_stub = f"{safe_id}__{bucket}mpx__{'ok' if success else 'fail'}"

            try:
                _save_viz(
                    out_dir=args.viz_dir,
                    out_stub=out_stub,
                    src_image_path=src_path,
                    model_w=int(model_w),
                    model_h=int(model_h),
                    pred_xy=(int(pred_xy_model[0]), int(pred_xy_model[1])),
                    gt_xyxy=[int(v) for v in gt_xyxy_model],
                )
                saved += 1
            except Exception as e:
                print(f"[WARN] viz failed for {out_stub}: {e}", file=sys.stderr)
                failed += 1

    print(f"[DONE] total={total}, saved={saved}, skipped={skipped}, failed={failed}")

if __name__ == "__main__":
    main()
