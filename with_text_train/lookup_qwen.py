from __future__ import annotations
import argparse, json, time, os, hashlib, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

try:
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info
    from transformers import Qwen2_5_VLModel
except Exception as e:
    raise RuntimeError("You need 'transformers' (with Qwen2.5-VL support) and 'qwen-vl-utils' installed.") from e


def _file_uri(p: str) -> str:
    return "file://" + str(Path(p).resolve())


class QwenFrontEnd:
    def __init__(self, model_id: str, device: str = "cuda"):
        self.device = torch.device(device)
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLModel.from_pretrained(model_id, torch_dtype="auto").to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # hidden size detection
        try:
            self.hidden_size = int(self.model.config.hidden_size)
        except Exception:
            # Fallback: cheap forward
            dummy_msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
            text = self.proc.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=False)
            enc = self.proc(text=[text], padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=True, return_dict=True)
            self.hidden_size = int(out.hidden_states[0].shape[-1])

    @torch.no_grad()
    def embed_one(self, image_path: str, text: str) -> Dict[str, Any]:
        msg = [{"role": "user", "content": [
            {"type": "image", "image": _file_uri(image_path)},
            {"type": "text", "text": text},
        ]}]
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
        emb0 = out.hidden_states[0][0]                 # [L,H]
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
        prompts = [self.proc.apply_chat_template([m], tokenize=False, add_generation_prompt=False) for m in msgs]
        img_inp, vid_inp = process_vision_info(msgs)
        enc = self.proc(text=prompts, images=img_inp, videos=vid_inp, padding=True, return_tensors="pt").to(self.device)
        out = self.model(**enc, output_hidden_states=True, return_dict=True)
        # unpack per-item from batch
        tokens_list, masks_list = [], []
        for i in range(len(image_paths)):
            tokens_list.append(out.hidden_states[0][i].detach().cpu())      # [Li,H]
            masks_list.append(enc["attention_mask"][i].to(torch.bool).cpu())# [Li]
        # pad
        H = int(tokens_list[0].shape[-1])
        Lmax = max(t.shape[0] for t in tokens_list)
        B = len(tokens_list)
        toks = torch.zeros(B, Lmax, H, dtype=torch.float32)
        msk  = torch.zeros(B, Lmax, dtype=torch.bool)
        for i, (s, m) in enumerate(zip(tokens_list, masks_list)):
            L = s.shape[0]
            toks[i, :L, :] = s
            msk[i, :L] = m[:L]
        return toks.to(device), msk.to(device)

def _safe_stat_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except Exception:
        return 0.0

class QwenTokenCache:
    def __init__(self, fe: QwenFrontEnd, base: Optional[str], fp16: bool, rebuild: bool, strict_mtime: bool):
        self.fe = fe
        self.dir = Path(base) if base else None
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.fp16 = bool(fp16)
        self.rebuild = bool(rebuild)
        self.strict_mtime = bool(strict_mtime)
        self.model_id = getattr(self.fe.model.config, "_name_or_path", "qwen2.5-vl")

    def _key_path(self, image_path: str, text: str) -> Optional[Path]:
        if self.dir is None:
            return None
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
        if dst is not None and (not self.rebuild) and dst.exists():
            return torch.load(dst, map_location="cpu")
        out = self.fe.embed_one(image_path, text)
        toks = out["tokens"].to(torch.float16 if self.fp16 else torch.float32).contiguous()
        mask = out["mask"]
        obj = {"tokens": toks, "mask": mask}
        if dst is not None:
            torch.save(obj, dst)
        return obj

    def batch(self, image_paths: List[str], texts: List[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        # If we have a cache dir, load/build individually to populate disk; then pad
        if self.dir is None:
            return self.fe.batch_embed(image_paths, texts, device)
        items = [self.get_or_build(p, t) for p, t in zip(image_paths, texts)]
        seqs = [it["tokens"].to(torch.float32) for it in items]
        masks = [it["mask"].to(torch.bool) for it in items]
        H = int(seqs[0].shape[-1])
        Lmax = max(s.shape[0] for s in seqs)
        B = len(seqs)
        toks = torch.zeros(B, Lmax, H, dtype=torch.float32)
        msk  = torch.zeros(B, Lmax, dtype=torch.bool)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            L = s.shape[0]
            toks[i, :L, :] = s
            msk[i, :L] = m[:L]
        return toks.to(device), msk.to(device)

class QueryAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ln_out = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # q: [B,Q,D], x: [B,L,D], mask: [B,L] (True=valid)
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
        self.queries = nn.Parameter(torch.randn(num_queries, D) * 0.02)
        self.blocks = nn.ModuleList([QueryAttentionBlock(D, num_heads, dropout) for _ in range(max(1, attn_layers))])
        hid = (max(128, D) if mlp_hidden is None or mlp_hidden <= 0 else mlp_hidden)
        self.head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, num_classes),
        )

    def forward(self, tokens: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        # tokens: [B,L,H_in], tok_mask: [B,L] (True=valid)
        z = self.project(tokens)                 # [B,L,D]
        B = z.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # [B,Q,D]
        for blk in self.blocks:
            q = blk(q, z, tok_mask)
        q = q.mean(dim=1)                        # [B,D]
        logits = self.head(q)                    # [B,C]
        return logits

def _floatish(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        try:
            return float(str(v))
        except Exception:
            return None

def _boolish(v: Any) -> Optional[bool]:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1","true","t","yes","y"):
        return True
    if s in ("0","false","f","no","n"):
        return False
    return None

def _canonical_key(image_id: str, instruction: str) -> Tuple[str, str]:
    return (str(image_id), str(instruction).strip())

def _from_precomp_bucket(rec: Dict[str, Any], key: str) -> Optional[float]:
    v = rec.get(key)
    return _floatish(v)

def _from_precomp_latency(rec: Dict[str, Any]) -> float:
    return float(rec.get("model_latency_s", rec.get("latency_s", 0.0)) or 0.0)

def _from_precomp_success(rec: Dict[str, Any]) -> bool:
    val = rec.get("success")
    if val is None:
        val = rec.get("pred_result")
    b = _boolish(val)
    return bool(b) if b is not None else False

class PrecomputedIndex:
    def __init__(self, path: str):
        self.by_key_bucket: Dict[Tuple[str, str], Dict[float, Dict[str, Any]]] = defaultdict(dict)
        self.baseline: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._load(path)

    def _load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                iid = rec.get("image_id", rec.get("imageID", rec.get("id", "")))
                ins = rec.get("instruction", rec.get("prompt", ""))
                if not iid or not ins:
                    continue
                key = _canonical_key(iid, ins)
                rb = _from_precomp_bucket(rec, "resized_mpx_bucket")
                if rb is not None:
                    self.by_key_bucket[key][float(rb)] = rec
                # detect baseline: either explicitly was_resized=False or original==resized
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

    def keys(self) -> List[Tuple[str,str]]:
        return list(self.by_key_bucket.keys())

    def get(self, image_id: str, instruction: str, target_bucket: float) -> Optional[Dict[str, Any]]:
        key = _canonical_key(image_id, instruction)
        bucket_map = self.by_key_bucket.get(key)
        if not bucket_map:
            return None
        if target_bucket in bucket_map:
            return bucket_map[target_bucket]
        # nearest fallback
        buckets = sorted(bucket_map.keys())
        if not buckets:
            return None
        nearest = min(buckets, key=lambda b: abs(b - target_bucket))
        return bucket_map[nearest]

    def get_baseline(self, image_id: str, instruction: str) -> Optional[Dict[str, Any]]:
        return self.baseline.get(_canonical_key(image_id, instruction))

@dataclass
class Row:
    image_id: str
    instruction: str
    image_path: str

def build_rows_from_precomp(pre: PrecomputedIndex, image_root: Optional[str]) -> List[Row]:
    rows: List[Row] = []
    root = Path(image_root) if image_root else None
    for (iid, ins) in pre.keys():
        if not root:
            raise ValueError("image_root is required when using precomputed index")

        img_path = root / str(iid)

        if not img_path.is_file():
            warnings.warn(f"Skipping ({iid}) — cannot resolve image path at {img_path}")
            continue

        _ = pre.by_key_bucket.get((iid, ins), {})

        rows.append(Row(iid, ins, str(img_path)))

    return rows

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Qwen-VL attention-head selector lookup (inference)")
    # Required
    p.add_argument("--best_pt", type=str, required=True, help="Path to checkpoint saved by train_qwen25vl_tokens.py (contains state_dict + cfg).")
    p.add_argument("--precomputed_jsonl", type=str, required=True, help="JSONL of per-(image_id,instruction,bucket) results used for lookup.")
    # Optional
    p.add_argument("--image_root", type=str, default=None, help="Optional root to resolve image paths if precomputed JSONL paths are relative/missing.")
    p.add_argument("--qwen_id", type=str, default=None, help="Override Qwen model id. By default, uses the id stored in the checkpoint cfg.")
    p.add_argument("--mpx_buckets", type=str, default=None, help="Override buckets as comma-separated list like '1,2,4,6,8'. Defaults to those in checkpoint cfg.")
    p.add_argument("--device", type=str, default="cuda", choices=["cuda","cpu"])
    p.add_argument("--out_dir", type=str, required=True, help="Where to write per-item JSONL and a summary JSON.")
    # Cache
    p.add_argument("--cache_dir", type=str, default=None, help="Directory to cache Qwen token sequences. If unset, no on-disk cache is used.")
    p.add_argument("--cache_fp16", action="store_true", default=True, help="Store cached tokens in FP16 to save space (default: on).")
    p.add_argument("--cache_rebuild", action="store_true", default=False, help="Force rebuild cache entries.")
    p.add_argument("--cache_strict_mtime", action="store_true", default=True, help="Include image mtime in cache keys (default: on).")
    return p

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


def main():
    args = build_argparser().parse_args()
    device = torch.device(args.device)

    # Load checkpoint
    ckpt = torch.load(args.best_pt, map_location="cpu")
    sd = ckpt["state_dict"]
    cfg = ckpt.get("cfg", {})
    # buckets
    if args.mpx_buckets:
        buckets = [int(float(x)) for x in args.mpx_buckets.split(",") if str(x).strip()]
    else:
        buckets = [int(b) for b in cfg.get("buckets", [1,2,4,6,8])]
    num_classes = len(buckets)

    # Qwen front-end
    qwen_id = args.qwen_id or cfg.get("qwen_id") or "Qwen/Qwen2.5-VL-7B-Instruct"
    fe = QwenFrontEnd(qwen_id, device=str(device))
    cache = QwenTokenCache(
        fe,
        base=args.cache_dir,
        fp16=bool(args.cache_fp16),
        rebuild=bool(args.cache_rebuild),
        strict_mtime=bool(args.cache_strict_mtime),
    )

    # Build head
    # d_model may be None or string "None"
    d_model = cfg.get("d_model", None)
    if isinstance(d_model, str):
        d_model = None if d_model.strip().lower() == "none" else int(d_model)
    num_queries = int(cfg.get("num_queries", 64))
    num_heads   = int(cfg.get("num_heads", 8))
    dropout     = float(cfg.get("dropout", 0.1))
    mlp_hidden  = int(cfg.get("mlp_hidden", 0))
    attn_layers = int(cfg.get("attn_layers", 1))

    head = QwenQueryHeadClassifier(
        input_dim=int(fe.hidden_size),
        num_classes=num_classes,
        d_model=d_model,
        num_queries=num_queries,
        num_heads=num_heads,
        dropout=dropout,
        mlp_hidden=mlp_hidden,
        attn_layers=attn_layers,
    ).to(device)
    missing, unexpected = head.load_state_dict(sd, strict=False)
    if missing or unexpected:
        warnings.warn(f"Non-strict load: missing={len(missing)} unexpected={len(unexpected)}")

        # Debug: show exactly which parameters are mismatched
        if missing:
            print("[DEBUG] Missing keys (expected by model but not found in checkpoint):")
            for k in missing:
                print("   ", k)
        if unexpected:
            print("[DEBUG] Unexpected keys (found in checkpoint but not used by model):")
            for k in unexpected:
                print("   ", k)

    head.eval()

    # Data
    pre = PrecomputedIndex(args.precomputed_jsonl)
    rows = build_rows_from_precomp(pre, args.image_root)
    if not rows:
        raise RuntimeError("No rows to process. Check precomputed_jsonl and image_root.")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    per_item_path = out_dir / "per_item.jsonl"
    summary_path  = out_dir / "summary.json"

    # Accumulators
    per_item_lat_feat: List[float] = []
    per_item_lat_sel:  List[float] = []
    per_item_lat_model: List[float] = []
    per_item_lat_e2e:  List[float] = []
    successes = 0

    per_item_lat_baseline_model: List[float] = []
    model_deltas_vs_baseline: List[float] = []
    e2e_deltas_vs_baseline: List[float] = []
    successes_base = 0

    with open(per_item_path, "w", encoding="utf-8") as out_f:
        for r in rows:
            # feature time
            t0 = time.perf_counter()
            tok, tok_mask = cache.batch([r.image_path], [r.instruction], device)
            t_feat = time.perf_counter() - t0
            per_item_lat_feat.append(t_feat)

            # selector forward
            t1 = time.perf_counter()
            with torch.no_grad():
                logits = head(tok, tok_mask)  # [1,C]
            t_sel = time.perf_counter() - t1
            per_item_lat_sel.append(t_sel)

            idx = int(torch.argmax(logits, dim=-1).item())
            chosen_bucket = float(buckets[idx])

            # lookup chosen + baseline
            chosen_rec = pre.get(r.image_id, r.instruction, chosen_bucket) or {}
            base_rec   = pre.get_baseline(r.image_id, r.instruction) or {}

            model_secs = _from_precomp_latency(chosen_rec)
            base_secs  = _from_precomp_latency(base_rec)
            ok         = _from_precomp_success(chosen_rec)
            ok_base    = _from_precomp_success(base_rec)

            e2e_secs = t_feat + t_sel + model_secs
            per_item_lat_model.append(model_secs)
            per_item_lat_e2e.append(e2e_secs)
            successes += int(ok)

            per_item_lat_baseline_model.append(base_secs)
            model_deltas_vs_baseline.append(model_secs - base_secs)
            e2e_deltas_vs_baseline.append(e2e_secs - base_secs)
            successes_base += int(ok_base)

            rec_out = {
                "image_id": r.image_id,
                "instruction": r.instruction,
                "selector_feature_latency_s": t_feat,
                "selector_inference_latency_s": t_sel,
                "model_latency_s": model_secs,
                "end_to_end_latency_s": e2e_secs,
                "selected_bucket_mpx": chosen_bucket,
                "selected_index": idx,
                "success": ok,
            }
            out_f.write(json.dumps(rec_out) + "\n")

    n = len(rows)
    summary = {
        "count": n,
        "buckets": buckets,
        "selector_feature_latency_s_p50": percentile(per_item_lat_feat, 50),
        "selector_feature_latency_s_p90": percentile(per_item_lat_feat, 90),
        "selector_inference_latency_s_p50": percentile(per_item_lat_sel, 50),
        "selector_inference_latency_s_p90": percentile(per_item_lat_sel, 90),
        "model_latency_s_p50": percentile(per_item_lat_model, 50),
        "model_latency_s_p90": percentile(per_item_lat_model, 90),
        "end_to_end_latency_s_p50": percentile(per_item_lat_e2e, 50),
        "end_to_end_latency_s_p90": percentile(per_item_lat_e2e, 90),
        "success_rate": (successes / n) if n else 0.0,
        "baseline_model_latency_s_p50": percentile(per_item_lat_baseline_model, 50),
        "baseline_model_latency_s_p90": percentile(per_item_lat_baseline_model, 90),
        "model_latency_delta_vs_baseline_s_p50": percentile(model_deltas_vs_baseline, 50),
        "model_latency_delta_vs_baseline_s_p90": percentile(model_deltas_vs_baseline, 90),
        "end_to_end_latency_delta_vs_baseline_s_p50": percentile(e2e_deltas_vs_baseline, 50),
        "end_to_end_latency_delta_vs_baseline_s_p90": percentile(e2e_deltas_vs_baseline, 90),
        "arch_kind": "qwen_head",
        "qwen_id": qwen_id,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote per-item results to: {per_item_path}")
    print(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()
