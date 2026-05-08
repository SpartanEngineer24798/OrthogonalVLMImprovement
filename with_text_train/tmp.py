import json
import random
from pathlib import Path

random.seed(42)

# Input files
UIVISION = "/share_1/users/eddie/RESIZE_SELECTOR/data/ground_truth/data_with_text/balanced_leeway1/uivision_label_balanced.jsonl"
FIGMA = "/share_1/users/eddie/RESIZE_SELECTOR/data/ground_truth/data_with_text/balanced_leeway1/figma_label_balanced.jsonl"
MANUAL = "/share_1/users/eddie/RESIZE_SELECTOR/data/ground_truth/data_with_text/balanced_leeway1/manual_label_balanced.jsonl"
MANUAL2 = "/share_1/users/eddie/RESIZE_SELECTOR/data/ground_truth/data_with_text/balanced_leeway1/manual2_label_balanced.jsonl"

OUT_DIR = Path("/share_1/users/eddie/RESIZE_SELECTOR/data/ground_truth/data_with_text/balanced_leeway1_subsampled")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_jsonl(fp):
    with open(fp, "r") as f:
        return [json.loads(line) for line in f]

def save_jsonl(data, fp):
    with open(fp, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

def subsample(data, fraction):
    n = int(len(data) * fraction)
    return random.sample(data, n)

# Load all data
uivision_data = load_jsonl(UIVISION)
figma_data = load_jsonl(FIGMA)
manual_data = load_jsonl(MANUAL)
manual2_data = load_jsonl(MANUAL2)

fractions = [0.75, 0.5, 0.25]

for frac in fractions:
    tag = f"{int(frac*100)}"

    uiv_sub = subsample(uivision_data, frac)
    figma_sub = subsample(figma_data, frac)

    # Save new files
    save_jsonl(uiv_sub, OUT_DIR / f"uivision_{tag}.jsonl")
    save_jsonl(figma_sub, OUT_DIR / f"figma_{tag}.jsonl")

    # Manual stays untouched (just copy)
    save_jsonl(manual_data, OUT_DIR / f"manual_{tag}.jsonl")
    save_jsonl(manual2_data, OUT_DIR / f"manual2_{tag}.jsonl")

    print(f"Done {tag}% split:")
    print(f"  UIvision: {len(uiv_sub)}")
    print(f"  Figma:    {len(figma_sub)}")
    print(f"  Manual:   {len(manual_data)} (full)")
    print(f"  Manual2:  {len(manual2_data)} (full)")