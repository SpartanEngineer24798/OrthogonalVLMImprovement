import json
import argparse
from collections import defaultdict

def analyze_jsonl(path):
    # Dictionary: (image_id, instruction) → list of pred_result values
    groups = defaultdict(list)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)

            key = (record["image_id"], record["instruction"])
            groups[key].append(record.get("pred_result"))

    total_datapoints = len(groups)

    any_true = 0     # at least one pred_result == true
    all_false = 0    # all pred_result == false

    for key, preds in groups.items():
        if any(preds):
            any_true += 1
        if all(not p for p in preds):
            all_false += 1

    # Output results
    print(f"Total datapoints (unique image_id + instruction pairs): {total_datapoints}")
    print(f"Datapoints where ANY pred_result == true: {any_true}")
    print(f"Datapoints where ALL pred_result == false: {all_false}")
    print()
    # Optional: sanity check
    if any_true + all_false != total_datapoints:
        print("WARNING: Some datapoints have mixed or missing values (should not happen).")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze grouped pred_result correctness across multiple resolutions"
    )
    parser.add_argument("file", type=str, help="Path to JSONL file")
    args = parser.parse_args()

    analyze_jsonl(args.file)


if __name__ == "__main__":
    main()
