import json
import argparse
from collections import defaultdict

def analyze_jsonl(path):
    # dictionary keyed by (image_id, instruction)
    # value = list of pred_result values for each trial
    groups = defaultdict(list)

    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            key = (data["image_id"], data["instruction"])
            groups[key].append(data["pred_result"])

    all_true = 0
    all_false = 0
    mixed = 0

    for key, results in groups.items():
        if all(results):
            all_true += 1
        elif not any(results):
            all_false += 1
        else:
            mixed += 1

    return all_true, all_false, mixed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze image_id + instruction pairs in a JSONL file.")
    parser.add_argument("jsonl_path", type=str, help="Path to the JSONL file")
    args = parser.parse_args()

    all_true, all_false, mixed = analyze_jsonl(args.jsonl_path)

    print("Results:")
    print(f"  All trials TRUE:  {all_true}")
    print(f"  All trials FALSE: {all_false}")
    print(f"  Mixed trials:     {mixed}")
