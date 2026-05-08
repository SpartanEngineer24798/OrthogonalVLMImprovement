import json
import argparse

def analyze_jsonl(path):
    total_not_resized = 0
    pred_true_given_not_resized = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue  # skip empty or whitespace-only lines

            record = json.loads(line)

            was_resized = record.get("was_resized")
            pred_result = record.get("pred_result")

            if was_resized is False:  # adjust if your data uses strings
                total_not_resized += 1
                if pred_result is True:
                    pred_true_given_not_resized += 1

    if total_not_resized == 0:
        print("No lines found where was_resized == false.")
        return

    percentage = (pred_true_given_not_resized / total_not_resized) * 100

    print(f"Total lines with was_resized == false: {total_not_resized}")
    print(
        f"Percentage of those with pred_result == true: "
        f"{percentage:.2f}% ({pred_true_given_not_resized}/{total_not_resized})"
    )

def main():
    parser = argparse.ArgumentParser(
        description="Analyze JSONL file for was_resized == false statistics"
    )
    parser.add_argument(
        "file",
        type=str,
        help="Path to the JSONL file",
    )

    args = parser.parse_args()
    analyze_jsonl(args.file)

if __name__ == "__main__":
    main()
