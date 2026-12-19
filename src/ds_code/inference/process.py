"""Collect SageMaker batch-transform scores for the inference pipeline."""
import glob
import os


def collect_scores(pred_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    files = [
        path
        for path in glob.glob(os.path.join(pred_dir, "**", "*"), recursive=True)
        if os.path.isfile(path)
    ]
    summary = os.path.join(output_dir, "summary.txt")
    with open(summary, "w", encoding="utf-8") as handle:
        # Use chr(10) so copies of this script into Lambda seed strings stay valid Python.
        handle.write("files=" + str(len(files)) + chr(10))
    scores = os.path.join(output_dir, "scores.csv")
    for path in files:
        if path.endswith(".out") or path.endswith(".csv"):
            with open(path, encoding="utf-8", errors="ignore") as src:
                with open(scores, "w", encoding="utf-8") as dest:
                    dest.write(src.read())
            break
    return summary, scores if os.path.isfile(scores) else None


if __name__ == "__main__":
    summary, scores = collect_scores(
        "/opt/ml/processing/input/preds", "/opt/ml/processing/output"
    )
    print("processed", os.path.exists(summary), scores)
