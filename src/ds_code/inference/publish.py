"""Publish a marker after inference post-processing."""
import glob
import os


def publish(summary_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    files = [
        path
        for path in glob.glob(os.path.join(summary_dir, "**", "*"), recursive=True)
        if os.path.isfile(path)
    ]
    path = os.path.join(output_dir, "published.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("published=" + str(len(files)) + chr(10))
    return path


if __name__ == "__main__":
    path = publish("/opt/ml/processing/input/summary", "/opt/ml/processing/output")
    print("published", path)
