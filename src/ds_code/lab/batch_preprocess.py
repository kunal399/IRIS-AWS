"""Batch-only iris CSV for the lab inference SageMaker pipeline (no labels, no training)."""
import os

from sklearn.datasets import load_iris


def write_batch_csv(output_dir, batch_rows=12):
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)
    df = load_iris(as_frame=True).frame.drop(columns=["target"]).head(batch_rows)
    path = os.path.join(output_dir, "batch.csv")
    df.to_csv(path, index=False, header=False)
    return path


if __name__ == "__main__":
    write_batch_csv("/opt/ml/processing/output")
    print("wrote iris batch csv")
