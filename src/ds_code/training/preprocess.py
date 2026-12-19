"""Create sklearn Iris CSVs for the SageMaker training processing step."""
import os

from sklearn.datasets import load_iris


def write_iris_csvs(train_dir, output_dir, batch_rows=12):
    import pandas as pd

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    df = load_iris(as_frame=True).frame
    train_path = os.path.join(train_dir, "train.csv")
    batch_path = os.path.join(output_dir, "batch.csv")
    df.to_csv(train_path, index=False)
    df.drop(columns=["target"]).head(batch_rows).to_csv(
        batch_path, index=False, header=False
    )
    return train_path, batch_path


if __name__ == "__main__":
    write_iris_csvs("/opt/ml/processing/train", "/opt/ml/processing/output")
    print("wrote iris train and batch csv")
