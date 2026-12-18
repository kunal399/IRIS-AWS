"""Training module for PCS short call demand prediction model.

This module implements a training pipeline:
1. Hyperparameter tuning with Optuna on train/val split
2. Retrain best model with early stopping
3. Temperature calibration on validation split
4. Evaluation on held-out test set

The pipeline uses ordinal regression with CORAL loss and temperature scaling
for calibrated probability predictions.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# pylint: disable=wrong-import-position
import json
import logging
import random
import sys

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
from config import (
    BINARY_COLS,
    CAT_COLS,
    CHECKPOINT_FILENAME,
    CONTINUOUS_COLS,
    CYCLIC_COLS,
    DATASET_FILENAME,
    FEATURE_PREPROCESSOR_FILENAME,
    FORECAST_DAYS,
    HAS_GPU,
    IS_LOCAL,
    LOOKBACK_DAYS,
    MODEL_DIR,
    MODEL_FILENAME,
    NUM_CLASSES,
    OUTPUT_DATA_DIR,
    SEED,
    TEST_DATASET_FILENAME,
    TEST_DAYS,
    TRAIN_BATCH_SIZE,
    TRAIN_DATASET_FILENAME,
    TRAIN_NUM_WORKERS,
    TRAINING_DATA_DIR,
    VAL_DATASET_FILENAME,
    VAL_DAYS,
)
from evaluate import evaluate_timeseries
from fe import assemble_features
from loss_fn import timeseries_coral_loss
from model import ModelWithTemperature, TimeSeriesOrdinalModel
from preprocessor import (
    TimeSeriesDataset,
    fit_preprocessors,
    prepare_raw_sequences,
    preprocess_sequences,
)
from torch.utils.data import DataLoader
from utils import EarlyStopping, predict_proba_timeseries, set_seed

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("train")

# Check and log device information
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", device)

# If using GPU, you might also want to log additional information
if device.type == "cuda":
    logger.info("GPU Device Name: %s", torch.cuda.get_device_name(0))
    logger.info("Number of GPUs available: %d", torch.cuda.device_count())
    logger.info(
        "Current GPU Memory Usage: %.2f MB",
        torch.cuda.memory_allocated(0) / 1024**2,
    )

if not IS_LOCAL and os.path.exists("/opt/ml"):
    sys.path.append("/opt/ml/input")
    logger.info("Running in SageMaker environment")
else:
    logger.info("Running in local environment")

logger.info(
    "Using paths - Data: %s, Model: %s",
    str(TRAINING_DATA_DIR).replace("\n", " ").replace("\r", " "),
    str(MODEL_DIR).replace("\n", " ").replace("\r", " "),
)

# Tuning configuration
N_TRIALS = 5 if IS_LOCAL else 70
TUNE_EPOCHS = 20 if IS_LOCAL else 500
TUNE_PATIENCE = 8 if HAS_GPU else 4
TRAIN_EPOCHS = 30 if IS_LOCAL else 500
TRAIN_PATIENCE = 5 if IS_LOCAL else 10


def worker_init_fn(worker_id):
    """Initialize DataLoader worker with deterministic random seeds.

    Args:
        worker_id: Worker process ID assigned by DataLoader
    """
    np.random.seed(SEED + worker_id)
    random.seed(SEED + worker_id)


def get_timeseries_splits(
    dataset: pd.DataFrame,
    val_days: int,
    test_days: int,
    gap_days: int,
):
    """Calculate time series data splits with fixed-size val/test windows and temporal gaps.

    Works backwards from the latest date: test window, gap, val window, gap, then
    everything remaining goes to training. This is the single source of truth for
    the train/val/test date boundaries used across the training pipeline.

    Args:
        dataset: Full dataset with 'date' column
        val_days: Number of days for the validation split
        test_days: Number of days for the test split
        gap_days: Gap days between splits to prevent leakage

    Returns:
        tuple: (train_start, train_end, val_start, val_end, test_start, test_end)
            All dates as pd.Timestamp objects
    """
    dates = pd.to_datetime(dataset["date"])
    latest_date = dates.max()
    earliest_date = dates.min()

    # Work backwards from latest date
    test_start = latest_date - pd.Timedelta(days=test_days)
    gap2_start = test_start - pd.Timedelta(days=gap_days)
    val_start = gap2_start - pd.Timedelta(days=val_days)
    gap1_start = val_start - pd.Timedelta(days=gap_days)
    train_end = gap1_start

    logger.info("\n%s", "=" * 80)
    logger.info(
        "FIXED-SIZE SPLIT: val=%d days, test=%d days, gap=%d days",
        val_days,
        test_days,
        gap_days,
    )
    logger.info("%s", "=" * 80)
    logger.info(
        "Full date range: %s to %s (%d days)",
        earliest_date.date(),
        latest_date.date(),
        (latest_date - earliest_date).days,
    )
    logger.info(
        "Train: %s to %s (%d days)",
        earliest_date.date(),
        train_end.date(),
        (train_end - earliest_date).days,
    )
    logger.info(
        "Gap 1: %s to %s (%d days)", train_end.date(), val_start.date(), gap_days
    )
    logger.info(
        "Validation: %s to %s (%d days)", val_start.date(), gap2_start.date(), val_days
    )
    logger.info(
        "Gap 2: %s to %s (%d days)", gap2_start.date(), test_start.date(), gap_days
    )
    logger.info(
        "Test: %s to %s (%d days)",
        test_start.date(),
        latest_date.date(),
        (latest_date - test_start).days,
    )
    logger.info("%s\n", "=" * 80)

    return earliest_date, train_end, val_start, gap2_start, test_start, latest_date


# pylint: disable=redefined-outer-name
def prepare_sequence_data(
    dataframe: pd.DataFrame, lookback_days: int, forecast_days: int
):
    """Prepare time series sequences for train/val/test splits with proper lookback buffers.

    Args:
        dataframe: Full dataset with date column
        lookback_days: Number of historical days needed for each sequence
        forecast_days: Number of future days to predict

    Returns:
        tuple: (train_sequences, val_sequences, test_sequences)
    """
    (
        train_start,
        train_end,
        val_start,
        val_end,
        test_start,
        test_end,
    ) = get_timeseries_splits(
        dataframe, val_days=VAL_DAYS, test_days=TEST_DAYS, gap_days=forecast_days
    )

    # Train: no lookback buffer needed at start
    train_data = dataframe[dataframe["date"].between(train_start, train_end)]

    # Build the Arize-formatted training export in a SEPARATE frame so train_data
    # (consumed by prepare_raw_sequences below) is not mutated. This export feeds
    # drift analysis, so it keeps ALL pre-sequence features from train_data (the
    # inputs the model sees) plus the wide binary demand levels. Each row is:
    #   {prediction_id, demand, <all engineered features>,
    #    demand_level_1, ..., demand_level_{NUM_CLASSES-1}}
    # where demand_level_k is the cumulative ordinal binary label
    # (1 if capped_demand >= k else 0), matching preprocessor._label_to_levels.
    # Demand is capped at NUM_CLASSES-1 the same way levels_from_labelbatch caps it.
    train_export = train_data.rename(columns={"uuid": "prediction_id"}).copy()
    capped_demand = train_export["demand"].clip(upper=NUM_CLASSES - 1)
    for level in range(1, NUM_CLASSES):
        train_export[f"demand_level_{level}"] = (capped_demand >= level).astype(int)

    train_export.to_parquet(f"{OUTPUT_DATA_DIR}/{TRAIN_DATASET_FILENAME}", index=False)
    # Also emit the train split as JSON Lines (one JSON object per row) alongside
    # the parquet, in the same output location.
    train_jsonl_filename = TRAIN_DATASET_FILENAME.replace(".parquet", ".jsonl")
    train_export.to_json(
        f"{OUTPUT_DATA_DIR}/{train_jsonl_filename}",
        orient="records",
        lines=True,
        date_format="iso",
    )
    train_sequences = prepare_raw_sequences(
        train_data,
        lookback_days=lookback_days,
        forecast_days=forecast_days,
    )

    # Val: add lookback buffer before val_start to ensure complete sequences
    val_buffer_start = val_start - pd.Timedelta(days=lookback_days)
    val_data = dataframe[dataframe["date"].between(val_buffer_start, val_end)]
    val_data.to_parquet(f"{OUTPUT_DATA_DIR}/{VAL_DATASET_FILENAME}", index=False)
    val_all_sequences = prepare_raw_sequences(
        val_data,
        lookback_days=lookback_days,
        forecast_days=forecast_days,
    )
    # Filter to only sequences that start in validation period
    val_sequences = [s for s in val_all_sequences if s["future_dates"][0] >= val_start]

    # Test: add lookback buffer before test_start
    test_buffer_start = test_start - pd.Timedelta(days=lookback_days)
    test_data = dataframe[dataframe["date"].between(test_buffer_start, test_end)]
    test_data.to_parquet(f"{OUTPUT_DATA_DIR}/{TEST_DATASET_FILENAME}", index=False)
    test_all_sequences = prepare_raw_sequences(
        test_data,
        lookback_days=lookback_days,
        forecast_days=forecast_days,
    )
    # Filter to only sequences that start in test period
    test_sequences = [
        s for s in test_all_sequences if s["future_dates"][0] >= test_start
    ]

    return train_sequences, val_sequences, test_sequences


def train_timeseries_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    n_epochs: int = 100,
    patience: int = 10,
):
    """Train time series model with early stopping and checkpoint management.

    Performs full training loop with automatic GPU/CPU placement, early stopping
    based on validation loss, and loads best checkpoint after training completes.

    Args:
        model: PyTorch model accepting (hist_demand, static_features, future_features)
        train_loader: Training data loader with TimeSeriesDataset
        val_loader: Validation data loader for early stopping monitoring
        criterion: Loss function (e.g., timeseries_coral_loss)
        optimizer: Optimizer for parameter updates (e.g., Adam)
        n_epochs: Maximum training epochs. Defaults to 100
        patience: Early stopping patience (epochs without improvement). Defaults to 10.
                  If None, trains for exactly n_epochs without early stopping.

    Returns:
        tuple: (trained_model, best_epoch) where best_epoch is the epoch with lowest val loss

    Note:
        Automatically uses GPU if available. Checkpoint path depends on IS_LOCAL flag.
        Best model is saved via EarlyStopping callback and loaded before returning.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    early_stopping = (
        EarlyStopping(patience=patience, verbose=True) if patience else None
    )

    for epoch in range(n_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for hist_demand, static_feat, future_feat, targets in train_loader:
            # Move batch to device
            hist_demand, static_feat, future_feat, targets = (
                hist_demand.to(device),
                static_feat.to(device),
                future_feat.to(device),
                targets.to(device),
            )
            optimizer.zero_grad()
            outputs = model(hist_demand, static_feat, future_feat)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * hist_demand.size(0)

        train_loss = train_loss / len(train_loader.dataset)

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for hist_demand, static_feat, future_feat, targets in val_loader:
                # Move batch to device
                hist_demand, static_feat, future_feat, targets = (
                    hist_demand.to(device),
                    static_feat.to(device),
                    future_feat.to(device),
                    targets.to(device),
                )
                outputs = model(hist_demand, static_feat, future_feat)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * hist_demand.size(0)

        val_loss = val_loss / len(val_loader.dataset)

        logger.info(
            "Epoch %d/%d - train_loss=%.6f, val_loss=%.6f",
            epoch + 1,
            n_epochs,
            train_loss,
            val_loss,
        )

        # Check early stopping if enabled
        if early_stopping:
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                logger.info("Early stopping triggered at epoch %d", epoch + 1)
                break

    # Load best model from checkpoint if early stopping was used
    if early_stopping:
        checkpoint_path = os.path.join(MODEL_DIR, os.path.basename(CHECKPOINT_FILENAME))
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.to(device)
        return model, early_stopping.best_epoch

    # No early stopping - return final epoch
    return model, n_epochs


# pylint: disable=too-many-statements
def tune_timeseries_model(
    static_dim: int,
    future_dim: int,
    forecast_days: int,
    train_loader: DataLoader,
    es_val_loader: DataLoader,
    hp_val_loader: DataLoader,
    n_trials: int = 30,
    n_epochs: int = 20,
    patience: int = 4,
):
    """Perform hyperparameter optimization using Optuna with TPE sampler and pruning.

    Searches hyperparameter space efficiently using Tree-structured Parzen Estimator
    (TPE) sampler and MedianPruner to terminate unpromising trials early. Each trial
    trains a model with early stopping and evaluates on validation data.

    Args:
        static_dim: Dimension of static features input
        future_dim: Dimension of future features input
        forecast_days: Number of days to forecast
        train_loader: Training data loader for model training
        es_val_loader: Validation loader for early stopping during training
        hp_val_loader: Separate validation loader for final hyperparameter scoring
        n_trials: Number of Optuna trials to run. Defaults to 30
        n_epochs: Maximum epochs per trial. Defaults to 20
        patience: Early stopping patience per trial. Defaults to 4

    Returns:
        dict: Best hyperparameters with keys:
            - lr: Learning rate (float, log scale 0.0003-0.003)
            - lstm_hidden: LSTM hidden dimension (int, [32, 64, 128])
            - lstm_layers: LSTM layer count (int, 1-3)
            - static_hidden: Static MLP first layer size (int, [64, 128, 256, 512])
            - static_layers: Static MLP depth (int, 1-3)
            - future_hidden: Future MLP first layer size (int, [64, 128, 256, 512])
            - future_layers: Future MLP depth (int, 1-4)
            - fusion_hidden: Fusion MLP first layer size (int, [32, 64, 128, 256, 512])
            - fusion_layers: Fusion MLP depth (int, 1-3)
            - static_dropout: Static MLP dropout rate (float, 0.2-0.75)
            - future_dropout: Future MLP dropout rate (float, 0.2-0.75)
            - fusion_dropout: Fusion MLP dropout rate (float, 0.2-0.6)

    Note:
        Uses MedianPruner with 5 startup trials and 3 warmup steps.
        Supports KeyboardInterrupt for manual stopping.
        Each trial uses CORAL loss and Adam optimizer.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def objective(trial):
        """Optuna objective function for single trial evaluation."""
        # Sample hyperparameters
        lr = trial.suggest_float("lr", 0.0003, 0.003, log=True)
        lstm_hidden = trial.suggest_categorical("lstm_hidden", [16, 32, 64])
        lstm_layers = 1
        static_hidden = trial.suggest_categorical("static_hidden", [32, 64, 128])
        static_layers = trial.suggest_int("static_layers", 1, 3)
        future_hidden = trial.suggest_categorical("future_hidden", [32, 64, 128])
        future_layers = trial.suggest_int("future_layers", 1, 3)
        fusion_hidden = trial.suggest_categorical("fusion_hidden", [64, 128, 256])
        fusion_layers = trial.suggest_int("fusion_layers", 1, 2)
        static_dropout = trial.suggest_float("static_dropout", 0.2, 0.5)
        future_dropout = trial.suggest_float("future_dropout", 0.2, 0.5)
        fusion_dropout = trial.suggest_float("fusion_dropout", 0.2, 0.6)

        model = TimeSeriesOrdinalModel(
            static_dim=static_dim,
            future_dim=future_dim,
            forecast_days=forecast_days,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            static_hidden=static_hidden,
            static_layers=static_layers,
            future_hidden=future_hidden,
            future_layers=future_layers,
            fusion_hidden=fusion_hidden,
            fusion_layers=fusion_layers,
            static_dropout=static_dropout,
            future_dropout=future_dropout,
            fusion_dropout=fusion_dropout,
            num_classes=NUM_CLASSES,
        )
        model = model.to(device)
        criterion = timeseries_coral_loss
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Train with pruning and early stopping
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(n_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            for hist_demand, static_feat, future_feat, targets in train_loader:
                hist_demand, static_feat, future_feat, targets = (
                    hist_demand.to(device),
                    static_feat.to(device),
                    future_feat.to(device),
                    targets.to(device),
                )
                optimizer.zero_grad()
                outputs = model(hist_demand, static_feat, future_feat)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * hist_demand.size(0)

            train_loss = train_loss / len(train_loader.dataset)

            # Validation phase
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for hist_demand, static_feat, future_feat, targets in es_val_loader:
                    hist_demand, static_feat, future_feat, targets = (
                        hist_demand.to(device),
                        static_feat.to(device),
                        future_feat.to(device),
                        targets.to(device),
                    )
                    outputs = model(hist_demand, static_feat, future_feat)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item() * hist_demand.size(0)

            val_loss = val_loss / len(es_val_loader.dataset)

            # Report to Optuna for pruning decision
            trial.report(val_loss, epoch)

            # Check if trial should be pruned
            if trial.should_prune():
                logger.debug("Trial %d pruned at epoch %d", trial.number, epoch)
                raise optuna.exceptions.TrialPruned()

            # Early stopping within trial
            if epoch > 0 and val_loss > best_val_loss:
                patience_counter += 1
                if patience_counter >= patience:
                    break
            else:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model checkpoint
                checkpoint_path = os.path.join(
                    MODEL_DIR, os.path.basename(CHECKPOINT_FILENAME)
                )
                torch.save(model.state_dict(), checkpoint_path)

        # Load best model from checkpoint
        checkpoint_path = os.path.join(MODEL_DIR, os.path.basename(CHECKPOINT_FILENAME))
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

        # Evaluate on hyperparameter validation set
        hp_val_score = 0.0
        model.eval()
        with torch.no_grad():
            for hist_demand, static_feat, future_feat, targets in hp_val_loader:
                hist_demand, static_feat, future_feat, targets = (
                    hist_demand.to(device),
                    static_feat.to(device),
                    future_feat.to(device),
                    targets.to(device),
                )
                outputs = model(hist_demand, static_feat, future_feat)
                loss = criterion(outputs, targets)
                hp_val_score += loss.item() * hist_demand.size(0)
        hp_val_score = hp_val_score / len(hp_val_loader.dataset)

        return hp_val_score

    # Create Optuna study with TPE sampler and median pruner
    logger.info("Starting hyperparameter tuning with %d trials", n_trials)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,  # Don't prune first 5 trials
        n_warmup_steps=10 if HAS_GPU else 3,  # Wait 3 epochs before pruning
        interval_steps=3 if HAS_GPU else 1,  # Check pruning every epoch
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=pruner,
    )

    try:
        study.optimize(objective, n_trials=n_trials)
        logger.info("Best trial value: %.4f", study.best_value)
    except KeyboardInterrupt:
        logger.warning("Hyperparameter tuning interrupted by user")

    # Extract best parameters
    params = {
        "lr": study.best_params["lr"],
        "lstm_hidden": study.best_params["lstm_hidden"],
        "lstm_layers": 1,
        "static_hidden": study.best_params["static_hidden"],
        "static_layers": study.best_params["static_layers"],
        "future_hidden": study.best_params["future_hidden"],
        "future_layers": study.best_params["future_layers"],
        "fusion_hidden": study.best_params["fusion_hidden"],
        "fusion_layers": study.best_params["fusion_layers"],
        "static_dropout": study.best_params["static_dropout"],
        "future_dropout": study.best_params["future_dropout"],
        "fusion_dropout": study.best_params["fusion_dropout"],
    }

    return params


# pylint: disable=too-many-statements,redefined-outer-name
def train_pipeline(
    dataset: pd.DataFrame,
    feature_types: dict,
):
    """Execute training pipeline with hyperparameter tuning and temperature scaling.

    1. Optuna hyperparameter tuning on train split
    2. Retrain best model on train split with early stopping on val
    3. Temperature calibration on val split
    4. Evaluate on held-out test set
    5. Save fused metrics + hyperparameters to output

    Args:
        dataset: Full dataset with all features
        feature_types: Dictionary mapping feature type names to column lists
            (categorical, binary, cyclic, continuous, ordinal)

    Returns:
        tuple: (model_with_temp, best_params, test_metrics,
                preprocessor, demand_scaler)
    """
    num_workers = 0 if IS_LOCAL else min(4, int(TRAIN_NUM_WORKERS / 4))

    # Prepare train/val/test sequence splits
    train_sequences, val_sequences, test_sequences = prepare_sequence_data(
        dataframe=dataset,
        lookback_days=LOOKBACK_DAYS,
        forecast_days=FORECAST_DAYS,
    )

    # Fit preprocessors
    preprocessor, demand_scaler = fit_preprocessors(
        train_sequences, dataset, feature_types
    )

    # Apply preprocessors
    train_processed = preprocess_sequences(
        train_sequences, dataset, preprocessor, demand_scaler
    )
    val_processed = preprocess_sequences(
        val_sequences, dataset, preprocessor, demand_scaler
    )
    test_processed = preprocess_sequences(
        test_sequences, dataset, preprocessor, demand_scaler
    )

    # Get sample dimensiosn for model init
    sample = train_processed[0]
    static_dim = sample["static_features"].shape[0]
    future_dim = sample["future_features"].shape[1]

    train_loader = DataLoader(
        TimeSeriesDataset(train_processed),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        TimeSeriesDataset(val_processed),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
        worker_init_fn=worker_init_fn,
    )
    test_loader = DataLoader(
        TimeSeriesDataset(test_processed),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
        worker_init_fn=worker_init_fn,
    )

    # Run Optuna hyperparameter optimization
    params = tune_timeseries_model(
        static_dim=static_dim,
        future_dim=future_dim,
        forecast_days=FORECAST_DAYS,
        train_loader=train_loader,
        es_val_loader=val_loader,
        hp_val_loader=val_loader,
        n_trials=N_TRIALS,
        n_epochs=TUNE_EPOCHS,
        patience=TUNE_PATIENCE,
    )
    with open(f"{MODEL_DIR}/best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    logger.info("Hyperparameters tuned and saved: %s", params)

    # Train model on train split for temperature calibration
    model = TimeSeriesOrdinalModel(
        static_dim=static_dim,
        future_dim=future_dim,
        forecast_days=FORECAST_DAYS,
        lstm_hidden=params["lstm_hidden"],
        lstm_layers=params["lstm_layers"],
        static_hidden=params["static_hidden"],
        static_layers=params["static_layers"],
        future_hidden=params["future_hidden"],
        future_layers=params["future_layers"],
        fusion_hidden=params["fusion_hidden"],
        fusion_layers=params["fusion_layers"],
        static_dropout=params["static_dropout"],
        future_dropout=params["future_dropout"],
        fusion_dropout=params["fusion_dropout"],
        num_classes=NUM_CLASSES,
    )
    criterion = timeseries_coral_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])

    model, _ = train_timeseries_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        n_epochs=TRAIN_EPOCHS,
        patience=TRAIN_PATIENCE,
    )

    # Calibrate temperature on held-out validation set
    model_with_temp = ModelWithTemperature(model)
    model_with_temp.set_temperature(val_loader)
    temperature = model_with_temp.log_temperature.data.clone()
    logger.info(
        "Temperature calibrated on validation set: %.4f",
        torch.exp(temperature).item(),
    )

    # Evaluate model performance on held-out test set
    test_metrics = None
    if len(test_sequences) > 0:
        y_pred_levels = predict_proba_timeseries(model_with_temp, test_loader)
        test_metrics = evaluate_timeseries(
            y_pred_levels=y_pred_levels,
            test_sequences=test_sequences,
            dataset=dataset,
            threshold=0.1,
        )
        logger.info("Test Metrics: %s", test_metrics["overall"])

    # Save metrics and hyperparameters to output for platform visibility
    output_data_path = f"{OUTPUT_DATA_DIR}/data"
    os.makedirs(output_data_path, exist_ok=True)
    metrics_rows = [
        {"type": "hyperparameter", "name": k, "value": v} for k, v in params.items()
    ]
    if test_metrics:
        metrics_rows += [
            {"type": "metric", "name": k, "value": v}
            for k, v in test_metrics["overall"].items()
        ]
    pd.DataFrame(metrics_rows).to_csv(f"{output_data_path}/metrics.csv", index=False)

    return (
        model_with_temp,
        params,
        test_metrics,
        preprocessor,
        demand_scaler,
    )


def main():
    """Execute training pipeline and save production model artifacts.

    Saves:
    - Trained model with temperature scaling (TorchScript)
    - Feature preprocessor and demand scaler (joblib)
    - Best hyperparameters (JSON)
    - Feature type mappings (JSON)
    """
    logger.info("Starting training pipeline")
    set_seed(SEED)
    logger.info("Random seed set to %d", SEED)

    # Limit PyTorch threading to prevent oversubscription
    local_thread_cap = max(1, (os.cpu_count() or 4) // 2)
    sagemaker_thread_cap = max(1, (os.cpu_count() or 4) // 4)
    torch.set_num_threads(local_thread_cap if IS_LOCAL else sagemaker_thread_cap)
    logger.info("PyTorch threads limited to %d", torch.get_num_threads())

    # Load dataset from disk
    logger.info("Loading dataset from %s/%s", TRAINING_DATA_DIR, DATASET_FILENAME)
    raw_dataset = pd.read_parquet(f"{TRAINING_DATA_DIR}/{DATASET_FILENAME}")
    logger.info("Dataset loaded with shape: %s", str(raw_dataset.shape))

    # Define feature type mappings
    feature_types = {
        "categorical": CAT_COLS.copy(),
        "binary": BINARY_COLS.copy(),
        "cyclic": CYCLIC_COLS.copy(),
        "continuous": CONTINUOUS_COLS.copy(),
        "ordinal": [],
    }

    # Generate features if dataset is UUID skeleton only
    if (
        raw_dataset.shape[1] == 2
        and "uuid" in raw_dataset.columns
        and "demand" in raw_dataset.columns
    ):
        logger.info("Generating features from UUID skeleton")
        uuid_skeleton = raw_dataset[["uuid"]].copy()
        features_df, _ = assemble_features(uuid_skeleton)
        dataset = pd.concat([raw_dataset, features_df], axis=1)
        logger.info("Features generated, final shape: %s", str(dataset.shape))
    else:
        dataset = raw_dataset
        logger.info("Using pre-processed dataset with shape: %s", str(dataset.shape))

    # Filter feature types to only include existing columns
    dataset_cols = set(dataset.columns)
    feature_types = {
        k: [c for c in v if c in dataset_cols] for k, v in feature_types.items()
    }
    logger.info(
        "Feature types: %d categorical, %d binary, %d cyclic, %d continuous",
        len(feature_types["categorical"]),
        len(feature_types["binary"]),
        len(feature_types["cyclic"]),
        len(feature_types["continuous"]),
    )

    # Execute training pipeline
    final_model, _, test_metrics, final_prep, final_scaler = train_pipeline(
        dataset, feature_types
    )

    # Save final production artifacts
    logger.info("\n%s", "=" * 80)
    logger.info("Saving final production model artifacts")
    logger.info("%s", "=" * 80)

    # Save preprocessor and scaler
    preprocessor_path = f"{MODEL_DIR}/{FEATURE_PREPROCESSOR_FILENAME}"
    joblib.dump((final_prep, final_scaler), preprocessor_path)
    logger.info("Feature preprocessor saved to: %s", preprocessor_path)

    # Save feature type mappings
    feature_types_path = (
        f"{MODEL_DIR}/{DATASET_FILENAME.replace('.parquet', '_feature_types.json')}"
    )
    with open(feature_types_path, "w", encoding="utf-8") as f:
        json.dump(feature_types, f, indent=2)
    logger.info("Feature types saved to: %s", feature_types_path)

    # Save model as TorchScript
    model_scripted = torch.jit.script(final_model)
    model_scripted.save(os.path.join(MODEL_DIR, MODEL_FILENAME))
    logger.info("Model saved to: %s", os.path.join(MODEL_DIR, MODEL_FILENAME))

    # Log completion summary
    logger.info("\n%s", "=" * 80)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("Test Metrics: %s", test_metrics["overall"] if test_metrics else "N/A")
    logger.info("%s", "=" * 80)


def load_data_from_parquet_on_disk(full_path: str) -> pd.DataFrame:
    """Load dataset from parquet file on disk.

    Args:
        full_path: Absolute path to parquet file

    Returns:
        pd.DataFrame: Loaded dataset
    """
    df = pd.read_parquet(full_path)
    return df


if __name__ == "__main__":
    main()
