"""Module for evaluating model performance and calculating metrics.

This module provides functions to evaluate the ordinal regression model using:
1. Expected Calibration Error (ECE) - measures how well calibrated the probabilities are
2. Brier Score - measures how well calibrated the probabilities are
3. Negative Log-Likelihood (NLL) - measures how well calibrated the probabilities are
4. Precision and Recall at threshold - measures recommendation accuracy

The evaluation is specialized for the demand prediction task where we need to
recommend the right number of crew members based on predicted probabilities.
"""

import logging

import numpy as np
import pandas as pd
from config import NUM_CLASSES, RESPONSE_COL_NAME
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score

# Initialize logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("evaluate")


def _get_uniform_bin_counts(dataframe: pd.DataFrame, n_bins: int = 10) -> list[int]:
    """Gets the count of samples within each uniform probability bin.

    Args:
        dataframe (pd.DataFrame): The predictions DataFrame with column 'prob_of_need'.
        n_bins (int, optional): The number of uniform bins. Defaults to 10.

    Returns:
        list[int]: Sample size of each bin, sorted by bin index.
    """
    eval_df = dataframe.copy()

    # Define evenly-spaced probability bins
    bins = np.linspace(0, 1, n_bins + 1)

    # Bin the model probs
    eval_df["bin"] = pd.cut(eval_df["prob_of_need"], bins=bins, include_lowest=True)

    # Get number of samples in each bin
    bin_counts = eval_df["bin"].value_counts().sort_index()
    return bin_counts


def _calculate_ece(dataframe: pd.DataFrame) -> float:
    """Calculates Expected Calibration Error (ECE).

    ECE measures how well calibrated the model's probability estimates are.
    A perfectly calibrated model would have predictions where:
    - When it predicts 70% probability, the event occurs 70% of the time
    - When it predicts 30% probability, the event occurs 30% of the time

    Lower ECE values indicate better calibration (0 is perfect).

    Args:
        dataframe (pd.DataFrame): DataFrame containing RESPONSE_COL_NAME,
            placement_number, and prob_of_need columns.

    Returns:
        float: Expected Calibration Error (0-1 scale, lower is better).

    Raises:
        AssertionError: If any bin has insufficient sample size (< 50).

    Notes:
        - Uses n_bins = 10 and strategy = 'uniform'.
        - Removes the first bin, (-0.001, ...], if it exists,
          to avoid skewing results as NUM_CLASSES increases.
    """
    eval_df = dataframe.copy()
    n_bins = 10
    strategy = "uniform"

    # Binarize demand
    eval_df["demand_binarized"] = (
        eval_df[RESPONSE_COL_NAME] >= eval_df["placement_number"]
    ).astype(int)

    # Get avg prob and true freq of events in each bin
    prob_true, prob_pred = calibration_curve(
        eval_df["demand_binarized"],
        eval_df["prob_of_need"],
        n_bins=n_bins,
        strategy=strategy,
    )

    # Get sample sizes
    bin_counts = _get_uniform_bin_counts(eval_df, n_bins)

    # Note: calibration_curve() will automatically remove these
    bin_counts = bin_counts[bin_counts > 0]

    # Remove first bin (-0.001, ...] if it exists
    if bin_counts.index[0].left == -0.001:
        bin_counts = np.delete(bin_counts, 0)
        prob_true = np.delete(prob_true, 0)
        prob_pred = np.delete(prob_pred, 0)

    # Check sample sizes
    assert not any(binsize < 50 for binsize in bin_counts), "Insufficient sample size"

    # Calculate ece
    ece = np.sum((bin_counts / np.sum(bin_counts)) * np.abs(prob_pred - prob_true))
    return ece.item()


def _calculate_pr_at_threshold(dataframe: pd.DataFrame, threshold: float) -> tuple:
    """Calculates precision and recall at a specified threshold.

    Args:
        dataframe (pd.DataFrame): DataFrame containing RESPONSE_COL_NAME and prob_of_need columns.
        threshold (float): The decision threshold to calculate precision/recall at.

    Returns:
        tuple: A tuple containing (TP, FP, FN, precision, recall) metrics at the threshold.
    """
    eval_df = dataframe.copy()

    # Apply decision threshold
    eval_df["recs_above_threshold"] = np.where(
        eval_df["prob_of_need"] >= threshold, 1, 0
    )
    # Total recommendations above threshold
    eval_df = (
        eval_df.groupby("sample_nb")
        .agg({"recs_above_threshold": "sum", RESPONSE_COL_NAME: "first"})
        .reset_index()
    )

    # True Positives (Demand Captured by the Model)
    TP = eval_df[[RESPONSE_COL_NAME, "recs_above_threshold"]].min(axis=1).sum()

    # False Positives (Incorrect Recommendations by the Model)
    FP = (
        (eval_df["recs_above_threshold"] - eval_df[RESPONSE_COL_NAME])
        .clip(lower=0)
        .sum()
    )

    # False Negatives (Demand the Model did NOT Identify)
    FN = (
        (eval_df[RESPONSE_COL_NAME] - eval_df["recs_above_threshold"])
        .clip(lower=0)
        .sum()
    )

    # Precision = TP / (TP + FP)
    if (TP + FP) == 0:
        precision = 0
    else:
        precision = (TP / (TP + FP)).item()

    # Recall = TP / (TP + FN) = TP / TOTAL ACTUAL POSITIVES
    if (TP + FN) == 0:
        recall = 0
    else:
        recall = (TP / (TP + FN)).item()

    return TP.item(), FP.item(), FN.item(), precision, recall


def _calculate_auprc(dataframe: pd.DataFrame) -> float:
    """Calculate Area Under the Precision-Recall Curve (AUPRC).

    AUPRC summarizes the tradeoff between precision and recall across all
    thresholds. Higher values indicate better ranking quality — the model
    assigns higher probabilities to actual demand events.

    Args:
        dataframe (pd.DataFrame): DataFrame containing columns:
                - RESPONSE_COL_NAME: actual demand values
                - placement_number: crew placement level being evaluated
                - prob_of_need: predicted probability of needing this placement

    Returns:
        AUPRC on 0-1 scale where higher values indicate better performance.
    """
    eval_df = dataframe.copy()
    eval_df["demand_binarized"] = (
        eval_df[RESPONSE_COL_NAME] >= eval_df["placement_number"]
    ).astype(int)

    return average_precision_score(eval_df["demand_binarized"], eval_df["prob_of_need"])


def _calculate_brier_score(dataframe: pd.DataFrame) -> float:
    """Calculate Brier score for probability calibration assessment.

    The Brier score measures the mean squared difference between predicted
    probabilities and actual binary outcomes. It combines calibration and
    sharpness into a single metric, with perfect predictions scoring 0.

    Args:
        dataframe (pd.DataFrame): DataFrame containing columns:
                - RESPONSE_COL_NAME: actual demand values
                - placement_number: crew placement level being evaluated
                - prob_of_need: predicted probability of needing this placement

    Returns:
        Brier score on 0-1 scale where lower values indicate better calibration.
        Perfect predictions = 0, worst possible = 1.

    Note:
        Brier score = (1/n) * Σ(forecast_probability - actual_outcome)²
    """
    eval_df = dataframe.copy()

    # Convert demand to binary outcome: 1 if demand >= placement level, 0 otherwise
    eval_df["demand_binarized"] = (
        eval_df[RESPONSE_COL_NAME] >= eval_df["placement_number"]
    ).astype(int)

    # Calculate mean squared difference between probabilities and outcomes
    squared_differences = (eval_df["prob_of_need"] - eval_df["demand_binarized"]) ** 2

    return np.mean(squared_differences)


def _calculate_nll(dataframe: pd.DataFrame) -> float:
    """Calculate Negative Log-Likelihood for probability calibration assessment.

    NLL measures how well the predicted probabilities match the actual binary
    outcomes using the logarithmic scoring rule. Lower values indicate better
    calibrated probabilities, with perfect calibration approaching 0.

    Args:
        dataframe (pd.DataFrame): DataFrame containing columns:
                - RESPONSE_COL_NAME: actual demand values
                - placement_number: crew placement level being evaluated
                - prob_of_need: predicted probability of needing this placement

    Returns:
        Negative log-likelihood value where lower values indicate better
        probability calibration. Range is [0, ∞) with 0 being perfect.

    Note:
        NLL = -(1/n) * Σ[y*log(p) + (1-y)*log(1-p)]
        where y is binary outcome and p is predicted probability.
    """
    eval_df = dataframe.copy()

    # Convert demand to binary outcome: 1 if demand >= placement level, 0 otherwise
    eval_df["demand_binarized"] = (
        eval_df[RESPONSE_COL_NAME] >= eval_df["placement_number"]
    ).astype(int)

    # Clip probabilities to prevent log(0) which would cause infinite loss
    clipped_probabilities = np.clip(
        eval_df["prob_of_need"],
        1e-15,  # Minimum probability to avoid log(0)
        1 - 1e-15,  # Maximum probability to avoid log(0)
    )
    binary_outcomes = eval_df["demand_binarized"]

    # Calculate negative log-likelihood using binary cross-entropy formula
    log_likelihood = binary_outcomes * np.log(clipped_probabilities) + (
        1 - binary_outcomes
    ) * np.log(1 - clipped_probabilities)

    return -np.mean(log_likelihood)


def evaluate(
    y_pred_levels: np.ndarray, y_true_labels: np.ndarray, threshold: float = 0.1
) -> dict:
    """Calculate comprehensive evaluation metrics for the demand prediction model.

    This function evaluates three key aspects of model performance:
    1. Calibration: How well predicted probabilities match actual frequencies (ECE, Brier, NLL)
    2. Recommendation accuracy: How well the model identifies actual demand (Precision/Recall)
    3. Decision quality: Performance at a specific probability threshold for operational use

    For crew scheduling, we prioritize high recall (capture most actual demand) while
    maintaining reasonable precision (minimize unnecessary recommendations).

    Args:
        y_pred_levels: Model predictions with shape (num_samples, num_classes-1).
                      Each value represents P(demand >= level) for ordinal regression.
        y_true_labels: Actual demand labels with shape (num_samples,).
                      Integer values representing true demand levels.
        threshold: Decision threshold for making crew recommendations.
                  Lower values increase recall but reduce precision.
                  Defaults to 0.1 (10% probability threshold).

    Returns:
        Dictionary containing comprehensive evaluation metrics:

        Calibration Metrics:
            - ece (float): Expected Calibration Error (0-1, lower is better)
            - brier_score (float): Brier score for probability accuracy (0-1, lower is better)
            - nll (float): Negative log-likelihood for probability quality (0+, lower is better)

        Classification Metrics @ threshold:
            - TP (int): True Positives (correctly recommended crew)
            - FP (int): False Positives (unnecessary recommendations)
            - FN (int): False Negatives (missed demand)
            - precision (float): Precision = TP/(TP+FP)
            - recall (float): Recall = TP/(TP+FN)

    Note:
        All probability-based metrics (ECE, Brier, NLL) assess how well the model's
        confidence estimates match reality, which is crucial for operational decision-making.
    """

    logger.info("Starting model evaluation with threshold: %s", str(threshold))
    logger.info(
        "Predictions shape: %s, Labels shape: %s",
        y_pred_levels.shape,
        y_true_labels.shape,
    )

    # Create df where each row corresponds to a uuid's predicted level
    # probabilities, and the actual true (uncapped) demand.
    eval_df = pd.DataFrame(
        y_pred_levels, columns=[f"prob_{i}" for i in range(1, NUM_CLASSES, 1)]
    )
    eval_df.index.name = "sample_nb"
    eval_df.reset_index(drop=False, inplace=True)
    eval_df[RESPONSE_COL_NAME] = y_true_labels

    # wide->long
    eval_df = eval_df.melt(
        id_vars=["sample_nb", RESPONSE_COL_NAME],
        value_vars=[f"prob_{i}" for i in range(1, NUM_CLASSES, 1)],
        value_name="prob_of_need",
        var_name="placement_number",
    )
    eval_df["placement_number"] = (
        eval_df["placement_number"].str.split("_").str[1].astype(int)
    )

    # Calculate and return metrics
    logger.info("Calculating evaluation metrics")
    metrics = {}
    metrics["ece"] = _calculate_ece(eval_df)
    logger.info("Expected Calibration Error: %.4f", metrics["ece"])

    # Calculate Brier score for probability calibration assessment
    metrics["brier_score"] = _calculate_brier_score(eval_df)
    logger.info("Brier Score: %.4f", metrics["brier_score"])

    # Calculate Negative Log-Likelihood for probability quality assessment
    metrics["nll"] = _calculate_nll(eval_df)
    logger.info("Negative Log Likelihood: %.4f", metrics["nll"])

    # Calculate AUPRC
    metrics["auprc"] = _calculate_auprc(eval_df)
    logger.info("AUPRC: %.4f", metrics["auprc"])

    (
        metrics["TP"],
        metrics["FP"],
        metrics["FN"],
        metrics["precision"],
        metrics["recall"],
    ) = _calculate_pr_at_threshold(eval_df, threshold)

    logger.info(
        "Precision/Recall metrics - TP: %d, FP: %d, FN: %d",
        metrics["TP"],
        metrics["FP"],
        metrics["FN"],
    )
    logger.info(
        "Precision: %.4f, Recall: %.4f",
        metrics["precision"],
        metrics["recall"],
    )
    logger.info("Model evaluation completed")

    return metrics


def evaluate_timeseries(
    y_pred_levels: np.ndarray,
    test_sequences: list,
    dataset: pd.DataFrame,
    threshold: float = 0.1,
    save_path: str = None,
) -> dict:
    """Calculate evaluation metrics for time series forecasting model.

    Evaluates multi-horizon predictions by computing metrics both aggregated
    and per forecast horizon. Optionally saves predictions and actuals.

    Args:
        y_pred_levels: Model predictions with shape (num_sequences, forecast_days, num_classes-1).
                      Each value represents P(demand >= level) for ordinal regression.
        test_sequences: List of test sequence dictionaries containing 'future_indices'.
        dataset: Full dataset containing demand labels.
        threshold: Decision threshold for making crew recommendations.
                  Defaults to 0.1 (10% probability threshold).
        save_path: Optional path to save predictions and actuals parquet file.

    Returns:
        Dictionary containing:
            - overall: Aggregate metrics across all horizons
            - by_horizon: Dict mapping horizon (0-4) to metrics for that horizon
            - predictions_path: Path where predictions were saved (if save_path provided)

    Note:
        Saves predictions/actuals with columns: horizon, y_true, prob_0, prob_1, ..., prob_9
        for generating PR/AUCPR curves.
    """
    logger.info(
        "Starting time series model evaluation with threshold: %s", str(threshold)
    )
    logger.info("Predictions shape: %s", y_pred_levels.shape)

    _, forecast_days, num_classes_minus_1 = y_pred_levels.shape

    # Extract true labels, identifiers, and organize by horizon
    horizons = []
    y_true_labels = []
    y_pred_list = []
    series_ids = []
    dates = []
    uuids = []

    for seq_idx, seq in enumerate(test_sequences):
        for horizon_day, future_idx in enumerate(seq["future_indices"]):
            horizons.append(horizon_day)
            y_true_labels.append(dataset.loc[future_idx, RESPONSE_COL_NAME])
            y_pred_list.append(y_pred_levels[seq_idx, horizon_day, :])
            series_ids.append(seq["series_id"])
            dates.append(seq["future_dates"][horizon_day])
            uuids.append(dataset.loc[future_idx, "uuid"])

    horizons = np.array(horizons)
    y_true_labels = np.array(y_true_labels, dtype=int)
    y_pred_flat = np.array(y_pred_list)

    logger.info(
        "Flattened predictions shape: %s, Labels shape: %s",
        y_pred_flat.shape,
        y_true_labels.shape,
    )

    # Overall metrics
    overall_metrics = evaluate(
        y_pred_levels=y_pred_flat, y_true_labels=y_true_labels, threshold=threshold
    )

    # Per-horizon metrics
    by_horizon = {}
    for h in range(forecast_days):
        mask = horizons == h
        if mask.sum() > 0:
            by_horizon[h] = evaluate(
                y_pred_levels=y_pred_flat[mask],
                y_true_labels=y_true_labels[mask],
                threshold=threshold,
            )
            logger.info(
                "Horizon %d metrics: Precision=%.4f, Recall=%.4f, ECE=%.4f",
                h,
                by_horizon[h]["precision"],
                by_horizon[h]["recall"],
                by_horizon[h]["ece"],
            )

    # Save predictions and actuals if path provided
    if save_path:
        pred_df = pd.DataFrame(
            y_pred_flat,
            columns=[f"prob_{i}" for i in range(1, num_classes_minus_1 + 1)],
        )
        pred_df.insert(0, "uuid", uuids)
        pred_df.insert(1, "series_id", series_ids)
        pred_df.insert(2, "date", dates)
        pred_df.insert(3, "horizon", horizons)
        pred_df.insert(4, "y_true", y_true_labels)
        pred_df.to_parquet(save_path, index=False)
        logger.info("Predictions and actuals saved to: %s", save_path)

    logger.info("Time series model evaluation completed")
    return {
        "overall": overall_metrics,
        "by_horizon": by_horizon,
        "predictions_path": save_path if save_path else None,
    }
