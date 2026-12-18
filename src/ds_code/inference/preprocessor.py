"""Module for feature preprocessing and transformation.

This module handles the preprocessing of features for the demand prediction model:
1. Cyclic encoding of temporal features (sin/cos transformation)
2. One-hot encoding of categorical features
3. Passthrough of binary features
4. Label transformation for ordinal regression

The preprocessing pipeline ensures features are properly normalized and encoded
for the neural network model.
"""

import logging

import numpy as np
import pandas as pd
import torch
from config import BINARY_COLS, CAT_COLS, CYCLIC_COLS, NUM_CLASSES
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


class CyclicEncoder(BaseEstimator, TransformerMixin):
    """Sine/Cosine Cyclic Transformer for temporal features.

    This encoder transforms cyclic features (like day of week, month, etc.) into
    sine and cosine components to preserve their cyclic nature. For example,
    December (12) is close to January (1) in a yearly cycle, which is not
    captured by standard numerical encoding.

    The transformation uses:
    - sin(2π * value / max_value)
    - cos(2π * value / max_value)

    Attributes:
        columns: List of column names to encode cyclically.
        max_values_: Dictionary mapping column names to their maximum values.
    """

    def __init__(self, columns: list[str]) -> None:
        """Initialize the CyclicEncoder.

        Args:
            columns: List of column names to encode cyclically.
        """
        self.columns = columns
        self.max_values_ = {}

    def fit(self, X: pd.DataFrame, _y=None) -> "CyclicEncoder":
        """Fit the encoder by determining the maximum values for each column.

        Args:
            X: DataFrame containing the columns to be encoded.
            _y: Ignored, present for API compatibility.

        Returns:
            The fitted encoder instance.
        """
        for column_name in self.columns:
            self.max_values_[column_name] = X[column_name].max()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform the columns into sine and cosine components.

        Args:
            X: DataFrame containing the columns to be encoded.

        Returns:
            Transformed DataFrame with original columns replaced by sine/cosine pairs.
        """
        transformed_df = X.copy()
        for column_name in self.columns:
            max_value = self.max_values_[column_name]
            # Create sine and cosine components for cyclic encoding
            transformed_df[f"{column_name}_sin"] = np.sin(
                2 * np.pi * transformed_df[column_name] / max_value
            )
            transformed_df[f"{column_name}_cos"] = np.cos(
                2 * np.pi * transformed_df[column_name] / max_value
            )
            # Remove original column
            transformed_df.drop(columns=[column_name], inplace=True)
        return transformed_df

    def get_feature_names_out(self, _input_features=None) -> list[str]:
        """Get the feature names after transformation.

        Args:
            _input_features: Original feature names (ignored, present for API compatibility).

        Returns:
            List of transformed feature names (column_sin, column_cos pairs).
        """
        feature_names = []
        for column_name in self.columns:
            feature_names.extend([f"{column_name}_sin", f"{column_name}_cos"])
        return feature_names


# pylint: disable=too-many-instance-attributes
class AutoScalerSelector:
    """Automatically selects appropriate scaler for numeric features."""

    def __init__(
        self,
        model_hint: str = "nn",
        bounded: bool = True,
        outlier_heavy: float = 0.01,
        skew_strong: float = 1.0,
        verbose: bool = False,
        ordinal_numeric_cols: list[str] | None = None,
        scale_ordinal_with: str = "minmax",
    ):
        self.model_hint = model_hint
        self.bounded = bounded
        self.outlier_heavy = outlier_heavy
        self.skew_strong = skew_strong
        self.verbose = verbose
        self.ordinal_numeric_cols = ordinal_numeric_cols or []
        self.scale_ordinal_with = scale_ordinal_with
        self.scaler_map_ = {}

    def profile(self, df: pd.DataFrame):
        """Profile numeric columns and assign scalers."""
        for col in df.columns:
            if col in self.ordinal_numeric_cols:
                # Ordinal features use MinMaxScaler
                self.scaler_map_[col] = MinMaxScaler()
            else:
                # Default to StandardScaler for neural networks
                self.scaler_map_[col] = StandardScaler()

    def build_preprocessor(self, remainder: str = "drop") -> ColumnTransformer:
        """Build ColumnTransformer with assigned scalers."""
        transformers = []
        for col, scaler in self.scaler_map_.items():
            transformers.append((f"scaler_{col}", scaler, [col]))
        return ColumnTransformer(transformers=transformers, remainder=remainder)


def build_unified_preprocessor(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    scaler_config: dict | None = None,
    feature_types: dict[str, list[str]] | None = None,
) -> ColumnTransformer:
    """Build unified preprocessing pipeline with automatic numeric scaling.

    Integrates cyclic encoding, categorical encoding, binary passthrough, and
    intelligent numeric scaling based on feature distributions.

    Args:
        df: Training DataFrame for profiling numeric features
        numeric_cols: List of numeric column names. Auto-detected if None.
        scaler_config: Configuration for AutoScalerSelector. Defaults to NN-optimized settings.
        feature_types: Optional dictionary of feature types from metadata.

    Returns:
        ColumnTransformer with all feature types handled appropriately
    """
    # Use feature_types if provided, otherwise fall back to config constants
    if feature_types is not None:
        cyclic_cols = feature_types.get("cyclic", CYCLIC_COLS)
        cat_cols = feature_types.get("categorical", CAT_COLS)
        binary_cols = feature_types.get("binary", BINARY_COLS)
        ordinal_cols = feature_types.get("ordinal", [])
    else:
        cyclic_cols = CYCLIC_COLS
        cat_cols = CAT_COLS
        binary_cols = BINARY_COLS
        ordinal_cols = []

    # Auto-detect numeric columns
    if numeric_cols is None:
        all_feature_cols = set(df.columns) - {"demand", "uuid", "date"}
        known_cols = set(cyclic_cols + cat_cols + binary_cols)
        numeric_cols = list(all_feature_cols - known_cols)

    # Build transformers list
    transformers = []

    # 1. Cyclic features
    if cyclic_cols:
        transformers.append(("cyclic", CyclicEncoder(columns=cyclic_cols), cyclic_cols))

    # 2. Binary features
    if binary_cols:
        transformers.append(("binary", "passthrough", binary_cols))

    # 3. Categorical features
    if cat_cols:
        transformers.append(
            ("categorical", OneHotEncoder(sparse_output=False), cat_cols)
        )

    # 4. Numeric features with auto-scaling
    if numeric_cols:
        config = scaler_config or {}
        auto_scaler = AutoScalerSelector(
            model_hint=config.get("model_hint", "nn"),
            bounded=config.get("bounded", True),
            outlier_heavy=config.get("outlier_heavy", 0.01),
            skew_strong=config.get("skew_strong", 1.0),
            verbose=config.get("verbose", False),
            ordinal_numeric_cols=ordinal_cols,
            scale_ordinal_with="minmax",
        )
        auto_scaler.profile(df[numeric_cols])
        numeric_preprocessor = auto_scaler.build_preprocessor(remainder="drop")
        transformers.append(("numeric", numeric_preprocessor, numeric_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _label_to_levels(
    label: int, num_classes: int, dtype: type = np.float32
) -> np.ndarray:
    """Converts integer class label to extended binary label vector.

    Reference:
    https://github.com/Raschka-research-group/coral-pytorch/blob/main/coral_pytorch/dataset.py

    Args:
        label (int): Class label to be converted into an extended
            binary vector. Should be smaller than num_classes-1.
        num_classes (int): The number of class labels in the dataset. Assumes
            class labels start at 0. Determines the size of the output vector.
        dtype (numpy data type, optional): Data type of the numpy output vector for the
            extended binary labels. Defaults to np.float32.

    Returns:
        np.ndarray: Extended binary label vector with shape (num_classes-1,).
            Type is determined by the `dtype` parameter.

    Raises:
        ValueError: If label is greater than num_classes-1.

    Examples:
        >>> label_to_levels(0, num_classes=5)
        ndarray([0., 0., 0., 0.])
        >>> label_to_levels(1, num_classes=5)
        ndarray([1., 0., 0., 0.])
        >>> label_to_levels(3, num_classes=5)
        ndarray([1., 1., 1., 0.])
        >>> label_to_levels(4, num_classes=5)
        ndarray([1., 1., 1., 1.])
    """
    if not label <= num_classes - 1:
        raise ValueError(
            f"Class label must be smaller or equal to {num_classes - 1} (num_classes-1). Got {label}."
        )

    if isinstance(label, np.ndarray):
        int_label = label.item()
    else:
        int_label = label

    levels = [1] * int_label + [0] * (num_classes - 1 - int_label)
    levels = np.array(levels, dtype=dtype)
    return levels


def levels_from_labelbatch(labels: pd.Series, dtype: type = np.float32) -> np.ndarray:
    """Converts a list of integer class labels to extended binary label
    vectors.

    Reference:
    https://github.com/Raschka-research-group/coral-pytorch/blob/main/coral_pytorch/dataset.py

    Args:
        labels (pd.Series): A pandas Series with integer class labels
            to be converted into extended binary label vectors.
        dtype (numpy data type, optional): Data type of the output vector for the
            extended binary labels. Defaults to np.float32.

    Returns:
        np.ndarray: Array of extended binary label vectors with shape (num_labels, NUM_CLASSES-1).

    Examples:
        >>> levels_from_labelbatch(labels=[2, 1, 4], dtype=np.float32)
        ndarray([[1., 1., 0., 0.],
                [1., 0., 0., 0.],
                [1., 1., 1., 1.]])
    """

    # Cap demand
    labels = labels.where(
        labels <= NUM_CLASSES - 1,
        NUM_CLASSES - 1,
    ).astype(int)

    # Labels -> Levels (Batch)
    levels = []
    for label in labels:
        levels_from_label = _label_to_levels(
            label=label, num_classes=NUM_CLASSES, dtype=dtype
        )
        levels.append(levels_from_label)

    levels = np.stack(levels)
    return levels


def prepare_raw_sequences(
    dataset: pd.DataFrame,
    lookback_days: int = 30,
    forecast_days: int = 4,
) -> list:
    """Prepare time series sequences.

    Creates sliding window sequences from time series data grouped by fleet, seat,
    base, and hour_bin combinations. Each sequence contains historical indices for
    training and future indices for forecasting.

    Args:
        dataset (pd.DataFrame): Pre-sorted DataFrame containing fleet operational data.
            Must include columns: 'fleet', 'seat', 'base', 'hour_bin', 'date'.
            Dataset must be sorted by date before calling this function.
        lookback_days (int, optional): Number of historical days to include in each
            sequence for training. Defaults to 30.
        forecast_days (int, optional): Number of future days to predict. Defaults to 4.

    Returns:
        list: List of dictionaries, each containing:
            - 'hist_indices': List of DataFrame indices for historical data
            - 'future_indices': List of DataFrame indices for future data
            - 'series_id': String identifier for the time series
            - 'future_dates': List of dates corresponding to future indices

    Note:
        Series with insufficient data (< lookback_days + forecast_days + 1) are skipped.
        The series_id is constructed as 'fleet_seat_base_hour_bin'.

        If predicting on day t, the first prediction will be for day t+1.
    """
    logger.info(
        "Starting sequence preparation: lookback=%d days, forecast=%d days",
        lookback_days,
        forecast_days,
    )
    logger.info("Input dataset shape: %s", dataset.shape)

    dataset = dataset.copy()
    dataset["series_id"] = (
        dataset["fleet"].astype(str)
        + "_"
        + dataset["seat"].astype(str)
        + "_"
        + dataset["base"].astype(str)
        + "_"
        + dataset["hour_bin"].astype(str)
    )

    sequences = []
    min_length = lookback_days + forecast_days + 1
    skipped_series = 0
    total_series = 0

    # Optimize: Use groupby instead of filtering for each series
    grouped = dataset.groupby("series_id", sort=False)
    logger.info(
        "Found %d unique time series (fleet_seat_base_hour combinations)", len(grouped)
    )

    for series_id, series_data in grouped:
        total_series += 1

        # Check if series has sufficient data
        if len(series_data) < min_length:
            skipped_series += 1
            continue

        # Optimize: Pre-extract as numpy arrays for faster indexing
        series_indices = series_data.index.values
        series_dates = pd.to_datetime(series_data["date"]).values

        # Adjust range to account for excluded current day
        max_i = len(series_data) - forecast_days - 1

        for i in range(lookback_days, max_i):
            future_start = i + 1
            sequences.append(
                {
                    "series_id": series_id,
                    # "inference_date": pd.to_datetime(series_dates[i]),
                    "hist_indices": series_indices[i - lookback_days : i].tolist(),
                    # "hist_dates": pd.to_datetime(series_dates[i - lookback_days : i]),
                    "future_indices": series_indices[
                        future_start : future_start + forecast_days
                    ].tolist(),
                    "future_dates": pd.to_datetime(
                        series_dates[future_start : future_start + forecast_days]
                    ).tolist(),
                }
            )

    logger.info(
        "Sequence preparation complete: %d total sequences created from %d series",
        len(sequences),
        total_series - skipped_series,
    )
    logger.info(
        "Skipped %d series with insufficient data (< %d rows required)",
        skipped_series,
        min_length,
    )
    logger.info(
        "Average sequences per series: %.1f",
        len(sequences) / max(1, total_series - skipped_series),
    )

    return sequences


def fit_preprocessors(
    train_sequences: list,
    dataset: pd.DataFrame,
    feature_types: dict[str, list[str]] | None = None,
):
    """Fit feature preprocessor and demand scaler on training data only.

    Extracts all indices from training sequences and fits preprocessing components
    to prevent data leakage by ensuring only training data is used for fitting.

    Args:
        train_sequences (list): List of training sequence dictionaries containing
            'hist_indices' and 'future_indices' keys with DataFrame index values.
        dataset (pd.DataFrame): Complete dataset containing all features and demand
            column used for fitting the preprocessors.
        feature_types (dict, optional): Dictionary of feature types from metadata.

    Returns:
        tuple: A tuple containing:
            - preprocessor: Fitted unified feature preprocessor
            - demand_scaler (MinMaxScaler): Fitted scaler for demand normalization

    Note:
        Only data corresponding to indices in train_sequences is used for fitting
        to maintain proper train/validation/test separation.
    """
    logger.info("Fitting preprocessors on %d training sequences", len(train_sequences))

    # Extract all indices from training sequences
    train_indices = set()
    for seq in train_sequences:
        train_indices.update(seq["hist_indices"])
        train_indices.update(seq["future_indices"])

    logger.info(
        "Extracted %d unique training data points from sequences", len(train_indices)
    )

    # Fit feature preprocessor with unified approach
    train_data = dataset.loc[list(train_indices)]
    logger.info(
        "Fitting feature preprocessor on training data shape: %s", train_data.shape
    )
    preprocessor = build_unified_preprocessor(train_data, feature_types=feature_types)
    preprocessor.fit(train_data)

    # Fit demand scaler
    demand_scaler = MinMaxScaler()
    demand_scaler.fit(train_data[["demand"]])
    logger.info(
        "Demand scaler fitted: min=%.2f, max=%.2f",
        demand_scaler.data_min_[0],
        demand_scaler.data_max_[0],
    )

    logger.info("Preprocessor fitting complete")
    return preprocessor, demand_scaler


# pylint: disable=too-many-branches
def _get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Extract feature names from a fitted ColumnTransformer preprocessor.

    Handles nested ColumnTransformers from unified preprocessing including
    numeric scalers, cyclic encoders, and categorical encoders.

    Args:
        preprocessor (ColumnTransformer): Fitted sklearn ColumnTransformer
            containing various feature transformation pipelines.

    Returns:
        list: List of feature names after transformation, including:
            - Cyclic features as '{column}_sin' and '{column}_cos' pairs
            - Binary features with original column names
            - Categorical features with encoded names
            - Numeric features with original column names

    Note:
        This is a private helper function that handles compatibility across
        different scikit-learn versions and transformer configurations.
    """
    try:
        return preprocessor.get_feature_names_out().tolist()
    except AttributeError:
        # Construct from transformers
        feature_names = []
        for name, transformer, columns in preprocessor.transformers_:
            if name == "cyclic":
                for col in columns:
                    feature_names.extend([f"{col}_sin", f"{col}_cos"])
            elif name == "binary":
                feature_names.extend(columns)
            elif name == "categorical":
                if hasattr(transformer, "get_feature_names_out"):
                    feature_names.extend(
                        transformer.get_feature_names_out(columns).tolist()
                    )
                else:
                    for col in columns:
                        n_cats = len(transformer.categories_[columns.index(col)])
                        feature_names.extend([f"{col}_{i}" for i in range(n_cats)])
            elif name == "numeric":
                # Handle nested ColumnTransformer from AutoScalerSelector
                if isinstance(transformer, ColumnTransformer):
                    try:
                        feature_names.extend(
                            transformer.get_feature_names_out().tolist()
                        )
                    except AttributeError:
                        # Fallback: use original column names
                        feature_names.extend(columns)
                else:
                    feature_names.extend(columns)
        return feature_names


def _identify_feature_types(feature_names: list) -> tuple:
    """Categorize features into static and future-known types based on keywords.

    Creates boolean masks to separate features that remain constant over time
    (static) from those that vary and are known for future periods (future-known).
    Static features are identified by containing specific operational keywords.

    Args:
        feature_names (list): List of feature names from the preprocessor output.

    Returns:
        tuple: A tuple containing:
            - static_mask (np.ndarray): Boolean array where True indicates static features
            - future_mask (np.ndarray): Boolean array where True indicates future-known features

    Note:
        Static features are identified by containing any of: 'fleet', 'seat',
        'base', 'timezone', 'hour_bin'. All other features are considered future-known.
    """
    static_keywords = ["fleet", "seat", "base", "timezone", "hour_bin"]

    static_mask = np.array(
        [any(keyword in name for keyword in static_keywords) for name in feature_names]
    )
    future_mask = ~static_mask

    return static_mask, future_mask


def preprocess_sequences(
    raw_sequences: list, dataset: pd.DataFrame, preprocessor, demand_scaler
) -> list:
    """Transform raw sequences into model-ready format using fitted preprocessors.

    Applies feature preprocessing and demand scaling to the entire dataset, then
    extracts and formats sequences for model training/inference with proper
    feature type separation (static vs future features).

    Args:
        raw_sequences (list): List of raw sequence dictionaries containing
            'hist_indices', 'future_indices', 'future_dates', and 'series_id'.
        dataset (pd.DataFrame): Complete dataset with features and demand column.
        preprocessor: Fitted feature preprocessor for transforming input features.
        demand_scaler: Fitted MinMaxScaler for normalizing demand values.

    Returns:
        list: List of processed sequence dictionaries containing:
            - 'hist_demand': Historical demand values as float32 array (lookback_days, 1)
            - 'static_features': Static features as float32 array (extracted from first future index)
            - 'future_features': Future features as float32 array (forecast_days, n_future_features)
            - 'targets': Target levels from demand values for forecasting
            - 'future_dates': Original future dates from raw sequences
            - 'series_id': Original series identifier from raw sequences

    Note:
        Features are automatically categorized into static and future types based
        on feature names using internal helper functions.
    """
    logger.info("Preprocessing %d sequences", len(raw_sequences))

    processed_features = preprocessor.transform(dataset)
    processed_demand = demand_scaler.transform(dataset[["demand"]]).flatten()
    processed_target = levels_from_labelbatch(dataset["demand"], dtype=np.float32)
    static_mask, future_mask = _identify_feature_types(_get_feature_names(preprocessor))

    logger.info(
        "Feature dimensions: %d static features, %d future features",
        static_mask.sum(),
        future_mask.sum(),
    )

    processed_sequences = []
    for seq in raw_sequences:
        hist_demand = (
            processed_demand[seq["hist_indices"]].reshape(-1, 1).astype(np.float32)
        )
        static_features = processed_features[seq["future_indices"][0]][
            static_mask
        ].astype(np.float32)
        future_features = processed_features[seq["future_indices"]][
            :, future_mask
        ].astype(np.float32)
        targets_levels = processed_target[seq["future_indices"]]

        processed_sequences.append(
            {
                "hist_demand": hist_demand,
                "static_features": static_features,
                "future_features": future_features,
                "targets": targets_levels,
                "future_dates": seq["future_dates"],
                "series_id": seq["series_id"],
            }
        )

    logger.info(
        "Sequence preprocessing complete: %d sequences ready", len(processed_sequences)
    )
    return processed_sequences


class TimeSeriesDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for time series forecasting with preprocessed sequences.

    Wraps preprocessed time series sequences for use with PyTorch DataLoader,
    converting numpy arrays to tensors and providing standardized access to
    historical demand, static features, future features, and targets.

    Args:
        sequences (list): List of preprocessed sequence dictionaries containing:
            - 'hist_demand': Historical demand values as numpy array
            - 'static_features': Static features as numpy array
            - 'future_features': Future features as numpy array
            - 'targets': Target values as numpy array

    Returns:
        tuple: When accessed via __getitem__, returns a tuple of PyTorch tensors:
            - hist_demand: Historical demand tensor (enc_len, 1)
            - static_features: Static features tensor (d_static,)
            - future_features: Future features tensor (forecast_horizon, d_future)
            - targets: Target levels tensor (forecast_horizon, NUM_CLASSES-1)

    Example:
        dataset = TimeSeriesDataset(processed_sequences)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    """

    def __init__(self, sequences: list):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        return (
            torch.from_numpy(seq["hist_demand"]),  # (enc_len, 1)
            torch.from_numpy(seq["static_features"]),  # (d_static,)
            torch.from_numpy(seq["future_features"]),  # (forecast_horizon, d_future)
            torch.from_numpy(seq["targets"]),  # (forecast_horizon, NUM_CLASSES-1)
        )
