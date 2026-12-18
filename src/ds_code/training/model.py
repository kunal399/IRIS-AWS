"""Module containing neural network model definitions for ordinal
regression."""

import torch
from torch import nn


class CoralLayer(nn.Module):
    """
    https://github.com/Raschka-research-group/coral-pytorch/blob/main/coral_pytorch/layers.py

    Implements CORAL layer described in Cao, Mirjalili, and Raschka (2020)
    *Rank Consistent Ordinal Regression for Neural Networks
       with Application to Age Estimation*
    Pattern Recognition Letters, https://doi.org/10.1016/j.patrec.2020.11.008

    Parameters
    -----------
    size_in : int
        Number of input features for the inputs to the forward method, which
        are expected to have shape=(num_examples, num_features).

    num_classes : int
        Number of classes in the dataset.

    preinit_bias : bool (default=True)
        If true, it will pre-initialize the biases to descending values in
        [0, 1] range instead of initializing it to all zeros. This pre-
        initialization scheme results in faster learning and better
        generalization performance in practice.
    """

    def __init__(
        self, size_in: int, num_classes: int, preinit_bias: bool = True
    ) -> None:
        super().__init__()
        self.size_in, self.size_out = size_in, 1

        self.coral_weights = torch.nn.Linear(self.size_in, 1, bias=False)
        if preinit_bias:
            self.coral_bias = torch.nn.Parameter(
                torch.arange(num_classes - 1, 0, -1).float() / (num_classes - 1)
            )
        else:
            self.coral_bias = torch.nn.Parameter(torch.zeros(num_classes - 1).float())

    def forward(self, x):
        """Computes forward pass.a.

        Parameters
        -----------
        x : torch.tensor, shape=(num_examples, num_features)
            Input features.

        Returns
        -----------
        logits : torch.tensor, shape=(num_examples, num_classes-1)
        """
        return self.coral_weights(x) + self.coral_bias


class ModelWithTemperature(nn.Module):
    """Temperature scaling wrapper for neural network calibration in ordinal regression.

    This wrapper applies temperature scaling to improve the calibration of neural network
    predictions without changing the accuracy. Temperature scaling divides the logits by
    a learned temperature parameter, which adjusts the confidence of the sigmoid-activated
    ordinal regression outputs to better match their actual accuracy.

    In this ordinal regression context, the model outputs logits that are passed through
    sigmoid activation (not softmax) during inference to produce probabilities representing
    P(y > k) for each threshold k, as seen in the predict_proba function in utils.py.

    The temperature parameter is optimized on a validation set to minimize binary
    cross-entropy loss of the calibrated predictions.

    References:
        - Guo et al. "On Calibration of Modern Neural Networks" (2017)
          https://arxiv.org/pdf/1706.04599
        - Implementation reference:
          https://github.com/gpleiss/temperature_scaling/blob/master/temperature_scaling.py

    Attributes:
        model (nn.Module): The base neural network model to be calibrated.
        log_temperature (nn.Parameter): Learnable log-temperature parameter.
    """

    def __init__(self, model: nn.Module):
        """Initialize the temperature scaling wrapper.

        Args:
            model (nn.Module): Pre-trained neural network model to be calibrated.
                              The model should already be trained and ready for inference.
        """
        super().__init__()

        self.model = model
        self.model.eval()  # Set base model to evaluation mode

        # Initialize log-temperature to 0 (exp(0) = 1, so initial temperature = 1)
        # Using log ensures temperature remains strictly positive during optimization
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(self, hist_demand, static_features, future_features):
        """Forward pass through the base model with temperature scaling applied.

        Args:
            hist_demand: Historical demand tensor (batch, encoder_len, 1)
            static_features: Static features tensor (batch, static_dim)
            future_features: Future features tensor (batch, forecast_days, future_dim)

        Returns:
            torch.Tensor: Temperature-scaled logits from the base model.
        """
        # Get raw logits from the base model
        logits = self.model(hist_demand, static_features, future_features)

        # Apply temperature scaling to calibrate the predictions
        return self.temperature_scale(logits)

    def temperature_scale(self, logits):
        """Apply temperature scaling to logits for calibration in ordinal regression.

        Temperature scaling divides logits by the learned temperature parameter,
        which adjusts the "sharpness" of the sigmoid-activated probability distribution
        without changing the predicted ordinal thresholds. In ordinal regression, these
        logits represent P(y > k) for each threshold k after sigmoid activation.

        Args:
            logits (torch.Tensor): Raw logits from the model of shape (batch_size, forecast_days, num_classes-1)
                                  or (batch_size, num_classes-1). These represent ordinal thresholds
                                  before sigmoid activation.

        Returns:
            torch.Tensor: Temperature-scaled logits of the same shape as input.
        """
        # Convert log-temperature to actual temperature (ensures positive value)
        temperature = torch.exp(self.log_temperature)

        # Divide logits by temperature to scale the confidence
        # Broadcasting handles all dimensions automatically
        return logits / temperature

    def set_temperature(self, calib_loader):
        """Optimize the temperature parameter using a calibration dataset for ordinal regression.

        This method finds the optimal temperature value by minimizing binary cross-entropy
        loss on a held-out calibration set. The temperature is optimized using L-BFGS,
        which is effective for single-parameter optimization.

        For ordinal regression with extended binary labels (CORAL format), BCE loss
        is the correct choice as it measures calibration quality of sigmoid-activated
        probabilities for each threshold independently.

        Args:
            calib_loader (torch.utils.data.DataLoader): DataLoader containing calibration
                                                       data for temperature tuning.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.model.eval()

        ce_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.01, max_iter=50)

        # Collect all logits and labels from calibration set
        logits_list = []
        labels_list = []
        with torch.no_grad():
            for hist_demand, static_feat, future_feat, targets in calib_loader:
                hist_demand, static_feat, future_feat, targets = (
                    hist_demand.to(device),
                    static_feat.to(device),
                    future_feat.to(device),
                    targets.to(device),
                )

                # Get raw logits from base model (no temperature scaling yet)
                logits = self.model(hist_demand, static_feat, future_feat)
                logits_list.append(logits)
                labels_list.append(targets)

            logits = torch.cat(logits_list)
            labels = torch.cat(labels_list)

            # Flatten batch and forecast_days dimensions for BCE loss
            num_classes_minus_1 = logits.shape[2]
            logits = logits.reshape(-1, num_classes_minus_1)
            labels = labels.reshape(-1, num_classes_minus_1)

        def closure():
            """Closure function that computes loss and gradients for L-BFGS."""
            optimizer.zero_grad()
            scaled_logits = self.temperature_scale(logits)
            loss = ce_criterion(scaled_logits, labels)
            loss.backward()
            return loss

        optimizer.step(closure)


def _build_pyramid_mlp(
    input_dim: int, hidden: int, n_layers: int, dropout: float
) -> tuple:
    """Build a pyramidal MLP where each layer halves the hidden size.

    Returns (nn.Sequential, output_dim) so callers know the final dimension.
    """
    layers = []
    in_dim = input_dim
    out_dim = hidden
    for _ in range(n_layers):
        layers += [nn.Linear(in_dim, out_dim), nn.Dropout(dropout), nn.LeakyReLU()]
        in_dim = out_dim
        out_dim = max(out_dim // 2, 16)
    return nn.Sequential(*layers), in_dim


class TimeSeriesOrdinalModel(nn.Module):
    """Time-series ordinal regression model with LSTM and static feature fusion.

    Architecture:
    1. LSTM processes historical demand: (batch, encoder_len, 1) -> (batch, lstm_hidden)
    2. Static MLP processes time-invariant features: (batch, static_dim) -> (batch, static_hidden)
    3. Future MLP processes known future features: (batch, future_dim) -> (batch, future_hidden)
    4. LayerNorm normalizes concatenated features before fusion
    5. Fusion MLP combines all: (batch, lstm_hidden + static_hidden + future_hidden) -> (batch, fusion_hidden)
    6. CORAL layer outputs ordinal logits per forecast day: (batch, fusion_hidden) -> (batch, num_classes-1)

    Each branch has an independent hidden size and depth to match its input complexity.

    TODO: Try static embeddings rather than one-hot encoding fleet/seat/base/hour_bin

    Final output: (batch, forecast_days, num_classes-1)
    """

    def __init__(
        self,
        static_dim: int,
        future_dim: int,
        forecast_days: int = 4,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        static_hidden: int = 128,
        static_layers: int = 1,
        future_hidden: int = 128,
        future_layers: int = 1,
        fusion_hidden: int = 128,
        fusion_layers: int = 1,
        num_classes: int = 11,
        static_dropout: float = 0.3,
        future_dropout: float = 0.3,
        fusion_dropout: float = 0.3,
    ):
        super().__init__()
        self.forecast_days = forecast_days

        self.lstm = nn.LSTM(1, lstm_hidden, num_layers=lstm_layers, batch_first=True)

        self.static_mlp, static_out = _build_pyramid_mlp(
            static_dim, static_hidden, static_layers, static_dropout
        )
        self.future_mlp, future_out = _build_pyramid_mlp(
            future_dim, future_hidden, future_layers, future_dropout
        )

        fusion_in = lstm_hidden + static_out + future_out
        self.layer_norm = nn.LayerNorm(fusion_in)
        self.fusion, fusion_out = _build_pyramid_mlp(
            fusion_in, fusion_hidden, fusion_layers, fusion_dropout
        )

        self.coral = CoralLayer(fusion_out, num_classes, preinit_bias=True)

    def forward(self, hist_demand, static_features, future_features):
        """Forward pass.

        Args:
            hist_demand: (batch, encoder_len, 1)
            static_features: (batch, static_dim)
            future_features: (batch, forecast_days, future_dim)

        Returns:
            (batch, forecast_days, num_classes-1)
        """
        _, (h_n, _) = self.lstm(hist_demand)
        enc_state = h_n[-1]

        static_emb = self.static_mlp(static_features)

        probabilities = []
        for t in range(self.forecast_days):
            future_emb = self.future_mlp(future_features[:, t, :])
            fused = torch.cat([enc_state, static_emb, future_emb], dim=1)
            fused = self.layer_norm(fused)
            fused = self.fusion(fused)
            pred = self.coral(fused)
            probabilities.append(pred)

        return torch.stack(probabilities, dim=1)
