"""Module containing loss functions for ordinal regression."""

import torch
from torch.nn.functional import logsigmoid


def coral_loss(
    logits: torch.tensor,
    levels: torch.tensor,
    importance_weights: torch.tensor = None,
    reduction: str = "mean",
) -> torch.tensor:
    """
    https://github.com/Raschka-research-group/coral-pytorch/blob/main/coral_pytorch/losses.py

    Computes the CORAL loss described in Cao, Mirjalili, and Raschka (2020)
    *Rank Consistent Ordinal Regression for Neural Networks
       with Application to Age Estimation*
    Pattern Recognition Letters, https://doi.org/10.1016/j.patrec.2020.11.008

    Parameters
    ----------
    logits : torch.tensor, shape(num_examples, num_classes-1)
        Outputs of the CORAL layer.

    levels : torch.tensor, shape(num_examples, num_classes-1)
        True labels represented as extended binary vectors
        (via `coral_pytorch.dataset.levels_from_labelbatch`).

    importance_weights : torch.tensor, shape=(num_classes-1,) (default=None)
        Optional weights for the different labels in levels.
        A tensor of ones, i.e.,
        `torch.ones(num_classes-1, dtype=torch.float32)`
        will result in uniform weights that have the same effect as None.

    reduction : str or None (default='mean')
        If 'mean' or 'sum', returns the averaged or summed loss value across
        all data points (rows) in logits. If None, returns a vector of
        shape (num_examples,)

    Returns
    ----------
        loss : torch.tensor
        A torch.tensor containing a single loss value (if `reduction='mean'` or '`sum'`)
        or a loss value for each data record (if `reduction=None`).

    Examples
    ----------
    >>> import torch
    >>> from coral_pytorch.losses import coral_loss
    >>> levels = torch.tensor(
    ...    [[1., 1., 0., 0.],
    ...     [1., 0., 0., 0.],
    ...    [1., 1., 1., 1.]])
    >>> logits = torch.tensor(
    ...    [[2.1, 1.8, -2.1, -1.8],
    ...     [1.9, -1., -1.5, -1.3],
    ...     [1.9, 1.8, 1.7, 1.6]])
    >>> coral_loss(logits, levels)
    tensor(0.6920)
    """

    if logits.shape != levels.shape:
        raise ValueError(
            f"Please ensure that logits ({logits.shape}) has the same shape as levels ({levels.shape})."
        )

    # pylint: disable=not-callable
    term1 = logsigmoid(logits) * levels + (logsigmoid(logits) - logits) * (1 - levels)

    if importance_weights is not None:
        term1 *= importance_weights

    val = -torch.sum(term1, dim=1)

    if reduction == "mean":
        loss = torch.mean(val)
    elif reduction == "sum":
        loss = torch.sum(val)
    elif reduction is None:
        loss = val
    else:
        s = f'Invalid value for `reduction`. Should be "mean", "sum", or None. Got {reduction}'
        raise ValueError(s)

    return loss


def timeseries_coral_loss(
    logits: torch.tensor, targets_levels: torch.tensor, reduction: str = "mean"
) -> torch.tensor:
    """CORAL loss for time-series predictions with pre-converted levels.

    Args:
        logits: (batch, forecast_days, num_classes-1) - model outputs
        targets_levels: (batch, forecast_days, num_classes-1) - pre-converted ordinal levels
        reduction: Loss reduction method

    Returns:
        Loss tensor: scalar if reduction != None, else (batch*forecast_days,)
    """
    # Flatten both tensors
    # (batch, forecast_days, num_classes-1) -> (batch*forecast_days, num_classes-1)
    logits_flat = logits.view(-1, logits.size(-1))
    levels_flat = targets_levels.view(-1, targets_levels.size(-1))

    # Apply standard CORAL loss
    return coral_loss(logits_flat, levels_flat, reduction=reduction)
