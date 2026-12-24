"""Jensen-free exact-mean single-cell transport operator."""

import torch
import torch.nn.functional as F


def exact_mean_transport(
    x0: torch.Tensor,
    mu0: torch.Tensor,
    mu_hat: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Map basal single-cell profiles x0 (mean mu0) to a non-negative anchor distribution
    whose exact population mean equals mu_hat without Jensen clipping distortion.

    For each gene g:
      - Repressed (mu_hat_g <= mu0_g): proportional scaling  x0_g * (mu_hat_g / (mu0_g + eps))
      - Induced   (mu_hat_g >  mu0_g): positive shift        x0_g + (mu_hat_g - mu0_g)

    Guarantees:
      1. Non-negativity: x_anchor >= 0 everywhere whenever x0 >= 0 and mu_hat >= 0.
      2. Exact population mean: E[x_anchor] == mu_hat identically (eliminates ReLU Jensen gap).
      3. Asymmetric variance structure: repressed genes smoothly contract variance toward 0
         as mu_hat -> 0, while induced/unchanged genes retain authentic single-cell variance.

    Args:
        x0: Control single-cell expression tensor of shape [N, G], non-negative.
        mu0: Control pool mean expression tensor of shape [1, G] or [N, G].
        mu_hat: Target non-negative population mean of shape [1, G] or [N, G].
        eps: Small denominator stabilizer.

    Returns:
        Transported single-cell expression anchor tensor of shape [N, G].
    """
    ratio = torch.clamp(mu_hat / (mu0 + eps), max=1.0)
    up_shift = F.relu(mu_hat - mu0)
    return x0 * ratio + up_shift
