"""The TICA model: a linear layer fitted with an elastic-net penalty.

Methods, "Modeling tissue specific chromatin accessibility".

The outcome is accessibility standardized within each RE,

    y[r, s] = (O[r, s] - mu[r]) / sigma[r],

and the prediction is a linear combination of the single, pair and (for
TICA-H) triple features.  Training minimizes mean squared error with an
elastic-net penalty, using Adam followed by proximal soft-thresholding of the
weights after each step, which is what drives coefficients exactly to zero.
"""
from __future__ import annotations

import numpy as np
import torch


class ElasticLinear(torch.nn.Module):
    """Linear model with L1 + L2 regularization.

    Parameters
    ----------
    n_inputs : number of features
    learning_rate : Adam step size (1e-5 for both published models)
    l1_lambda, l2_lambda : elastic-net weights; the Methods write the penalty
        as ``alpha * (||b||_1 + 0.5 * ||b||_2^2)``, i.e.
        ``l1_lambda = alpha`` and ``l2_lambda = 0.5 * alpha``
    """

    def __init__(
        self,
        n_inputs: int,
        learning_rate: float = 1e-5,
        l1_lambda: float = 0.05,
        l2_lambda: float = 0.05,
    ):
        super().__init__()
        self.learning_rate = learning_rate
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda
        self.output_layer = torch.nn.Linear(n_inputs, 1)

    def forward(self, x):
        return self.output_layer(x)

    # -- penalty terms ----------------------------------------------------
    def l1_reg(self):
        return self.l1_lambda * self.output_layer.weight.abs().sum()

    def l2_reg(self):
        return self.l2_lambda * self.output_layer.weight.pow(2).sum()

    @torch.no_grad()
    def soft_threshold(self):
        """Proximal soft-thresholding, applied after every Adam update.

            b <- sign(b) * max(|b| - lr * alpha, 0)
        """
        w = self.output_layer.weight
        shrink = self.learning_rate * self.l1_lambda
        w.copy_(torch.sign(w) * torch.clamp(w.abs() - shrink, min=0.0))

    # -- coefficients -----------------------------------------------------
    @property
    def coef_(self) -> np.ndarray:
        return self.output_layer.weight.detach().cpu().numpy().ravel()

    @property
    def intercept_(self) -> float:
        return float(self.output_layer.bias.detach().cpu().numpy().ravel()[0])


def load_coef(model_path: str, n_inputs: int) -> np.ndarray:
    """Read the coefficient vector out of a saved state dict.

    ``n_inputs`` must match the saved model: 18,145 for TICA-P
    (190 + 17,955) and 479,905 for TICA-H.
    """
    model = ElasticLinear(n_inputs=n_inputs)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    return model.coef_


def load_model(model_path: str, n_inputs: int) -> ElasticLinear:
    """Load a trained model, ready for prediction."""
    model = ElasticLinear(n_inputs=n_inputs)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def predict_openness(
    y_hat: np.ndarray, re_mean: np.ndarray, re_sd: np.ndarray
) -> np.ndarray:
    """Put a standardized prediction back on the openness scale.

        O_hat = mu[r] + sigma[r] * y_hat

    Every evaluation and every variant score is computed on this scale, not on
    z.  The variant score dO therefore carries the RE's own standard
    deviation: the model is trained on z-scored accessibility and multiplying
    by sigma simply undoes that transform.
    """
    return re_mean + re_sd * y_hat
