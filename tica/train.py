"""Training and cross-validation.

Methods, "Modeling tissue specific chromatin accessibility" and "Evaluation
across tissues and REs".

Both models are trained for 200 epochs with Adam at a learning rate of 1e-5,
in mini-batches of 100 REs, each batch carrying all training samples for
those REs.  Proximal soft-thresholding is applied after every update.  The
epoch with the lowest training loss is kept.

Alpha is chosen by cross-validation before this step, with scikit-learn's
``ElasticNetCV`` (``l1_ratio = 0.5``).  The published values are
alpha = 0.00254 for TICA-P and alpha = 1e-6 for TICA-H.

Generalization across tissues is assessed by leave-one-tissue-out
cross-validation over the 23 tissues.  Openness and expression are
standardized across the **full** sample set before the tissue split, and
alpha is held at the value selected above.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.linear_model import ElasticNetCV

from .model import ElasticLinear


@dataclass
class TrainingResult:
    model: ElasticLinear
    loss_history: list[float] = field(default_factory=list)
    mse_history: list[float] = field(default_factory=list)
    best_epoch: int = -1


def select_alpha(
    features: np.ndarray,
    outcome: np.ndarray,
    alphas=None,
    cv: int = 4,
    l1_ratio: float = 0.5,
    random_state: int = 0,
) -> float:
    """Choose the elastic-net alpha by cross-validated MSE.

    With ``alphas=None`` scikit-learn uses its default path of 40 values
    spaced evenly on a log scale between alpha_max — the smallest alpha
    giving an all-zero solution — and 1e-4 * alpha_max, which is how the
    TICA-P value was chosen.  TICA-H was searched over 0 and four log-spaced
    values from 1e-4 to 1e-7.
    """
    search = ElasticNetCV(
        alphas=alphas, l1_ratio=l1_ratio, cv=cv, random_state=random_state
    )
    search.fit(features, outcome)
    return float(search.alpha_)


def train(
    features: np.ndarray,
    outcome: np.ndarray,
    alpha: float,
    n_re: int,
    n_sample: int,
    learning_rate: float = 1e-5,
    epochs: int = 200,
    batch_res: int = 100,
    device: str = "cpu",
    seed: int = 0,
    verbose: bool = True,
) -> TrainingResult:
    """Fit a TICA model.

    Parameters
    ----------
    features : (n_re * n_sample, n_term) design matrix, REs varying slowest
    outcome : (n_re * n_sample,) accessibility standardized within each RE
    alpha : elastic-net strength; the penalty is
        ``alpha * (||b||_1 + 0.5 * ||b||_2^2)``
    n_re, n_sample : the shape the rows unflatten to
    batch_res : REs per mini-batch (all their samples go together)

    Returns
    -------
    TrainingResult with the model at the lowest-loss epoch.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)

    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(outcome, dtype=torch.float32).reshape(-1, 1)

    model = ElasticLinear(
        n_inputs=x.shape[1],
        learning_rate=learning_rate,
        l1_lambda=alpha,
        l2_lambda=0.5 * alpha,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()

    result = TrainingResult(model=model)
    best_loss, best_state = np.inf, None

    for epoch in range(epochs):
        order = torch.randperm(n_re)
        epoch_loss = epoch_mse = 0.0
        n_batch = 0
        for start in range(0, n_re, batch_res):
            res = order[start : start + batch_res]
            rows = (res[:, None] * n_sample + torch.arange(n_sample)).reshape(-1)
            xb, yb = x[rows].to(dev), y[rows].to(dev)

            optimizer.zero_grad()
            pred = model(xb)
            mse = loss_fn(pred, yb)
            loss = mse + model.l1_reg() + model.l2_reg()
            loss.backward()
            optimizer.step()
            model.soft_threshold()   # proximal step: drives coefficients to 0

            epoch_loss += float(loss)
            epoch_mse += float(mse)
            n_batch += 1

        epoch_loss /= n_batch
        epoch_mse /= n_batch
        result.loss_history.append(epoch_loss)
        result.mse_history.append(epoch_mse)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            result.best_epoch = epoch

        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            nz = int((model.coef_ != 0).sum())
            print(
                f"epoch {epoch:3d}  loss {epoch_loss:.5f}  mse {epoch_mse:.5f}  "
                f"non-zero {nz}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return result


def leave_one_tissue_out(tissues) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Folds for leave-one-tissue-out cross-validation.

    Parameters
    ----------
    tissues : one tissue label per sample column

    Yields
    ------
    (held-out tissue, training sample indices, held-out sample indices)
    """
    tissues = np.asarray(tissues)
    folds = []
    for tissue in sorted(set(tissues.tolist())):
        test = np.flatnonzero(tissues == tissue)
        train_idx = np.flatnonzero(tissues != tissue)
        folds.append((tissue, train_idx, test))
    return folds
