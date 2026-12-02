"""Regularized DCCA and TRAIN-fitted canonical directions for diagnostics.

Cholesky whitening has the same canonical singular values as symmetric
whitening. Float64 avoids unstable float32 covariance factorizations. This is
not coordinate-wise cosine similarity, Pearson matching, or an inference layer.
"""
import math
import torch


def covariance_factors(left, right, ridge):
    if left.ndim != 2 or left.shape != right.shape or len(left) < 2:
        raise ValueError('CCA expects paired [N,D] arrays with N >= 2')
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('CCA ridge must be finite and positive')
    left, right = left.double(), right.double()
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise FloatingPointError('Nonfinite CCA input')
    ml, mr = left.mean(0), right.mean(0)
    x, y = left-ml, right-mr
    divisor = len(x)-1
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    ll = torch.linalg.cholesky(x.T @ x/divisor + ridge*eye)
    lr = torch.linalg.cholesky(y.T @ y/divisor + ridge*eye)
    cross = x.T @ y/divisor
    whitened = torch.linalg.solve_triangular(ll, cross, upper=False)
    whitened = torch.linalg.solve_triangular(lr, whitened.T, upper=False).T
    return ml, mr, ll, lr, whitened


def dcca_loss(left, right, ridge=1e-3, components=None):
    components = left.shape[1] if components is None else components
    if not 1 <= components <= left.shape[1]:
        raise ValueError('Invalid number of canonical components')
    *_, cross = covariance_factors(left, right, ridge)
    values = torch.linalg.svdvals(cross)[:components]
    # Mean, rather than sum, keeps the lambda scale independent of output width.
    return -values.mean()


@torch.no_grad()
def fit_canonical(left, right, ridge=1e-3, components=None):
    """Call with TRAIN ONLY; never refit directions on validation or test."""
    ml, mr, ll, lr, cross = covariance_factors(left, right, ridge)
    u, values, vh = torch.linalg.svd(cross, full_matrices=False)
    k = left.shape[1] if components is None else components
    if not 1 <= k <= left.shape[1]:
        raise ValueError('Invalid canonical component count')
    wl = torch.linalg.solve_triangular(ll.T, u[:, :k], upper=True)
    wr = torch.linalg.solve_triangular(lr.T, vh.T[:, :k], upper=True)
    return dict(mean_left=ml.cpu(), mean_right=mr.cpu(),
                weight_left=wl.cpu(), weight_right=wr.cpu(),
                train_regularized_correlations=values[:k].cpu())


@torch.no_grad()
def pearson_in_fixed_directions(left, right, fitted):
    """Evaluate signed correlations, NOT a fresh held-out CCA maximization.

Held-out means/stds here are only descriptive Pearson statistics; they never
change model inference or the canonical directions fitted on TRAIN.
"""
    a = (left.double().cpu()-fitted['mean_left']) @ fitted['weight_left']
    b = (right.double().cpu()-fitted['mean_right']) @ fitted['weight_right']
    a, b = a-a.mean(0), b-b.mean(0)
    denominator = (a.square().sum(0)*b.square().sum(0)).sqrt()
    valid = denominator > 1e-12
    corr = (a*b).sum(0)/denominator.clamp_min(1e-12)
    corr = torch.where(valid, corr.clamp(-1, 1), torch.zeros_like(corr))
    return dict(mean_signed_correlation=float(corr.mean()),
                per_component=corr.tolist(), valid_components=int(valid.sum()), rows=len(a))
