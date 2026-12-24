"""Clinical-style evaluation: AUC with bootstrap CI, calibration (ECE), temperature scaling, decile risk score, rule-out."""
import numpy as np
from sklearn.metrics import roc_auc_score

def auc_ci(y, p, n=1000, seed=0):
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

def ece(y, p, bins=10):
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e

def fit_temperature(logits, y):
    """Pick T > 0 minimising negative log-likelihood on validation logits (grid search, simple and robust)."""
    best, best_t = 1e9, 1.0
    for t in np.linspace(0.25, 5, 96):
        p = 1 / (1 + np.exp(-logits / t))
        nll = -np.mean(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7))
        if nll < best:
            best, best_t = nll, t
    return best_t

def decile_score(p_ref, p):
    """Turn probabilities into a 1-10 risk score using deciles of a reference (validation) set."""
    cuts = np.quantile(p_ref, np.linspace(0.1, 0.9, 9))
    return 1 + np.searchsorted(cuts, p, side="right")

def rule_out(y, p, threshold):
    """At a threshold: sensitivity (cancers caught) and share of benign nodules that could avoid follow-up."""
    below = p < threshold
    sens = (~below & (y == 1)).sum() / max((y == 1).sum(), 1)
    benign_ruled_out = (below & (y == 0)).sum() / max((y == 0).sum(), 1)
    return sens, benign_ruled_out

def threshold_for_sensitivity(y, p, target=1.0):
    """Highest threshold that still keeps sensitivity >= target on the given (validation) set."""
    cancers = np.sort(p[y == 1])
    k = int(np.floor((1 - target) * len(cancers)))
    return cancers[k] - 1e-9 if len(cancers) else 0.5

def fit_platt(logits, y):
    """Platt scaling: p = sigmoid(a*logit + b), fitted on validation. Unlike temperature scaling it can also
    shift the scores, which is needed when class weighting has pushed every risk upwards."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logits.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])
