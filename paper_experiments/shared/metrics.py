"""
Beyond-Accuracy Metrics for SNN Representation Analysis.

All metrics operate on numpy arrays of spike count representations [N, D]
or weight matrices, and return scalar or structured results.
"""

import numpy as np
from scipy import linalg
from scipy.stats import entropy as scipy_entropy
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances


# ─────────────────────────────────────────────
# Representation geometry
# ─────────────────────────────────────────────

def effective_rank(X: np.ndarray, eps: float = 1e-10) -> float:
    """Effective Rank (Roy & Vetterli, 2007): exp(H) where H is entropy
    of normalised singular values. Measures how many dimensions are
    actually used. Range: [1, min(N, D)].
    """
    X_c = X - X.mean(axis=0, keepdims=True)
    sv = linalg.svdvals(X_c)
    sv = sv[sv > eps]
    p = sv / sv.sum()
    return float(np.exp(-np.sum(p * np.log(p + eps))))


def participation_ratio(X: np.ndarray, eps: float = 1e-10) -> float:
    """Participation Ratio: (sum λ_i)^2 / sum λ_i^2.
    Equal to effective rank under a different norm.  Range: [1, min(N, D)].
    """
    X_c = X - X.mean(axis=0, keepdims=True)
    cov = X_c.T @ X_c / max(len(X) - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals, 0, None)
    lam_sum = eigvals.sum()
    lam_sq_sum = (eigvals ** 2).sum()
    if lam_sq_sum < eps:
        return 1.0
    return float(lam_sum ** 2 / lam_sq_sum)


def pca_variance_explained(X: np.ndarray, n_components: int = 20) -> np.ndarray:
    """Cumulative variance explained by first n_components PCs."""
    n = min(n_components, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=n)
    pca.fit(X)
    return np.cumsum(pca.explained_variance_ratio_)


def inter_intra_class_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """Between-class distance / within-class distance.
    Higher = better class separability.
    """
    classes = np.unique(y)
    centroids = np.array([X[y == c].mean(0) for c in classes])
    grand_mean = X.mean(0)

    # Between-class scatter
    between = np.mean([np.linalg.norm(c - grand_mean) ** 2 for c in centroids])

    # Within-class scatter
    within_list = []
    for c in classes:
        Xc = X[y == c]
        if len(Xc) < 2:
            continue
        within_list.append(np.mean(np.linalg.norm(Xc - centroids[c], axis=1) ** 2))
    within = np.mean(within_list) if within_list else 1e-10

    return float(between / (within + 1e-10))


def linear_separability(X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Linear (logistic regression) accuracy — separability proxy.
    Uses a fast solver to keep overhead low.
    """
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=2000, solver='saga', C=1.0, n_jobs=1)
    clf.fit(X_train, y_train)
    return float(clf.score(X_test, y_test))


# ─────────────────────────────────────────────
# Spike-activity metrics
# ─────────────────────────────────────────────

def sparsity(X: np.ndarray, threshold: float = 0.0) -> float:
    """Fraction of neuron-sample pairs with zero (or sub-threshold) activity."""
    return float((X <= threshold).mean())


def dead_neuron_fraction(X: np.ndarray, threshold: float = 1e-4) -> float:
    """Fraction of neurons with mean activity < threshold across all samples."""
    mean_per_neuron = X.mean(axis=0)
    return float((mean_per_neuron < threshold).mean())


def saturated_neuron_fraction(X: np.ndarray, max_rate: float = 0.5) -> float:
    """Fraction of neurons with mean firing rate > max_rate."""
    mean_per_neuron = X.mean(axis=0)
    return float((mean_per_neuron > max_rate).mean())


def firing_rate_stats(X: np.ndarray) -> dict:
    """Full distribution stats for per-neuron mean firing rates."""
    rates = X.mean(axis=0)
    return {
        'mean': float(rates.mean()),
        'std': float(rates.std()),
        'min': float(rates.min()),
        'max': float(rates.max()),
        'median': float(np.median(rates)),
        'p10': float(np.percentile(rates, 10)),
        'p90': float(np.percentile(rates, 90)),
        'dead_frac': float((rates < 1e-4).mean()),
        'saturated_frac': float((rates > 0.5).mean()),
    }


def bimodality_coefficient(X: np.ndarray) -> float:
    """Bimodality Coefficient of the neuron-activity distribution.
    BC = (skewness^2 + 1) / (kurtosis + 3(N-1)^2/((N-2)(N-3))).
    BC > 0.555 suggests bimodal distribution (indicator of good STDP selectivity).
    """
    rates = X.mean(axis=0)
    N = len(rates)
    if N < 4:
        return float('nan')
    mean = rates.mean()
    std = rates.std() + 1e-10
    skew = float(np.mean(((rates - mean) / std) ** 3))
    kurt = float(np.mean(((rates - mean) / std) ** 4))
    # Excess kurtosis correction
    bc = (skew ** 2 + 1) / (kurt + 3 * (N - 1) ** 2 / (max((N - 2) * (N - 3), 1)))
    return float(bc)


# ─────────────────────────────────────────────
# Weight-matrix metrics
# ─────────────────────────────────────────────

def weight_entropy(W: np.ndarray, bins: int = 50) -> float:
    """Entropy of the weight value histogram.
    Higher entropy = more diverse/distributed weights.
    """
    counts, _ = np.histogram(W.ravel(), bins=bins, density=True)
    counts = counts + 1e-10
    counts /= counts.sum()
    return float(-np.sum(counts * np.log(counts)))


def weight_bimodality(W: np.ndarray) -> float:
    """Bimodality coefficient applied to the weight distribution.
    High bimodality in STDP weights → neurons have developed selectivity
    (weights either fully potentiated or fully depressed).
    """
    w = W.ravel()
    N = len(w)
    if N < 4:
        return float('nan')
    mean = w.mean()
    std = w.std() + 1e-10
    skew = float(np.mean(((w - mean) / std) ** 3))
    kurt = float(np.mean(((w - mean) / std) ** 4))
    bc = (skew ** 2 + 1) / (kurt + 3 * (N - 1) ** 2 / (max((N - 2) * (N - 3), 1)))
    return float(bc)


def weight_sparsity(W: np.ndarray, threshold: float = 0.05) -> float:
    """Fraction of weights with |w| < threshold (near-zero = effectively pruned)."""
    return float((np.abs(W) < threshold).mean())


def per_neuron_weight_stats(W: np.ndarray) -> dict:
    """Per-neuron L1 norm and coefficient of variation across input weights.
    Useful for detecting weight collapse: if all neurons have similar norms,
    they have failed to specialise.
    """
    # W shape: [input_dim, hidden_size] for FC, [out_maps, K] for CNN
    if W.ndim == 2:
        norms = np.abs(W).sum(axis=0)  # L1 norm per output neuron
    else:
        norms = np.abs(W.reshape(W.shape[0], -1)).sum(axis=1)
    return {
        'norm_mean': float(norms.mean()),
        'norm_std': float(norms.std()),
        'norm_cv': float(norms.std() / (norms.mean() + 1e-10)),  # coefficient of variation
        'norm_min': float(norms.min()),
        'norm_max': float(norms.max()),
    }


# ─────────────────────────────────────────────
# Energy proxy
# ─────────────────────────────────────────────

def synaptic_operations(spike_counts: np.ndarray, fan_in: int) -> float:
    """PER-NEURON synaptic operations per sample — energy proxy for SNNs.

    SOP_per_neuron = mean spike count per (neuron, sample) * fan_in.

    NOTE: `.mean()` averages over BOTH samples and neurons, so this value does
    NOT scale with layer width — a 64-unit and a 400-unit layer with the same
    per-neuron firing rate return the same number.  Ratios between models of
    equal width are meaningful, but any comparison ACROSS widths must first
    multiply by the layer width to recover the total:

        SOP_total = synaptic_operations(...) * n_neurons

    report/make_energy_pareto.py does exactly this; see Eq. (6) of the paper.
    """
    return float(spike_counts.mean() * fan_in)


# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────

def full_representation_report(X_train: np.ndarray, y_train: np.ndarray,
                                X_test: np.ndarray, y_test: np.ndarray,
                                W: np.ndarray = None) -> dict:
    """Compute all representation metrics and return as a flat dict."""
    report = {}

    # Geometry
    report['effective_rank'] = effective_rank(X_test)
    report['participation_ratio'] = participation_ratio(X_test)
    report['inter_intra_ratio'] = inter_intra_class_ratio(X_test, y_test)
    report['linear_separability'] = linear_separability(X_train, y_train, X_test, y_test)

    # Activity
    fr = firing_rate_stats(X_test)
    report.update({f'fr_{k}': v for k, v in fr.items()})
    report['sparsity'] = sparsity(X_test)
    report['bimodality_coeff'] = bimodality_coefficient(X_test)

    # Weights (if provided)
    if W is not None:
        report['weight_entropy'] = weight_entropy(W)
        report['weight_bimodality'] = weight_bimodality(W)
        report['weight_sparsity'] = weight_sparsity(W)
        wstats = per_neuron_weight_stats(W)
        report.update({f'w_{k}': v for k, v in wstats.items()})

    return report
