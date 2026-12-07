"""Histogram fitting utilities."""

import logging

import numpy as np
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)


def _exponential(x, A, lam):
    return A * np.exp(-x / lam)


def _gaussian(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


_MODELS = {
    "exponential": (_exponential, ["A", r"\lambda"]),
    "gaussian": (_gaussian, ["A", r"\mu", r"\sigma"]),
}

# Parameters shown in the on-canvas text (default: all)
DISPLAY_PARAMS = {
    "gaussian": [r"\mu", r"\sigma"],
}


def _seed_gaussian(x, y):
    """Seed (A, mu, sigma) from the tallest bin and its FWHM."""
    i = int(np.argmax(y))
    above = x[y >= 0.5 * y[i]]
    width = x[1] - x[0] if len(x) > 1 else 1.0
    sigma = max((above.max() - above.min()) / 2.355, width)
    return [y[i], x[i], sigma]


def _fit_gaussian_core(x, y, err, core_sigma, n_iter=10):
    """Iteratively fit a Gaussian to the bins within mu +- core_sigma*sigma."""
    p = _seed_gaussian(x, y)
    pcov = None
    # Keep the window at least ~5 bins wide so narrow peaks remain fittable
    min_half = 2.5 * (x[1] - x[0]) if len(x) > 1 else 0.0
    for _ in range(n_iter):
        half = max(core_sigma * abs(p[2]), min_half)
        lo, hi = p[1] - half, p[1] + half
        m = (x >= lo) & (x <= hi)
        if np.sum(m) < 4:
            logger.warning("Gaussian core fit: only %d bins in window", np.sum(m))
            break
        p_new, pcov = curve_fit(_gaussian, x[m], y[m], p0=p, sigma=err[m],
                                absolute_sigma=True)
        p_new[2] = abs(p_new[2])
        converged = abs(p_new[1] - p[1]) < 1e-3 * p_new[2] and \
            abs(p_new[2] - p[2]) < 1e-3 * p_new[2]
        p = list(p_new)
        if converged:
            break
    if pcov is None:
        raise RuntimeError("no successful core fit iteration")
    half = max(core_sigma * p[2], min_half)
    return np.array(p), pcov, (p[1] - half, p[1] + half)


def fit_histogram(hdata, fit_cfg, hist_cfg):
    """Fit a HistogramData with the configured function.

    Returns (popt, pcov, x_curve, y_curve, param_labels) or None on failure.
    """
    model_func, param_labels = _MODELS[fit_cfg.function]

    centers = hdata.bin_centers
    contents = hdata.bin_contents
    errors = hdata.bin_errors

    # Determine fit range
    x_min = fit_cfg.x_min if fit_cfg.x_min is not None else hist_cfg.x_min
    x_max = fit_cfg.x_max if fit_cfg.x_max is not None else hist_cfg.x_max

    mask = (centers >= x_min) & (centers <= x_max) & (errors > 0)
    if np.sum(mask) < len(param_labels):
        logger.warning("Not enough bins for fit (need >= %d, got %d)",
                       len(param_labels), np.sum(mask))
        return None

    x_fit = centers[mask]
    y_fit = contents[mask]
    sigma = errors[mask]

    p0 = fit_cfg.p0 if fit_cfg.p0 else None
    if p0 is None and fit_cfg.function == "gaussian":
        p0 = _seed_gaussian(x_fit, y_fit)

    try:
        if fit_cfg.function == "gaussian" and fit_cfg.core_sigma:
            popt, pcov, (x_min, x_max) = _fit_gaussian_core(
                x_fit, y_fit, sigma, fit_cfg.core_sigma)
        else:
            popt, pcov = curve_fit(model_func, x_fit, y_fit, p0=p0, sigma=sigma,
                                   absolute_sigma=True)
    except RuntimeError as e:
        logger.warning("Fit failed: %s", e)
        return None

    x_curve = np.linspace(x_min, x_max, 100)
    y_curve = model_func(x_curve, *popt)

    return popt, pcov, x_curve, y_curve, param_labels
