"""Score distribution and DET plots."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure  # no pyplot: works headless, no global state
from scipy.special import ndtri

from sv.eval.metrics import compute_eer, get_error_rates

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
DET_TICKS = np.array([0.0002, 0.001, 0.005, 0.02, 0.05, 0.1, 0.2, 0.4])
DET_LIMITS = (0.0001, 0.5)


def new_axes(xlabel: str, ylabel: str, title: str, figsize: tuple[float, float]):
    """Return (figure, axes) with the shared style."""
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.add_subplot()
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def plot_scores(scores, labels, path: Path, bins: int = 100) -> None:
    """Save same- vs. different-speaker score histograms with the EER threshold."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    fpr, fnr, thresholds = get_error_rates(scores, labels)
    threshold = thresholds[np.argmin(np.abs(fpr - fnr))]  # nearest operating point

    fig, ax = new_axes("Cosine Similarity", "Density", "Score Distribution", (7, 4))
    edges = np.histogram_bin_edges(scores, bins)  # shared, so bars are comparable
    for label, name, color in ((0, "Different speaker", BLUE), (1, "Same speaker", ORANGE)):
        # density=True: each class has area 1, whatever its trial count
        ax.hist(scores[labels == label], edges, density=True, histtype="stepfilled",
                facecolor=(color, 0.3), edgecolor=color, linewidth=1.5, label=name)
    ax.axvline(threshold, color=GRAY, linestyle="--", linewidth=1.2,
               label=f"EER threshold ({threshold:.3f})")
    ax.legend(frameon=False)
    save(fig, path)


def plot_det(fpr: np.ndarray, fnr: np.ndarray, path: Path, p_target: float = 0.01,
             c_miss: float = 1.0, c_fa: float = 1.0) -> None:
    """Save a DET curve on normal-deviate axes, marking the EER and minDCF points."""
    eer = compute_eer(fpr, fnr)
    best = np.argmin(c_miss * p_target * fnr + c_fa * (1 - p_target) * fpr)

    def probit(rate):
        return ndtri(np.clip(rate, 1e-7, 1 - 1e-7))  # 0 and 1 map to -inf and +inf

    fig, ax = new_axes("False positive rate (%)", "False negative rate (%)",
                       "DET curve", (5.5, 5.5))
    limits = probit(DET_LIMITS)
    ax.plot(limits, limits, color=GRAY, linestyle=":", linewidth=1)  # FPR = FNR
    ax.plot(probit(fpr), probit(fnr), color=BLUE, linewidth=2)
    ax.plot(probit(eer), probit(eer), "o", color=BLUE, markersize=8,
            markeredgecolor="white", label=f"EER = {100 * eer:.2f}%")
    ax.plot(probit(fpr[best]), probit(fnr[best]), "D", color=ORANGE, markersize=8,
            markeredgecolor="white",
            label=f"minDCF point (FPR {100 * fpr[best]:.2f}%, FNR {100 * fnr[best]:.2f}%)")

    tick_labels = [f"{100 * t:g}" for t in DET_TICKS]
    ax.set_xticks(probit(DET_TICKS), tick_labels)
    ax.set_yticks(probit(DET_TICKS), tick_labels)
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ax.legend(loc="upper right", framealpha=1, edgecolor="none")  # hide the diagonal
    save(fig, path)
