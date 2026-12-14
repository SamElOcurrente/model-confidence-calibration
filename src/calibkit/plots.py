from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .metrics import expected_calibration_error, reliability_table  # noqa: E402


def reliability_diagram(curves: dict[str, tuple], path: str, n_bins: int = 15) -> None:
    """curves: {label: (confidence, correct[, weights])}."""
    fig, (ax, hist) = plt.subplots(
        2, 1, figsize=(5, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect")
    for label, args in curves.items():
        t = reliability_table(*args, n_bins=n_bins).dropna()
        ece = expected_calibration_error(*args, n_bins=n_bins)
        ax.plot(t.confidence, t.accuracy, "o-", label=f"{label} (ECE {ece:.3f})")
        hist.bar(t.confidence, t.weight / t.weight.sum(), width=1 / n_bins, alpha=0.4)
    ax.set_ylabel("accuracy")
    ax.legend()
    hist.set_xlabel("confidence")
    hist.set_ylabel("share")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
