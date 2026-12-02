import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from src.common import FIGS


def plot_confusions(thresholds, test_scores, y_te):
    names = [n for n in test_scores if not n.startswith("Baseline")]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6))
    for ax, n in zip(axs.ravel(), names):
        thr = thresholds[n]
        cm = confusion_matrix(y_te, (test_scores[n] >= thr).astype(int))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=13,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_title(f"{n}\nthr={thr:.2f}", fontsize=9); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred 0", "pred 1"]); ax.set_yticklabels(["true 0", "true 1"])
    for ax in axs.ravel()[len(names):]: ax.axis("off")
    plt.tight_layout(); plt.savefig(FIGS / "confusion_matrices.png", dpi=130); plt.close()
