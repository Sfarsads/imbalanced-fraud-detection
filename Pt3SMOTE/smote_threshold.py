"""Person 3: SMOTE + decision-threshold tuning, with logistic regression.

Steps:
  1. Load the shared train/test split. The test set is not used again until step 5.
  2. Carve a stratified validation set out of the training data. This happens BEFORE
     SMOTE, so the validation set holds only real transactions.
  3. SMOTE the rest of the training data (fraud and legit become 50/50), then fit
     logistic regression with the same settings as the baseline.
  4. On the validation set, find the threshold that gives the best F1.
  5. Score the test set twice: once at the default 0.5, once at the tuned threshold.

Outputs (repo root):
  results/smote_logreg.json        SMOTE + logistic regression, threshold 0.5
  results/smote_logreg_tuned.json  same model, tuned threshold
  results/*_probs.npy              test-set probabilities, for the shared PR-curve plot
  Pt3SMOTE/threshold_tuning.png    precision/recall/F1 vs threshold (for the report)

Run from anywhere:  python Pt3SMOTE/smote_threshold.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save the figure to a file without opening a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "Baseline"))  # the shared data.py / metrics.py live here
from data import RANDOM_STATE, load_split  # noqa: E402
from metrics import evaluate, save_results  # noqa: E402

VAL_SIZE = 0.2  # fraction of the training set held out for picking the threshold
RESULTS_DIR = REPO / "results"


def best_f1_threshold(y_true, y_prob):
    """Return (threshold, precision, recall, f1) for the cutoff with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision/recall have one extra trailing point (recall=0) with no threshold; drop it.
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(precision[i]), float(recall[i]), float(f1[i])


def plot_threshold_curve(y_true, y_prob, tuned, path):
    """Precision, recall and F1 on the validation set as the threshold moves."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)

    lo, hi = 0.1, 1 - 1e-7  # SMOTE pushes fraud probabilities to ~1, so zoom in there
    keep = (thresholds >= lo) & (thresholds <= hi)
    t = thresholds[keep]

    text, muted, grid = "#191919", "#666666", "#e5e5e5"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.set_xscale("logit")  # spreads out 0.9, 0.99, 0.999, ... evenly
    for values, label, color in [(precision[keep], "Precision", "#257de0"),
                                 (recall[keep], "Recall", "#f47230"),
                                 (f1[keep], "F1", "#00b894")]:
        ax.plot(t, values, color=color, lw=2, label=label)

    for x, label in [(0.5, "default 0.5"), (tuned, f"tuned {tuned:.6f}")]:
        ax.axvline(x, color=muted, lw=1, ls="--")
        ax.annotate(label, (x, 1.02), xycoords=("data", "axes fraction"), ha="center",
                    va="bottom", color=text, fontsize=9)

    ticks = [0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Decision threshold (flag as fraud if probability ≥ threshold)", color=text)
    ax.set_ylabel("Score on validation set", color=text)
    ax.set_title("SMOTE + logistic regression: choosing the threshold", color=text,
                 loc="left", pad=22)
    ax.grid(axis="y", color=grid, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=muted, labelcolor=text, labelsize=9)
    ax.legend(loc="center left", frameon=False, labelcolor=text)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def show(name, m):
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    print(f"  {name:20} precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
          f"f1 {m['f1']:.3f}  pr_auc {m['pr_auc']:.3f}  |  caught {tp}/{tp + fn} frauds, "
          f"{fp} false alarms")


# 1. Shared split (stratified 80/20, scaled Time/Amount, seed 42)
X_train, X_test, y_train, y_test = load_split(REPO / "creditcard.csv")

# 2. Validation set carved from train, before any resampling
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=VAL_SIZE, stratify=y_train, random_state=RANDOM_STATE
)

# 3. SMOTE on the fit part only, then logistic regression
X_res, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_fit, y_fit)
print(f"Fit part:   {int(y_fit.sum())} frauds of {len(y_fit)} rows")
print(f"After SMOTE: {int(y_res.sum())} frauds of {len(y_res)} rows "
      f"({int(y_res.sum()) - int(y_fit.sum())} synthetic)")
print(f"Validation: {int(y_val.sum())} frauds of {len(y_val)} rows (real data, no SMOTE)")

clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
clf.fit(X_res, y_res)

# 4. Pick the threshold on the validation set
val_prob = clf.predict_proba(X_val)[:, 1]
threshold, val_p, val_r, val_f1 = best_f1_threshold(y_val, val_prob)
val_default = evaluate(y_val, val_prob, threshold=0.5)
print(f"\nValidation at 0.5:      precision {val_default['precision']:.3f}  "
      f"recall {val_default['recall']:.3f}  f1 {val_default['f1']:.3f}")
print(f"Validation best F1 at {threshold:.7f}: precision {val_p:.3f}  recall {val_r:.3f}  "
      f"f1 {val_f1:.3f}")
plot_threshold_curve(y_val, val_prob, threshold, HERE / "threshold_tuning.png")

# 5. Test set: same model, two thresholds
test_prob = clf.predict_proba(X_test)[:, 1]
print("\nTest set:")
for name, thr in [("smote_logreg", 0.5), ("smote_logreg_tuned", threshold)]:
    m = evaluate(y_test, test_prob, threshold=thr)
    save_results(name, m, results_dir=RESULTS_DIR, y_prob=test_prob)
    show(name, m)
print(f"\nSaved to {RESULTS_DIR}")
