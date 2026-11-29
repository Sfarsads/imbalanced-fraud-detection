"""Person 2: cost-sensitive logistic regression + random undersampling."""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

# Use Person 1's shared code from the Baseline folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Baseline"))
from data import load_split
from metrics import evaluate, save_results

X_train, X_test, y_train, y_test = load_split()


def report(name, model, X_tr, y_tr):
    model.fit(X_tr, y_tr)
    y_prob = model.predict_proba(X_test)[:, 1]   # always score the untouched test set
    metrics = evaluate(y_test, y_prob)
    save_results(name, metrics, y_prob=y_prob)
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})


# Fix 1: class weights (change the penalty).
# "balanced" sets weight = N / (2 * N_class): fraud ~289, normal ~0.5
report("logreg_class_weight",
       LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
       X_train, y_train)

# Fix 2: random undersampling (change the data), TRAIN SET ONLY.
# Keep every training fraud + an equal number of random normals (1:1).
y_arr = np.asarray(y_train)
fraud_idx = np.where(y_arr == 1)[0]
rng = np.random.default_rng(42)
normal_idx = rng.choice(np.where(y_arr == 0)[0], size=len(fraud_idx), replace=False)
keep = np.concatenate([fraud_idx, normal_idx])

X_us = X_train.iloc[keep] if hasattr(X_train, "iloc") else X_train[keep]
y_us = y_arr[keep]
print(f"Undersampled train set: {len(y_us)} rows ({y_us.sum()} fraud)")

report("logreg_undersample",
       LogisticRegression(max_iter=1000, random_state=42),
       X_us, y_us)
