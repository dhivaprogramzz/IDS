from typing import Tuple, List
from pathlib import Path
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.impute import SimpleImputer


def select_kbest_anova(X: pd.DataFrame, y: pd.Series, k: int = 20) -> Tuple[SelectKBest, List[str]]:
    """Perform ANOVA (f_classif) feature selection using SelectKBest.

    Returns the fitted selector and the list of selected feature names (in X order).
    """
    k = min(k, X.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X, y)
    mask = selector.get_support()
    selected = list(X.columns[mask])
    return selector, selected


def evaluate_k_candidates(X: pd.DataFrame, y: pd.Series, k_candidates: List[int], cv: int = 3, random_state: int = 42):
    """
    Evaluate multiple K candidates using StratifiedKFold CV on the provided (training) data.

    Returns a list of dict rows with K, mean_f1, std_f1, and elapsed seconds.
    """

    results = []
    n_features = X.shape[1]
    k_candidates = sorted([int(k) for k in k_candidates if 1 <= int(k) <= n_features])

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    for k in k_candidates:
        fold_scores = []
        t0 = time.time()

        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Fit fold preprocessing only on the fold-training portion.
            fold_imputer = SimpleImputer(strategy="median")
            X_tr = pd.DataFrame(
                fold_imputer.fit_transform(X_tr),
                columns=X.columns,
                index=X_tr.index,
            )
            X_val = pd.DataFrame(
                fold_imputer.transform(X_val),
                columns=X.columns,
                index=X_val.index,
            )

            # A feature can become constant in one fold even when it is
            # non-constant in the full training set. Remove it using only
            # the fold-training variance before running ANOVA.
            variable_columns = X_tr.columns[X_tr.var(axis=0) > 0]
            X_tr = X_tr[variable_columns]
            X_val = X_val[variable_columns]

            # Fit selector on fold train only
            sel = SelectKBest(score_func=f_classif, k=min(k, len(variable_columns)))
            sel.fit(X_tr, y_tr)

            X_tr_sel = sel.transform(X_tr)
            X_val_sel = sel.transform(X_val)

            # Lightweight classifier for validation
            clf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
            clf.fit(X_tr_sel, y_tr)
            y_pred = clf.predict(X_val_sel)

            _, _, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='weighted', zero_division=0)
            fold_scores.append(float(f1))

        elapsed = time.time() - t0
        mean_f1 = float(np.mean(fold_scores))
        std_f1 = float(np.std(fold_scores))

        results.append({
            'K': k,
            'mean_validation_f1': mean_f1,
            'std_validation_f1': std_f1,
            'selection_time_sec': elapsed
        })

    return results
