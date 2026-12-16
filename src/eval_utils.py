"""Ortak degerlendirme, capraz dogrulama ve karsilastirma tablosu yardimcilari."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_validate

CLF_SCORING = {
    "f1_macro": "f1_macro",
    "balanced_acc": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

REG_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def _get_selected_feature_count(fitted_pipe: Any, fallback_n: int) -> int:
    """Pipeline icindeki selector varsa secilen oznitelik sayisini dondurur."""
    if hasattr(fitted_pipe, "named_steps") and "selector" in fitted_pipe.named_steps:
        sel = fitted_pipe.named_steps["selector"]
        if hasattr(sel, "get_support"):
            return int(sel.get_support().sum())
        if hasattr(sel, "n_components_"):
            return int(sel.n_components_)
    if hasattr(fitted_pipe, "named_steps") and "prep" in fitted_pipe.named_steps:
        try:
            return int(len(fitted_pipe.named_steps["prep"].get_feature_names_out()))
        except Exception:
            pass
    return fallback_n


def evaluate_classification_suite(
    models: List[Tuple[str, str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: Any,
) -> pd.DataFrame:
    """Siniflandirma modellerini ortak 5-katli CD ve tek seferlik test kumesi ile degerlendirir."""
    rows = []
    for name, subset_label, pipe in models:
        t0 = time.perf_counter()
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=CLF_SCORING,
            return_train_score=True,
            n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test)[:, 1]
        elif hasattr(pipe, "decision_function"):
            y_prob = pipe.decision_function(X_test)
        else:
            y_prob = y_pred

        n_feats = _get_selected_feature_count(pipe, X_train.shape[1])

        rows.append(
            {
                "Model": name,
                "Oznitelik Alt Kumesi": f"{subset_label} ({n_feats})",
                "Egitim F1 (Makro)": f"{cv_res['train_f1_macro'].mean():.4f}",
                "CD F1 (Makro)": f"{cv_res['test_f1_macro'].mean():.4f} ± {cv_res['test_f1_macro'].std():.4f}",
                "CD Dengeli Dogruluk": f"{cv_res['test_balanced_acc'].mean():.4f} ± {cv_res['test_balanced_acc'].std():.4f}",
                "CD ROC-AUC": f"{cv_res['test_roc_auc'].mean():.4f} ± {cv_res['test_roc_auc'].std():.4f}",
                "CD PR-AUC": f"{cv_res['test_pr_auc'].mean():.4f} ± {cv_res['test_pr_auc'].std():.4f}",
                "Test F1 (Makro)": round(float(f1_score(y_test, y_pred, average="macro")), 4),
                "Test Dengeli Dogruluk": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
                "Test ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
                "Test PR-AUC": round(float(average_precision_score(y_test, y_prob)), 4),
                "Sure (sn)": round(elapsed, 2),
            }
        )
    return pd.DataFrame(rows)


def evaluate_regression_suite(
    models: List[Tuple[str, str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: Any,
) -> pd.DataFrame:
    """Regresyon modellerini ortak 5-katli CD ve tek seferlik test kumesi ile degerlendirir."""
    rows = []
    for name, subset_label, pipe in models:
        t0 = time.perf_counter()
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=REG_SCORING,
            return_train_score=True,
            n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        n_feats = _get_selected_feature_count(pipe, X_train.shape[1])

        train_mae = -cv_res["train_mae"]
        cd_mae = -cv_res["test_mae"]
        cd_rmse = -cv_res["test_rmse"]
        cd_r2 = cv_res["test_r2"]

        rows.append(
            {
                "Model": name,
                "Oznitelik Alt Kumesi": f"{subset_label} ({n_feats})",
                "Egitim MAE": f"{train_mae.mean():.3f}",
                "CD MAE (dk)": f"{cd_mae.mean():.3f} ± {cd_mae.std():.3f}",
                "CD RMSE (dk)": f"{cd_rmse.mean():.3f} ± {cd_rmse.std():.3f}",
                "CD R2": f"{cd_r2.mean():.4f} ± {cd_r2.std():.4f}",
                "Test MAE (dk)": round(float(mean_absolute_error(y_test, y_pred)), 3),
                "Test RMSE (dk)": round(float(root_mean_squared_error(y_test, y_pred)), 3),
                "Test R2": round(float(r2_score(y_test, y_pred)), 4),
                "Sure (sn)": round(elapsed, 2),
            }
        )
    return pd.DataFrame(rows)
