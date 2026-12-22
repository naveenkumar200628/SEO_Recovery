"""Step 7: Local ablation & regularization experiment on cached page_decay_dataset.parquet.

Tests whether removing snapshot/client-fingerprint features, tightening LightGBM
regularization, client-size inverse-sqrt weighting, and blending with Logistic Regression
shrinks the Train-Val gap and improves unseen-client OOF ROC-AUC / Brier / Precision@K.
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import importlib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

base = importlib.import_module("05_train_and_evaluate")

RANDOM_SEED = 42

# Features strictly from time-series behavior + content lifecycle/intent (no snapshot kw/backlinks/model fingerprints)
SNAPSHOT_AND_FINGERPRINT_COLS = {
    "search_volume",
    "competition",
    "competition_level",
    "cpc",
    "backlinks",
    "has_keyword_data",
    "has_backlinks",
    "provider_used",
    "model_used",
    "word_count",
    "char_count",
    "has_word_count",
    "url_char_count",
    "keyword_char_count",
    "category_count",
}


def make_lgb_pipe(cat_cols: list[str], num_cols: list[str], **lgb_params) -> Pipeline:
    prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    defaults = dict(
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=6,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    defaults.update(lgb_params)
    return Pipeline([("prep", prep), ("clf", lgb.LGBMClassifier(**defaults))])


def make_lr_pipe(cat_cols: list[str], num_cols: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat_cols),
        ]
    )
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=RANDOM_SEED))])


def eval_variant(
    name: str,
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    sgkf: StratifiedGroupKFold,
    sample_weight: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    oof = np.zeros(len(y), dtype=float)
    tr_aucs, va_aucs = [], []
    for tr_idx, va_idx in sgkf.split(X, y, groups):
        est = clone(pipe)
        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs["clf__sample_weight"] = sample_weight[tr_idx]
        est.fit(X.iloc[tr_idx], y[tr_idx], **fit_kwargs)
        p_tr = est.predict_proba(X.iloc[tr_idx])[:, 1]
        p_va = est.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = p_va
        tr_aucs.append(roc_auc_score(y[tr_idx], p_tr))
        va_aucs.append(roc_auc_score(y[va_idx], p_va))

    metrics = {
        "variant": name,
        "train_auc": float(np.mean(tr_aucs)),
        "val_auc_mean": float(np.mean(va_aucs)),
        "gap_tr_va": float(np.mean(tr_aucs) - np.mean(va_aucs)),
        "oof_roc_auc": float(roc_auc_score(y, oof)),
        "oof_pr_auc": float(average_precision_score(y, oof)),
        "oof_brier": float(brier_score_loss(y, oof)),
        "p@50": base.precision_at_k(y, oof, 50),
        "p@200": base.precision_at_k(y, oof, 200),
        "p@500": base.precision_at_k(y, oof, 500),
    }
    return metrics, oof


def main() -> None:
    df = pd.read_parquet(base.INPUT_PATH)
    y = df["y_fail"].to_numpy()
    groups = df["client_hash_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)

    # Full features vs cleaned behavioral/lifecycle features
    X_full = base.prepare_matrix(df, base.ALL_FEATURE_COLS)
    num_full = [c for c in base.ALL_FEATURE_COLS if c not in base.CAT_COLS]

    clean_cols = [c for c in base.ALL_FEATURE_COLS if c not in SNAPSHOT_AND_FINGERPRINT_COLS]
    clean_cat = [c for c in base.CAT_COLS if c in clean_cols]
    clean_num = [c for c in clean_cols if c not in clean_cat]
    X_clean = base.prepare_matrix(df, clean_cols)

    # Inverse-sqrt client size weights (mean = 1.0)
    client_counts = df["client_hash_id"].map(df["client_hash_id"].value_counts()).to_numpy()
    inv_sqrt_w = 1.0 / np.sqrt(client_counts)
    inv_sqrt_w = inv_sqrt_w / inv_sqrt_w.mean()

    results = []
    m1, _ = eval_variant("v1: LGBM (All 53 cols, baseline)", make_lgb_pipe(base.CAT_COLS, num_full), X_full, y, groups, sgkf)
    results.append(m1)

    m2, _ = eval_variant(
        "v2: LGBM (Clean 38 cols, no snapshot/fp)",
        make_lgb_pipe(clean_cat, clean_num),
        X_clean,
        y,
        groups,
        sgkf,
    )
    results.append(m2)

    tight_params = dict(
        n_estimators=280,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=200,
        subsample=0.7,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=10.0,
    )
    m3, oof_v3 = eval_variant(
        "v3: LGBM (Clean + Tight Regularization)",
        make_lgb_pipe(clean_cat, clean_num, **tight_params),
        X_clean,
        y,
        groups,
        sgkf,
    )
    results.append(m3)

    m4, oof_v4 = eval_variant(
        "v4: v3 + inv-sqrt Client Weights",
        make_lgb_pipe(clean_cat, clean_num, **tight_params),
        X_clean,
        y,
        groups,
        sgkf,
        sample_weight=inv_sqrt_w,
    )
    results.append(m4)

    _, oof_lr = eval_variant(
        "LR (Clean 38 cols)",
        make_lr_pipe(clean_cat, clean_num),
        X_clean,
        y,
        groups,
        sgkf,
    )
    oof_blend = 0.75 * oof_v3 + 0.25 * oof_lr
    results.append(
        {
            "variant": "v5: Blend (0.75*v3 + 0.25*LR Clean)",
            "train_auc": np.nan,
            "val_auc_mean": np.nan,
            "gap_tr_va": np.nan,
            "oof_roc_auc": float(roc_auc_score(y, oof_blend)),
            "oof_pr_auc": float(average_precision_score(y, oof_blend)),
            "oof_brier": float(brier_score_loss(y, oof_blend)),
            "p@50": base.precision_at_k(y, oof_blend, 50),
            "p@200": base.precision_at_k(y, oof_blend, 200),
            "p@500": base.precision_at_k(y, oof_blend, 500),
        }
    )

    res_df = pd.DataFrame(results)
    print("\n=== Regularization & Feature Cleanup Comparison (5-Fold Client-Grouped CV) ===")
    print(res_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
