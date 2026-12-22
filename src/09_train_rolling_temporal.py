"""Step 9: Multi-month rolling temporal & cross-client validation (2026-04, 2026-05, 2026-06).

Evaluates:
  A. Forward Temporal Split: Train 2026-04 -> Test 2026-05; Train 2026-04+05 -> Test 2026-06
  B. Strict Double Holdout (Unseen Clients AND Unseen Future Month 2026-06)
  C. Feature Set Lift: 60d baseline features vs 90d + spike/mean-reversion features
  D. Probability Calibration & Train-vs-Test gap check
"""

import json
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import DATA_PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, ensure_project_dirs

RANDOM_SEED = 42
INPUT_PATH = DATA_PROCESSED_DIR / "rolling_3m_dataset.parquet"
FIGURES_DIR = OUTPUTS_DIR / "figures"

CAT_COLS = ["content_type", "main_intent", "provider_used", "model_used"]

LOG1P_COLS = {
    "word_count", "char_count",
    "imp_early_30d", "clicks_early_30d",
    "imp_mid_30d", "clicks_mid_30d",
    "imp_prior_30d", "clicks_prior_30d",
    "imp_std_prior_30d", "imp_max_daily_prior_30d",
    "imp_last_7d_prior", "imp_first_7d_prior", "imp_max_last_7d_prior",
    "imp_90d_total",
    "ga4_pageviews_60d", "ga4_sessions_60d", "ga4_engaged_sessions_60d",
    "ga4_engagement_sec_60d", "sessions_organic_60d", "sessions_ai_60d", "scroll_events_60d",
}

NON_FEATURE_COLS = {
    "target_month", "cutoff_date", "client_hash_id", "content_hash_id",
    "imp_target_30d", "clicks_target_30d", "pct_change_target_vs_prior", "y_fail",
}

NEW_90D_SPIKE_COLS = {
    "imp_early_30d", "clicks_early_30d", "avg_pos_early_30d", "ctr_early_30d",
    "imp_90d_total", "imp_momentum_60d_pct", "late_vs_90d_runrate", "prior30_vs_90d_avg",
    "imp_max_daily_prior_30d", "imp_max_last_7d_prior", "imp_cv_prior_30d",
    "spike_ratio_prior_30d", "spike_last7d_vs_90d_avg",
}


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    return float(np.asarray(y_true)[order[:k]].mean())


def rule_baseline(df: pd.DataFrame) -> np.ndarray:
    runrate = df["late_vs_prior_runrate"].fillna(1.0).to_numpy()
    pos = df["avg_pos_prior_30d"].fillna(50.0).to_numpy()
    age = df["content_age_days"].fillna(0.0).to_numpy()
    pos_slip = df["pos_change_last7d_vs_prior"].fillna(0.0).to_numpy()
    pts = (
        (runrate < 0.70).astype(float) * 2.0
        + ((runrate >= 0.70) & (runrate < 0.90)).astype(float) * 1.0
        + (pos > 10.0).astype(float) * 1.0
        + (age >= 180.0).astype(float) * 1.0
        + (pos_slip > 0.5).astype(float) * 1.0
    )
    return np.clip((pts + np.clip(1.0 - runrate, -1.0, 1.0) * 0.1 + 0.1) / 5.2, 0.0, 1.0)


def prepare_X(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = df[cols].copy()
    for c in cols:
        if c in CAT_COLS:
            X[c] = X[c].fillna("Missing").astype(str)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
            if c in LOG1P_COLS:
                X[c] = np.log1p(np.clip(X[c], a_min=0.0, a_max=None))
    return X


def make_lgb(cat_cols: list[str], num_cols: list[str], tight: bool = True) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    params = (
        dict(
            n_estimators=320,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            min_child_samples=200,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=2.0,
            reg_lambda=10.0,
            n_jobs=-1,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
        if tight
        else dict(
            n_estimators=350,
            learning_rate=0.04,
            max_depth=6,
            num_leaves=31,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            n_jobs=-1,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
    )
    return Pipeline([("prep", prep), ("clf", lgb.LGBMClassifier(**params))])


def make_lr(cat_cols: list[str], num_cols: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat_cols),
        ]
    )
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=RANDOM_SEED))])


def client_inv_sqrt_weights(df: pd.DataFrame) -> np.ndarray:
    counts = df["client_hash_id"].map(df["client_hash_id"].value_counts()).to_numpy()
    w = 1.0 / np.sqrt(counts)
    return w / w.mean()


def eval_scores(name: str, y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    return {
        "model": name,
        "base_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds)),
        "brier": float(brier_score_loss(y_true, probs)),
        "p@50": precision_at_k(y_true, probs, 50),
        "p@200": precision_at_k(y_true, probs, 200),
        "p@500": precision_at_k(y_true, probs, 500),
        "p@1000": precision_at_k(y_true, probs, 1000),
    }


def main() -> None:
    ensure_project_dirs()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_PATH)
    all_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    cols_60d = [c for c in all_cols if c not in NEW_90D_SPIKE_COLS]

    print("=== Cohort Summary ===")
    print(
        df.groupby("target_month")
        .agg(n_pages=("y_fail", "size"), n_clients=("client_hash_id", "nunique"), fail_rate=("y_fail", "mean"))
        .round(4)
        .to_string()
    )

    df_04 = df[df["target_month"] == "2026-04"].reset_index(drop=True)
    df_05 = df[df["target_month"] == "2026-05"].reset_index(drop=True)
    df_0405 = df[df["target_month"].isin(["2026-04", "2026-05"])].reset_index(drop=True)
    df_06 = df[df["target_month"] == "2026-06"].reset_index(drop=True)

    # 1. Temporal Split A: Train 2026-04 -> Test 2026-05
    print("\n=== 1. Forward Temporal Holdout: Train 2026-04 -> Test 2026-05 ===")
    num_all = [c for c in all_cols if c not in CAT_COLS]
    m_0405 = make_lgb(CAT_COLS, num_all, tight=True)
    w_04 = client_inv_sqrt_weights(df_04)
    m_0405.fit(prepare_X(df_04, all_cols), df_04["y_fail"].to_numpy(), clf__sample_weight=w_04)
    p_05_lgb = m_0405.predict_proba(prepare_X(df_05, all_cols))[:, 1]
    p_05_rule = rule_baseline(df_05)
    t1 = pd.DataFrame([
        eval_scores("Rule Baseline (2026-05)", df_05["y_fail"].to_numpy(), p_05_rule),
        eval_scores("LGBM Tight + 90d Spike (2026-05)", df_05["y_fail"].to_numpy(), p_05_lgb),
    ])
    print(t1.round(4).to_string(index=False))

    # 2. Temporal Split B: Train 2026-04+05 -> Test strictly future 2026-06
    print("\n=== 2. Forward Temporal Holdout: Train 2026-04+05 -> Test Unseen Future 2026-06 ===")
    X_0405 = prepare_X(df_0405, all_cols)
    y_0405 = df_0405["y_fail"].to_numpy()
    w_0405 = client_inv_sqrt_weights(df_0405)

    X_06 = prepare_X(df_06, all_cols)
    y_06 = df_06["y_fail"].to_numpy()

    lr = make_lr(CAT_COLS, num_all)
    lr.fit(X_0405, y_0405)
    p_06_lr = lr.predict_proba(X_06)[:, 1]

    num_60 = [c for c in cols_60d if c not in CAT_COLS]
    lgb_60 = make_lgb(CAT_COLS, num_60, tight=True)
    lgb_60.fit(prepare_X(df_0405, cols_60d), y_0405, clf__sample_weight=w_0405)
    p_06_lgb60 = lgb_60.predict_proba(prepare_X(df_06, cols_60d))[:, 1]

    lgb_90 = make_lgb(CAT_COLS, num_all, tight=True)
    lgb_90.fit(X_0405, y_0405, clf__sample_weight=w_0405)
    p_06_lgb90 = lgb_90.predict_proba(X_06)[:, 1]
    tr_auc_0405 = roc_auc_score(y_0405, lgb_90.predict_proba(X_0405)[:, 1])

    t2 = pd.DataFrame([
        eval_scores("Rule Baseline (2026-06)", y_06, rule_baseline(df_06)),
        eval_scores("Logistic Regression (2026-06)", y_06, p_06_lr),
        eval_scores("LGBM Tight 60d cols (2026-06)", y_06, p_06_lgb60),
        eval_scores("LGBM Tight + 90d Spike (2026-06)", y_06, p_06_lgb90),
    ])
    print(t2.round(4).to_string(index=False))
    print(f"Train ROC-AUC (2026-04+05): {tr_auc_0405:.4f} | Test ROC-AUC (2026-06): {roc_auc_score(y_06, p_06_lgb90):.4f} | Gap: {tr_auc_0405 - roc_auc_score(y_06, p_06_lgb90):+.4f}")

    # 3. Strict Double Holdout: Unseen Future Month (2026-06) AND Unseen Clients (5-Fold Group CV)
    print("\n=== 3. Double Holdout (Unseen Clients AND Unseen Month 2026-06) ===")
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_double = np.zeros(len(df_06), dtype=float)
    tr_aucs, va_aucs = [], []

    # Group folds on 2026-06 clients, train ONLY on 2026-04+05 rows of non-val clients
    for _, val_06_idx in sgkf.split(X_06, y_06, df_06["client_hash_id"].to_numpy()):
        val_clients = set(df_06.iloc[val_06_idx]["client_hash_id"].unique())
        tr_mask = ~df_0405["client_hash_id"].isin(val_clients)
        X_tr_d = X_0405.loc[tr_mask]
        y_tr_d = y_0405[tr_mask.to_numpy()]
        w_tr_d = client_inv_sqrt_weights(df_0405.loc[tr_mask])

        est = clone(lgb_90)
        est.fit(X_tr_d, y_tr_d, clf__sample_weight=w_tr_d)
        p_tr_d = est.predict_proba(X_tr_d)[:, 1]
        p_va_d = est.predict_proba(X_06.iloc[val_06_idx])[:, 1]
        oof_double[val_06_idx] = p_va_d
        tr_aucs.append(roc_auc_score(y_tr_d, p_tr_d))
        va_aucs.append(roc_auc_score(y_06[val_06_idx], p_va_d))

    double_res = eval_scores("LGBM Double Holdout (Unseen Clients + Future 2026-06)", y_06, oof_double)
    print(pd.DataFrame([double_res]).round(4).to_string(index=False))
    print(f"Double-Holdout Mean Train AUC: {np.mean(tr_aucs):.4f} | Mean Val AUC: {np.mean(va_aucs):.4f} | Gap: {np.mean(tr_aucs) - np.mean(va_aucs):+.4f}")

    # 4. Feature Importances on final 2026-04+05 model
    clf = lgb_90.named_steps["clf"]
    feat_names = num_all + CAT_COLS
    imp = (
        pd.DataFrame({"feature": feat_names, "gain_importance": clf.booster_.feature_importance(importance_type="gain")})
        .sort_values("gain_importance", ascending=False)
        .head(15)
    )
    print("\n=== 4. Top 15 Gain Importances (Trained on 2026-04+05) ===")
    print(imp.round(1).to_string(index=False))

    # Save rolling model & outputs
    final_full = make_lgb(CAT_COLS, num_all, tight=True)
    final_full.fit(prepare_X(df, all_cols), df["y_fail"].to_numpy(), clf__sample_weight=client_inv_sqrt_weights(df))
    joblib.dump({"model": final_full, "feature_cols": all_cols, "cat_cols": CAT_COLS}, MODELS_DIR / "lgbm_rolling_3m.joblib")

    out_summary = {
        "train_04_test_05": t1.to_dict(orient="records"),
        "train_0405_test_06": t2.to_dict(orient="records"),
        "double_holdout_06": double_res,
        "double_holdout_train_auc": float(np.mean(tr_aucs)),
        "double_holdout_val_auc_mean": float(np.mean(va_aucs)),
    }
    (OUTPUTS_DIR / "rolling_temporal_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    # Save temporal comparison figure
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [
        "Rule Baseline\n(May)",
        "LGBM 90d\n(Apr->May)",
        "Rule Baseline\n(June)",
        "LGBM 90d\n(Apr+May->Jun)",
        "Double Holdout\n(Unseen Client+Jun)",
    ]
    aucs = [
        t1.loc[0, "roc_auc"],
        t1.loc[1, "roc_auc"],
        t2.loc[0, "roc_auc"],
        t2.loc[3, "roc_auc"],
        double_res["roc_auc"],
    ]
    colors = ["#64748b", "#2563eb", "#64748b", "#16a34a", "#0ea5e9"]
    bars = ax.bar(labels, aucs, color=colors)
    ax.axhline(0.5, color="#dc2626", linestyle="--", label="Random (0.50)")
    ax.set_ylim(0.45, 0.90)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Multi-Month Temporal & Double-Holdout Generalization")
    for b, v in zip(bars, aucs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "rolling_temporal_validation.png", dpi=150)
    plt.close(fig)
    print("\nSaved rolling model, JSON summary, and chart.")


if __name__ == "__main__":
    main()
