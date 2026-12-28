"""End-to-end Machine Learning Semester Pipeline on Getting Over It RL Data.

Covers ALL Machine Learning Theory & Lab topics from machine-learning-topics-by-class.pdf:
  - Week 1:  Supervised, Unsupervised, Reinforcement (RL data source), train/val/test split
  - Week 2-3: Data types, duplicates, missing imputation, Z-score/IQR outliers, binning,
              one-hot encoding, MinMaxScaler & StandardScaler, Pandas aggregation
  - Week 4/8: Mamdani Fuzzy Inference System (27 rules, centroid defuzzification)
  - Week 5:  Simple Linear, Multiple Linear, Polynomial Regression (deg 1/2/3), MAE/MSE/RMSE/R2/Adj-R2
  - Week 6-8: Binary & Multiclass Classification, Confusion Matrix, Accuracy/Precision/Recall/F1, ROC/AUC
  - Week 7/12: KNN (K tuning, Euclidean & Cosine similarity), SVM (linear vs rbf)
  - Week 10: Decision Tree (Entropy & Gini), Random Forest, AdaBoost, Gradient Boosting, XGBoost
  - Week 11: Naive Bayes (Gaussian, Multinomial, Bernoulli), Hierarchical Clustering + Dendrogram
  - Week 12: K-Means, K-Medoids (real medoids), Elbow, Inertia, Silhouette, Davies-Bouldin, Calinski-Harabasz
  - Lab W13: K-Fold & StratifiedKFold Cross-Validation
  - Lab W14: PCA (95% variance & 2D), save/load best model with pickle & joblib
  - Lab W5-6: Matplotlib & Seaborn plots saved to ml_analysis/plots/

Usage:
    python ml_analysis/run_all.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_dataset import OUT_CSV, build_dataset
from fuzzy_risk import RISK_MF, RISK_U, batch_fuzzy_risk, evaluate_fuzzy_risk

PLOTS_DIR = HERE / "plots"
MODELS_DIR = HERE / "models"
RESULTS_JSON = HERE / "results.json"

SEED = 42
rng = np.random.default_rng(SEED)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, p: int) -> dict[str, float]:
    n = len(y_true)
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / max(1, n - p - 1))
    return {"MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(rmse, 4),
            "R2": round(r2, 4), "Adj_R2": round(adj_r2, 4)}


def compute_medoids(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Find the actual data point closest to each cluster centroid (K-Medoids concept)."""
    medoid_idxs = []
    for k in range(len(centers)):
        mask = np.where(labels == k)[0]
        if len(mask) == 0:
            medoid_idxs.append(0)
            continue
        dists = np.linalg.norm(X[mask] - centers[k], axis=1)
        medoid_idxs.append(int(mask[int(np.argmin(dists))]))
    return np.array(medoid_idxs, dtype=np.int32)


def main() -> None:
    t0 = time.perf_counter()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # ------------------------------------------------------------------
    # 1. Load clean pretrained dataset (fallback to builder if missing)
    # ------------------------------------------------------------------
    pretrained_csv = HERE / "data" / "goi_pretrained_dataset.csv"
    if pretrained_csv.exists():
        print(f"[1/7] Loading clean pretrained dataset from {pretrained_csv} ...")
        df = pd.read_csv(pretrained_csv)
    elif OUT_CSV.exists():
        print(f"[1/7] Loading dataset from {OUT_CSV} ...")
        df = pd.read_csv(OUT_CSV)
    else:
        print("[1/7] Building dataset from runs/**/plan_r*.npz ...")
        df = build_dataset()

    raw_rows, raw_cols = df.shape

    # ------------------------------------------------------------------
    # 2. Preprocessing: duplicates, missing values, outliers, encoding, aggregation
    # ------------------------------------------------------------------
    print("[2/7] Running preprocessing & EDA ...")
    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    num_cols_check = [
        "pot_x", "pot_y", "pot_vx", "pot_vy", "pot_speed",
        "hammer_ext", "hammer_angvel", "progress",
        "cursor_dist", "cursor_head_dist", "min_ray", "mean_ray",
        "std_ray", "mouse_speed", "stuck_ratio", "gap_below_record",
    ]
    missing_before = int(df[num_cols_check].isna().sum().sum())
    imputer = SimpleImputer(strategy="median")
    df[num_cols_check] = imputer.fit_transform(df[num_cols_check])

    # Z-score & IQR outlier audit (on pot_speed)
    sp = df["pot_speed"].to_numpy()
    z_scores = np.abs((sp - sp.mean()) / (sp.std() + 1e-9))
    z_outliers = int((z_scores > 3.0).sum())
    q1, q3 = np.percentile(sp, [25, 75])
    iqr = q3 - q1
    iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_outliers = int(((sp < iqr_low) | (sp > iqr_high)).sum())

    # One-hot encoding of nominal level_name (top levels kept clean)
    level_ohe = pd.get_dummies(df["level_name"], prefix="lvl", drop_first=True, dtype=np.float32)

    # Pandas aggregation by level
    level_agg = (
        df.groupby("level_name", observed=True)
        .agg(
            samples=("progress", "count"),
            avg_progress=("progress", "mean"),
            avg_speed=("pot_speed", "mean"),
            grip_rate=("target_head_grip", "mean"),
            avg_action_mag=("action_mag", "mean"),
        )
        .sort_values("avg_progress")
        .round(3)
    )

    # Plot 1: EDA Overview (Histogram, Pie Chart, Scatter Map, Level Bar)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].hist(df["pot_speed"], bins=40, color="#2563eb", edgecolor="white", alpha=0.85)
    axes[0, 0].axvline(iqr_high, color="#dc2626", linestyle="--", label=f"IQR upper ({iqr_high:.1f})")
    axes[0, 0].set_title("Pot Speed Distribution (Histogram + IQR Fence)")
    axes[0, 0].set_xlabel("pot_speed")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].legend()

    phase_counts = df["phase_name"].value_counts()
    axes[0, 1].pie(
        phase_counts.values, labels=phase_counts.index, autopct="%1.1f%%",
        startangle=140, colors=["#2563eb", "#16a34a", "#dc2626", "#f59e0b"],
        explode=[0.03] * len(phase_counts),
    )
    axes[0, 1].set_title("Movement Phase Breakdown (Pie Chart)")

    sample_idx = rng.choice(len(df), size=min(3500, len(df)), replace=False)
    sc = axes[1, 0].scatter(
        df["pot_x"].iloc[sample_idx], df["pot_y"].iloc[sample_idx],
        c=df["target_head_grip"].iloc[sample_idx], cmap="coolwarm", s=8, alpha=0.6,
    )
    axes[1, 0].set_title("Climber Positions Colored by Hammer Head Grip")
    axes[1, 0].set_xlabel("pot_x")
    axes[1, 0].set_ylabel("pot_y")
    plt.colorbar(sc, ax=axes[1, 0], label="head_contact (0/1)")

    top_lvls = level_agg.sort_values("samples", ascending=False).head(10)
    axes[1, 1].barh(top_lvls.index[::-1], top_lvls["samples"].values[::-1], color="#0d9488")
    axes[1, 1].set_title("Top 10 Levels by Sample Count")
    axes[1, 1].set_xlabel("Samples")

    fig.suptitle("Getting Over It RL Dataset — Exploratory Data Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_eda_overview.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Regression: Simple Linear, Multiple Linear, Polynomial (deg 1,2,3)
    # ------------------------------------------------------------------
    print("[3/7] Running regression & polynomial overfitting analysis ...")
    reg_features = [
        "pot_vx", "pot_vy", "pot_angvel", "hammer_cos", "hammer_sin",
        "hammer_angvel", "hammer_ext", "hammer_extvel",
        "cursor_dx", "cursor_dy", "cursor_dist", "cursor_head_dist",
        "mouse_x", "mouse_y", "mouse_speed",
        "min_ray", "mean_ray", "std_ray", "ahead10_dist",
    ]
    Xr = df[reg_features].to_numpy(dtype=np.float64)
    yr = df["target_action_mag"].to_numpy(dtype=np.float64)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)

    r_scaler = StandardScaler()
    Xr_tr_s = r_scaler.fit_transform(Xr_tr)
    Xr_te_s = r_scaler.transform(Xr_te)

    # Simple linear (1 feature: cursor_dist)
    cx_idx = reg_features.index("cursor_dist")
    slr = LinearRegression().fit(Xr_tr_s[:, [cx_idx]], yr_tr)
    slr_pred = slr.predict(Xr_te_s[:, [cx_idx]])
    reg_results = {"Simple Linear (cursor_dist)": regression_metrics(yr_te, slr_pred, 1)}

    # Multiple linear
    mlr = LinearRegression().fit(Xr_tr_s, yr_tr)
    mlr_pred = mlr.predict(Xr_te_s)
    reg_results["Multiple Linear (19 features)"] = regression_metrics(yr_te, mlr_pred, Xr.shape[1])

    # Polynomial regression (deg 1, 2, 3 on cursor_dist -> overfitting curve)
    poly_1d_tr = Xr_tr_s[:, [cx_idx]]
    poly_1d_te = Xr_te_s[:, [cx_idx]]
    poly_curves = {}
    for deg in (1, 2, 3):
        pf = PolynomialFeatures(degree=deg, include_bias=False)
        Xp_tr = pf.fit_transform(poly_1d_tr)
        Xp_te = pf.transform(poly_1d_te)
        pm = LinearRegression().fit(Xp_tr, yr_tr)
        p_tr_pred = pm.predict(Xp_tr)
        p_te_pred = pm.predict(Xp_te)
        reg_results[f"Polynomial (deg={deg}, 1D)"] = regression_metrics(yr_te, p_te_pred, deg)
        poly_curves[deg] = (pm, pf, float(r2_score(yr_tr, p_tr_pred)), float(r2_score(yr_te, p_te_pred)))

    # Plot 2: Regression comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    p_idx = rng.choice(len(yr_te), size=min(1200, len(yr_te)), replace=False)
    axes[0].scatter(poly_1d_te[p_idx, 0], yr_te[p_idx], s=10, alpha=0.25, color="#64748b", label="Actual")
    xs_grid = np.linspace(np.percentile(poly_1d_te[:, 0], 1), np.percentile(poly_1d_te[:, 0], 99), 200).reshape(-1, 1)
    for deg, col in ((1, "#2563eb"), (2, "#16a34a"), (3, "#dc2626")):
        pm, pf, rtr, rte = poly_curves[deg]
        axes[0].plot(xs_grid[:, 0], pm.predict(pf.transform(xs_grid)), color=col, lw=2,
                     label=f"Deg {deg} (test R²={rte:.3f})")
    axes[0].set_title("Simple vs Polynomial Regression (cursor_dist → action_mag)")
    axes[0].set_xlabel("Standardized cursor_dist")
    axes[0].set_ylabel("action_mag")
    axes[0].legend()

    axes[1].scatter(yr_te[p_idx], mlr_pred[p_idx], s=10, alpha=0.35, color="#2563eb")
    lim_lo, lim_hi = min(yr_te.min(), mlr_pred.min()), max(yr_te.max(), mlr_pred.max())
    axes[1].plot([lim_lo, lim_hi], [lim_lo, lim_hi], "r--", lw=1.5, label="Ideal fit")
    axes[1].set_title(f"Multiple Linear: Actual vs Predicted (R²={reg_results['Multiple Linear (19 features)']['R2']:.3f})")
    axes[1].set_xlabel("Actual action_mag")
    axes[1].set_ylabel("Predicted action_mag")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_regression_comparison.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Binary Classification (ALL semester models) on target_head_grip
    # ------------------------------------------------------------------
    print("[4/7] Training & evaluating all binary classifiers + K-Fold CV ...")
    ray_cols = [f"ray_{i}" for i in range(32)]
    cls_features = [
        "pot_x", "pot_y", "pot_vx", "pot_vy", "pot_angle", "pot_angvel",
        "hammer_cos", "hammer_sin", "hammer_angvel", "hammer_ext", "hammer_extvel",
        "pot_contact", "progress",
        "cursor_dx", "cursor_dy", "cursor_head_dx", "cursor_head_dy",
        "mouse_x", "mouse_y", "mouse_speed",
        "min_ray", "mean_ray", "std_ray", "pot_speed", "cursor_dist", "cursor_head_dist",
        "prev_ax0", "prev_ay0", "prev_ax1", "prev_ay1",
        "stuck_ratio", "gap_below_record",
    ] + ray_cols  # 64 real non-leaky physics + ray features

    Xc = df[cls_features].to_numpy(dtype=np.float32)
    yc = df["target_head_grip"].to_numpy(dtype=np.int32)

    # Stratified 70/15/15 split
    X_train, X_tmp, y_train, y_tmp = train_test_split(Xc, yc, test_size=0.30, stratify=yc, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    # Leak-free scalers fit on Train ONLY
    std_scaler = StandardScaler()
    X_train_s = std_scaler.fit_transform(X_train)
    X_val_s = std_scaler.transform(X_val)
    X_test_s = std_scaler.transform(X_test)

    mm_scaler = MinMaxScaler()
    X_train_mm = np.clip(mm_scaler.fit_transform(X_train), 0.0, 1.0)
    X_test_mm = np.clip(mm_scaler.transform(X_test), 0.0, 1.0)

    # KNN K-tuning on Val set (Theory W7 / Lab W12)
    knn_k_scores = {}
    for k in (3, 5, 7, 11):
        km = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        km.fit(X_train_s, y_train)
        knn_k_scores[k] = round(float(km.score(X_val_s, y_val)), 4)
    best_k = max(knn_k_scores, key=knn_k_scores.get)

    # Quick Cosine similarity check (Theory W7)
    cos_sim_pair = float(cosine_similarity(X_test_s[:1], X_test_s[1:2])[0, 0])

    # Random Forest n_estimators tuning on Val set (Lab W11)
    rf_tree_scores = {}
    for nt in (30, 60, 120):
        rf_t = RandomForestClassifier(n_estimators=nt, random_state=SEED, n_jobs=-1)
        rf_t.fit(X_train, y_train)
        rf_tree_scores[nt] = round(float(rf_t.score(X_val, y_val)), 4)
    best_nt = max(rf_tree_scores, key=rf_tree_scores.get)

    # Use a stratified subset of train for SVM/CV speed while keeping full test eval
    svm_sub_n = min(4000, len(X_train_s))
    svm_idx = rng.choice(len(X_train_s), size=svm_sub_n, replace=False)

    models_spec = [
        ("Logistic Regression", LogisticRegression(max_iter=500, random_state=SEED), True, X_train_s, X_test_s),
        (f"KNN (K={best_k})", KNeighborsClassifier(n_neighbors=best_k, metric="euclidean"), True, X_train_s, X_test_s),
        ("Decision Tree (Entropy)", DecisionTreeClassifier(criterion="entropy", max_depth=12, random_state=SEED), False, X_train, X_test),
        ("Decision Tree (Gini)", DecisionTreeClassifier(criterion="gini", max_depth=12, random_state=SEED), False, X_train, X_test),
        (f"Random Forest ({best_nt} trees)", RandomForestClassifier(n_estimators=best_nt, random_state=SEED, n_jobs=-1), False, X_train, X_test),
        ("SVM (Linear)", SVC(kernel="linear", probability=True, random_state=SEED), True, X_train_s[svm_idx], X_test_s),
        ("SVM (RBF)", SVC(kernel="rbf", C=1.5, probability=True, random_state=SEED), True, X_train_s[svm_idx], X_test_s),
        ("Naive Bayes (Gaussian)", GaussianNB(), True, X_train_s, X_test_s),
        ("Naive Bayes (Multinomial)", MultinomialNB(), False, X_train_mm, X_test_mm),
        ("Naive Bayes (Bernoulli)", BernoulliNB(), False, X_train_mm, X_test_mm),
        ("AdaBoost", AdaBoostClassifier(n_estimators=80, random_state=SEED), False, X_train, X_test),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=SEED), False, X_train, X_test),
        ("XGBoost", XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, eval_metric="logloss", random_state=SEED, n_jobs=-1), False, X_train, X_test),
    ]

    cls_results = {}
    roc_data = {}
    cms = {}
    trained_models = {}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    for name, mdl, needs_std, Xtr_m, Xte_m in models_spec:
        t_m = time.perf_counter()
        ytr_m = y_train[svm_idx] if name.startswith("SVM") else y_train
        mdl.fit(Xtr_m, ytr_m)
        fit_s = time.perf_counter() - t_m
        y_pred = mdl.predict(Xte_m)
        if hasattr(mdl, "predict_proba"):
            y_prob = mdl.predict_proba(Xte_m)[:, 1]
        else:
            y_prob = y_pred.astype(np.float64)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        cls_results[name] = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC_AUC": round(roc_auc, 4),
            "Fit_sec": round(fit_s, 3),
            "Confusion_Matrix": cm.tolist(),
        }
        roc_data[name] = (fpr, tpr, roc_auc)
        cms[name] = cm
        trained_models[name] = (mdl, needs_std)

    # K-Fold vs StratifiedKFold CV comparison on 4 core models (Lab W13)
    cv_summary = {}
    cv_idx = rng.choice(len(X_train_s), size=min(4000, len(X_train_s)), replace=False)
    for cname, cmdl, Xcv in [
        ("Logistic Regression", LogisticRegression(max_iter=500, random_state=SEED), X_train_s[cv_idx]),
        ("Random Forest", RandomForestClassifier(n_estimators=60, random_state=SEED, n_jobs=-1), X_train[cv_idx]),
        ("KNN", KNeighborsClassifier(n_neighbors=best_k), X_train_s[cv_idx]),
        ("XGBoost", XGBClassifier(n_estimators=80, max_depth=4, eval_metric="logloss", random_state=SEED, n_jobs=-1), X_train[cv_idx]),
    ]:
        s_scores = cross_val_score(cmdl, Xcv, y_train[cv_idx], cv=skf, scoring="accuracy", n_jobs=-1)
        k_scores = cross_val_score(cmdl, Xcv, y_train[cv_idx], cv=kf, scoring="accuracy", n_jobs=-1)
        cv_summary[cname] = {
            "Stratified5Fold_Mean": round(float(s_scores.mean()), 4),
            "Stratified5Fold_Std": round(float(s_scores.std()), 4),
            "KFold5_Mean": round(float(k_scores.mean()), 4),
        }

    # Save best classifier using BOTH pickle and joblib (Lab W14)
    best_name = max(cls_results, key=lambda n: cls_results[n]["F1"])
    best_model, best_needs_std = trained_models[best_name]
    bundle = {
        "model_name": best_name,
        "model": best_model,
        "scaler": std_scaler,
        "needs_std": best_needs_std,
        "features": cls_features,
        "target": "target_head_grip",
    }
    pkl_path = MODELS_DIR / "best_classifier.pkl"
    jlb_path = MODELS_DIR / "best_classifier.joblib"
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f)
    joblib.dump(bundle, jlb_path)

    # Verify reload matches original prediction exactly
    with open(pkl_path, "rb") as f:
        loaded_pkl = pickle.load(f)
    loaded_jlb = joblib.load(jlb_path)
    X_check = X_test_s[:5] if best_needs_std else X_test[:5]
    assert np.array_equal(best_model.predict(X_check), loaded_pkl["model"].predict(X_check))
    assert np.array_equal(best_model.predict(X_check), loaded_jlb["model"].predict(X_check))
    print(f"    Best binary model: {best_name} (F1={cls_results[best_name]['F1']:.4f}, AUC={cls_results[best_name]['ROC_AUC']:.4f}) [pickle & joblib verified]")

    # Plot 3: Confusion matrices (top 6 models)
    top6 = sorted(cls_results, key=lambda n: cls_results[n]["F1"], reverse=True)[:6]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for ax, name in zip(axes.ravel(), top6):
        sns.heatmap(cms[name], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["No Grip", "Grip"], yticklabels=["No Grip", "Grip"])
        ax.set_title(f"{name}\nF1={cls_results[name]['F1']:.3f} | Acc={cls_results[name]['Accuracy']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Binary Classification — Confusion Matrices (Top 6 Models)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_confusion_matrices.png", dpi=140)
    plt.close(fig)

    # Plot 4: ROC Curves
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    for name in sorted(roc_data, key=lambda n: roc_data[n][2], reverse=True):
        fpr, tpr, ra = roc_data[name]
        ax.plot(fpr, tpr, lw=1.7, label=f"{name} (AUC = {ra:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, label="Random (AUC = 0.500)")
    ax.set_title("ROC Curves — All 13 Semester Classifiers (Head Grip Prediction)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_roc_curves.png", dpi=140)
    plt.close(fig)

    # Plot 5: Metrics comparison bar chart
    ord_names = sorted(cls_results, key=lambda n: cls_results[n]["F1"])
    y_pos = np.arange(len(ord_names))
    fig, ax = plt.subplots(figsize=(11, 7.2))
    h = 0.25
    ax.barh(y_pos + h, [cls_results[n]["Accuracy"] for n in ord_names], height=h, label="Accuracy", color="#2563eb")
    ax.barh(y_pos, [cls_results[n]["F1"] for n in ord_names], height=h, label="F1", color="#16a34a")
    ax.barh(y_pos - h, [cls_results[n]["ROC_AUC"] for n in ord_names], height=h, label="ROC-AUC", color="#f59e0b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ord_names)
    ax.set_xlim(0.4, 1.02)
    ax.set_title("Binary Classification — Accuracy, F1 & ROC-AUC Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_model_metrics_bar.png", dpi=140)
    plt.close(fig)

    # Multiclass Classification: target_phase (0=Grounded, 1=Climbing, 2=Falling, 3=Airborne)
    mc_features = [c for c in cls_features if c not in ("pot_contact", "pot_vx", "pot_vy", "pot_speed")]
    Xm = df[mc_features].to_numpy(dtype=np.float32)
    ym = df["target_phase"].to_numpy(dtype=np.int32)
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.25, stratify=ym, random_state=SEED)
    mc_scaler = StandardScaler()
    Xm_tr_s = mc_scaler.fit_transform(Xm_tr)
    Xm_te_s = mc_scaler.transform(Xm_te)

    mc_results = {}
    phase_labels = ["Grounded", "Climbing", "Falling", "Airborne"]
    mc_cms = {}
    for mname, mmdl, Xtr_u, Xte_u in [
        ("Logistic Regression (Multiclass)", LogisticRegression(max_iter=500, random_state=SEED), Xm_tr_s, Xm_te_s),
        ("Random Forest (Multiclass)", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1), Xm_tr, Xm_te),
        ("XGBoost (Multiclass)", XGBClassifier(n_estimators=120, max_depth=5, eval_metric="mlogloss", random_state=SEED, n_jobs=-1), Xm_tr, Xm_te),
    ]:
        mmdl.fit(Xtr_u, ym_tr)
        yp = mmdl.predict(Xte_u)
        mc_results[mname] = {
            "Accuracy": round(float(accuracy_score(ym_te, yp)), 4),
            "Macro_F1": round(float(f1_score(ym_te, yp, average="macro")), 4),
            "Weighted_F1": round(float(f1_score(ym_te, yp, average="weighted")), 4),
        }
        mc_cms[mname] = confusion_matrix(ym_te, yp)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, mname in zip(axes, mc_cms):
        sns.heatmap(mc_cms[mname], annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax,
                    xticklabels=phase_labels, yticklabels=phase_labels)
        ax.set_title(f"{mname}\nAcc={mc_results[mname]['Accuracy']:.3f} | Macro F1={mc_results[mname]['Macro_F1']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Multiclass Classification — Movement Phase Confusion Matrices", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_multiclass_confusion.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Unsupervised: K-Means, K-Medoids, Elbow, Silhouette, Hierarchical, PCA
    # ------------------------------------------------------------------
    print("[5/7] Running K-Means, K-Medoids, Hierarchical Clustering & PCA ...")
    clu_features = ["pot_speed", "hammer_ext", "min_ray", "mean_ray", "mouse_speed", "cursor_dist", "gap_below_record"]
    Xclu = df[clu_features].to_numpy(dtype=np.float64)
    Xclu_mm = MinMaxScaler().fit_transform(Xclu)
    clu_idx = rng.choice(len(Xclu_mm), size=min(2500, len(Xclu_mm)), replace=False)
    Xs_clu = Xclu_mm[clu_idx]

    inertias, silhouettes = [], []
    k_range = list(range(2, 9))
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs_clu)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(Xs_clu, km.labels_)))

    best_k_clu = k_range[int(np.argmax(silhouettes))]
    km_best = KMeans(n_clusters=best_k_clu, n_init=10, random_state=SEED).fit(Xs_clu)
    medoid_idxs = compute_medoids(Xs_clu, km_best.labels_, km_best.cluster_centers_)
    dbi = float(davies_bouldin_score(Xs_clu, km_best.labels_))
    chi = float(calinski_harabasz_score(Xs_clu, km_best.labels_))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(k_range, inertias, "o-", color="#2563eb", lw=2)
    axes[0].set_title("Elbow Method (Inertia / SSE vs K)")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(k_range, silhouettes, "s-", color="#16a34a", lw=2)
    axes[1].axvline(best_k_clu, color="#dc2626", linestyle="--", label=f"Best K={best_k_clu}")
    axes[1].set_title("Silhouette Score vs K")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()

    sc = axes[2].scatter(Xs_clu[:, 0], Xs_clu[:, 2], c=km_best.labels_, cmap="viridis", s=12, alpha=0.6)
    axes[2].scatter(Xs_clu[medoid_idxs, 0], Xs_clu[medoid_idxs, 2], c="red", marker="X", s=140, edgecolor="black", label="Medoids")
    axes[2].scatter(km_best.cluster_centers_[:, 0], km_best.cluster_centers_[:, 2], c="white", marker="o", s=90, edgecolor="black", label="Centroids")
    axes[2].set_title(f"K-Means (K={best_k_clu}) + Medoids\nDBI={dbi:.2f}, CH={chi:.0f}")
    axes[2].set_xlabel("pot_speed (scaled)")
    axes[2].set_ylabel("min_ray (scaled)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "07_clustering_elbow_silhouette.png", dpi=140)
    plt.close(fig)

    # Hierarchical Clustering & Dendrogram (sample of 120 points for crisp readability)
    dend_idx = rng.choice(len(Xs_clu), size=min(120, len(Xs_clu)), replace=False)
    Z = linkage(Xs_clu[dend_idx], method="ward")
    _ = AgglomerativeClustering(n_clusters=best_k_clu).fit_predict(Xs_clu[dend_idx])
    fig, ax = plt.subplots(figsize=(12, 5.2))
    dendrogram(Z, truncate_mode="lastp", p=20, leaf_rotation=45, leaf_font_size=9, ax=ax)
    ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Truncated to 20 Clusters)")
    ax.set_xlabel("Cluster Size")
    ax.set_ylabel("Merge Distance")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "08_dendrogram.png", dpi=140)
    plt.close(fig)

    # PCA (95% variance + 2 components accuracy/speed trade-off, Lab W14)
    pca_full = PCA().fit(X_train_s)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    pca_95 = PCA(n_components=n_95, random_state=SEED)
    X_tr_95 = pca_95.fit_transform(X_train_s)
    X_te_95 = pca_95.transform(X_test_s)
    lr_full = LogisticRegression(max_iter=500, random_state=SEED).fit(X_train_s, y_train)
    lr_95 = LogisticRegression(max_iter=500, random_state=SEED).fit(X_tr_95, y_train)

    pca_2 = PCA(n_components=2, random_state=SEED)
    X_tr_2 = pca_2.fit_transform(X_train_s)
    X_te_2 = pca_2.transform(X_test_s)
    lr_2 = LogisticRegression(max_iter=500, random_state=SEED).fit(X_tr_2, y_train)

    pca_summary = {
        "Original_Features": int(X_train_s.shape[1]),
        "Components_95pct_Var": n_95,
        "Var_Explained_2PC": round(float(pca_2.explained_variance_ratio_.sum()), 4),
        "LogReg_Acc_Full": round(float(lr_full.score(X_test_s, y_test)), 4),
        "LogReg_Acc_PCA95": round(float(lr_95.score(X_te_95, y_test)), 4),
        "LogReg_Acc_PCA2": round(float(lr_2.score(X_te_2, y_test)), 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(np.arange(1, len(cum_var) + 1), cum_var * 100, color="#2563eb", lw=2)
    axes[0].axhline(95, color="#dc2626", linestyle="--", label="95% variance")
    axes[0].axvline(n_95, color="#16a34a", linestyle="--", label=f"{n_95} PCs (from {X_train_s.shape[1]})")
    axes[0].set_title("PCA Cumulative Explained Variance")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Variance (%)")
    axes[0].legend()

    p2_idx = rng.choice(len(X_tr_2), size=min(2500, len(X_tr_2)), replace=False)
    sc2 = axes[1].scatter(X_tr_2[p2_idx, 0], X_tr_2[p2_idx, 1], c=y_train[p2_idx], cmap="coolwarm", s=8, alpha=0.55)
    axes[1].set_title(f"2D PCA Projection ({pca_summary['Var_Explained_2PC']*100:.1f}% variance)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    plt.colorbar(sc2, ax=axes[1], label="head_contact (0/1)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "09_pca_analysis.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Mamdani Fuzzy Inference System (Theory W4 & W8)
    # ------------------------------------------------------------------
    print("[6/7] Running Mamdani Fuzzy Logic risk scorer ...")
    fz_scores, fz_labels = batch_fuzzy_risk(
        df["min_ray"].to_numpy(),
        df["pot_speed"].to_numpy(),
        df["gap_below_record"].to_numpy(),
    )
    df["fuzzy_risk_score"] = fz_scores
    df["fuzzy_risk_label"] = fz_labels
    fuzzy_dist = pd.Series(fz_labels).value_counts().to_dict()

    # Save enriched dataset with fuzzy scores too
    df.to_csv(HERE / "data" / "goi_dataset_enriched.csv", index=False)

    ex_score, ex_label, ex_agg = evaluate_fuzzy_risk(min_ray=6.0, pot_speed=8.5, gap_below=16.0)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for term, col in (("Low", "#16a34a"), ("Medium", "#f59e0b"), ("High", "#dc2626")):
        axes[0].plot(RISK_U, RISK_MF[term], color=col, lw=2, label=term)
    axes[0].fill_between(RISK_U, 0, ex_agg, color="#2563eb", alpha=0.25, label="Aggregated output")
    axes[0].axvline(ex_score, color="#111827", linestyle="--", lw=1.8, label=f"Centroid = {ex_score:.1f} ({ex_label})")
    axes[0].set_title("Mamdani Output Membership & Centroid Defuzzification")
    axes[0].set_xlabel("Risk Score (0–100)")
    axes[0].set_ylabel("Membership μ")
    axes[0].legend(fontsize=8.5)

    axes[1].hist(fz_scores, bins=30, color="#7c3aed", edgecolor="white", alpha=0.85)
    axes[1].set_title("Distribution of Fuzzy Risk Scores Across All Gameplay Steps")
    axes[1].set_xlabel("Fuzzy Risk Score (0–100)")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "10_fuzzy_system.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7. Save summary results.json
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    results = {
        "dataset": {
            "raw_rows": raw_rows,
            "raw_cols": raw_cols,
            "clean_rows": len(df),
            "duplicates_removed": n_dupes,
            "missing_values_imputed": missing_before,
            "z_score_outliers_speed": z_outliers,
            "iqr_outliers_speed": iqr_outliers,
            "iqr_upper_fence": round(float(iqr_high), 3),
            "one_hot_level_cols": int(level_ohe.shape[1]),
            "cosine_similarity_sample_pair": round(cos_sim_pair, 4),
            "train_val_test_split": [len(X_train), len(X_val), len(X_test)],
        },
        "level_aggregation": level_agg.reset_index().to_dict(orient="records"),
        "regression": reg_results,
        "knn_k_tuning": knn_k_scores,
        "rf_tree_tuning": rf_tree_scores,
        "binary_classification": cls_results,
        "best_binary_model": best_name,
        "cross_validation": cv_summary,
        "multiclass_classification": mc_results,
        "clustering": {
            "k_range": k_range,
            "inertias": [round(x, 2) for x in inertias],
            "silhouettes": [round(x, 4) for x in silhouettes],
            "best_k": best_k_clu,
            "davies_bouldin": round(dbi, 4),
            "calinski_harabasz": round(chi, 2),
        },
        "pca": pca_summary,
        "fuzzy": {
            "label_counts": {str(k): int(v) for k, v in fuzzy_dist.items()},
            "mean_risk": round(float(fz_scores.mean()), 2),
            "rules_count": 27,
        },
        "saved_models": {
            "pickle": str(pkl_path),
            "joblib": str(jlb_path),
        },
        "runtime_seconds": round(elapsed, 2),
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[7/7] Done in {elapsed:.1f}s! Plots -> {PLOTS_DIR}, results -> {RESULTS_JSON}")


if __name__ == "__main__":
    main()
