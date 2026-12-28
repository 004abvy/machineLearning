"""Fetch real verified Getting Over It speedruns from the public Speedrun.com REST API
and run a clean ML analysis (Regression, Classification, CV, Clustering, PCA, Plots).

Outputs:
  - ml_analysis/data/speedrun_goi.csv
  - ml_analysis/speedrun_results.json
  - ml_analysis/plots/sr_overview.png
  - ml_analysis/plots/sr_classification.png
  - ml_analysis/plots/sr_clustering_pca.png

Usage:
    python ml_analysis/fetch_speedrun.py
"""
from __future__ import annotations

import json
import pickle
import time
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PLOTS_DIR = HERE / "plots"
MODELS_DIR = HERE / "models"
OUT_CSV = DATA_DIR / "speedrun_goi.csv"
OUT_JSON = HERE / "speedrun_results.json"

GAME_ID = "pd0wx9w1"
CATEGORIES = [
    ("zd36l5rd", "Glitchless"),
    ("8246jnmd", "Snake"),
]
SEED = 42


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "GOI-ML-Analysis/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_speedruns(max_per_category: int = 800) -> pd.DataFrame:
    # Fetch platform lookup table
    plat_map: dict[str, str] = {}
    try:
        pdata = _get_json(f"https://www.speedrun.com/api/v1/platforms?max=200")
        for p in pdata.get("data", []):
            plat_map[p["id"]] = p["name"]
    except Exception:
        pass

    rows = []
    for cat_id, cat_name in CATEGORIES:
        offset = 0
        page_size = 200
        fetched = 0
        while fetched < max_per_category:
            url = (
                f"https://www.speedrun.com/api/v1/runs?game={GAME_ID}"
                f"&category={cat_id}&status=verified&orderby=submitted&direction=desc"
                f"&max={page_size}&offset={offset}"
            )
            payload = _get_json(url)
            batch = payload.get("data", [])
            if not batch:
                break
            for run in batch:
                times = run.get("times", {})
                primary_t = times.get("primary_t")
                if primary_t is None or primary_t <= 0:
                    continue
                sys_info = run.get("system", {})
                plat_id = sys_info.get("platform") or ""
                plat_name = plat_map.get(plat_id, plat_id or "Unknown")
                date_str = run.get("date") or (run.get("submitted") or "")[:10]
                videos = (run.get("videos") or {}).get("links") or []
                comment = run.get("comment") or ""
                players = run.get("players") or []
                rows.append({
                    "run_id": run["id"],
                    "category": cat_name,
                    "time_sec": float(primary_t),
                    "time_min": float(primary_t) / 60.0,
                    "log_time_sec": float(np.log1p(primary_t)),
                    "platform": plat_name,
                    "emulated": int(bool(sys_info.get("emulated", False))),
                    "date": date_str,
                    "has_video": int(len(videos) > 0),
                    "comment_len": len(comment),
                    "n_players": len(players),
                    "verify_date": (run.get("status") or {}).get("verify-date", "")[:10],
                })
                fetched += 1
            if len(batch) < page_size:
                break
            offset += page_size
            time.sleep(0.15)

    df = pd.DataFrame(rows)
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date_dt"].dt.year.fillna(df["date_dt"].dt.year.median()).astype(int)
    df["month"] = df["date_dt"].dt.month.fillna(6).astype(int)
    df["days_since_release"] = (df["date_dt"] - pd.Timestamp("2017-12-06")).dt.days
    df["days_since_release"] = df["days_since_release"].fillna(df["days_since_release"].median()).astype(int)

    # Simplify rare platforms into "Other"
    top_plats = df["platform"].value_counts().head(4).index
    df["platform_grp"] = df["platform"].where(df["platform"].isin(top_plats), "Other")

    # Binary target: fast run (faster than category median time)
    cat_med = df.groupby("category")["time_sec"].transform("median")
    df["is_fast_run"] = (df["time_sec"] <= cat_med).astype(int)

    # Multiclass target: speed tier (Elite / Fast / Mid / Casual) by quantile within category
    df["speed_tier"] = df.groupby("category")["time_sec"].transform(
        lambda s: pd.qcut(s, q=4, labels=["Elite", "Fast", "Mid", "Casual"], duplicates="drop")
    ).astype(str)

    # Clean up temporary datetime column before saving CSV
    df = df.drop(columns=["date_dt"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df):,} verified human speedruns -> {OUT_CSV}")
    return df


def analyze_speedruns(df: pd.DataFrame) -> dict:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Basic stats & outliers (IQR on time_sec)
    q1, q3 = np.percentile(df["time_sec"], [25, 75])
    iqr = q3 - q1
    iqr_hi = q3 + 1.5 * iqr
    n_outliers = int((df["time_sec"] > iqr_hi).sum())

    cat_summary = (
        df.groupby("category")
        .agg(
            runs=("run_id", "count"),
            best_sec=("time_sec", "min"),
            median_sec=("time_sec", "median"),
            mean_sec=("time_sec", "mean"),
            std_sec=("time_sec", "std"),
        )
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    # Plot 1: Speedrun overview (time histogram, category box/strip, year trend, platform pie)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    gl = df[df["category"] == "Glitchless"]
    axes[0, 0].hist(np.clip(gl["time_min"], 0, np.percentile(gl["time_min"], 98)), bins=35, color="#2563eb", edgecolor="white")
    axes[0, 0].set_title("Glitchless Human Run Times (minutes, <=98th pct)")
    axes[0, 0].set_xlabel("Time (minutes)")
    axes[0, 0].set_ylabel("Verified Runs")

    sns.boxplot(data=df[df["time_min"] <= np.percentile(df["time_min"], 95)], x="category", y="time_min", ax=axes[0, 1], palette="Set2")
    axes[0, 1].set_title("Run Time by Category (Glitchless vs Snake)")
    axes[0, 1].set_ylabel("Time (minutes)")

    yr = df.groupby("year")["time_min"].median()
    axes[1, 0].plot(yr.index, yr.values, "o-", color="#16a34a", lw=2)
    axes[1, 0].set_title("Median Human Run Time by Year")
    axes[1, 0].set_xlabel("Year")
    axes[1, 0].set_ylabel("Median Time (minutes)")

    pc = df["platform_grp"].value_counts()
    axes[1, 1].pie(pc.values, labels=pc.index, autopct="%1.1f%%", startangle=130)
    axes[1, 1].set_title("Verified Runs by Platform")

    fig.suptitle("Speedrun.com — Getting Over It Verified Human Runs", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sr_overview.png", dpi=140)
    plt.close(fig)

    # 2. Regression: predict log_time_sec from days_since_release, year, month, category, platform, comment_len, has_video
    feat_df = pd.get_dummies(df[["days_since_release", "year", "month", "emulated", "has_video", "comment_len", "category", "platform_grp"]], drop_first=True, dtype=np.float32)
    Xr = feat_df.to_numpy()
    yr_target = df["log_time_sec"].to_numpy()
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr_target, test_size=0.2, random_state=SEED)
    r_sc = StandardScaler()
    Xr_tr_s = r_sc.fit_transform(Xr_tr)
    Xr_te_s = r_sc.transform(Xr_te)
    lr_reg = LinearRegression().fit(Xr_tr_s, yr_tr)
    rp = lr_reg.predict(Xr_te_s)
    reg_res = {
        "MAE_log_sec": round(float(mean_absolute_error(yr_te, rp)), 4),
        "RMSE_log_sec": round(float(np.sqrt(mean_squared_error(yr_te, rp))), 4),
        "R2": round(float(r2_score(yr_te, rp)), 4),
    }

    # 3. Binary Classification: predict is_fast_run (faster than category median)
    # Note: time_sec/log_time_sec are strictly EXCLUDED (zero leakage!)
    cls_df = feat_df.copy()
    Xc = cls_df.to_numpy()
    yc = df["is_fast_run"].to_numpy(dtype=np.int32)
    X_tr, X_te, y_tr, y_te = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=SEED)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = [
        ("Logistic Regression", LogisticRegression(max_iter=500, random_state=SEED), True),
        ("KNN (K=7)", KNeighborsClassifier(n_neighbors=7), True),
        ("SVM (RBF)", SVC(kernel="rbf", probability=True, random_state=SEED), True),
        ("Random Forest", RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=-1), False),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=SEED), False),
        ("XGBoost", XGBClassifier(n_estimators=120, max_depth=4, eval_metric="logloss", random_state=SEED, n_jobs=-1), False),
    ]

    cls_res = {}
    roc_curves = {}
    cms = {}
    best_name, best_f1, best_mdl, best_std = "", -1.0, None, False
    for name, mdl, use_std in models:
        Xtr_u = X_tr_s if use_std else X_tr
        Xte_u = X_te_s if use_std else X_te
        mdl.fit(Xtr_u, y_tr)
        yp = mdl.predict(Xte_u)
        pr = mdl.predict_proba(Xte_u)[:, 1]
        cv = cross_val_score(mdl, Xtr_u, y_tr, cv=skf, scoring="accuracy")
        f1 = float(f1_score(y_te, yp))
        ra = float(roc_auc_score(y_te, pr))
        cls_res[name] = {
            "Accuracy": round(float(accuracy_score(y_te, yp)), 4),
            "Precision": round(float(precision_score(y_te, yp, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_te, yp, zero_division=0)), 4),
            "F1": round(f1, 4),
            "ROC_AUC": round(ra, 4),
            "CV5_Mean": round(float(cv.mean()), 4),
        }
        fpr, tpr, _ = roc_curve(y_te, pr)
        roc_curves[name] = (fpr, tpr, ra)
        cms[name] = confusion_matrix(y_te, yp)
        if f1 > best_f1:
            best_name, best_f1, best_mdl, best_std = name, f1, mdl, use_std

    with open(MODELS_DIR / "speedrun_best_classifier.pkl", "wb") as f:
        pickle.dump({
            "model_name": best_name,
            "model": best_mdl,
            "scaler": sc,
            "needs_std": best_std,
            "features": list(cls_df.columns),
        }, f)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for name, (fpr, tpr, ra) in sorted(roc_curves.items(), key=lambda x: x[1][2], reverse=True):
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={ra:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("Speedrun ROC Curves — Predicting Fast Run (< Median)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    sns.heatmap(cms[best_name], annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1],
                xticklabels=["Slower", "Fast"], yticklabels=["Slower", "Fast"])
    axes[1].set_title(f"Best Model Confusion Matrix: {best_name}")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sr_classification.png", dpi=140)
    plt.close(fig)

    # 4. Clustering (K-Means + Silhouette) & PCA
    clu_cols = ["log_time_sec", "days_since_release", "comment_len", "has_video", "emulated"]
    Xclu = StandardScaler().fit_transform(df[clu_cols].to_numpy(dtype=np.float64))
    sils = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xclu)
        sils.append(float(silhouette_score(Xclu, km.labels_)))
    best_k = list(range(2, 7))[int(np.argmax(sils))]
    km_b = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(Xclu)
    pca2 = PCA(n_components=2, random_state=SEED).fit_transform(Xclu)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(list(range(2, 7)), sils, "s-", color="#16a34a", lw=2)
    axes[0].axvline(best_k, color="#dc2626", linestyle="--", label=f"Best K={best_k}")
    axes[0].set_title("Speedrun K-Means Silhouette Score")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Silhouette")
    axes[0].legend()

    axes[1].scatter(pca2[:, 0], pca2[:, 1], c=km_b.labels_, cmap="tab10", s=14, alpha=0.65)
    axes[1].set_title(f"2D PCA of Speedrun Clusters (K={best_k})")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sr_clustering_pca.png", dpi=140)
    plt.close(fig)

    res = {
        "source": "Speedrun.com REST API (game pd0wx9w1: Getting Over It With Bennett Foddy)",
        "rows": len(df),
        "categories": df["category"].value_counts().to_dict(),
        "platforms": df["platform_grp"].value_counts().to_dict(),
        "iqr_time_outliers": n_outliers,
        "category_summary": cat_summary,
        "regression_log_time": reg_res,
        "binary_classification": cls_res,
        "best_binary_model": best_name,
        "clustering": {"best_k": best_k, "silhouettes": [round(s, 4) for s in sils]},
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Speedrun analysis done -> {OUT_JSON} (best model: {best_name}, F1={cls_res[best_name]['F1']:.4f})")
    return res


def main():
    df = fetch_speedruns(max_per_category=800)
    analyze_speedruns(df)


if __name__ == "__main__":
    main()
