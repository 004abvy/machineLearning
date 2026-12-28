"""Streamlit Web Dashboard for Getting Over It — Both Datasets + Interactive Guide.

Launch:
    .\.venv\Scripts\streamlit.exe run ml_analysis\app.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fuzzy_risk import evaluate_fuzzy_risk

PLOTS_DIR = HERE / "plots"
RESULTS_JSON = HERE / "results.json"
SR_JSON = HERE / "speedrun_results.json"
MODEL_PKL = HERE / "models" / "best_classifier.pkl"
DATA_CSV = HERE / "data" / "goi_dataset_enriched.csv"
SR_CSV = HERE / "data" / "speedrun_goi.csv"

st.set_page_config(page_title="Getting Over It — ML Semester Dashboard", layout="wide")
st.sidebar.title("Data Source")
source = st.sidebar.radio(
    "Choose dataset",
    ["Gameplay Physics (RL)", "Speedrun.com Human Leaderboards", "What to Test & When"],
)

st.title("Getting Over It — Complete ML Semester Dashboard")

if source == "What to Test & When":
    st.subheader("What to Test & When (Quick Guide)")
    st.markdown(
        """
| When you want to... | Dataset | Command | What it proves |
| :--- | :--- | :--- | :--- |
| **Test exact game physics** (head grip, phase, rays) | Gameplay Physics (RL) | `python ml_analysis\\run_all.py` | 13 classifiers, K-Fold CV, regression, clustering, PCA, Fuzzy Logic |
| **Record accurate full-game climbs** | Pretrained Agent (`policy.npz`) | `python ml_analysis\\record_pretrained.py --game-dir "..." --episodes 2` | Clean, non-noisy full-mountain physics dataset |
| **Test real human leaderboard data** | Speedrun.com API | `python ml_analysis\\fetch_speedrun.py` | Verified human speedruns (Glitchless & Snake), API ingestion, ML |
| **Predict on real states in terminal** | Gameplay Physics (RL) | `python ml_analysis\\predict.py --samples 15` | Live inference using pickled XGBoost + Mamdani Fuzzy Risk |
| **Demo in browser for viva** | Both | `.\\.venv\\Scripts\\streamlit.exe run ml_analysis\\app.py` | Interactive dashboard + live predictor |
        """
    )
    st.info("**Tip for Viva:** Keep PPO/SAC for *playing the game* (continuous 30 Hz RL control). Use this dashboard's classical ML models for *analyzing states, predicting grip/phases, clustering, PCA, fuzzy risk, and human speedrun patterns*.")
    st.stop()

if source == "Speedrun.com Human Leaderboards":
    if not SR_JSON.exists():
        st.warning("Run `python ml_analysis/fetch_speedrun.py` first to download verified Speedrun.com runs.")
        st.stop()
    sr = json.loads(SR_JSON.read_text(encoding="utf-8"))
    st.caption(sr["source"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Verified Human Runs", f"{sr['rows']:,}")
    c2.metric("Glitchless Runs", f"{sr['categories'].get('Glitchless', 0):,}")
    c3.metric("Snake Runs", f"{sr['categories'].get('Snake', 0):,}")
    c4.metric("Best Classifier", sr["best_binary_model"])

    st.image(str(PLOTS_DIR / "sr_overview.png"), use_container_width=True)
    st.subheader("Category Summary (Pandas GroupBy)")
    st.dataframe(pd.DataFrame(sr["category_summary"]), use_container_width=True)
    st.subheader("Predicting Fast Runs (< Category Median Time)")
    st.dataframe(pd.DataFrame(sr["binary_classification"]).T.sort_values("F1", ascending=False), use_container_width=True)
    st.image(str(PLOTS_DIR / "sr_classification.png"), use_container_width=True)
    st.subheader("Regression (log run time) & Clustering / PCA")
    st.json({"regression": sr["regression_log_time"], "clustering": sr["clustering"]})
    st.image(str(PLOTS_DIR / "sr_clustering_pca.png"), use_container_width=True)
    if SR_CSV.exists():
        st.subheader("Sample Raw Speedrun.com Data")
        st.dataframe(pd.read_csv(SR_CSV).head(25), use_container_width=True)
    st.stop()

# Default: Gameplay Physics (RL)
st.caption("Covers Theory & Lab Weeks 1–14: Preprocessing, Regression, 13 Classifiers, CV, Clustering, PCA, Fuzzy Logic & Deployment")
if not RESULTS_JSON.exists():
    st.error("Run `python ml_analysis/run_all.py` first to generate results, models, and plots.")
    st.stop()

res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

tab_eda, tab_cls, tab_reg, tab_unsup, tab_fuzzy, tab_live = st.tabs([
    "EDA & Preprocessing",
    "Classification & CV",
    "Regression",
    "Clustering & PCA",
    "Fuzzy Logic",
    "Live Predictor",
])

with tab_eda:
    ds = res["dataset"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean Gameplay Rows", f"{ds['clean_rows']:,}")
    c2.metric("Duplicates Removed", f"{ds['duplicates_removed']}")
    c3.metric("IQR Outliers (speed)", f"{ds['iqr_outliers_speed']:,}")
    c4.metric("One-Hot Level Cols", f"{ds['one_hot_level_cols']}")
    st.image(str(PLOTS_DIR / "01_eda_overview.png"), use_container_width=True)
    st.subheader("Level Aggregation (Pandas GroupBy)")
    st.dataframe(pd.DataFrame(res["level_aggregation"]), use_container_width=True)

with tab_cls:
    st.subheader(f"Best Binary Model: {res['best_binary_model']}")
    cls_df = pd.DataFrame(res["binary_classification"]).T.drop(columns=["Confusion_Matrix"])
    st.dataframe(cls_df.sort_values("F1", ascending=False), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.image(str(PLOTS_DIR / "04_roc_curves.png"), use_container_width=True)
    with col2:
        st.image(str(PLOTS_DIR / "05_model_metrics_bar.png"), use_container_width=True)
    st.image(str(PLOTS_DIR / "03_confusion_matrices.png"), use_container_width=True)
    st.subheader("5-Fold vs Stratified 5-Fold Cross-Validation")
    st.dataframe(pd.DataFrame(res["cross_validation"]).T, use_container_width=True)
    st.subheader("Multiclass Movement Phase Classification")
    st.dataframe(pd.DataFrame(res["multiclass_classification"]).T, use_container_width=True)
    st.image(str(PLOTS_DIR / "06_multiclass_confusion.png"), use_container_width=True)

with tab_reg:
    st.subheader("Regression Models (target: continuous mouse action magnitude)")
    st.dataframe(pd.DataFrame(res["regression"]).T, use_container_width=True)
    st.image(str(PLOTS_DIR / "02_regression_comparison.png"), use_container_width=True)

with tab_unsup:
    st.subheader("K-Means, K-Medoids, Elbow & Silhouette")
    clu = res["clustering"]
    st.write(f"Best K = **{clu['best_k']}** | Davies-Bouldin = **{clu['davies_bouldin']}** | Calinski-Harabasz = **{clu['calinski_harabasz']}**")
    st.image(str(PLOTS_DIR / "07_clustering_elbow_silhouette.png"), use_container_width=True)
    st.subheader("Hierarchical Clustering Dendrogram")
    st.image(str(PLOTS_DIR / "08_dendrogram.png"), use_container_width=True)
    st.subheader("PCA Dimensionality Reduction (95% Variance & 2D)")
    st.json(res["pca"])
    st.image(str(PLOTS_DIR / "09_pca_analysis.png"), use_container_width=True)

with tab_fuzzy:
    st.subheader("Mamdani Fuzzy Inference System (27 Rules, Centroid Defuzzification)")
    st.json(res["fuzzy"])
    st.image(str(PLOTS_DIR / "10_fuzzy_system.png"), use_container_width=True)

with tab_live:
    st.subheader("Live Risk & Hammer-Grip Predictor")
    mode = st.radio("Input mode", ["Manual sliders", "Pick a real gameplay row", "Batch test (random rows)"], horizontal=True)

    bundle = None
    df_full = None
    if MODEL_PKL.exists() and DATA_CSV.exists():
        with open(MODEL_PKL, "rb") as f:
            bundle = pickle.load(f)
        df_full = pd.read_csv(DATA_CSV)

    if mode == "Manual sliders":
        colA, colB, colC = st.columns(3)
        with colA:
            min_ray = st.slider("Nearest terrain distance (min_ray)", 0.0, 15.0, 2.5, 0.1)
        with colB:
            pot_speed = st.slider("Pot speed", 0.0, 15.0, 4.0, 0.1)
        with colC:
            gap = st.slider("Distance behind record (gap)", 0.0, 50.0, 5.0, 0.5)
        score, label, _ = evaluate_fuzzy_risk(min_ray, pot_speed, gap)
        st.metric("Fuzzy Climb Risk Score", f"{score:.1f} / 100", label)
        if bundle is not None and df_full is not None:
            x_row = df_full[bundle["features"]].median().to_numpy(dtype=np.float32)
            feat_map = {n: i for i, n in enumerate(bundle["features"])}
            if "min_ray" in feat_map:
                x_row[feat_map["min_ray"]] = min_ray
            if "pot_speed" in feat_map:
                x_row[feat_map["pot_speed"]] = pot_speed
            if "gap_below_record" in feat_map:
                x_row[feat_map["gap_below_record"]] = gap
            x_in = x_row.reshape(1, -1)
            if bundle["needs_std"]:
                x_in = bundle["scaler"].transform(x_in)
            prob = float(bundle["model"].predict_proba(x_in)[0, 1])
            st.metric(f"{bundle['model_name']} — Grip Probability", f"{prob*100:.1f}%",
                      "Hammer Head Gripping" if prob >= 0.5 else "No Grip / Free")

    elif mode == "Pick a real gameplay row" and bundle is not None and df_full is not None:
        row_idx = st.number_input("Dataset row index", min_value=0, max_value=len(df_full) - 1, value=42, step=1)
        row = df_full.iloc[int(row_idx)]
        st.caption(f"Level: **{row['level_name']}** | Progress: **{row['progress']:.1f}** | Phase: **{row['phase_name']}**")
        x_in = row[bundle["features"]].to_numpy(dtype=np.float32).reshape(1, -1)
        if bundle["needs_std"]:
            x_in = bundle["scaler"].transform(x_in)
        prob = float(bundle["model"].predict_proba(x_in)[0, 1])
        pred_lbl = "Grip" if prob >= 0.5 else "No Grip"
        actual_lbl = "Grip" if int(row["target_head_grip"]) == 1 else "No Grip"
        score, fz_lbl, _ = evaluate_fuzzy_risk(float(row["min_ray"]), float(row["pot_speed"]), float(row["gap_below_record"]))
        c1, c2, c3 = st.columns(3)
        c1.metric("Actual Head Grip", actual_lbl)
        c2.metric(f"{bundle['model_name']} Prediction", f"{pred_lbl} ({prob*100:.1f}%)",
                  "Correct" if pred_lbl == actual_lbl else "Miss")
        c3.metric("Fuzzy Risk Score", f"{score:.1f} / 100", fz_lbl)

    elif mode == "Batch test (random rows)" and bundle is not None and df_full is not None:
        n_batch = st.slider("Number of random real rows", 5, 100, 20, 5)
        seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
        sample_df = df_full.sample(n=int(n_batch), random_state=int(seed))
        x_in = sample_df[bundle["features"]].to_numpy(dtype=np.float32)
        if bundle["needs_std"]:
            x_in = bundle["scaler"].transform(x_in)
        probs = bundle["model"].predict_proba(x_in)[:, 1]
        preds = (probs >= 0.5).astype(int)
        actuals = sample_df["target_head_grip"].to_numpy(dtype=int)
        st.metric("Batch Accuracy", f"{(preds == actuals).mean()*100:.1f}%",
                  f"{int((preds == actuals).sum())}/{len(sample_df)} correct")
        st.dataframe(pd.DataFrame({
            "row": sample_df.index,
            "level": sample_df["level_name"].values,
            "progress": sample_df["progress"].round(1).values,
            "phase": sample_df["phase_name"].values,
            "actual": ["Grip" if a == 1 else "No Grip" for a in actuals],
            "predicted": ["Grip" if p == 1 else "No Grip" for p in preds],
            "grip_prob_%": np.round(probs * 100, 1),
            "fuzzy_risk": sample_df["fuzzy_risk_score"].round(1).values,
            "correct": ["YES" if p == a else "NO" for p, a in zip(preds, actuals)],
        }), use_container_width=True)
