# Getting Over It — Full ML Semester Analysis Suite

Covers **both** data sources in one clean folder (`getting-over-it-rl/ml_analysis/`):

1. **Gameplay Physics Dataset (`goi_dataset.csv`)** — 16,417 real Box2D physics steps from `runs/**/plan_r*.npz` (plus `record_pretrained.py` to record clean full-game climbs from `pretrained/policy.npz` anytime).
2. **Speedrun.com Verified Human Runs (`speedrun_goi.csv`)** — real verified *Getting Over It With Bennett Foddy* human speedruns pulled live from the Speedrun.com REST API (`Glitchless` + `Snake`).

---

## What to Test & When (Cheat Sheet)

| When you want to... | Dataset | Script / Command | Topics Shown |
| :--- | :--- | :--- | :--- |
| **Record clean full-game climbs** from the pretrained agent | Pretrained Physics | `python ml_analysis\record_pretrained.py --game-dir "C:\...\Getting Over It" --episodes 2 --steps 4500` | RL environment hook, headless data collection |
| **Rebuild physics CSV** after new training runs | Gameplay Physics | `python ml_analysis\build_dataset.py` | NumPy alignment, Pandas, binning, target engineering |
| **Run ALL semester ML topics** on gameplay physics | Gameplay Physics | `python ml_analysis\run_all.py` | EDA, outliers (Z-score/IQR), one-hot, scaling, regression/poly, 13 classifiers, CV, K-Means/Medoids/Hierarchical, PCA, Fuzzy Logic, pickle/joblib, 10 plots |
| **Pull & analyze real human speedruns** | Speedrun.com API | `python ml_analysis\fetch_speedrun.py` | Live REST API data, Pandas, regression, 6 classifiers, ROC/AUC, K-Means, PCA, plots |
| **Predict live on real rows or custom values** | Gameplay Physics | `python ml_analysis\predict.py --samples 15` | Pickled XGBoost inference + Mamdani Fuzzy Risk |
| **Demo everything in a browser (for viva)** | Both | `.\.venv\Scripts\streamlit.exe run ml_analysis\app.py` | Streamlit web deployment, interactive charts, live predictor |

### Which Model Should You Point To in Viva?
- **Best Accuracy / F1 / ROC-AUC (Binary & Multiclass):** `XGBoost` (handles non-linear physics & terrain rays best, regularized, fast)
- **Simple / Interpretable Baseline:** `Logistic Regression` (linear decision boundary, probability via sigmoid)
- **Visual / Explainable Rules:** `Decision Tree (Entropy vs Gini)` + `Mamdani Fuzzy Logic` (27 IF–THEN rules)
- **Distance-Based (Needs Scaling!):** `KNN` & `SVM (RBF)` — great place to explain why `StandardScaler` matters
- **Dimensionality Reduction:** `PCA` (64 → 36 features keeps 95% variance with nearly identical Logistic Regression accuracy)
- **Unsupervised Pattern Discovery:** `K-Means` + `Silhouette` + `Elbow` + `Hierarchical Dendrogram`
