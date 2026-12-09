Explainable Network Intrusion Detection using Machine Learning
==============================================================

Overview
--------
This repository implements Module I and Module II for the IDS2025 dataset and a Module IV live-window bridge that consumes Module III outputs.

- **Module 1** — model development: preprocessing, ANOVA feature selection, global SHAP analysis, Random Forest + XGBoost training, soft-voting ensemble, and evaluation.
- **Module 2** — explainable AI: local SHAP and LIME explanations, SHAP vs LIME comparison, feature-ranking overlap validation, and human-readable explanations.

The Module III capture/extractor and Module V dashboard are deployed separately from this checkout. The live bridge requires Module III's `results/live_windows/window_*.csv` files and matching `results/ids_status.json`; it does not capture packets or fabricate predictions when those inputs are absent.

Quickstart
----------
1. Create and activate a Python environment (recommended: project `venv`).

```bash
python -m pip install -r requirements.txt
```

2. Place the original dataset at `dataset/IDS2025.xlsx` (do not modify this file).

3. Run Module 1:

```bash
python main.py
```

4. Run Module 2 (requires Module 1 artifacts in `models/`):

```bash
python module2.py
```

5. For live Module IV analysis, start Module III first, then start the bridge in a second terminal:

```bash
python run_live_module4.py
```

The bridge processes only newly created live windows. Existing windows are treated as history on first startup. It applies the saved selected-feature order and saved imputer medians, runs the existing `final_model.pkl`, and writes live records to `/mnt/hgfs/IDS_Shared/threat_analysis.json` (or `D:\FYP\IDS_Shared\threat_analysis.json` on Windows). It exits clearly if the shared dashboard folder or required model artifacts are unavailable.

Offline Module IV analysis must specify its input and writes locally by default; dataset rows are not written to the live dashboard file:

```bash
python module4.py --input results/module2/prediction.json
```

### Live behavioural risk analysis

The live bridge scores each new window independently of the model prediction using the available selected flow features: destination-port diversity, SYN-flag presence, flow-record volume, forward packet rate, and changes in median flow duration. It keeps a five-window baseline in `results/module4/live_bridge_state.json`. Source/target IPs are shown only when supplied by matching Module III rule evidence; the saved model feature CSV does not contain IP address columns.

The behavioural score is deterministic and is not a probability. Its indicators add:

- **25 points** when at least three destination ports across five or more flows are at least two above the recent median and at least half of the flows have SYN flags; **35 points** for four to seven ports, and **45 points** for eight or more ports. Eight or more ports across ten or more flows can also trigger the indicator when SYN data is absent.
- **25 points** when the flow-record count is at least ten, at least twice the recent median, and at least five above that median.
- **20 points** when at least eight flows and at least 75% of the flows contain SYN flags.
- **25 points** when mean forward packet rate is at least three times the recent median and at least 10 packets/second higher.
- **20 points** when median flow duration is at most half its recent median and the window contains at least five flows.
- **10 additional points** for an indicator repeated within the previous two windows and **10 points** when multiple indicators correlate. The total is capped at 100.

Scores map to LOW (0–24), MEDIUM (25–49), HIGH (50–74), and CRITICAL (75–100). When suspicious indicators subside, risk decays by 25% per processed window. The dashboard gives confirmed Module III attack alerts priority over potential-threat status; a potential-threat card expires when its observation is more than 60 seconds old. Traffic-rate comparisons are per-window or per-flow feature comparisons because a window-duration field is not present in the saved selected-feature schema.

Run the dashboard in a separate terminal:

```bash
streamlit run module3/ids_dashboard.py
```

Project structure
-----------------
```text
IDS_Project/
├── dataset/IDS2025.xlsx
├── main.py                  # Module 1 entry point
├── module2.py               # Module 2 entry point
├── module4.py               # Explicit offline threat analysis
├── live_module4_bridge.py   # Module III live-window inference and threat analysis
├── run_live_module4.py      # Continuous live bridge entry point
├── models/                  # Saved model + preprocessing artifacts
├── results/                 # Metrics, plots, SHAP/LIME outputs
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_selection.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── explainability.py    # Global SHAP (Module 1)
│   ├── artifact_loader.py   # Load Module 1 artifacts (Module 2)
│   ├── shap_explainer.py    # Local SHAP (Module 2)
│   ├── lime_explainer.py    # Local LIME (Module 2)
│   └── explanation_comparison.py
└── notebooks/module1_model_building.ipynb
```

Module 1 — Model Development
------------------------------
Entry point: `main.py`

Pipeline:

```text
IDS2025 → clean → train/test split → impute(train) → ANOVA K-selection (CV on train)
       → train RF + XGBoost → soft voting ensemble → evaluate → save artifacts
       → global SHAP on RF and XGBoost
```

### Data leakage prevention
- Cleaning (duplicates, infinities, constant columns) runs before the split.
- `LabelEncoder`, `SimpleImputer`, and `SelectKBest` are fit on training data only.
- K-selection cross-validation refits imputer and selector inside each fold.

### Saved artifacts (`models/`)
| File | Description |
|------|-------------|
| `final_model.pkl` | Best model (VotingClassifier ensemble) |
| `feature_selector.pkl` | Fitted ANOVA selector |
| `selected_features.json` | Selected feature names (40 features at best K) |
| `input_features.json` | Original feature order before selection |
| `imputer.pkl` | Median imputer fitted on `X_train` |
| `imputer_features.json` | Columns used by the imputer |
| `label_encoder.pkl` | Target label encoder |
| `label_mapping.json` | Encoded class index mapping |

### Key results (`results/`)
- `dataset_summary.json`, `dataset_info.json`, `cleaning_summary.json`
- `feature_scores.csv`, `feature_selection.png`
- `k_selection_results.csv`, `k_selection.png`
- `random_forest_*`, `xgboost_*`, `ensemble_*` — per-model metrics, confusion matrices, reports
- `model_comparison.json`, `model_selection.json`
- `shap_random_forest_feature_importance.csv`, `shap_xgboost_feature_importance.csv`
- `shap_random_forest_global.png`, `shap_xgboost_global.png`

### Global SHAP design
The final model is a `VotingClassifier`, which is not directly explainable with `TreeExplainer`. Global SHAP is therefore computed separately for the two base tree models:

```text
Random Forest → TreeExplainer → global feature importance
XGBoost       → TreeExplainer → global feature importance
```

SHAP uses a reproducible sample from the **training** set (not the test set).

Module 2 — Explainable AI
-------------------------
Entry point: `module2.py`

Pipeline:

```text
Load Module 1 artifacts → rebuild same test split (random_state=42)
       → ensemble prediction + confidence
       → local SHAP (RF + XGBoost, mean SHAP for predicted class)
       → local LIME (ensemble predict_proba)
       → SHAP vs LIME comparison → feature-ranking overlap → human-readable text
```

### Explanation approach
| Method | Model explained | Notes |
|--------|-----------------|-------|
| **Local SHAP** | Random Forest + XGBoost | Mean SHAP values for the predicted class; `VotingClassifier` is not explained directly |
| **LIME** | Voting ensemble | `LimeTabularExplainer` uses training data as background and `predict_proba` from the saved ensemble |

### Outputs (`results/shap/`)
For each explained test sample:
- `local_explanation_sample_*.json` / `.png` — local SHAP summary and waterfall-style plot
- `shap_local_sample_*.csv` — per-model SHAP values
- `lime_local_sample_*.csv` / `.html` — LIME weights and interactive HTML
- `explanation_comparison_sample_*.csv` / `.json` — SHAP vs LIME side-by-side
- `human_readable_explanation_sample_*.txt` — plain-language summary

Cross-sample validation:
- `explanation_agreement_summary.csv` / `.json` — top-5 **Feature Ranking Overlap** between SHAP and LIME across representative test samples

This overlap score is a consistency check only; it does not prove explanation correctness.

Dependencies
------------
Core: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `joblib`, `openpyxl`

Explainability: `shap`, `lime`

Live bridge: the same saved Module I model artifacts plus Module III's `live_windows/` CSVs and `ids_status.json`.

Troubleshooting
---------------
- **Dataset not found** — ensure `dataset/IDS2025.xlsx` exists and run commands from the project root.
- **Module 2 fails** — run `python main.py` first to generate `models/` artifacts.
- **sklearn version warnings** — use the same environment that trained the models (project `venv`) to load pickled artifacts.
- **Permission denied on results files** — close any open CSV/Excel files in `results/` and re-run.

Reproducibility
---------------
`RANDOM_STATE = 42` in `main.py` and `module2.py` controls the train/test split and explanation sample selection. Module 1 writes dataset metadata, feature scores, K-selection results, and model metrics to `results/`.

License
-------
College Software Development Project / mini-project.
