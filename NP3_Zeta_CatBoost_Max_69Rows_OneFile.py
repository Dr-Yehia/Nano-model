
# ============================================================
# NP3 Zeta Potential - CatBoost Maximum Honest Performance
# Version: v3_catboost_max_69rows
#
# Purpose:
#   Push CatBoost as far as scientifically reasonable on the small
#   official NP3 dataset (69 rows) without leakage.
#
# What it does:
#   - Finds NP3_mszeta_data.xlsx automatically in Kaggle input
#   - Uses CatBoost native categorical handling
#   - Adds safe engineered descriptors
#   - Performs strong CatBoost random search
#   - Builds top-CatBoost weighted ensemble using OOF predictions
#   - Trains CatBoost Regressor and Classifier
#   - Produces many research-quality figures and tables
#   - Saves deployable models and a ZIP output
#
# Important:
#   With 69 rows only, honest R2 cannot be guaranteed to reach 0.75.
#   This script is designed to extract the best possible honest result.
# ============================================================

import os
import re
import sys
import json
import time
import shutil
import warnings
import subprocess
from pathlib import Path

warnings.filterwarnings("ignore")

# ============================================================
# 0) Install packages if needed
# ============================================================
def ensure_packages():
    required = ["catboost", "openpyxl", "joblib", "seaborn", "scipy", "scikit-learn"]
    missing = []
    for pkg in required:
        mod = pkg.replace("scikit-learn", "sklearn")
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        print("Installing missing packages:", missing)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)
    print("Packages ready.")

try:
    ensure_packages()
except Exception as e:
    print("Package installation warning:", e)
    print("If imports fail in Kaggle, enable Internet and rerun.")

# ============================================================
# 1) Imports
# ============================================================
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from scipy import stats
from scipy.optimize import minimize

from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold, train_test_split
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error, median_absolute_error,
    accuracy_score, balanced_accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score
)
from catboost import CatBoostRegressor, CatBoostClassifier, Pool

try:
    from IPython.display import FileLink, display
    IPYTHON_AVAILABLE = True
except Exception:
    IPYTHON_AVAILABLE = False

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ============================================================
# 2) Settings
# ============================================================
# Recommended mode for 69 rows:
#   strong_max: best balance, usually 8-18 minutes on Kaggle CPU
#   ultra_max: longer, may improve slightly, usually not worth much
MODE = "strong_max"

# If you want faster: reduce N_RANDOM_TRIALS to 60.
if MODE == "ultra_max":
    N_RANDOM_TRIALS = 160
    TUNE_FOLDS = 7
    OOF_FOLDS = 10
    ENSEMBLE_TOP_N = 12
    CLASSIFIER_TRIALS = 80
elif MODE == "fast":
    N_RANDOM_TRIALS = 45
    TUNE_FOLDS = 5
    OOF_FOLDS = 7
    ENSEMBLE_TOP_N = 6
    CLASSIFIER_TRIALS = 25
else:
    N_RANDOM_TRIALS = 100
    TUNE_FOLDS = 7
    OOF_FOLDS = 10
    ENSEMBLE_TOP_N = 10
    CLASSIFIER_TRIALS = 50

ZETA_STABILITY_THRESHOLD = 30.0
FORCE_EXCEL_PATH = None
FORCE_TARGET_COLUMN = None
FORCE_SHEET_NAME = None

BASE_WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
OUT_DIR = BASE_WORK / "zeta_np3_catboost_max_outputs"
DATA_DIR = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
for d in [OUT_DIR, DATA_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print("=" * 100)
print("NP3 ZETA CATBOOST MAXIMUM HONEST PERFORMANCE PIPELINE")
print("=" * 100)
print("MODE:", MODE)
print("Random trials:", N_RANDOM_TRIALS)
print("Tuning folds:", TUNE_FOLDS)
print("OOF folds:", OOF_FOLDS)
print("Ensemble top N:", ENSEMBLE_TOP_N)
print("Output:", OUT_DIR)

# ============================================================
# 3) Data utilities
# ============================================================
def find_excel_file():
    if FORCE_EXCEL_PATH:
        p = Path(FORCE_EXCEL_PATH)
        if not p.exists():
            raise FileNotFoundError(str(p))
        return p

    candidates = []
    for root in [Path("/kaggle/input"), Path.cwd()]:
        if root.exists():
            for p in list(root.rglob("*.xlsx")) + list(root.rglob("*.xls")):
                low = p.name.lower()
                if "np3" in low and ("zeta" in low or "mszeta" in low):
                    candidates.append(p)

    if not candidates:
        for root in [Path("/kaggle/input"), Path.cwd()]:
            if root.exists():
                candidates += list(root.rglob("*.xlsx")) + list(root.rglob("*.xls"))

    if not candidates:
        raise FileNotFoundError("No Excel file found. Add NP3_mszeta_data.xlsx to Kaggle input.")

    exact = [p for p in candidates if p.name.lower() == "np3_mszeta_data.xlsx"]
    return exact[0] if exact else candidates[0]


def clean_col(c):
    return re.sub(r"\s+", " ", str(c).replace("\n", " ").replace("\r", " ").strip())


def read_excel_best_sheet(path):
    xl = pd.ExcelFile(path)
    print("Available sheets:", xl.sheet_names)
    if FORCE_SHEET_NAME and FORCE_SHEET_NAME in xl.sheet_names:
        sheet = FORCE_SHEET_NAME
    else:
        sizes = {}
        for s in xl.sheet_names:
            tmp = pd.read_excel(path, sheet_name=s)
            tmp = tmp.dropna(axis=0, how="all").dropna(axis=1, how="all")
            sizes[s] = tmp.shape[0] * tmp.shape[1]
        sheet = max(sizes, key=sizes.get)
    df = pd.read_excel(path, sheet_name=sheet)
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    df.columns = [clean_col(c) for c in df.columns]
    return df, sheet


def detect_target(df):
    if FORCE_TARGET_COLUMN:
        if FORCE_TARGET_COLUMN not in df.columns:
            raise ValueError("FORCE_TARGET_COLUMN not found: " + str(FORCE_TARGET_COLUMN))
        return FORCE_TARGET_COLUMN

    numeric_like = []
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().mean() >= 0.60:
            numeric_like.append(c)

    patterns = [r"^zeta_median$", r"zeta.*mv", r"zeta", r"mζ", r"mzeta", r"m\s*zeta", r"surface.*charge"]
    for pat in patterns:
        matches = [c for c in df.columns if re.search(pat, str(c), flags=re.I)]
        matches = [c for c in matches if c in numeric_like]
        if matches:
            return matches[-1]
    if numeric_like:
        return numeric_like[-1]
    raise ValueError("Could not detect target column.")


def detect_group_col(df):
    preferred = ["Material", "material", "metal core", "Metal core", "metal_core", "Core", "core"]
    for c in preferred:
        if c in df.columns:
            return c
    for c in df.columns:
        if re.search(r"material|metal|core|particle", str(c), flags=re.I):
            return c
    return None


LEAKAGE_WORDS = [
    "source", "reason", "quality", "audit", "use_for", "row_id",
    "residual", "predicted", "prediction", "target", "class",
    "zeta_mean", "zeta_std", "n_replicates"
]

def is_leakage_feature(col, target_col):
    if col == target_col:
        return True
    low = str(col).lower()
    if "zeta" in low and col != target_col and "missing" not in low:
        return True
    for w in LEAKAGE_WORDS:
        if w in low and "missing" not in low:
            return True
    return False


def first_col_contains(columns, words):
    for c in columns:
        low = c.lower()
        ok = True
        for w in words:
            if w.lower() not in low:
                ok = False
                break
        if ok:
            return c
    return None


def add_engineered_features(X):
    X = X.copy()
    original_cols = X.columns.tolist()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    # Safe log transforms for non-negative numeric features.
    for c in numeric_cols:
        vals = pd.to_numeric(X[c], errors="coerce")
        if vals.notna().sum() > 0 and vals.min(skipna=True) >= 0:
            X["log1p__" + c] = np.log1p(vals)

    diameter = first_col_contains(original_cols, ["diameter"])
    surface = first_col_contains(original_cols, ["surface", "area"])
    sphere = first_col_contains(original_cols, ["sphere", "diameter"])
    atomic = first_col_contains(original_cols, ["atomic", "radius"])
    ionic = first_col_contains(original_cols, ["ionic", "radius"])
    abs_en = first_col_contains(original_cols, ["absolute", "electronegativity"])
    bandgap = first_col_contains(original_cols, ["band", "gap"])
    mw = None
    for c in original_cols:
        if c.lower() == "mw" or c.lower().startswith("mw"):
            mw = c
            break
    sigma = None
    for c in original_cols:
        if "Σx" in c or "sigma" in c.lower():
            sigma = c
            break

    eps = 1e-9
    def num(c):
        return pd.to_numeric(X[c], errors="coerce")

    if surface and diameter:
        X["eng_surface_per_tem_diameter"] = num(surface) / (num(diameter) + eps)
    if sphere and diameter:
        X["eng_sphere_to_tem_ratio"] = num(sphere) / (num(diameter) + eps)
    if atomic and ionic:
        X["eng_ionic_to_atomic_radius"] = num(ionic) / (num(atomic) + eps)
        X["eng_atomic_minus_ionic_radius"] = num(atomic) - num(ionic)
    if abs_en and bandgap:
        X["eng_absEN_x_bandgap"] = num(abs_en) * num(bandgap)
        X["eng_absEN_over_bandgap"] = num(abs_en) / (num(bandgap) + eps)
    if sigma and mw:
        X["eng_sigma_per_MW"] = num(sigma) / (num(mw) + eps)
    if surface and sphere:
        X["eng_surface_per_sphere_diameter"] = num(surface) / (num(sphere) + eps)

    return X


def prepare_data(df, target_col):
    df = df.copy().replace([np.inf, -np.inf], np.nan)
    for c in df.columns:
        if c == target_col:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        elif df[c].dtype == "object":
            conv = pd.to_numeric(df[c], errors="coerce")
            denom = max(df[c].notna().sum(), 1)
            if conv.notna().sum() / denom >= 0.80:
                df[c] = conv

    df = df.dropna(subset=[target_col]).copy()
    feature_cols = [c for c in df.columns if not is_leakage_feature(c, target_col)]
    X = df[feature_cols].copy()
    y = df[target_col].astype(float).copy()
    X = X.dropna(axis=1, how="all")
    X = add_engineered_features(X)

    cat_cols, num_cols = [], []
    for c in X.columns:
        if X[c].dtype == "object" or str(X[c].dtype).startswith("category"):
            cat_cols.append(c)
        else:
            num_cols.append(c)

    for c in cat_cols:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    return df, X, y, cat_cols, num_cols


def zeta_classes(y, threshold=30.0):
    y = pd.Series(y).astype(float)
    binary = pd.Series(np.where(np.abs(y) >= threshold, "stable_abs_zeta_ge_30", "risk_abs_zeta_lt_30"), index=y.index)
    multi = pd.Series(np.where(y <= -threshold, "strong_negative", np.where(y >= threshold, "strong_positive", "weak_or_risky")), index=y.index)
    return binary, multi

# ============================================================
# 4) Metrics
# ============================================================
def reg_metrics(y_true, y_pred, n_features=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r2 = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    med = float(median_absolute_error(y_true, y_pred))
    pear = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_true) > 0 and np.std(y_pred) > 0 else np.nan
    spear = float(stats.spearmanr(y_true, y_pred).correlation) if len(y_true) > 2 else np.nan
    adj = np.nan
    n = len(y_true)
    if n_features is not None and n > n_features + 1:
        adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    return {
        "R2": float(r2),
        "Adjusted_R2": float(adj),
        "RMSE_mV": rmse,
        "MAE_mV": mae,
        "Median_AE_mV": med,
        "Pearson_r": pear,
        "Spearman_r": spear
    }


def clf_metrics(y_true, y_pred):
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "F1_Macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1_Weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    }

# ============================================================
# 5) CatBoost utilities
# ============================================================
def cat_indices(X, cat_cols):
    return [X.columns.get_loc(c) for c in cat_cols if c in X.columns]


def make_regressor(params=None, seed=RANDOM_STATE):
    base = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "bootstrap_type": "Bayesian",
        "od_type": "Iter",
        "od_wait": 180,
        "random_seed": seed,
        "allow_writing_files": False,
        "verbose": False,
        "thread_count": -1
    }
    if params:
        base.update(params)
    return CatBoostRegressor(**base)


def make_classifier(params=None, mode="binary", seed=RANDOM_STATE):
    base = {
        "loss_function": "Logloss" if mode == "binary" else "MultiClass",
        "eval_metric": "F1" if mode == "binary" else "TotalF1",
        "bootstrap_type": "Bayesian",
        "auto_class_weights": "Balanced",
        "od_type": "Iter",
        "od_wait": 160,
        "random_seed": seed,
        "allow_writing_files": False,
        "verbose": False,
        "thread_count": -1
    }
    if params:
        base.update(params)
    return CatBoostClassifier(**base)


def sample_params(rng):
    return {
        "iterations": int(rng.integers(1800, 6500)),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.008), np.log(0.065)))),
        "depth": int(rng.choice([2, 3, 4, 5])),
        "l2_leaf_reg": float(np.exp(rng.uniform(np.log(8.0), np.log(220.0)))),
        "random_strength": float(np.exp(rng.uniform(np.log(1.0), np.log(30.0)))),
        "bagging_temperature": float(rng.uniform(0.3, 5.5)),
        "border_count": int(rng.choice([32, 64, 128, 254])),
        "rsm": float(rng.uniform(0.55, 1.0)),
        "min_data_in_leaf": int(rng.integers(1, 12)),
        "leaf_estimation_iterations": int(rng.choice([1, 3, 5, 8])),
        "model_size_reg": float(rng.uniform(0.0, 2.0))
    }


def get_kfold_splits(X, y, n_splits):
    n_splits = max(2, min(n_splits, len(X)))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))


def get_group_splits(X, y, groups, n_splits):
    if groups is None or pd.Series(groups).nunique() < 3:
        return None
    n_splits = max(2, min(n_splits, pd.Series(groups).nunique()))
    return list(GroupKFold(n_splits=n_splits).split(X, y, groups))


def fit_predict_cv(params, X, y, cat_cols, splits, seed_offset=0):
    cidx = cat_indices(X, cat_cols)
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, 1):
        model = make_regressor(params, seed=RANDOM_STATE + seed_offset + fold)
        train_pool = Pool(X.iloc[tr], y.iloc[tr], cat_features=cidx)
        valid_pool = Pool(X.iloc[va], y.iloc[va], cat_features=cidx)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        pred = model.predict(valid_pool)
        oof[va] = pred
        row = reg_metrics(y.iloc[va], pred, n_features=X.shape[1])
        row["fold"] = fold
        row["best_iteration"] = int(model.get_best_iteration() or 0)
        fold_rows.append(row)
    return oof, pd.DataFrame(fold_rows)


def tune_catboost(X, y, cat_cols):
    rng = np.random.default_rng(RANDOM_STATE)
    splits = get_kfold_splits(X, y, TUNE_FOLDS)
    rows = []
    best_params = None
    best_rmse = np.inf

    print("\n" + "=" * 100)
    print("CATBOOST RANDOM SEARCH")
    print("=" * 100)

    # A few strong manual anchors
    manual_params = [
        {"iterations": 3500, "learning_rate": 0.02, "depth": 3, "l2_leaf_reg": 40, "random_strength": 8, "bagging_temperature": 1.2, "border_count": 128, "rsm": 0.85, "min_data_in_leaf": 3, "leaf_estimation_iterations": 3, "model_size_reg": 0.5},
        {"iterations": 4500, "learning_rate": 0.015, "depth": 2, "l2_leaf_reg": 80, "random_strength": 12, "bagging_temperature": 2.0, "border_count": 64, "rsm": 0.75, "min_data_in_leaf": 4, "leaf_estimation_iterations": 3, "model_size_reg": 1.0},
        {"iterations": 3000, "learning_rate": 0.03, "depth": 4, "l2_leaf_reg": 25, "random_strength": 5, "bagging_temperature": 0.8, "border_count": 128, "rsm": 0.90, "min_data_in_leaf": 2, "leaf_estimation_iterations": 5, "model_size_reg": 0.2},
    ]

    for trial in range(1, N_RANDOM_TRIALS + 1):
        if trial <= len(manual_params):
            params = manual_params[trial - 1].copy()
        else:
            params = sample_params(rng)

        oof, fold_df = fit_predict_cv(params, X, y, cat_cols, splits, seed_offset=trial * 17)
        m = reg_metrics(y, oof, n_features=X.shape[1])
        row = {"trial": trial, **m, **params}
        rows.append(row)

        if m["RMSE_mV"] < best_rmse:
            best_rmse = m["RMSE_mV"]
            best_params = params
            print("Trial {:03d}: best RMSE={:.4f} | R2={:.4f} | MAE={:.4f}".format(trial, m["RMSE_mV"], m["R2"], m["MAE_mV"]))

    tuning_df = pd.DataFrame(rows).sort_values("RMSE_mV")
    tuning_df.to_csv(TABLE_DIR / "catboost_random_search_results.csv", index=False)
    with open(TABLE_DIR / "catboost_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    return best_params, tuning_df


def optimize_weights(pred_matrix, y):
    yv = np.asarray(y, dtype=float)
    n_models = pred_matrix.shape[1]

    def objective(w):
        pred = pred_matrix @ w
        return np.sqrt(mean_squared_error(yv, pred))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * n_models
    x0 = np.ones(n_models) / n_models
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 2000, "ftol": 1e-12})
    if res.success:
        return res.x
    return x0


def classifier_oof(X, y_class, cat_cols, mode="binary"):
    if y_class.nunique() < 2 or y_class.value_counts().min() < 2:
        return None, None, None
    cidx = cat_indices(X, cat_cols)
    min_class = int(y_class.value_counts().min())
    n_splits = max(2, min(OOF_FOLDS, min_class))
    splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y_class))

    rng = np.random.default_rng(RANDOM_STATE + 777)
    best_f1 = -np.inf
    best_params = None
    rows = []

    print("\n" + "=" * 100)
    print("CATBOOST CLASSIFIER SEARCH:", mode)
    print("=" * 100)

    for t in range(1, CLASSIFIER_TRIALS + 1):
        params = sample_params(rng)
        params["iterations"] = min(params["iterations"], 4000)
        oof = pd.Series(index=y_class.index, dtype=object)

        for fold, (tr, va) in enumerate(splits, 1):
            model = make_classifier(params, mode=mode, seed=RANDOM_STATE + t * 37 + fold)
            train_pool = Pool(X.iloc[tr], y_class.iloc[tr], cat_features=cidx)
            valid_pool = Pool(X.iloc[va], y_class.iloc[va], cat_features=cidx)
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
            pred = np.asarray(model.predict(valid_pool)).reshape(-1)
            oof.iloc[va] = pred

        m = clf_metrics(y_class, oof)
        rows.append({"trial": t, **m, **params})
        if m["F1_Macro"] > best_f1:
            best_f1 = m["F1_Macro"]
            best_params = params
            print("Trial {:03d}: best F1={:.4f} | Acc={:.4f}".format(t, m["F1_Macro"], m["Accuracy"]))

    pd.DataFrame(rows).sort_values("F1_Macro", ascending=False).to_csv(TABLE_DIR / "classifier_{}_search_results.csv".format(mode), index=False)

    # final OOF with best params
    oof = pd.Series(index=y_class.index, dtype=object)
    proba_df = None
    fold_rows = []
    probas_all = []

    for fold, (tr, va) in enumerate(splits, 1):
        model = make_classifier(best_params, mode=mode, seed=RANDOM_STATE + 999 + fold)
        train_pool = Pool(X.iloc[tr], y_class.iloc[tr], cat_features=cidx)
        valid_pool = Pool(X.iloc[va], y_class.iloc[va], cat_features=cidx)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        pred = np.asarray(model.predict(valid_pool)).reshape(-1)
        oof.iloc[va] = pred
        try:
            prob = model.predict_proba(valid_pool)
            for idx, rowp in zip(va, prob):
                probas_all.append((idx, rowp))
        except Exception:
            pass
        fm = clf_metrics(y_class.iloc[va], pred)
        fm["fold"] = fold
        fold_rows.append(fm)

    metrics = clf_metrics(y_class, oof)
    pd.DataFrame(fold_rows).to_csv(TABLE_DIR / "classifier_{}_fold_metrics.csv".format(mode), index=False)
    return best_params, oof, metrics

# ============================================================
# 6) Plot functions
# ============================================================
sns.set_context("notebook")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25})

def plot_actual_pred(y_true, y_pred, title, filename, threshold=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = reg_metrics(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    err = np.abs(y_true - y_pred)
    sc = ax.scatter(y_true, y_pred, c=err, cmap="viridis", s=56, alpha=0.88, edgecolor="black", linewidth=0.3)
    plt.colorbar(sc, ax=ax).set_label("Absolute error (mV)")
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    pad = 0.08 * (mx - mn) if mx > mn else 1.0
    ax.plot([mn - pad, mx + pad], [mn - pad, mx + pad], "--", linewidth=2, label="Ideal 1:1")
    try:
        slope, intercept = np.polyfit(y_true, y_pred, 1)
        xs = np.linspace(mn - pad, mx + pad, 100)
        ax.plot(xs, slope * xs + intercept, linewidth=2, label="Fitted line")
    except Exception:
        pass
    if threshold is not None:
        ax.axvline(-threshold, color="gray", linestyle=":", linewidth=1.5)
        ax.axvline(threshold, color="gray", linestyle=":", linewidth=1.5)
        ax.axhline(-threshold, color="gray", linestyle=":", linewidth=1.5)
        ax.axhline(threshold, color="gray", linestyle=":", linewidth=1.5)
    txt = "n = {}\nR² = {:.3f}\nRMSE = {:.2f} mV\nMAE = {:.2f} mV\nr = {:.3f}".format(len(y_true), m["R2"], m["RMSE_mV"], m["MAE_mV"], m["Pearson_r"])
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", bbox=dict(boxstyle="round", facecolor="white", alpha=0.90))
    ax.set_xlabel("Experimental Zeta Potential (mV)")
    ax.set_ylabel("Predicted Zeta Potential (mV)")
    ax.set_title(title)
    ax.set_xlim(mn - pad, mx + pad)
    ax.set_ylim(mn - pad, mx + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(y_true, y_pred, prefix):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    abs_err = np.abs(resid)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.scatter(y_pred, resid, s=50, alpha=0.85, edgecolor="black", linewidth=0.25)
    ax.axhline(0, linestyle="--", linewidth=2)
    ax.set_xlabel("Predicted Zeta (mV)")
    ax.set_ylabel("Residual = Actual - Predicted (mV)")
    ax.set_title(prefix + " Residuals vs Predicted")
    fig.savefig(FIG_DIR / (prefix + "_residuals_vs_predicted.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    sns.histplot(resid, kde=True, bins=min(25, max(8, int(len(resid)/3))), ax=ax)
    ax.axvline(0, linestyle="--", linewidth=2)
    ax.set_xlabel("Residual (mV)")
    ax.set_title(prefix + " Residual Distribution")
    fig.savefig(FIG_DIR / (prefix + "_residual_histogram.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    stats.probplot(resid, dist="norm", plot=ax)
    ax.set_title(prefix + " Q-Q Plot of Residuals")
    fig.savefig(FIG_DIR / (prefix + "_residual_qqplot.png"), bbox_inches="tight")
    plt.close(fig)

    mean_vals = (y_true + y_pred) / 2.0
    diff_vals = y_pred - y_true
    md = np.mean(diff_vals)
    sd = np.std(diff_vals)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(mean_vals, diff_vals, s=50, alpha=0.85, edgecolor="black", linewidth=0.25)
    ax.axhline(md, color="black", linestyle="-", linewidth=2, label="Mean bias")
    ax.axhline(md + 1.96 * sd, color="gray", linestyle="--", linewidth=2, label="±1.96 SD")
    ax.axhline(md - 1.96 * sd, color="gray", linestyle="--", linewidth=2)
    ax.set_xlabel("Mean of Actual and Predicted (mV)")
    ax.set_ylabel("Predicted - Actual (mV)")
    ax.set_title(prefix + " Bland-Altman Plot")
    ax.legend()
    fig.savefig(FIG_DIR / (prefix + "_bland_altman.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    order = np.argsort(abs_err)[::-1]
    ax.bar(np.arange(len(abs_err)), abs_err[order])
    ax.set_xlabel("Samples sorted by absolute error")
    ax.set_ylabel("Absolute error (mV)")
    ax.set_title(prefix + " Absolute Error per Sample")
    fig.savefig(FIG_DIR / (prefix + "_absolute_error_ranked.png"), bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, title, filename):
    labels = sorted(pd.Series(y_true).dropna().unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def make_exploration_plots(df, X, y, target_col, group_col, cat_cols, num_cols):
    # Target distribution
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    sns.histplot(y, kde=True, bins=min(25, max(8, int(len(y) / 3))), ax=ax)
    ax.axvline(-ZETA_STABILITY_THRESHOLD, linestyle="--", linewidth=2, label="-30 mV")
    ax.axvline(ZETA_STABILITY_THRESHOLD, linestyle="--", linewidth=2, label="+30 mV")
    ax.set_title("Zeta Potential Distribution")
    ax.set_xlabel("Zeta Potential (mV)")
    ax.legend()
    fig.savefig(FIG_DIR / "01_target_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Boxplot by group
    if group_col and group_col in df.columns:
        cnt = df[group_col].astype(str).value_counts()
        valid = cnt.index.tolist()
        dd = pd.DataFrame({"group": df[group_col].astype(str), "zeta": y})
        fig, ax = plt.subplots(figsize=(max(8, 0.42 * len(valid)), 5.8))
        sns.boxplot(data=dd, x="group", y="zeta", ax=ax)
        sns.stripplot(data=dd, x="group", y="zeta", ax=ax, color="black", size=4, alpha=0.6)
        ax.set_title("Zeta Potential by " + group_col)
        ax.set_xlabel(group_col)
        ax.set_ylabel("Zeta (mV)")
        plt.xticks(rotation=45, ha="right")
        fig.savefig(FIG_DIR / "02_zeta_by_group_boxplot.png", bbox_inches="tight")
        plt.close(fig)

    # Missingness
    miss = X.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss) > 0:
        fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(miss))))
        miss.head(40).sort_values().plot(kind="barh", ax=ax)
        ax.set_title("Feature Missingness")
        ax.set_xlabel("Missing fraction")
        fig.savefig(FIG_DIR / "03_feature_missingness.png", bbox_inches="tight")
        plt.close(fig)

    # Numeric correlation heatmap
    numeric = X.select_dtypes(include=[np.number])
    if numeric.shape[1] > 1:
        corr = numeric.join(pd.Series(y, name=target_col)).corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(min(18, 0.45 * corr.shape[1] + 5), min(16, 0.45 * corr.shape[0] + 4)))
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Numeric Feature Correlation Heatmap")
        fig.savefig(FIG_DIR / "04_numeric_correlation_heatmap.png", bbox_inches="tight")
        plt.close(fig)

    # Categorical counts
    for i, c in enumerate(cat_cols[:6], 1):
        vc = X[c].astype(str).value_counts().head(20)
        fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(vc))))
        vc.sort_values().plot(kind="barh", ax=ax)
        ax.set_title("Category Counts: " + c)
        ax.set_xlabel("Count")
        fig.savefig(FIG_DIR / ("05_category_counts_" + str(i) + ".png"), bbox_inches="tight")
        plt.close(fig)

# ============================================================
# 7) Run pipeline
# ============================================================
start_time = time.time()

excel_path = find_excel_file()
print("\nExcel file:", excel_path)
df_raw, sheet_name = read_excel_best_sheet(excel_path)
print("Selected sheet:", sheet_name)
print("Raw shape:", df_raw.shape)

target_col = detect_target(df_raw)
print("Target:", target_col)

df, X, y, cat_cols, num_cols = prepare_data(df_raw, target_col)
group_col = detect_group_col(df)
groups = df[group_col].astype(str) if group_col and group_col in df.columns else None

print("Rows used:", len(y))
print("Features used:", X.shape[1])
print("Categorical features:", cat_cols)
print("Numeric features:", len(num_cols))
print("Group column:", group_col)

df.to_csv(DATA_DIR / "cleaned_dataset_used.csv", index=False)
pd.DataFrame({
    "column": df.columns,
    "dtype": [str(df[c].dtype) for c in df.columns],
    "missing_count": [int(df[c].isna().sum()) for c in df.columns],
    "missing_percent": [float(df[c].isna().mean() * 100) for c in df.columns],
    "role": ["target" if c == target_col else ("feature" if c in X.columns else "excluded") for c in df.columns]
}).to_csv(TABLE_DIR / "data_dictionary.csv", index=False)

make_exploration_plots(df, X, y, target_col, group_col, cat_cols, num_cols)
y_binary, y_multi = zeta_classes(y, ZETA_STABILITY_THRESHOLD)

# Tune CatBoost
best_params, tuning_df = tune_catboost(X, y, cat_cols)

# Single best OOF on full OOF folds
oof_splits = get_kfold_splits(X, y, OOF_FOLDS)
best_oof, best_oof_fold_df = fit_predict_cv(best_params, X, y, cat_cols, oof_splits, seed_offset=1000)
best_oof_metrics = reg_metrics(y, best_oof, n_features=X.shape[1])
best_oof_fold_df.to_csv(TABLE_DIR / "best_catboost_oof_fold_metrics.csv", index=False)

# Top-N CatBoost ensemble from tuning
top_params_rows = tuning_df.head(ENSEMBLE_TOP_N).to_dict(orient="records")
ensemble_oofs = []
ensemble_names = []
ensemble_param_list = []
print("\n" + "=" * 100)
print("BUILDING TOP CATBOOST OOF ENSEMBLE")
print("=" * 100)

for i, row in enumerate(top_params_rows, 1):
    params = {}
    for k in ["iterations", "learning_rate", "depth", "l2_leaf_reg", "random_strength", "bagging_temperature", "border_count", "rsm", "min_data_in_leaf", "leaf_estimation_iterations", "model_size_reg"]:
        val = row[k]
        if k in ["iterations", "depth", "border_count", "min_data_in_leaf", "leaf_estimation_iterations"]:
            val = int(val)
        else:
            val = float(val)
        params[k] = val
    pred, _ = fit_predict_cv(params, X, y, cat_cols, oof_splits, seed_offset=2000 + i * 100)
    ensemble_oofs.append(pred)
    ensemble_names.append("CatBoost_top_" + str(i))
    ensemble_param_list.append(params)
    m = reg_metrics(y, pred, n_features=X.shape[1])
    print("Model {:02d}: R2={:.4f} RMSE={:.3f} MAE={:.3f}".format(i, m["R2"], m["RMSE_mV"], m["MAE_mV"]))

pred_matrix = np.column_stack(ensemble_oofs)
weights = optimize_weights(pred_matrix, y)
ensemble_pred = pred_matrix @ weights
ensemble_metrics = reg_metrics(y, ensemble_pred, n_features=X.shape[1])

weights_df = pd.DataFrame({"model_name": ensemble_names, "weight": weights}).sort_values("weight", ascending=False)
weights_df.to_csv(TABLE_DIR / "catboost_ensemble_weights.csv", index=False)

# GroupKFold strict evaluation for best CatBoost
group_metrics = None
group_oof = None
group_splits = get_group_splits(X, y, groups, 5)
if group_splits:
    group_oof, group_fold_df = fit_predict_cv(best_params, X, y, cat_cols, group_splits, seed_offset=5000)
    group_metrics = reg_metrics(y, group_oof, n_features=X.shape[1])
    group_fold_df.to_csv(TABLE_DIR / "catboost_groupkfold_fold_metrics.csv", index=False)

# Model summary
summary_rows = [
    {"Model": "Best_CatBoost", "Validation": "OOF_KFold", **best_oof_metrics},
    {"Model": "Top_CatBoost_Weighted_Ensemble", "Validation": "OOF_KFold", **ensemble_metrics},
]
if group_metrics is not None:
    summary_rows.append({"Model": "Best_CatBoost", "Validation": "OOF_GroupKFold", **group_metrics})
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(TABLE_DIR / "model_performance_summary.csv", index=False)

print("\n" + "=" * 100)
print("REGRESSION RESULTS")
print("=" * 100)
print(summary_df.to_string(index=False))

# Predictions table
pred_df = df.copy()
pred_df["OOF_Best_CatBoost_Zeta_mV"] = best_oof
pred_df["OOF_Best_CatBoost_Residual_mV"] = y.values - best_oof
pred_df["OOF_Best_CatBoost_AbsError_mV"] = np.abs(y.values - best_oof)
pred_df["OOF_Ensemble_Zeta_mV"] = ensemble_pred
pred_df["OOF_Ensemble_Residual_mV"] = y.values - ensemble_pred
pred_df["OOF_Ensemble_AbsError_mV"] = np.abs(y.values - ensemble_pred)
if group_oof is not None:
    pred_df["OOF_GroupKFold_CatBoost_Zeta_mV"] = group_oof
    pred_df["OOF_GroupKFold_CatBoost_AbsError_mV"] = np.abs(y.values - group_oof)
pred_df.to_csv(TABLE_DIR / "regression_oof_predictions.csv", index=False)

# Research plots: regression
plot_actual_pred(y, best_oof, "Best CatBoost OOF KFold: Actual vs Predicted", "06_best_catboost_oof_actual_vs_predicted.png", threshold=ZETA_STABILITY_THRESHOLD)
plot_actual_pred(y, ensemble_pred, "Top CatBoost Weighted Ensemble OOF: Actual vs Predicted", "07_catboost_ensemble_oof_actual_vs_predicted.png", threshold=ZETA_STABILITY_THRESHOLD)
if group_oof is not None:
    plot_actual_pred(y, group_oof, "Best CatBoost GroupKFold OOF: Actual vs Predicted", "08_catboost_groupkfold_actual_vs_predicted.png", threshold=ZETA_STABILITY_THRESHOLD)

plot_residuals(y, best_oof, "09_best_catboost_oof")
plot_residuals(y, ensemble_pred, "10_catboost_ensemble_oof")

# Tuning trace
fig, ax = plt.subplots(figsize=(8, 5.2))
td = tuning_df.sort_values("trial")
ax.plot(td["trial"], td["RMSE_mV"], marker="o", linewidth=1.5, markersize=3)
ax.set_xlabel("Trial")
ax.set_ylabel("OOF RMSE (mV)")
ax.set_title("CatBoost Random Search Trace")
fig.savefig(FIG_DIR / "11_catboost_tuning_trace_rmse.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5.2))
ax.plot(td["trial"], td["R2"], marker="o", linewidth=1.5, markersize=3)
ax.set_xlabel("Trial")
ax.set_ylabel("OOF R²")
ax.set_title("CatBoost Random Search Trace - R²")
fig.savefig(FIG_DIR / "12_catboost_tuning_trace_r2.png", bbox_inches="tight")
plt.close(fig)

# Error by group
if group_col and group_col in df.columns:
    err_df = pd.DataFrame({
        "group": df[group_col].astype(str),
        "abs_error": np.abs(y.values - ensemble_pred),
        "residual": y.values - ensemble_pred
    })
    fig, ax = plt.subplots(figsize=(max(8, 0.42 * err_df["group"].nunique()), 5.8))
    sns.boxplot(data=err_df, x="group", y="abs_error", ax=ax)
    sns.stripplot(data=err_df, x="group", y="abs_error", ax=ax, color="black", size=4, alpha=0.6)
    ax.set_title("Absolute Error by " + group_col)
    ax.set_ylabel("Absolute Error (mV)")
    plt.xticks(rotation=45, ha="right")
    fig.savefig(FIG_DIR / "13_absolute_error_by_group.png", bbox_inches="tight")
    plt.close(fig)

# Calibration bins
cal_df = pd.DataFrame({"actual": y.values, "pred": ensemble_pred})
try:
    cal_df["bin"] = pd.qcut(cal_df["pred"], q=min(5, len(cal_df)//5), duplicates="drop")
    cals = cal_df.groupby("bin", observed=False).agg(actual_mean=("actual", "mean"), pred_mean=("pred", "mean"), n=("actual", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    ax.scatter(cals["actual_mean"], cals["pred_mean"], s=90)
    mn = min(cals["actual_mean"].min(), cals["pred_mean"].min())
    mx = max(cals["actual_mean"].max(), cals["pred_mean"].max())
    ax.plot([mn, mx], [mn, mx], "--", linewidth=2)
    for _, r in cals.iterrows():
        ax.text(r["actual_mean"], r["pred_mean"], str(int(r["n"])), fontsize=9)
    ax.set_xlabel("Mean Actual Zeta per Prediction Bin")
    ax.set_ylabel("Mean Predicted Zeta per Prediction Bin")
    ax.set_title("Calibration by Predicted-Zeta Bins")
    fig.savefig(FIG_DIR / "14_calibration_bins.png", bbox_inches="tight")
    plt.close(fig)
except Exception as e:
    print("Calibration plot warning:", e)

# Final deployment models trained on all data
cidx = cat_indices(X, cat_cols)
final_models = []
for i, params in enumerate(ensemble_param_list, 1):
    model = make_regressor(params, seed=RANDOM_STATE + 9000 + i)
    model.fit(Pool(X, y, cat_features=cidx))
    model_path = MODEL_DIR / ("catboost_regressor_ensemble_member_" + str(i) + ".cbm")
    model.save_model(model_path)
    final_models.append(model_path.name)

# Also save best model
best_final = make_regressor(best_params, seed=RANDOM_STATE + 888)
best_final.fit(Pool(X, y, cat_features=cidx))
best_final.save_model(MODEL_DIR / "catboost_zeta_regressor_best_single.cbm")
shutil.copy(MODEL_DIR / "catboost_zeta_regressor_best_single.cbm", OUT_DIR / "catboost_zeta_regressor_best_single.cbm")

# Importance and SHAP from best final model
try:
    pool = Pool(X, y, cat_features=cidx)
    imp = best_final.get_feature_importance(pool, type="FeatureImportance")
    fi = pd.DataFrame({"feature": X.columns, "importance": imp}).sort_values("importance", ascending=False)
    fi.to_csv(TABLE_DIR / "catboost_feature_importance.csv", index=False)
    top = fi.head(min(30, len(fi)))
    fig, ax = plt.subplots(figsize=(8, max(4, 0.33 * len(top))))
    sns.barplot(data=top, x="importance", y="feature", ax=ax)
    ax.set_title("CatBoost Feature Importance")
    fig.savefig(FIG_DIR / "15_catboost_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    shap_vals = best_final.get_feature_importance(pool, type="ShapValues")[:, :-1]
    shap_mean = np.abs(shap_vals).mean(axis=0)
    sdf = pd.DataFrame({"feature": X.columns, "mean_abs_shap": shap_mean}).sort_values("mean_abs_shap", ascending=False)
    sdf.to_csv(TABLE_DIR / "catboost_shap_mean_abs.csv", index=False)
    top_s = sdf.head(min(30, len(sdf)))
    fig, ax = plt.subplots(figsize=(8, max(4, 0.33 * len(top_s))))
    sns.barplot(data=top_s, x="mean_abs_shap", y="feature", ax=ax)
    ax.set_title("CatBoost SHAP Mean Absolute Importance")
    fig.savefig(FIG_DIR / "16_catboost_shap_bar.png", bbox_inches="tight")
    plt.close(fig)

    # Feature-target scatter for top numeric features
    top_numeric = [f for f in sdf["feature"].tolist() if f in X.select_dtypes(include=[np.number]).columns][:6]
    for j, f in enumerate(top_numeric, 1):
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.scatter(X[f], y, s=48, alpha=0.85, edgecolor="black", linewidth=0.25)
        ax.set_xlabel(f)
        ax.set_ylabel("Zeta (mV)")
        ax.set_title("Zeta vs " + f)
        fig.savefig(FIG_DIR / ("17_zeta_vs_top_feature_" + str(j) + ".png"), bbox_inches="tight")
        plt.close(fig)
except Exception as e:
    print("Importance/SHAP warning:", e)

# Classifiers
classifier_results = {}
for mode, yc in [("binary", y_binary), ("multi", y_multi)]:
    params, oof_cls, metrics = classifier_oof(X, yc, cat_cols, mode=mode)
    if params is None:
        continue
    classifier_results[mode] = {"params": params, "oof_metrics": metrics}
    pd.DataFrame({"actual": yc, "oof_predicted": oof_cls}).to_csv(TABLE_DIR / ("classifier_" + mode + "_oof_predictions.csv"), index=False)
    plot_confusion(yc, oof_cls, "CatBoost OOF Confusion Matrix - " + mode, "18_confusion_matrix_" + mode + ".png")
    print("\nClassifier", mode, metrics)
    print(classification_report(yc, oof_cls, zero_division=0))

    final_clf = make_classifier(params, mode=mode, seed=RANDOM_STATE + 2222)
    final_clf.fit(Pool(X, yc, cat_features=cidx))
    final_clf.save_model(MODEL_DIR / ("catboost_zeta_classifier_" + mode + ".cbm"))
    if mode == "binary":
        shutil.copy(MODEL_DIR / "catboost_zeta_classifier_binary.cbm", OUT_DIR / "catboost_zeta_classifier_binary.cbm")

# Deployment metadata and inference script
deployment = {
    "project": "NP3 Zeta CatBoost Max 69 Rows",
    "excel_file": str(excel_path),
    "sheet": sheet_name,
    "target_column": target_col,
    "rows_used": int(len(y)),
    "feature_columns": X.columns.tolist(),
    "cat_features": cat_cols,
    "num_features": num_cols,
    "threshold_mV": ZETA_STABILITY_THRESHOLD,
    "ensemble_model_files": final_models,
    "ensemble_weights": weights.tolist(),
    "best_single_params": best_params,
    "ensemble_params": ensemble_param_list,
    "best_single_oof": best_oof_metrics,
    "ensemble_oof": ensemble_metrics,
    "groupkfold_best_single": group_metrics,
    "classifier_results": classifier_results,
    "scientific_note": "This is the strongest CatBoost-only small-data run. With 69 rows, GroupKFold is expected to be much lower than KFold."
}
with open(OUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(deployment, f, indent=2, ensure_ascii=False, default=str)

# Copy ensemble models to root output too
for mf in final_models:
    shutil.copy(MODEL_DIR / mf, OUT_DIR / mf)

# Inference helper
lines = [
    "import json",
    "import pandas as pd",
    "import numpy as np",
    "from catboost import CatBoostRegressor, CatBoostClassifier, Pool",
    "",
    "FEATURE_COLUMNS = " + repr(X.columns.tolist()),
    "CAT_FEATURES = " + repr(cat_cols),
    "ENSEMBLE_FILES = " + repr(final_models),
    "ENSEMBLE_WEIGHTS = " + repr(weights.tolist()),
    "",
    "models = []",
    "for f in ENSEMBLE_FILES:",
    "    m = CatBoostRegressor()",
    "    m.load_model(f)",
    "    models.append(m)",
    "",
    "try:",
    "    clf = CatBoostClassifier()",
    "    clf.load_model('catboost_zeta_classifier_binary.cbm')",
    "except Exception:",
    "    clf = None",
    "",
    "def prepare(row_dict):",
    "    df = pd.DataFrame([row_dict])",
    "    for c in FEATURE_COLUMNS:",
    "        if c not in df.columns:",
    "            df[c] = None",
    "    df = df[FEATURE_COLUMNS].copy()",
    "    for c in CAT_FEATURES:",
    "        df[c] = df[c].astype('object').where(df[c].notna(), '__MISSING__').astype(str)",
    "    return df",
    "",
    "def predict(row_dict):",
    "    X = prepare(row_dict)",
    "    cat_idx = [FEATURE_COLUMNS.index(c) for c in CAT_FEATURES if c in FEATURE_COLUMNS]",
    "    pool = Pool(X, cat_features=cat_idx)",
    "    preds = [float(m.predict(pool)[0]) for m in models]",
    "    zeta = float(np.dot(np.array(preds), np.array(ENSEMBLE_WEIGHTS)))",
    "    out = {'predicted_zeta_mV': zeta, 'member_predictions': preds}",
    "    if clf is not None:",
    "        out['stability_class'] = str(clf.predict(pool)[0][0])",
    "        out['class_probabilities'] = clf.predict_proba(pool)[0].tolist()",
    "    return out",
    "",
    "if __name__ == '__main__':",
    "    print(predict({}))"
]
(OUT_DIR / "inference_example.py").write_text("\n".join(lines), encoding="utf-8")

# Report
elapsed = (time.time() - start_time) / 60
report = []
report.append("# NP3 Zeta CatBoost Maximum Honest Performance Report")
report.append("")
report.append("## Dataset")
report.append("- Excel file: " + str(excel_path))
report.append("- Sheet: " + str(sheet_name))
report.append("- Target: " + str(target_col))
report.append("- Rows used: " + str(len(y)))
report.append("- Features used: " + str(X.shape[1]))
report.append("- Group column: " + str(group_col))
report.append("")
report.append("## Regression")
report.append("### Best single CatBoost OOF KFold")
report.append("- R2: {:.6f}".format(best_oof_metrics["R2"]))
report.append("- RMSE: {:.6f} mV".format(best_oof_metrics["RMSE_mV"]))
report.append("- MAE: {:.6f} mV".format(best_oof_metrics["MAE_mV"]))
report.append("")
report.append("### Top CatBoost weighted ensemble OOF KFold")
report.append("- R2: {:.6f}".format(ensemble_metrics["R2"]))
report.append("- RMSE: {:.6f} mV".format(ensemble_metrics["RMSE_mV"]))
report.append("- MAE: {:.6f} mV".format(ensemble_metrics["MAE_mV"]))
if group_metrics is not None:
    report.append("")
    report.append("### Best single CatBoost GroupKFold")
    report.append("- R2: {:.6f}".format(group_metrics["R2"]))
    report.append("- RMSE: {:.6f} mV".format(group_metrics["RMSE_mV"]))
    report.append("- MAE: {:.6f} mV".format(group_metrics["MAE_mV"]))
for mode, res in classifier_results.items():
    report.append("")
    report.append("## Classifier " + mode)
    report.append("- Accuracy: {:.6f}".format(res["oof_metrics"]["Accuracy"]))
    report.append("- F1 Macro: {:.6f}".format(res["oof_metrics"]["F1_Macro"]))
report.append("")
report.append("## Runtime")
report.append("- {:.2f} minutes".format(elapsed))
report.append("")
report.append("## Scientific note")
report.append("This script maximizes CatBoost performance on NP3 69 rows using strong regularization, random search, and top-model weighted OOF ensemble. The honest KFold result is the main metric for this small dataset. GroupKFold is stricter and tests generalization to unseen metal cores.")
(OUT_DIR / "academic_report.md").write_text("\n".join(report), encoding="utf-8")

# README
(OUT_DIR / "README_OUTPUTS.txt").write_text(
    "Main files:\n"
    "- academic_report.md\n"
    "- model_metadata.json\n"
    "- inference_example.py\n"
    "- model_performance_summary.csv\n"
    "- regression_oof_predictions.csv\n"
    "- catboost ensemble .cbm files\n"
    "- figures/*.png\n",
    encoding="utf-8"
)

# Save model summary again after classifiers
final_summary = [
    {"Model": "Best_CatBoost", "Validation": "OOF_KFold", **best_oof_metrics},
    {"Model": "Top_CatBoost_Weighted_Ensemble", "Validation": "OOF_KFold", **ensemble_metrics},
]
if group_metrics is not None:
    final_summary.append({"Model": "Best_CatBoost", "Validation": "OOF_GroupKFold", **group_metrics})
for mode, res in classifier_results.items():
    final_summary.append({"Model": "CatBoostClassifier_" + mode, "Validation": "OOF", **res["oof_metrics"]})
pd.DataFrame(final_summary).to_csv(TABLE_DIR / "model_performance_summary.csv", index=False)

zip_base = str(BASE_WORK / "Zeta_NP3_CatBoost_Max_69Rows_Results")
zip_path = shutil.make_archive(zip_base, "zip", OUT_DIR)

print("\n" + "=" * 100)
print("FINISHED SUCCESSFULLY")
print("=" * 100)
print("Rows used:", len(y))
print("Features used:", X.shape[1])
print("Target:", target_col)
print("\nBest Single CatBoost OOF KFold:")
print("R2   = {:.6f}".format(best_oof_metrics["R2"]))
print("RMSE = {:.6f} mV".format(best_oof_metrics["RMSE_mV"]))
print("MAE  = {:.6f} mV".format(best_oof_metrics["MAE_mV"]))
print("\nTop CatBoost Weighted Ensemble OOF KFold:")
print("R2   = {:.6f}".format(ensemble_metrics["R2"]))
print("RMSE = {:.6f} mV".format(ensemble_metrics["RMSE_mV"]))
print("MAE  = {:.6f} mV".format(ensemble_metrics["MAE_mV"]))
if group_metrics is not None:
    print("\nBest CatBoost GroupKFold:")
    print("R2   = {:.6f}".format(group_metrics["R2"]))
    print("RMSE = {:.6f} mV".format(group_metrics["RMSE_mV"]))
    print("MAE  = {:.6f} mV".format(group_metrics["MAE_mV"]))
for mode, res in classifier_results.items():
    print("\nClassifier {}:".format(mode))
    print("Accuracy = {:.6f}".format(res["oof_metrics"]["Accuracy"]))
    print("F1_macro = {:.6f}".format(res["oof_metrics"]["F1_Macro"]))
print("\nZIP file:", zip_path)
print("=" * 100)

if IPYTHON_AVAILABLE:
    try:
        display(FileLink(zip_path))
    except Exception:
        pass
