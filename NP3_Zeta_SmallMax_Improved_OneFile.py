# ============================================================
# NP3 Zeta Potential - Small-Data Maximum Performance Pipeline
# Version: v2_small_max
#
# Goal:
#   Improve the result on the small official NP3 dataset (69 rows)
#   using CatBoost + multiple small-data models + weighted OOF ensemble.
#
# Kaggle:
#   1) Add the dataset containing NP3_mszeta_data.xlsx
#   2) Paste this whole file into one notebook cell, or upload/run it
#   3) Run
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
# 0) Install/import packages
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
    print("If imports fail, enable Internet in Kaggle and rerun.")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from scipy import stats
from scipy.optimize import minimize

from sklearn.base import clone
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error, median_absolute_error,
    accuracy_score, balanced_accuracy_score, f1_score, classification_report,
    confusion_matrix
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from catboost import CatBoostRegressor, CatBoostClassifier, Pool

try:
    from IPython.display import FileLink, display
    IPYTHON_AVAILABLE = True
except Exception:
    IPYTHON_AVAILABLE = False

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ============================================================
# 1) Settings
# ============================================================
# Options: "fast", "small_max", "deep"
MODE = "small_max"
ZETA_STABILITY_THRESHOLD = 30.0
FORCE_EXCEL_PATH = None
FORCE_TARGET_COLUMN = None
FORCE_SHEET_NAME = None

BASE_WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
OUT_DIR = BASE_WORK / "zeta_np3_smallmax_outputs"
DATA_DIR = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
for d in [OUT_DIR, DATA_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

if MODE == "fast":
    CAT_TRIALS = 16
    OOF_FOLDS = 5
    TUNE_FOLDS = 5
elif MODE == "deep":
    CAT_TRIALS = 70
    OOF_FOLDS = 10
    TUNE_FOLDS = 7
else:
    CAT_TRIALS = 42
    OOF_FOLDS = 7
    TUNE_FOLDS = 5

print("=" * 90)
print("NP3 ZETA SMALL-DATA MAXIMUM PERFORMANCE PIPELINE")
print("=" * 90)
print("MODE:", MODE)
print("CAT_TRIALS:", CAT_TRIALS)
print("Output:", OUT_DIR)

# ============================================================
# 2) Data loading and preparation
# ============================================================
def find_excel_file():
    if FORCE_EXCEL_PATH:
        p = Path(FORCE_EXCEL_PATH)
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    candidates = []
    for root in [Path("/kaggle/input"), Path.cwd()]:
        if root.exists():
            for p in list(root.rglob("*.xlsx")) + list(root.rglob("*.xls")):
                name = p.name.lower()
                if "np3" in name and ("zeta" in name or "mszeta" in name):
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


def add_engineered_features(X):
    X = X.copy()
    def find_col(keywords):
        for c in X.columns:
            low = c.lower()
            if all(k.lower() in low for k in keywords):
                return c
        return None

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    for c in numeric_cols:
        vals = pd.to_numeric(X[c], errors="coerce")
        if vals.notna().sum() > 0 and vals.min(skipna=True) >= 0:
            X["log1p__" + c] = np.log1p(vals)

    diameter = find_col(["diameter"])
    surface = find_col(["surface", "area"])
    sphere = find_col(["sphere", "diameter"])
    atomic = find_col(["atomic", "radius"])
    ionic = find_col(["ionic", "radius"])
    abs_en = find_col(["absolute", "electronegativity"])
    bandgap = find_col(["band", "gap"])
    mw = find_col(["MW"])
    sigma = None
    for c in X.columns:
        if "Σx" in c or "sigma" in c.lower():
            sigma = c
            break

    eps = 1e-9
    if surface and diameter:
        X["engineered_surface_per_diameter"] = pd.to_numeric(X[surface], errors="coerce") / (pd.to_numeric(X[diameter], errors="coerce") + eps)
    if sphere and diameter:
        X["engineered_sphere_to_tem_ratio"] = pd.to_numeric(X[sphere], errors="coerce") / (pd.to_numeric(X[diameter], errors="coerce") + eps)
    if atomic and ionic:
        X["engineered_ionic_to_atomic_radius"] = pd.to_numeric(X[ionic], errors="coerce") / (pd.to_numeric(X[atomic], errors="coerce") + eps)
    if abs_en and bandgap:
        X["engineered_absEN_x_bandgap"] = pd.to_numeric(X[abs_en], errors="coerce") * pd.to_numeric(X[bandgap], errors="coerce")
    if sigma and mw:
        X["engineered_sigma_per_MW"] = pd.to_numeric(X[sigma], errors="coerce") / (pd.to_numeric(X[mw], errors="coerce") + eps)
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

    cat_cols = []
    num_cols = []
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
# 3) Metrics and plotting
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
    return {"R2": float(r2), "Adjusted_R2": float(adj), "RMSE_mV": rmse, "MAE_mV": mae, "Median_AE_mV": med, "Pearson_r": pear, "Spearman_r": spear}


def clf_metrics(y_true, y_pred):
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "F1_Macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1_Weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    }


def plot_actual_pred(y_true, y_pred, title, filename):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = reg_metrics(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    err = np.abs(y_true - y_pred)
    sc = ax.scatter(y_true, y_pred, c=err, cmap="viridis", s=48, alpha=0.88, edgecolor="black", linewidth=0.25)
    plt.colorbar(sc, ax=ax).set_label("Absolute error (mV)")
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    pad = 0.06 * (mx - mn) if mx > mn else 1.0
    ax.plot([mn - pad, mx + pad], [mn - pad, mx + pad], "--", linewidth=2, label="Ideal 1:1")
    try:
        slope, intercept = np.polyfit(y_true, y_pred, 1)
        xs = np.linspace(mn - pad, mx + pad, 100)
        ax.plot(xs, slope * xs + intercept, linewidth=2, label="Fitted line")
    except Exception:
        pass
    txt = "n = {}\nR² = {:.3f}\nRMSE = {:.2f} mV\nMAE = {:.2f} mV".format(len(y_true), m["R2"], m["RMSE_mV"], m["MAE_mV"])
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", bbox=dict(boxstyle="round", facecolor="white", alpha=0.88))
    ax.set_xlabel("Experimental Zeta Potential (mV)")
    ax.set_ylabel("Predicted Zeta Potential (mV)")
    ax.set_title(title)
    ax.set_xlim(mn - pad, mx + pad)
    ax.set_ylim(mn - pad, mx + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, title, filename):
    labels = sorted(pd.Series(y_true).dropna().unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ============================================================
# 4) Model builders and OOF utilities
# ============================================================
def cat_indices(X, cat_cols):
    return [X.columns.get_loc(c) for c in cat_cols if c in X.columns]


def make_cat_regressor(params=None, seed=RANDOM_STATE):
    base = dict(loss_function="RMSE", eval_metric="RMSE", bootstrap_type="Bayesian", od_type="Iter", od_wait=120, random_seed=seed, allow_writing_files=False, verbose=False, thread_count=-1)
    if params:
        base.update(params)
    return CatBoostRegressor(**base)


def make_cat_classifier(params=None, mode="binary", seed=RANDOM_STATE):
    base = dict(loss_function="Logloss" if mode == "binary" else "MultiClass", eval_metric="F1" if mode == "binary" else "TotalF1", bootstrap_type="Bayesian", auto_class_weights="Balanced", od_type="Iter", od_wait=120, random_seed=seed, allow_writing_files=False, verbose=False, thread_count=-1)
    if params:
        base.update(params)
    return CatBoostClassifier(**base)


def sample_cat_params(rng):
    return {
        "iterations": int(rng.integers(800, 3500 if MODE != "deep" else 6000)),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.012), np.log(0.09)))),
        "depth": int(rng.integers(3, 8)),
        "l2_leaf_reg": float(np.exp(rng.uniform(np.log(2.0), np.log(100.0)))),
        "random_strength": float(np.exp(rng.uniform(np.log(0.2), np.log(12.0)))),
        "bagging_temperature": float(rng.uniform(0.0, 4.0)),
        "border_count": int(rng.choice([64, 128, 254])),
        "rsm": float(rng.uniform(0.68, 1.0)),
        "min_data_in_leaf": int(rng.integers(1, 10))
    }


def make_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(num_cols, cat_cols, scaler="robust"):
    scale = StandardScaler() if scaler == "standard" else RobustScaler()
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scale)])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")), ("onehot", make_onehot())])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)], remainder="drop")


def get_kfold_splits(X, y, n_splits):
    n_splits = max(2, min(n_splits, len(X)))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))


def get_group_splits(X, y, groups, n_splits):
    if groups is None or pd.Series(groups).nunique() < 3:
        return None
    n_splits = max(2, min(n_splits, pd.Series(groups).nunique()))
    return list(GroupKFold(n_splits=n_splits).split(X, y, groups))


def cv_predict_sklearn(model, X, y, splits):
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, 1):
        m = clone(model)
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[va])
        oof[va] = pred
        row = reg_metrics(y.iloc[va], pred, n_features=X.shape[1])
        row["fold"] = fold
        fold_rows.append(row)
    return oof, pd.DataFrame(fold_rows)


def cv_predict_catboost(params, X, y, cat_cols, splits):
    cidx = cat_indices(X, cat_cols)
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, 1):
        model = make_cat_regressor(params, seed=RANDOM_STATE + fold)
        train_pool = Pool(X.iloc[tr], y.iloc[tr], cat_features=cidx)
        valid_pool = Pool(X.iloc[va], y.iloc[va], cat_features=cidx)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        pred = model.predict(valid_pool)
        oof[va] = pred
        row = reg_metrics(y.iloc[va], pred, n_features=X.shape[1])
        row["fold"] = fold
        fold_rows.append(row)
    return oof, pd.DataFrame(fold_rows)


def tune_catboost_regressor(X, y, cat_cols):
    rng = np.random.default_rng(RANDOM_STATE)
    splits = get_kfold_splits(X, y, TUNE_FOLDS)
    best_params = None
    best_rmse = np.inf
    rows = []
    print("\nTuning CatBoost Regressor...")
    for trial in range(1, CAT_TRIALS + 1):
        params = sample_cat_params(rng)
        oof, _ = cv_predict_catboost(params, X, y, cat_cols, splits)
        m = reg_metrics(y, oof, n_features=X.shape[1])
        row = {"trial": trial, **m, **params}
        rows.append(row)
        if m["RMSE_mV"] < best_rmse:
            best_rmse = m["RMSE_mV"]
            best_params = params
            print("  trial {:03d}: best RMSE={:.4f}, R2={:.4f}, MAE={:.4f}".format(trial, m["RMSE_mV"], m["R2"], m["MAE_mV"]))
    df = pd.DataFrame(rows).sort_values("RMSE_mV")
    df.to_csv(TABLE_DIR / "catboost_regressor_tuning_results.csv", index=False)
    with open(TABLE_DIR / "catboost_regressor_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    return best_params, df


def build_model_zoo(num_cols, cat_cols):
    prep_r = make_preprocessor(num_cols, cat_cols, "robust")
    prep_s = make_preprocessor(num_cols, cat_cols, "standard")
    zoo = []
    for C in [3, 10, 30, 100]:
        for gamma in ["scale", 0.01, 0.03, 0.1]:
            zoo.append(("SVR_rbf_C{}_g{}".format(C, gamma), Pipeline([("prep", prep_s), ("model", SVR(kernel="rbf", C=C, gamma=gamma, epsilon=2.0))])))
    for alpha in [0.1, 1.0, 3.0, 10.0]:
        for gamma in [0.003, 0.01, 0.03, 0.1]:
            zoo.append(("KernelRidge_rbf_a{}_g{}".format(alpha, gamma), Pipeline([("prep", prep_s), ("model", KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma))])))
    for alpha in [0.1, 1.0, 10.0, 50.0]:
        zoo.append(("Ridge_alpha{}".format(alpha), Pipeline([("prep", prep_s), ("model", Ridge(alpha=alpha))])))
    for alpha in [0.01, 0.05, 0.1, 0.5]:
        zoo.append(("ElasticNet_alpha{}".format(alpha), Pipeline([("prep", prep_s), ("model", ElasticNet(alpha=alpha, l1_ratio=0.2, random_state=RANDOM_STATE, max_iter=5000))])))
    for n in [300, 800]:
        for leaf in [1, 2, 4]:
            zoo.append(("ExtraTrees_n{}_leaf{}".format(n, leaf), Pipeline([("prep", prep_r), ("model", ExtraTreesRegressor(n_estimators=n, min_samples_leaf=leaf, max_features=0.8, random_state=RANDOM_STATE, n_jobs=-1))])))
            zoo.append(("RandomForest_n{}_leaf{}".format(n, leaf), Pipeline([("prep", prep_r), ("model", RandomForestRegressor(n_estimators=n, min_samples_leaf=leaf, max_features=0.8, random_state=RANDOM_STATE, n_jobs=-1))])))
    for k in [3, 5, 7, 9]:
        zoo.append(("KNN_k{}".format(k), Pipeline([("prep", prep_s), ("model", KNeighborsRegressor(n_neighbors=k, weights="distance"))])))
    return zoo


def evaluate_model_zoo(X, y, num_cols, cat_cols):
    splits = get_kfold_splits(X, y, TUNE_FOLDS)
    zoo = build_model_zoo(num_cols, cat_cols)
    rows = []
    predictions = {}
    models = {}
    print("\nEvaluating sklearn model zoo: {} candidates".format(len(zoo)))
    for i, (name, model) in enumerate(zoo, 1):
        try:
            oof, _ = cv_predict_sklearn(model, X, y, splits)
            m = reg_metrics(y, oof, n_features=X.shape[1])
            rows.append({"model_name": name, **m})
            predictions[name] = oof
            models[name] = model
            if i % 10 == 0:
                best = pd.DataFrame(rows).sort_values("RMSE_mV").iloc[0]
                print("  checked {:03d}/{} | best: {} R2={:.4f} RMSE={:.3f}".format(i, len(zoo), best["model_name"], best["R2"], best["RMSE_mV"]))
        except Exception as e:
            rows.append({"model_name": name, "error": str(e)})
    df = pd.DataFrame(rows).sort_values("RMSE_mV", na_position="last")
    df.to_csv(TABLE_DIR / "sklearn_model_zoo_results.csv", index=False)
    return df, predictions, models


def optimize_ensemble_weights(pred_matrix, y):
    n_models = pred_matrix.shape[1]
    yv = np.asarray(y, dtype=float)
    def objective(w):
        return np.sqrt(mean_squared_error(yv, pred_matrix @ w))
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * n_models
    x0 = np.ones(n_models) / n_models
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 1000})
    return res.x if res.success else x0


def oof_classifier_catboost(X, y_class, cat_cols, mode="binary"):
    if y_class.nunique() < 2 or y_class.value_counts().min() < 2:
        return None, None, None, None
    cidx = cat_indices(X, cat_cols)
    min_class = int(y_class.value_counts().min())
    splits_n = max(2, min(OOF_FOLDS, min_class))
    splits = list(StratifiedKFold(n_splits=splits_n, shuffle=True, random_state=RANDOM_STATE).split(X, y_class))
    rng = np.random.default_rng(RANDOM_STATE + 500)
    best_params = None
    best_f1 = -np.inf
    rows = []
    trials = 22 if MODE != "fast" else 10
    for t in range(1, trials + 1):
        params = sample_cat_params(rng)
        params["iterations"] = min(params["iterations"], 2800)
        oof = pd.Series(index=y_class.index, dtype=object)
        for fold, (tr, va) in enumerate(splits, 1):
            model = make_cat_classifier(params, mode=mode, seed=RANDOM_STATE + fold)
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
            print("  classifier {} trial {:03d}: best F1={:.4f}, acc={:.4f}".format(mode, t, m["F1_Macro"], m["Accuracy"]))
    oof = pd.Series(index=y_class.index, dtype=object)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, 1):
        model = make_cat_classifier(best_params, mode=mode, seed=RANDOM_STATE + fold)
        train_pool = Pool(X.iloc[tr], y_class.iloc[tr], cat_features=cidx)
        valid_pool = Pool(X.iloc[va], y_class.iloc[va], cat_features=cidx)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        pred = np.asarray(model.predict(valid_pool)).reshape(-1)
        oof.iloc[va] = pred
        fold_row = clf_metrics(y_class.iloc[va], pred)
        fold_row["fold"] = fold
        fold_rows.append(fold_row)
    metrics = clf_metrics(y_class, oof)
    pd.DataFrame(rows).sort_values("F1_Macro", ascending=False).to_csv(TABLE_DIR / "classifier_{}_tuning.csv".format(mode), index=False)
    pd.DataFrame(fold_rows).to_csv(TABLE_DIR / "classifier_{}_oof_fold_metrics.csv".format(mode), index=False)
    return best_params, oof, metrics, pd.DataFrame(fold_rows)

# ============================================================
# 5) Run pipeline
# ============================================================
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
pd.DataFrame({"column": df.columns, "dtype": [str(df[c].dtype) for c in df.columns], "missing_count": [int(df[c].isna().sum()) for c in df.columns], "missing_percent": [float(df[c].isna().mean() * 100) for c in df.columns], "role": ["target" if c == target_col else ("feature" if c in X.columns else "excluded") for c in df.columns]}).to_csv(TABLE_DIR / "data_dictionary.csv", index=False)

y_binary, y_multi = zeta_classes(y, ZETA_STABILITY_THRESHOLD)
pd.DataFrame({"Zeta_mV": y, "binary_class": y_binary, "multi_class": y_multi}).to_csv(TABLE_DIR / "charge_classes.csv", index=False)

sns.set_context("notebook")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25})
fig, ax = plt.subplots(figsize=(7.5, 5.2))
sns.histplot(y, kde=True, bins=min(25, max(8, int(len(y) / 3))), ax=ax)
ax.axvline(-ZETA_STABILITY_THRESHOLD, linestyle="--", linewidth=2, label="-30 mV")
ax.axvline(ZETA_STABILITY_THRESHOLD, linestyle="--", linewidth=2, label="+30 mV")
ax.set_title("Zeta Potential Distribution")
ax.set_xlabel("Zeta Potential (mV)")
ax.legend()
fig.savefig(FIG_DIR / "01_zeta_distribution.png", dpi=300, bbox_inches="tight")
plt.close(fig)

start_time = time.time()
best_cat_params, cat_tuning_df = tune_catboost_regressor(X, y, cat_cols)
kfold_splits = get_kfold_splits(X, y, OOF_FOLDS)
cat_oof, cat_fold_df = cv_predict_catboost(best_cat_params, X, y, cat_cols, kfold_splits)
cat_oof_metrics = reg_metrics(y, cat_oof, n_features=X.shape[1])
print("\nCatBoost OOF KFold:", cat_oof_metrics)

sk_results, sk_oof_preds, sk_models = evaluate_model_zoo(X, y, num_cols, cat_cols)

oof_pred_dict = {"CatBoost": cat_oof}
top_sk = sk_results.dropna(subset=["RMSE_mV"]).head(8)
for name in top_sk["model_name"].tolist():
    if name in sk_oof_preds:
        oof_pred_dict[name] = sk_oof_preds[name]

oof_matrix = np.column_stack([oof_pred_dict[k] for k in oof_pred_dict])
weights = optimize_ensemble_weights(oof_matrix, y)
ensemble_pred = oof_matrix @ weights
ensemble_metrics = reg_metrics(y, ensemble_pred, n_features=X.shape[1])

ensemble_weight_df = pd.DataFrame({"model_name": list(oof_pred_dict.keys()), "weight": weights}).sort_values("weight", ascending=False)
ensemble_weight_df.to_csv(TABLE_DIR / "ensemble_weights.csv", index=False)

model_rows = [{"model_name": "CatBoost", **cat_oof_metrics}]
for _, row in sk_results.dropna(subset=["RMSE_mV"]).iterrows():
    model_rows.append({"model_name": row["model_name"], "R2": row["R2"], "RMSE_mV": row["RMSE_mV"], "MAE_mV": row["MAE_mV"], "Median_AE_mV": row["Median_AE_mV"]})
model_rows.append({"model_name": "Weighted_Ensemble_OOF", **ensemble_metrics})
model_summary = pd.DataFrame(model_rows).sort_values("RMSE_mV")
model_summary.to_csv(TABLE_DIR / "regression_model_comparison_oof.csv", index=False)

print("\nBest OOF regression models:")
print(model_summary.head(10).to_string(index=False))

plot_actual_pred(y, cat_oof, "CatBoost OOF KFold: Actual vs Predicted", "02_catboost_oof_actual_vs_predicted.png")
plot_actual_pred(y, ensemble_pred, "Weighted Ensemble OOF: Actual vs Predicted", "03_ensemble_oof_actual_vs_predicted.png")

pred_df = df.copy()
pred_df["OOF_CatBoost_Zeta_mV"] = cat_oof
pred_df["OOF_Ensemble_Zeta_mV"] = ensemble_pred
pred_df["OOF_Ensemble_Residual_mV"] = y.values - ensemble_pred
pred_df["OOF_Ensemble_Absolute_Error_mV"] = np.abs(y.values - ensemble_pred)

group_metrics = None
group_splits = get_group_splits(X, y, groups, 5)
if group_splits:
    group_cat_oof, _ = cv_predict_catboost(best_cat_params, X, y, cat_cols, group_splits)
    group_metrics = reg_metrics(y, group_cat_oof, n_features=X.shape[1])
    pred_df["OOF_GroupKFold_CatBoost_Zeta_mV"] = group_cat_oof
    plot_actual_pred(y, group_cat_oof, "CatBoost GroupKFold OOF: Actual vs Predicted", "04_catboost_groupkfold_oof.png")
    print("\nCatBoost GroupKFold OOF:", group_metrics)

pred_df.to_csv(TABLE_DIR / "regression_oof_predictions.csv", index=False)

cidx = cat_indices(X, cat_cols)
final_cat = make_cat_regressor(best_cat_params)
final_cat.fit(Pool(X, y, cat_features=cidx))
final_cat.save_model(MODEL_DIR / "catboost_zeta_regressor.cbm")
joblib.dump(final_cat, MODEL_DIR / "catboost_zeta_regressor.joblib")

final_sklearn_models = {}
for name in top_sk["model_name"].tolist():
    if name in sk_models:
        model = clone(sk_models[name])
        model.fit(X, y)
        final_sklearn_models[name] = model
joblib.dump(final_sklearn_models, MODEL_DIR / "top_sklearn_regressors.joblib")

ensemble_bundle = {"model_names": list(oof_pred_dict.keys()), "weights": weights.tolist(), "feature_columns": X.columns.tolist(), "cat_features": cat_cols, "num_features": num_cols, "target_column": target_col, "threshold_mV": ZETA_STABILITY_THRESHOLD}
joblib.dump(ensemble_bundle, MODEL_DIR / "weighted_ensemble_bundle.joblib")

try:
    pool = Pool(X, y, cat_features=cidx)
    imp = final_cat.get_feature_importance(pool, type="FeatureImportance")
    fi = pd.DataFrame({"feature": X.columns, "importance": imp}).sort_values("importance", ascending=False)
    fi.to_csv(TABLE_DIR / "catboost_feature_importance.csv", index=False)
    top = fi.head(min(25, len(fi)))
    fig, ax = plt.subplots(figsize=(8, max(4, 0.34 * len(top))))
    sns.barplot(data=top, x="importance", y="feature", ax=ax)
    ax.set_title("CatBoost Feature Importance")
    fig.savefig(FIG_DIR / "05_catboost_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
except Exception as e:
    print("Importance warning:", e)

# Classifiers
classifier_results = {}
for mode, yc in [("binary", y_binary), ("multi", y_multi)]:
    print("\nTraining classifier:", mode)
    best_params, oof_cls, cls_metrics, fold_df = oof_classifier_catboost(X, yc, cat_cols, mode=mode)
    if best_params is None:
        continue
    print("Classifier {} metrics:".format(mode), cls_metrics)
    print(classification_report(yc, oof_cls, zero_division=0))
    plot_confusion_matrix(yc, oof_cls, "OOF Confusion Matrix - " + mode, "06_confusion_matrix_" + mode + ".png")
    pd.DataFrame({"actual": yc, "oof_predicted": oof_cls}).to_csv(TABLE_DIR / "classifier_{}_oof_predictions.csv".format(mode), index=False)
    final_clf = make_cat_classifier(best_params, mode=mode)
    final_clf.fit(Pool(X, yc, cat_features=cidx))
    final_clf.save_model(MODEL_DIR / "catboost_zeta_classifier_{}.cbm".format(mode))
    joblib.dump(final_clf, MODEL_DIR / "catboost_zeta_classifier_{}.joblib".format(mode))
    classifier_results[mode] = {"params": best_params, "oof_metrics": cls_metrics}

# Deployment helper
inference_lines = [
    "# Inference helper for NP3 Zeta CatBoost model",
    "import pandas as pd",
    "from catboost import CatBoostRegressor, CatBoostClassifier, Pool",
    "FEATURE_COLUMNS = {!r}".format(X.columns.tolist()),
    "CAT_FEATURES = {!r}".format(cat_cols),
    "reg = CatBoostRegressor()",
    "reg.load_model('catboost_zeta_regressor.cbm')",
    "try:",
    "    clf = CatBoostClassifier()",
    "    clf.load_model('catboost_zeta_classifier_binary.cbm')",
    "except Exception:",
    "    clf = None",
    "def prepare(row_dict):",
    "    df = pd.DataFrame([row_dict])",
    "    for c in FEATURE_COLUMNS:",
    "        if c not in df.columns:",
    "            df[c] = None",
    "    df = df[FEATURE_COLUMNS].copy()",
    "    for c in CAT_FEATURES:",
    "        df[c] = df[c].astype('object').where(df[c].notna(), '__MISSING__').astype(str)",
    "    return df",
    "def predict(row_dict):",
    "    X = prepare(row_dict)",
    "    cat_idx = [FEATURE_COLUMNS.index(c) for c in CAT_FEATURES if c in FEATURE_COLUMNS]",
    "    pool = Pool(X, cat_features=cat_idx)",
    "    out = {'catboost_predicted_zeta_mV': float(reg.predict(pool)[0])}",
    "    if clf is not None:",
    "        out['stability_class'] = str(clf.predict(pool)[0][0])",
    "        out['class_probabilities'] = clf.predict_proba(pool)[0].tolist()",
    "    return out",
    "if __name__ == '__main__':",
    "    print(predict({}))"
]
(OUT_DIR / "inference_example.py").write_text("\n".join(inference_lines), encoding="utf-8")

for fname in ["catboost_zeta_regressor.cbm", "catboost_zeta_classifier_binary.cbm", "weighted_ensemble_bundle.joblib"]:
    src = MODEL_DIR / fname
    if src.exists():
        shutil.copy(src, OUT_DIR / fname)

summary_rows = []
summary_rows.append({"Model": "CatBoost", "Validation": "OOF_KFold", **cat_oof_metrics})
summary_rows.append({"Model": "Weighted_Ensemble", "Validation": "OOF_KFold", **ensemble_metrics})
if group_metrics is not None:
    summary_rows.append({"Model": "CatBoost", "Validation": "OOF_GroupKFold", **group_metrics})
for mode, res in classifier_results.items():
    summary_rows.append({"Model": "CatBoostClassifier_" + mode, "Validation": "OOF", **res["oof_metrics"]})
pd.DataFrame(summary_rows).to_csv(TABLE_DIR / "model_performance_summary.csv", index=False)

metadata = {"project": "NP3 Zeta Small-Max Pipeline", "excel_file": str(excel_path), "sheet": sheet_name, "target_column": target_col, "rows_used": int(len(y)), "features_used": int(X.shape[1]), "cat_features": cat_cols, "num_features_count": len(num_cols), "group_column": group_col, "catboost_oof_kfold": cat_oof_metrics, "weighted_ensemble_oof_kfold": ensemble_metrics, "catboost_groupkfold": group_metrics, "classifier_results": classifier_results, "ensemble_weights": ensemble_weight_df.to_dict(orient="records"), "scientific_note": "Dataset has only 69 rows. KFold and especially GroupKFold are the honest metrics. High random split scores may be optimistic."}
with open(OUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

elapsed = (time.time() - start_time) / 60
report_lines = [
    "# NP3 Zeta Small-Max CatBoost/Ensemble Report", "", "## Dataset",
    "- Excel file: {}".format(excel_path), "- Sheet: {}".format(sheet_name), "- Target: {}".format(target_col), "- Rows used: {}".format(len(y)), "- Features used: {}".format(X.shape[1]), "- Group column: {}".format(group_col), "", "## Main Regression Results", "### CatBoost OOF KFold",
    "- R2: {:.6f}".format(cat_oof_metrics["R2"]), "- RMSE: {:.6f} mV".format(cat_oof_metrics["RMSE_mV"]), "- MAE: {:.6f} mV".format(cat_oof_metrics["MAE_mV"]), "", "### Weighted Ensemble OOF KFold", "- R2: {:.6f}".format(ensemble_metrics["R2"]), "- RMSE: {:.6f} mV".format(ensemble_metrics["RMSE_mV"]), "- MAE: {:.6f} mV".format(ensemble_metrics["MAE_mV"])
]
if group_metrics is not None:
    report_lines += ["", "### CatBoost GroupKFold by {}".format(group_col), "- R2: {:.6f}".format(group_metrics["R2"]), "- RMSE: {:.6f} mV".format(group_metrics["RMSE_mV"]), "- MAE: {:.6f} mV".format(group_metrics["MAE_mV"])]
for mode, res in classifier_results.items():
    report_lines += ["", "## Classifier {}".format(mode), "- Accuracy: {:.6f}".format(res["oof_metrics"]["Accuracy"]), "- F1 Macro: {:.6f}".format(res["oof_metrics"]["F1_Macro"])]
report_lines += ["", "## Runtime", "- {:.2f} minutes".format(elapsed), "", "## Scientific note", "This script maximizes performance on the 69-row NP3 dataset using model selection and OOF ensembling. Because the dataset is very small, GroupKFold remains the strictest generalization metric."]
(OUT_DIR / "academic_report.md").write_text("\n".join(report_lines), encoding="utf-8")

(OUT_DIR / "README_OUTPUTS.txt").write_text("Main ZIP contents:\n- academic_report.md\n- model_metadata.json\n- inference_example.py\n- models/catboost_zeta_regressor.cbm\n- models/catboost_zeta_classifier_binary.cbm\n- tables/model_performance_summary.csv\n- tables/regression_model_comparison_oof.csv\n- figures/\n", encoding="utf-8")

zip_base = str(BASE_WORK / "Zeta_NP3_SmallMax_Improved_Results")
zip_path = shutil.make_archive(zip_base, "zip", OUT_DIR)

print("\n" + "=" * 90)
print("FINISHED SUCCESSFULLY")
print("=" * 90)
print("Rows used:", len(y))
print("Features used:", X.shape[1])
print("Target:", target_col)
print("\nCatBoost OOF KFold:")
print("R2   = {:.6f}".format(cat_oof_metrics["R2"]))
print("RMSE = {:.6f} mV".format(cat_oof_metrics["RMSE_mV"]))
print("MAE  = {:.6f} mV".format(cat_oof_metrics["MAE_mV"]))
print("\nWeighted Ensemble OOF KFold:")
print("R2   = {:.6f}".format(ensemble_metrics["R2"]))
print("RMSE = {:.6f} mV".format(ensemble_metrics["RMSE_mV"]))
print("MAE  = {:.6f} mV".format(ensemble_metrics["MAE_mV"]))
if group_metrics is not None:
    print("\nCatBoost GroupKFold:")
    print("R2   = {:.6f}".format(group_metrics["R2"]))
    print("RMSE = {:.6f} mV".format(group_metrics["RMSE_mV"]))
    print("MAE  = {:.6f} mV".format(group_metrics["MAE_mV"]))
for mode, res in classifier_results.items():
    print("\nClassifier {}:".format(mode))
    print("Accuracy = {:.6f}".format(res["oof_metrics"]["Accuracy"]))
    print("F1_macro = {:.6f}".format(res["oof_metrics"]["F1_Macro"]))
print("\nZIP file:", zip_path)
print("=" * 90)

if IPYTHON_AVAILABLE:
    try:
        display(FileLink(zip_path))
    except Exception:
        pass
