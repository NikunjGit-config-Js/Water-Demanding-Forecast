"""One-hour-ahead water demand forecasting (Zenodo record 11045013).

Steps:
    1. Load the hourly data and build features that only use the past.
    2. Split by time: 70% train, 15% validation, 15% test.
    3. Compare models with 5-fold TimeSeriesSplit on the training part.
    4. Choose the voting weights that give the lowest validation MAE.
    5. Refit fresh models on train + validation (85%) and score the test part once.

Run from the repository root:  python main.py
"""
# Key points sit next to the code they describe; every number comes from results/current/.
# MAE and RMSE are in cubic metres of water per hour.

import hashlib
import json
import platform
import urllib.request
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingRegressor, HistGradientBoostingRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler
from sklearn.tree import ExtraTreeRegressor
from xgboost import XGBRegressor

# Fixed seed makes all three ensembles repeatable: a fresh clone reproduces the committed results exactly.
SEED = 42
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "current"
DATA_FILE = ROOT / "data" / "raw" / "waterconsumption_noNaN_fixedTimechange.csv"
DATA_URL = f"https://zenodo.org/api/records/11045013/files/{DATA_FILE.name}/content"
DATA_SHA256 = "3acf63ff46af582c00748a0d46fc4f10b1038a4eaf542a9cb882275d480b093a"

TARGET = "Consumption"
LAGS = [1, 2, 3, 24, 48, 72, 168]
WINDOWS = [3, 24, 168]
CATEGORICAL = ["day_of_week", "season", "hour_period"]
VOTERS = ["bagging", "hist_gradient_boosting", "xgboost"]


# ---------- 1. Data and features ----------

# Data: 46,032 real hourly readings, 1 Jan 2016 to 1 Apr 2021, with no gaps or duplicate timestamps.
# This file version fixes daylight saving, so every day has 24 hours and lag 24 is always the same hour.
# Caveat: the authors filled 509 missing demand values before publishing (505 in the training period).
# The SHA-256 check guarantees the exact published file; any other file stops the run.
def load_data():
    if not DATA_FILE.exists():
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    if hashlib.sha256(DATA_FILE.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError(f"{DATA_FILE} does not match the expected Zenodo file")

    df = pd.read_csv(DATA_FILE)
    start_hour = df["Time"].str.strip().str[:2].astype(int)  # " 07:00-08:00 " -> 7
    df["timestamp"] = pd.to_datetime(df["Date"], format="%m/%d/%Y") + pd.to_timedelta(start_hour, unit="h")
    return df.sort_values("timestamp").reset_index(drop=True)


def add_features(df):
    """Every feature for hour t uses the calendar or values from hour t-1 and earlier."""
    df = df.copy()
    ts = df["timestamp"].dt

    # Calendar: known in advance.
    # sin/cos puts hour, weekday and month on a circle, so 23:00 and 00:00 stay neighbours.
    # One-hot weekdays let Ridge learn a separate level per day; the overlap with sin/cos does not affect trees.
    df["is_weekend"] = (ts.day_of_week >= 5).astype(int)
    df["day_of_week"] = ts.day_of_week.astype(str)
    df["season"] = ts.month.map(lambda m: ["winter", "spring", "summer", "autumn"][m % 12 // 3])
    df["hour_period"] = ts.hour.map(lambda h: ["night", "morning", "afternoon", "evening"][h // 6])
    for name, value, period in [("hour", ts.hour, 24), ("dow", ts.day_of_week, 7), ("month", ts.month - 1, 12)]:
        df[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * value / period)

    # Demand history: shift(1) keeps the current hour out of every window.
    # Lags: 1-3 h give the current level, 24/48/72 h the same hour on past days, 168 h the same hour last week.
    # Weekly pattern is strongest: validation MAE same hour last week 276.0, yesterday 291.2, previous hour 336.1.
    # Rolling windows use demand shifted by one hour, so the window for hour t ends at t-1.
    # ewm_6/ewm_24 weight recent hours more; last_change (lag_1 - lag_2) shows if demand is rising or falling.
    past = df[TARGET].shift(1)
    for lag in LAGS:
        df[f"lag_{lag}"] = df[TARGET].shift(lag)
    for w in WINDOWS:
        roll = past.rolling(w)
        df[f"roll_mean_{w}"] = roll.mean()
        df[f"roll_std_{w}"] = roll.std()
        df[f"roll_min_{w}"] = roll.min()
        df[f"roll_max_{w}"] = roll.max()
    df["ewm_6"] = past.ewm(span=6, adjust=False).mean()
    df["ewm_24"] = past.ewm(span=24, adjust=False).mean()
    df["last_change"] = df["lag_1"] - df["lag_2"]

    # Weather: past measurements only, because target-hour weather is not known yet.
    # In production, a weather forecast would replace these past measurements.
    for col in ["Temperature", "Rain", "Sun"]:
        df[f"{col}_lag_1"] = df[col].shift(1)
        df[f"{col}_lag_24"] = df[col].shift(24)
        df[f"{col}_mean_24"] = df[col].shift(1).rolling(24).mean()
    # Ordered feature: 0 = none, 1 = light, 2 = moderate, 3 = heavy.
    # Ordinal, not one-hot, to keep the order; the thresholds are fixed, so nothing is learned from the data.
    df["rain_intensity"] = pd.cut(df["Rain_lag_1"], [-np.inf, 0, 0.5, 2, np.inf], labels=False)

    # The first week has no full demand history. Weather gaps stay and are imputed later.
    # Dropping the first 168 hours leaves 45,864 rows and 42 features.
    # The 25 missing rain values are imputed inside each pipeline, so the median never includes test data.
    df = df.dropna(subset=["lag_168", "roll_mean_168"]).reset_index(drop=True)
    raw_columns = ["Date", "Time", "Temperature", "Rain", "Sun", "timestamp", TARGET]
    features = [c for c in df.columns if c not in raw_columns]
    return df, features


# ---------- 2. Chronological split ----------

# Split by time, not randomly: a random split puts future hours into training and inflates the scores.
# Train 70% (32,104 rows, to 6 Sep 2019) fits the models and runs cross-validation.
# Validation 15% (6,880 rows, to 19 Jun 2020) is used only to choose the voting weights.
# Test 15% (6,880 rows, to 1 Apr 2021) is scored once, after every choice is fixed.
def split_by_time(df):
    i, j = int(len(df) * 0.70), int(len(df) * 0.85)
    return df.iloc[:i], df.iloc[i:j], df.iloc[j:]


# ---------- Models ----------

# Preprocessing sits inside each Pipeline, so imputers, encoders and scalers learn only from training rows.
# Ridge gets Yeo-Johnson (cuts skew, accepts zeros and negatives) and RobustScaler (median/IQR, resists spikes).
# Trees get no scaling, because a split only uses the order of values, which scaling does not change.
# Bagging averages 70 randomised trees to cut variance; the boosting models add trees that fix earlier errors.
# Validation MAE: XGBoost 150.9, Bagging 153.5, HistGradientBoosting 154.7, Ridge 190.4.
# Ridge is the linear reference: every tree model beats it by more than 35 MAE.
# Hyperparameters are fixed values from the earlier version; the only choice made on validation is the weights.
def build_models(features):
    """Each model is a pipeline, so its preprocessing is fitted only on the rows passed to fit()."""
    numeric = [f for f in features if f not in CATEGORICAL]
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    tree_prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", one_hot, CATEGORICAL),
    ])
    linear_prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              PowerTransformer(method="yeo-johnson", standardize=False),
                              RobustScaler()), numeric),
        ("cat", one_hot, CATEGORICAL),
    ])
    return {
        "ridge": make_pipeline(clone(linear_prep), Ridge(alpha=2.0)),
        "bagging": make_pipeline(clone(tree_prep), BaggingRegressor(
            ExtraTreeRegressor(max_depth=20, min_samples_leaf=2), n_estimators=70,
            max_samples=0.85, max_features=0.9, random_state=SEED, n_jobs=-1)),
        "hist_gradient_boosting": make_pipeline(clone(tree_prep), HistGradientBoostingRegressor(
            learning_rate=0.07, max_iter=180, l2_regularization=0.5, random_state=SEED)),
        "xgboost": make_pipeline(clone(tree_prep), XGBRegressor(
            n_estimators=350, learning_rate=0.05, max_depth=8, min_child_weight=3,
            subsample=0.85, colsample_bytree=0.85, tree_method="hist", random_state=SEED)),
    }


# MAE is the headline metric: same unit as demand and less driven by a few big errors than RMSE.
# sMAPE instead of MAPE, because the lowest hourly demand is 1 cubic metre and MAPE would blow up there.
def scores(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": mean_squared_error(actual, predicted) ** 0.5,
        "r2": r2_score(actual, predicted),
        "smape_pct": float(np.mean(200 * np.abs(actual - predicted) / (np.abs(actual) + np.abs(predicted)))),
    }


# clone gives an untrained copy for every fit, so nothing learned carries over between folds or stages.
def fit_predict(model, fit_rows, predict_rows, features):
    fresh = clone(model).fit(fit_rows[features], fit_rows[TARGET])
    return fresh.predict(predict_rows[features])


# ---------- 3. Cross-validation on the training part ----------

# TimeSeriesSplit is an expanding window: training grows from 5,354 to 26,754 rows, each test block 5,350.
# CV stays inside the 70% training part, so validation and test remain unused.
# Weighted voting is left out of CV because its weights come from the later validation period.
# CV MAE: equal-weight voting 152.3 ± 22.8, XGBoost 156.1, Bagging 156.5, HistGradientBoosting 157.0, Ridge 184.5.
# Equal-weight voting won 4 of 5 folds; Bagging edged fold 1 (114.8 vs 115.3).
def cross_validate(models, train, features):
    rows = []
    for fold, (fit_idx, check_idx) in enumerate(TimeSeriesSplit(n_splits=5).split(train), 1):
        fit_rows, check_rows = train.iloc[fit_idx], train.iloc[check_idx]
        preds = {name: fit_predict(m, fit_rows, check_rows, features) for name, m in models.items()}
        preds["equal_weight_voting"] = np.mean([preds[v] for v in VOTERS], axis=0)
        rows += [{"model": n, "fold": fold, **scores(check_rows[TARGET], p)} for n, p in preds.items()]
    return pd.DataFrame(rows)


# ---------- 4. Voting weights ----------

# All 66 weight combinations in 0.1 steps are scored on validation: Bagging 0.3, HGB 0.2, XGBoost 0.5 wins.
# A grid of 66 options is exhaustive at this step size and easy to reproduce; stacking needs another split.
# Weighted validation MAE 149.205 vs equal weights 149.449: optimistic and small, so averaging does most of the work.
def find_voting_weights(val_preds, actual):
    """Try every weight combination in steps of 0.1 that sums to 1; keep the lowest validation MAE."""
    best_mae, best = np.inf, None
    for steps in product(range(11), repeat=len(VOTERS)):
        if sum(steps) != 10:
            continue
        weights = [s / 10 for s in steps]
        blend = sum(w * val_preds[v] for w, v in zip(weights, VOTERS))
        mae = mean_absolute_error(actual, blend)
        if mae < best_mae:
            best_mae, best = mae, weights
    return dict(zip(VOTERS, best))


# ---------- 5. Output ----------

def save_plot(test, predicted):
    n = 24 * 14  # last two weeks
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(test["timestamp"].iloc[-n:], test[TARGET].iloc[-n:], label="Actual")
    ax.plot(test["timestamp"].iloc[-n:], predicted[-n:], label="Predicted")
    ax.set(title="Test period (last two weeks)", xlabel="Time", ylabel="Water consumption (cubic metres)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "test_forecast.png", dpi=120)
    plt.close(fig)


def to_table(predictions, actual):
    return pd.DataFrame([{"model": n, **scores(actual, p)} for n, p in predictions.items()]).sort_values("mae")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df, features = add_features(load_data())
    train, val, test = split_by_time(df)
    models = build_models(features)

    cv = cross_validate(models, train, features)
    cv.to_csv(RESULTS / "cv_folds.csv", index=False)
    cv_summary = cv.groupby("model")["mae"].agg(["mean", "std"]).sort_values("mean")
    cv_summary.to_csv(RESULTS / "cv_summary.csv")
    print("5-fold TimeSeriesSplit MAE (training part only)\n", cv_summary, "\n")

    # Validation: models are fitted on train only.
    val_preds = {f"naive_lag_{lag}": val[f"lag_{lag}"].to_numpy() for lag in (1, 24, 168)}
    val_preds.update({name: fit_predict(m, train, val, features) for name, m in models.items()})
    weights = find_voting_weights(val_preds, val[TARGET])
    val_preds["equal_weight_voting"] = np.mean([val_preds[v] for v in VOTERS], axis=0)
    val_preds["weighted_voting"] = sum(weights[v] * val_preds[v] for v in VOTERS)
    val_table = to_table(val_preds, val[TARGET])
    val_table.to_csv(RESULTS / "validation_metrics.csv", index=False)
    print("Validation\n", val_table.to_string(index=False), "\n\nVoting weights:", weights, "\n")

    # The final model is fixed before the test part is used: weighted voting, refitted on 85%.
    # Final refit uses all 38,984 train + validation rows with the weights fixed, since recent data matters most.
    # Test result: MAE 157.931, RMSE 220.470, R² 0.9590, sMAPE 8.325%.
    # That is 44% lower MAE than repeating the same hour last week (282.719).
    # Limitation: an earlier version was already scored on this test period (MAE 158.251, results/historical/).
    # Limitation: forecasts are one hour ahead and need the latest demand reading.
    final = VotingRegressor([(v, models[v]) for v in VOTERS], weights=[weights[v] for v in VOTERS])
    train_val = pd.concat([train, val])
    final_pred = fit_predict(final, train_val, test, features)
    test_preds = {f"naive_lag_{lag}": test[f"lag_{lag}"].to_numpy() for lag in (1, 24, 168)}
    test_preds["weighted_voting"] = final_pred
    test_table = to_table(test_preds, test[TARGET])
    test_table.to_csv(RESULTS / "test_metrics.csv", index=False)
    print("Test\n", test_table.to_string(index=False))

    pd.DataFrame({"timestamp": test["timestamp"], "actual": test[TARGET], "predicted": final_pred}).to_csv(
        RESULTS / "test_predictions.csv", index=False)
    save_plot(test, final_pred)

    summary = {
        "data_file": DATA_FILE.name,
        "data_sha256": DATA_SHA256,
        "split": {name: {"rows": len(part), "start": str(part["timestamp"].iloc[0]), "end": str(part["timestamp"].iloc[-1])}
                  for name, part in [("train", train), ("validation", val), ("test", test)]},
        "final_refit_rows": len(train_val),
        "voting_weights": weights,
        "test_metrics": scores(test[TARGET], final_pred),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    (RESULTS / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
