"""One-hour-ahead water demand forecasting (Zenodo record 11045013).

Steps:
    1. Load the hourly data and build features that only use the past.
    2. Split by time: 70% train, 15% validation, 15% test.
    3. Compare models with 5-fold TimeSeriesSplit on the training part.
    4. Choose the voting weights that give the lowest validation MAE.
    5. Refit fresh models on train + validation (85%) and score the test part once.

Run from the repository root:  python main.py
"""
# Design notes are written as Q&A next to the code they explain. Every number quoted in them
# comes from the committed run in results/current/ (package versions in requirements.txt).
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

# Q: Why a fixed seed?
# A: Bagging, HistGradientBoosting and XGBoost all use randomness. With SEED fixed, a fresh
#    clone of the repository reproduces the committed result files exactly.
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

# Q: Which of the three Zenodo files is used, and why?
# A: waterconsumption_noNaN_fixedTimechange.csv. The dataset authors adjusted the
#    daylight-saving changes so that every day has exactly 24 hours, so "24 rows back" is
#    always the same clock hour yesterday. The file has 46,032 hourly rows from
#    1 January 2016 to 1 April 2021, with no gaps and no duplicate timestamps.
# Q: Is anything in that file not an original measurement?
# A: Yes. The raw file has 509 missing demand values that the authors filled before
#    publishing: interpolation for short gaps and averages of earlier years for a long
#    gap in June 2017. 505 of the 509 fall in the training period.
# Q: Why check a SHA-256 hash?
# A: It proves the run used the exact published file. A changed or corrupted file stops
#    the script instead of silently producing different numbers.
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
    # Q: Why sin/cos for hour, weekday and month?
    # A: Time is circular: hour 23 is next to hour 0, but as plain numbers they are 23 apart.
    #    Putting the value on a circle with sin and cos keeps neighbouring hours close.
    # Q: Why one-hot day_of_week as well as dow_sin/dow_cos?
    # A: Ridge learns one coefficient per column, so one-hot columns let it give each weekday
    #    its own level. The two encodings overlap; trees are unaffected and Ridge's penalty
    #    keeps the overlap in check.
    df["is_weekend"] = (ts.day_of_week >= 5).astype(int)
    df["day_of_week"] = ts.day_of_week.astype(str)
    df["season"] = ts.month.map(lambda m: ["winter", "spring", "summer", "autumn"][m % 12 // 3])
    df["hour_period"] = ts.hour.map(lambda h: ["night", "morning", "afternoon", "evening"][h // 6])
    for name, value, period in [("hour", ts.hour, 24), ("dow", ts.day_of_week, 7), ("month", ts.month - 1, 12)]:
        df[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * value / period)

    # Demand history: shift(1) keeps the current hour out of every window.
    # Q: Why lags of 1, 2, 3, 24, 48, 72 and 168 hours?
    # A: 1-3 hours give the current level. 24, 48 and 72 give the same hour on the previous
    #    three days, and 168 the same hour last week, because demand follows daily and
    #    weekly routines.
    # Q: Is there evidence for the daily and weekly pattern?
    # A: The simple "copy an earlier value" baselines on the validation period:
    #    same hour last week MAE 276.0, same hour yesterday 291.2, previous hour 336.1.
    #    The previous hour is the worst guess because demand changes quickly during the day.
    # Q: How do the rolling features avoid using the value being predicted?
    # A: They are calculated on `past`, the demand series shifted by one hour, so the window
    #    for hour t ends at t-1. A plain rolling mean would include hour t itself.
    # Q: What do ewm_6, ewm_24 and last_change add?
    # A: Exponentially weighted means give more weight to the most recent hours.
    #    last_change (lag_1 - lag_2) tells the model whether demand is rising or falling.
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
    # Q: Why not use the temperature, rain and sun of the hour being predicted?
    # A: Those are observed during that hour, so they are not available when the forecast
    #    is made. A production system would use a weather forecast instead.
    for col in ["Temperature", "Rain", "Sun"]:
        df[f"{col}_lag_1"] = df[col].shift(1)
        df[f"{col}_lag_24"] = df[col].shift(24)
        df[f"{col}_mean_24"] = df[col].shift(1).rolling(24).mean()
    # Ordered feature: 0 = none, 1 = light, 2 = moderate, 3 = heavy.
    # Q: Why encode rain intensity as 0-3 instead of one-hot?
    # A: The levels have a natural order, and a single ordered number keeps it. One-hot
    #    columns would treat "heavy" as no closer to "moderate" than to "none". The
    #    thresholds are fixed in the code, so nothing here is learned from the data.
    df["rain_intensity"] = pd.cut(df["Rain_lag_1"], [-np.inf, 0, 0.5, 2, np.inf], labels=False)

    # The first week has no full demand history. Weather gaps stay and are imputed later.
    # Q: How many rows remain, and how many features?
    # A: Dropping the first 168 hours leaves 45,864 rows, with 42 features.
    # Q: Why not fill the missing weather values here?
    # A: Rain has 25 missing values. Filling them here with a median of the whole dataset
    #    would use test-period values. They are imputed inside each model's pipeline instead.
    df = df.dropna(subset=["lag_168", "roll_mean_168"]).reset_index(drop=True)
    raw_columns = ["Date", "Time", "Temperature", "Rain", "Sun", "timestamp", TARGET]
    features = [c for c in df.columns if c not in raw_columns]
    return df, features


# ---------- 2. Chronological split ----------

# Q: Why split by time instead of randomly?
# A: A random split puts hours from the future into training, and neighbouring hours are
#    almost identical, so the scores would look better than real forecasting. Splitting by
#    time matches real use: learn from the past, predict what comes next.
# Q: What does each part do?
# A: Train (70%, 32,104 rows, until 6 Sep 2019 15:00) fits the models and runs the
#    cross-validation. Validation (15%, 6,880 rows, until 19 Jun 2020 07:00) chooses the
#    voting weights. Test (15%, 6,880 rows, until 1 Apr 2021 23:00) is scored once, after
#    every choice is fixed.
def split_by_time(df):
    i, j = int(len(df) * 0.70), int(len(df) * 0.85)
    return df.iloc[:i], df.iloc[i:j], df.iloc[j:]


# ---------- Models ----------

# Q: How does preprocessing learn only from training data?
# A: Each imputer, encoder and scaler sits inside the model's Pipeline. Calling fit learns
#    the medians, categories and Yeo-Johnson parameters only from the rows passed to fit:
#    the earlier block in each CV fold, the 70% training part for validation, and the 85%
#    for the final model.
# Q: Why Yeo-Johnson and RobustScaler for Ridge but not for the tree models?
# A: Ridge fits a weighted sum of the inputs and its penalty depends on their scale, so
#    skewed features and outliers hurt it. Yeo-Johnson reduces skew and, unlike Box-Cox,
#    accepts zero and negative values (rain is often 0 and last_change can be negative).
#    RobustScaler uses the median and interquartile range, so demand spikes do not set the
#    scale. Tree splits only use the order of values, which scaling does not change.
# Q: Why Bagging, HistGradientBoosting and XGBoost?
# A: They reduce error in different ways. Bagging averages 70 randomised trees, each grown
#    on a random 85% sample of rows drawn with replacement, which mainly reduces variance.
#    The two boosting models add trees one after another, each correcting the errors left
#    by the previous ones. Validation MAE: XGBoost 150.9, Bagging 153.5,
#    HistGradientBoosting 154.7.
# Q: Why keep Ridge if it is clearly worse (validation MAE 190.4)?
# A: It is the simple linear reference. Every tree model beats it by more than 35 MAE,
#    which shows the non-linear models are worth their complexity.
# Q: Where do the hyperparameters come from?
# A: They are fixed values carried over from the earlier version of this project and are
#    not tuned in this script. The only choice made on the validation data is the set of
#    voting weights.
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


# Q: Why is MAE the main metric?
# A: It is in the same unit as demand (cubic metres per hour), is easy to explain, and is
#    less dominated by a few large errors than RMSE. RMSE is reported to show how large the
#    big errors are, and R² shows the share of variation explained.
# Q: Why sMAPE rather than MAPE for a percentage?
# A: MAPE divides by the actual value, and the lowest hourly demand in the data is 1 cubic
#    metre, so one such hour can blow up the average. sMAPE divides by the average of the
#    actual and predicted values, which stays bounded.
def scores(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": mean_squared_error(actual, predicted) ** 0.5,
        "r2": r2_score(actual, predicted),
        "smape_pct": float(np.mean(200 * np.abs(actual - predicted) / (np.abs(actual) + np.abs(predicted)))),
    }


# Q: Why clone the model before every fit?
# A: clone makes a fresh, untrained copy, so nothing learned in one fold or stage carries
#    into the next. The final model is therefore trained from scratch on the 85%.
def fit_predict(model, fit_rows, predict_rows, features):
    fresh = clone(model).fit(fit_rows[features], fit_rows[TARGET])
    return fresh.predict(predict_rows[features])


# ---------- 3. Cross-validation on the training part ----------

# Q: How does TimeSeriesSplit work?
# A: It uses an expanding window. Each fold trains on all rows up to a point and tests on
#    the next block, never on earlier rows. Here the training size grows from 5,354 to
#    26,754 rows, and each test block is 5,350 rows, all inside the 70% training part.
# Q: Why run cross-validation only on the training part?
# A: So the validation period stays unused until the voting weights are chosen, and the
#    test period stays unused until the final score.
# Q: Why is equal-weight voting in the CV but not weighted voting?
# A: The weights are chosen on the validation period, which comes after the training part.
#    Using them inside training-period folds would bring in information from later data.
#    Equal weights need no fitting, so they stand in for the ensemble.
# Q: What did the cross-validation show?
# A: Mean MAE over 5 folds: equal-weight voting 152.3 ± 22.8, XGBoost 156.1 ± 20.9,
#    Bagging 156.5 ± 25.7, HistGradientBoosting 157.0 ± 21.2, Ridge 184.5 ± 23.6.
#    The ± (standard deviation across folds) is larger than the gaps between the three tree
#    models, so they are close. Equal-weight voting had the lowest MAE in 4 of the 5 folds;
#    in fold 1 Bagging was slightly lower (114.8 vs 115.3).
def cross_validate(models, train, features):
    rows = []
    for fold, (fit_idx, check_idx) in enumerate(TimeSeriesSplit(n_splits=5).split(train), 1):
        fit_rows, check_rows = train.iloc[fit_idx], train.iloc[check_idx]
        preds = {name: fit_predict(m, fit_rows, check_rows, features) for name, m in models.items()}
        preds["equal_weight_voting"] = np.mean([preds[v] for v in VOTERS], axis=0)
        rows += [{"model": n, "fold": fold, **scores(check_rows[TARGET], p)} for n, p in preds.items()]
    return pd.DataFrame(rows)


# ---------- 4. Voting weights ----------

# Q: How are the voting weights chosen?
# A: The three models are trained on the 70% part and predict the validation period. All 66
#    weight combinations in steps of 0.1 that add up to 1 are tried, and the one with the
#    lowest validation MAE is kept: Bagging 0.3, HistGradientBoosting 0.2, XGBoost 0.5.
# Q: Why a grid search instead of an optimiser or stacking?
# A: With three weights, 66 combinations cover every option at this step size, and the
#    result is easy to check and reproduce. Stacking would need another model and another
#    held-out period to train it on.
# Q: Is the weighted model's validation score trustworthy?
# A: It is optimistic, because the weights were picked on that same data: 149.205 against
#    149.449 for equal weights. The gain is small, which shows that averaging the three
#    models matters more than the exact weights. The honest estimate is the test score.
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
    # Q: Why refit on train + validation before testing?
    # A: The validation period is the most recent data before the test period, so it is the
    #    most useful for learning. The weights stay fixed; only the three models are retrained,
    #    from scratch, on all 38,984 rows.
    # Q: What is the final result?
    # A: On the test period (19 Jun 2020 08:00 to 1 Apr 2021 23:00): MAE 157.931,
    #    RMSE 220.470, R² 0.9590, sMAPE 8.325%. That is 44% lower MAE than repeating the
    #    same hour last week (282.719).
    # Q: What are the limitations?
    # A: An earlier version of this project had already been scored on the same test period,
    #    and its model settings are reused here, so the test period is not completely unseen.
    #    Its result (MAE 158.251) is kept in results/historical/. Forecasts are one hour
    #    ahead and need the latest demand reading, and the weather inputs are past
    #    measurements rather than forecasts.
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
