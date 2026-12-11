# ObsSea4Clim - Grant ID 101136548 - WP2 Task 2.3 - HCMR/IO
# Sea temperature QC based on anomaly scores with CIs using LSTM (W = 4, H = 1)

### Import libraries

import copernicusmarine
import joblib
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model as keras_load_model, model_from_json
from sklearn.metrics import (mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score, precision_score, recall_score, f1_score, average_precision_score, confusion_matrix)
warnings.filterwarnings("ignore")


### Config

# Define the historical dataset and test period
BUOY_ID = "ATHOS"
HISTORICAL_NC_PATH = Path("./MO_TS_MO_ATHOS.nc")
TEST_START = pd.Timestamp("2019-11-08 21:00:00")

# Define the minimum number of historical samples required for calibration
CI_MIN_CALIB_GOOD = 10  

# Define the stuck-value detection parameters
STUCK_ENABLED = True
STUCK_N = 4  
STUCK_TOLERANCE = 0.001  

# Define the temporal continuity and physical range constraints
MAX_STEP_GAP_HOURS = 4.0
TEMP_VALID_MIN = 12
TEMP_VALID_MAX = 30.0

# Define the maximum number of consecutive prediction substitutions
MAX_CONSECUTIVE_SUBSTITUTIONS = 2

# Define the rolling residual window and quantile level
CI_N = 30
CI_ALPHA = 0.05
CI_K = 2

# Define the normalized anomaly score threshold for QC classification
DLSTM_THRESHOLD = 3.0  

# Define the block bootstrap parameters for metric uncertainty
BOOTSTRAP_N = 1000
BOOTSTRAP_CI_LOW = 2.5
BOOTSTRAP_CI_HIGH = 97.5
BOOTSTRAP_RANDOM_STATE = 42
BOOTSTRAP_BLOCK_SIZE = 10

WORKING_DIR = Path(".")
OVERALL_EXCEL_PATH = WORKING_DIR / f"buoy_{BUOY_ID}_results_4.xlsx"


### Functions

# Read historical observations and their corresponding reference QC flags
def preprocess_file(nc_path):
    with xr.open_dataset(nc_path) as ds:
        df = ds[["TEMP", "TEMP_QC"]].to_dataframe().reset_index()
    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
    df["DEPH"] = pd.to_numeric(df["DEPH"], errors="coerce")
    df["TEMP"] = pd.to_numeric(df["TEMP"], errors="coerce")
    df["VALUE_QC"] = pd.to_numeric(df["TEMP_QC"], errors="coerce")
    df["VALUE"] = df["TEMP"]
    df["REFERENCE_TARGET"] = np.where(
        df["VALUE_QC"].isin([1, 2]), 0.0,
        np.where(df["VALUE_QC"].isin([3, 4]), 1.0, np.nan)
    )
    df["REFERENCE_QC_LABEL"] = np.where(
        df["REFERENCE_TARGET"] == 0, "GOOD",
        np.where(df["REFERENCE_TARGET"] == 1, "BAD", "UNKNOWN")
    )
    return df.dropna(subset=["TIME"]).sort_values(["DEPH", "TIME"]).reset_index(drop=True)

# Load the historical temperature profile time series
def load_historical_data():
    if not HISTORICAL_NC_PATH.exists():
        raise FileNotFoundError(f"NetCDF file not found: {HISTORICAL_NC_PATH.resolve()}")
    print(f"Loading original observations and TEMP_QC from: {HISTORICAL_NC_PATH.resolve()}")
    print(f"Chronological test period starts at: {TEST_START}")
    data = preprocess_file(HISTORICAL_NC_PATH)
    data = data.drop_duplicates(subset=["TIME", "DEPH"], keep="last")
    return data.sort_values(["DEPH", "TIME"]).reset_index(drop=True)

# Load the scaler associated with the trained model
def find_scaler():
    scaler_files = sorted(WORKING_DIR.glob("*.pkl")) + sorted(WORKING_DIR.glob("*.joblib"))
    if len(scaler_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one scaler .pkl/.joblib in {WORKING_DIR.resolve()}, found {len(scaler_files)}."
        )
    print(f"Loaded scaler: {scaler_files[0].name}")
    return joblib.load(scaler_files[0])

# Load the previously trained model
def load_uploaded_model():
    full_models = [
        p for p in sorted(WORKING_DIR.glob("*.keras")) + sorted(WORKING_DIR.glob("*.h5"))
        if not p.name.endswith(".weights.h5")
    ]

    if len(full_models) == 1:
        model = keras_load_model(full_models[0], compile=False)
        print(f"Loaded model: {full_models[0].name}")
        return model

    json_files = sorted(WORKING_DIR.glob("*.json"))
    weight_files = sorted(WORKING_DIR.glob("*.weights.h5"))
    if len(json_files) == 1 and len(weight_files) == 1:
        with open(json_files[0], "r") as f:
            model = model_from_json(f.read())
        model.load_weights(weight_files[0])
        print(f"Loaded model: {json_files[0].name} + {weight_files[0].name}")
        return model

    raise FileNotFoundError(
        "Place exactly one full .keras/.h5 model, or one .json plus one .weights.h5 file, in the working folder."
    )

# Retrieve the input window size from the model 
def get_window_size(model):
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if len(input_shape) < 2 or input_shape[1] is None:
        raise ValueError(f"Could not determine window size from model input shape: {input_shape}")
    return int(input_shape[1])

# Construct prediction windows
def prepare_prediction_windows(df, window_size, scaler):
    feature_cols = [f"X{i + 1}" for i in range(window_size)]
    base_columns = ["ts", "actual", "valid_window", "skip_reason", *feature_cols]

    if df.empty:
        return pd.DataFrame(columns=base_columns)

    df = df.sort_values("TIME").drop_duplicates(subset=["TIME"], keep="last").reset_index(drop=True)
    rows = []

    for i, target in df.iterrows():
        target_time = target["TIME"]
        target_temp = target["TEMP"]
        row = {"ts": target_time, "actual": target_temp, "valid_window": False, "skip_reason": ""}
        row.update({col: np.nan for col in feature_cols})

        if pd.isna(target_temp):
            row["skip_reason"] = "missing/bad target TEMP"
            rows.append(row)
            continue

        if i < window_size:
            row["skip_reason"] = f"need {window_size} previous values"
            rows.append(row)
            continue

        window = df.iloc[i - window_size:i].copy()

        if window["TEMP"].isna().any():
            row["skip_reason"] = f"missing/bad value inside previous {window_size} values"
            rows.append(row)
            continue

        times = list(window["TIME"]) + [target_time]
        gaps_hours = [
            (times[j] - times[j - 1]).total_seconds() / 3600
            for j in range(1, len(times))
        ]

        if any(gap <= 0 or gap > MAX_STEP_GAP_HOURS for gap in gaps_hours):
            row["skip_reason"] = f"time gap exceeds {MAX_STEP_GAP_HOURS:g} hours"
            rows.append(row)
            continue

        scaled_values = scaler.transform(pd.DataFrame({"TEMP": window["TEMP"].values})).flatten()
        for j, value in enumerate(scaled_values):
            row[f"X{j + 1}"] = value

        row["valid_window"] = True
        rows.append(row)

    return pd.DataFrame(rows, columns=base_columns)

# Generate one-step-ahead predictions and calculate prediction residuals
def predict(prepared_df, model, scaler, window_size):
    feature_cols = [f"X{i + 1}" for i in range(window_size)]
    output = prepared_df[["ts", "actual", "valid_window", "skip_reason"]].copy()
    output["predicted"] = np.nan
    output["error"] = np.nan

    valid_mask = prepared_df["valid_window"] == True
    if valid_mask.any():
        X = prepared_df.loc[valid_mask, feature_cols].values.reshape(-1, window_size, 1)

        scaled_predictions_all = np.asarray(model.predict(X, batch_size=1, verbose=0))
        if scaled_predictions_all.ndim == 1:
            scaled_h1 = scaled_predictions_all.reshape(-1, 1)
        else:
            scaled_h1 = scaled_predictions_all[:, 0].reshape(-1, 1)

        predictions = np.asarray(
            scaler.inverse_transform(scaled_h1)
        ).reshape(-1).astype(float)

        actual = (
            pd.to_numeric(output.loc[valid_mask, "actual"], errors="coerce")
            .to_numpy(dtype=float)
        )

        output.loc[valid_mask, "predicted"] = predictions
        output.loc[valid_mask, "error"] = actual - predictions

    return output[["ts", "actual", "predicted", "error", "valid_window", "skip_reason"]]

# Perform anomaly score QC with stuck-value detection and recursive predictions
def add_interval_stuck_qc(predictions, reference, test_start, model, scaler, window_size):
    historical = predictions[predictions["ts"] < test_start].copy()
    good_errors = historical["error"].dropna().astype(float).tolist()
    if len(good_errors) < CI_MIN_CALIB_GOOD:
        raise ValueError(f"Only {len(good_errors)} pre-test prediction errors; need {CI_MIN_CALIB_GOOD}.")
    history = good_errors[-max(CI_N, CI_MIN_CALIB_GOOD):]
    score_errors = good_errors.copy()  

    pre_reference = reference.loc[reference["TIME"] < test_start,
                                  ["TIME", "REFERENCE_TARGET"]].drop_duplicates("TIME", keep="last")
    calibration = historical.merge(pre_reference, left_on="ts", right_on="TIME", how="left")
    calibration_errors = calibration["error"].to_numpy(dtype=float)
    calibration_good = (calibration["REFERENCE_TARGET"] == 0).to_numpy()
    historical_scores = []
    for j in range(CI_N - 1, len(calibration_errors)):
        window_errors = calibration_errors[j - CI_N + 1:j + 1]
        if calibration_good[j] and np.all(np.isfinite(window_errors)):
            historical_scores.append(float(np.median(np.square(window_errors))))
    if len(historical_scores) < CI_MIN_CALIB_GOOD:
        raise ValueError(f"Only {len(historical_scores)} pre-test GOOD dLSTM scores; need {CI_MIN_CALIB_GOOD}.")
    score_mean = float(np.mean(historical_scores))
    score_std = float(np.std(historical_scores))
    if not np.isfinite(score_std) or score_std <= 0:
        raise ValueError("Cannot normalize dLSTM scores: pre-test GOOD score standard deviation is zero.")

    historical_errors = np.asarray(good_errors, dtype=float)
    median_error = float(np.median(historical_errors))
    mad = float(np.median(np.abs(historical_errors - median_error)))
    h_min = 3.72*1.4826 * mad

    data = reference.sort_values("TIME").drop_duplicates("TIME", keep="last").reset_index(drop=True)
    test = data[data["TIME"] >= test_start].copy()

    columns = ["ts", "actual", "predicted", "error", "valid_window", "skip_reason",
               "CI_lower", "CI_upper", "inside_CI", "INTERVAL_SCORE",
               "STUCK_FLAG", "STUCK_RUN", "LSTM_QC_SCORE", "LSTM_QC_BINARY",
               "LSTM_QC_FLAG", "LSTM_QC_SOURCE"]
    rows = []

    pre = data[data["TIME"] < test_start].dropna(subset=["TEMP"]).tail(window_size)
    accepted_values = pre["TEMP"].astype(float).tolist()
    accepted_times = pd.to_datetime(pre["TIME"]).tolist()
    consecutive_substitutions = 0

    run = 0
    previous_value, previous_ts = np.nan, pd.NaT
    pre_stuck = data[data["TIME"] < test_start].dropna(subset=["TEMP"]).tail(max(STUCK_N - 1, 1))
    for _, old in pre_stuck.iterrows():
        old_t = old["TIME"]
        old_v = float(old["TEMP"])
        gap_ok = pd.notna(previous_ts) and 0 < (old_t - previous_ts).total_seconds() / 3600 <= MAX_STEP_GAP_HOURS
        if gap_ok and pd.notna(previous_value) and abs(old_v - previous_value) <= STUCK_TOLERANCE:
            run += 1
        else:
            run = 1
        previous_value, previous_ts = old_v, old_t

    for _, obs in test.iterrows():
        t = obs["TIME"]
        actual = obs["TEMP"]
        row = {c: np.nan for c in columns}
        row.update({"ts": t, "actual": actual, "valid_window": False,
                    "skip_reason": "", "LSTM_QC_FLAG": "NOT_EVALUABLE",
                    "LSTM_QC_SOURCE": "NONE"})

        if pd.isna(actual):
            row["skip_reason"] = "missing target TEMP"
            accepted_values = []
            accepted_times = []
            consecutive_substitutions = 0
            run, previous_value, previous_ts = 0, np.nan, pd.NaT
            rows.append(row)
            continue

        actual = float(actual)
        gap_ok = pd.notna(previous_ts) and 0 < (t - previous_ts).total_seconds() / 3600 <= MAX_STEP_GAP_HOURS
        if gap_ok and pd.notna(previous_value) and abs(actual - previous_value) <= STUCK_TOLERANCE:
            run += 1
        else:
            run = 1
        previous_value, previous_ts = actual, t
        stuck = bool(STUCK_ENABLED and run >= STUCK_N)
        row["STUCK_RUN"] = run
        row["STUCK_FLAG"] = int(stuck)

        if accepted_times:
            gap = (t - accepted_times[-1]).total_seconds() / 3600
            if gap <= 0 or gap > MAX_STEP_GAP_HOURS:
                accepted_values = []
                accepted_times = []
                consecutive_substitutions = 0

        if len(accepted_values) < window_size:
            if not stuck and TEMP_VALID_MIN <= actual <= TEMP_VALID_MAX:
                accepted_values.append(actual)
                accepted_times.append(t)
                accepted_values = accepted_values[-window_size:]
                accepted_times = accepted_times[-window_size:]
            else:
                accepted_values = []
                accepted_times = []
            consecutive_substitutions = 0
            row["skip_reason"] = f"rebuilding consecutive window ({len(accepted_values)}/{window_size})"
            if stuck:
                row["LSTM_QC_SCORE"] = DLSTM_THRESHOLD + 1.0
                row["LSTM_QC_BINARY"] = 1
                row["LSTM_QC_FLAG"] = "BAD"
                row["LSTM_QC_SOURCE"] = "STUCK_ONLY"
            rows.append(row)
            continue

        window_values = np.asarray(accepted_values[-window_size:], dtype=float)
        valid_input_window = (
            np.all(np.isfinite(window_values))
            and np.all(window_values >= TEMP_VALID_MIN)
            and np.all(window_values <= TEMP_VALID_MAX)
        )
        if not valid_input_window:
            accepted_values = [actual] if not stuck and TEMP_VALID_MIN <= actual <= TEMP_VALID_MAX else []
            accepted_times = [t] if accepted_values else []
            consecutive_substitutions = 0
            row["skip_reason"] = "W4 outside configured TEMP input range; rebuilding"
            if stuck:
                row["LSTM_QC_SCORE"] = DLSTM_THRESHOLD + 1.0
                row["LSTM_QC_BINARY"] = 1
                row["LSTM_QC_FLAG"] = "BAD"
                row["LSTM_QC_SOURCE"] = "STUCK_ONLY"
            rows.append(row)
            continue

        scaled = scaler.transform(pd.DataFrame({"TEMP": window_values})).reshape(1, window_size, 1)
        scaled_all = np.asarray(model(scaled, training=False))
        if scaled_all.ndim == 1:
            scaled_h1 = scaled_all.reshape(-1, 1)
        else:
            scaled_h1 = scaled_all[:, 0].reshape(-1, 1)
        pred = float(np.asarray(scaler.inverse_transform(scaled_h1)).reshape(-1)[0])

        if not np.isfinite(pred) or not (TEMP_VALID_MIN <= pred <= TEMP_VALID_MAX):
            accepted_values = [actual] if not stuck and TEMP_VALID_MIN <= actual <= TEMP_VALID_MAX else []
            accepted_times = [t] if accepted_values else []
            consecutive_substitutions = 0
            row["skip_reason"] = "non-finite or out-of-range H1 prediction; rebuilding"
            if stuck:
                row["LSTM_QC_SCORE"] = DLSTM_THRESHOLD + 1.0
                row["LSTM_QC_BINARY"] = 1
                row["LSTM_QC_FLAG"] = "BAD"
                row["LSTM_QC_SOURCE"] = "STUCK_ONLY"
            rows.append(row)
            continue

        error = float(actual - pred)
        residuals = np.asarray(history[-CI_N:], dtype=float)
        halfwidth = CI_K * float(np.quantile(np.abs(residuals), 1 - CI_ALPHA / 2))
        lower, upper = pred - halfwidth, pred + halfwidth
        
        inside = bool(lower <= actual <= upper)
        interval_score = float(np.median(np.square(np.asarray(score_errors[-(CI_N - 1):] + [error], dtype=float))))  # dLSTM S(t), l=CI_N
        score_errors.append(error)
        normalized_score = (interval_score - score_mean) / score_std
        bad = (normalized_score > DLSTM_THRESHOLD) or stuck

        row.update({"predicted": pred, "error": error, "valid_window": True,
                    "CI_lower": lower, "CI_upper": upper, "inside_CI": int(inside),
                    "INTERVAL_SCORE": interval_score,
                    "LSTM_QC_SCORE": max(normalized_score, DLSTM_THRESHOLD + 1.0) if stuck else normalized_score,
                    "LSTM_QC_BINARY": int(bad), "LSTM_QC_FLAG": "BAD" if bad else "GOOD",
                    "LSTM_QC_SOURCE": "DLSTM+STUCK" if stuck else "DLSTM"})

        if bad:
            if consecutive_substitutions < MAX_CONSECUTIVE_SUBSTITUTIONS:
                accepted_values.append(pred)
                accepted_times.append(t)
                consecutive_substitutions += 1
            else:
                accepted_values = []
                accepted_times = []
                consecutive_substitutions = 0
        else:
            accepted_values.append(actual)
            accepted_times.append(t)
            accepted_values = accepted_values[-window_size:]
            accepted_times = accepted_times[-window_size:]
            consecutive_substitutions = 0
            if inside:
                history.append(error)

        if accepted_values:
            accepted_values = accepted_values[-window_size:]
            accepted_times = accepted_times[-window_size:]

        rows.append(row)

    return pd.DataFrame(rows, columns=columns)

# Calculate the QC classification metrics
def classification_metrics(df):
    valid = df.dropna(subset=["REFERENCE_TARGET", "LSTM_QC_SCORE", "LSTM_QC_BINARY"]).copy()
    if valid.empty:
        return {"N_QC": 0, "Precision": np.nan, "Recall": np.nan, "F1": np.nan,
                "AP": np.nan, "FDR": np.nan, "TP": 0, "FP": 0, "TN": 0, "FN": 0}
    y_true = valid["REFERENCE_TARGET"].astype(int).to_numpy()
    y_pred = valid["LSTM_QC_BINARY"].astype(int).to_numpy()
    score = valid["LSTM_QC_SCORE"].astype(float).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    ap = average_precision_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {"N_QC": len(valid), "Precision": precision, "Recall": recall, "F1": f1,
            "AP": ap, "FDR": fdr, "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}

# Calculate the model evaluation metrics
def calculate_metrics(df):
    valid = df.dropna(subset=["actual", "predicted"])

    if valid.empty:
        return {"N": 0, "R2": np.nan, "RMSE": np.nan, "MSE": np.nan, "MAE": np.nan,
                "MAPE": np.nan, "Accuracy_%": np.nan}

    y_true = valid["actual"].values
    y_pred = valid["predicted"].values
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    mean_actual = np.mean(y_true)

    return {
        "N": len(valid),
        "R2": r2_score(y_true, y_pred) if len(valid) > 1 else np.nan,
        "RMSE": np.sqrt(mse),
        "MSE": mse,
        "MAE": mae,
        "MAPE": mape,
        "Accuracy_%": (1 - mae / mean_actual) * 100 if mean_actual != 0 else np.nan,
    }

# Estimate confidence intervals for evaluation metrics using block bootstrap
def bootstrap_metric_ci(df, n_bootstrap=BOOTSTRAP_N, ci_low=BOOTSTRAP_CI_LOW,
                        ci_high=BOOTSTRAP_CI_HIGH, random_state=BOOTSTRAP_RANDOM_STATE,
                        block_size=BOOTSTRAP_BLOCK_SIZE):
    clean_df = (
        df.dropna(subset=["actual", "predicted"])
        .sort_values("ts")
        .reset_index(drop=True)
    )
    metric_names = ["RMSE", "Accuracy_%", "MSE", "MAE", "MAPE", "R2"]

    if clean_df.empty:
        return {f"{metric}_CI_lower": np.nan for metric in metric_names} | \
               {f"{metric}_CI_upper": np.nan for metric in metric_names}

    rng = np.random.default_rng(random_state)
    n_rows = len(clean_df)

    if n_rows < 2:
        return {f"{metric}_CI_lower": np.nan for metric in metric_names} | \
               {f"{metric}_CI_upper": np.nan for metric in metric_names}

    block_size = max(1, min(int(block_size), n_rows))
    n_blocks = int(np.ceil(n_rows / block_size))
    max_start = n_rows - block_size

    boot_metrics = []

    for _ in range(n_bootstrap):
        sampled_indices = []

        for _ in range(n_blocks):
            start = int(rng.integers(0, max_start + 1))
            sampled_indices.extend(range(start, start + block_size))

        sampled_indices = sampled_indices[:n_rows]
        sample_df = clean_df.iloc[sampled_indices].reset_index(drop=True)
        boot_metrics.append(calculate_metrics(sample_df))

    boot_df = pd.DataFrame(boot_metrics)
    result = {}

    for metric in metric_names:
        values = pd.to_numeric(boot_df[metric], errors="coerce").dropna()
        if values.empty:
            result[f"{metric}_CI_lower"] = np.nan
            result[f"{metric}_CI_upper"] = np.nan
        else:
            result[f"{metric}_CI_lower"] = np.percentile(values, ci_low)
            result[f"{metric}_CI_upper"] = np.percentile(values, ci_high)
    return result

# Calculate evaluation metrics separately for each day
def daily_metrics(predictions_df):
    data = predictions_df.copy()
    data["Date"] = pd.to_datetime(data["ts"]).dt.date
    rows = []

    for day, group in data.groupby("Date"):
        metrics = calculate_metrics(group)
        metrics["Date"] = day
        rows.append(metrics)

    columns = ["Date", "N", "R2", "RMSE", "MSE", "MAE", "MAPE", "Accuracy_%"]
    return pd.DataFrame(rows, columns=columns)

# Format the measurement depth for use in Excel sheet names
def deph_label(deph):
    if float(deph).is_integer():
        return str(int(deph))
    return f"{deph:g}"

# Export predictions for each depth
def write_results_excel(excel_path, predictions_by_deph):
    regression_rows = []
    qc_rows = []
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for deph, predictions in predictions_by_deph.items():
            label = deph_label(deph)
            predictions.to_excel(writer, sheet_name=f"DEPH_{label}"[:31], index=False)
            daily_metrics(predictions).to_excel(writer, sheet_name=f"Daily_{label}"[:31], index=False)

            overall = calculate_metrics(predictions)
            overall.update(bootstrap_metric_ci(predictions))
            overall["DEPH"] = deph
            regression_rows.append(overall)

            qc = classification_metrics(predictions)
            qc["DEPH"] = deph
            qc_rows.append(qc)

        overall_df = pd.DataFrame(regression_rows)
        if not overall_df.empty:
            overall_df = overall_df[[
                "DEPH", "N", "R2", "R2_CI_lower", "R2_CI_upper",
                "RMSE", "RMSE_CI_lower", "RMSE_CI_upper",
                "MSE", "MSE_CI_lower", "MSE_CI_upper",
                "MAE", "MAE_CI_lower", "MAE_CI_upper",
                "MAPE", "MAPE_CI_lower", "MAPE_CI_upper",
                "Accuracy_%", "Accuracy_%_CI_lower", "Accuracy_%_CI_upper"
            ]]
        overall_df.to_excel(writer, sheet_name="Overall_Metrics", index=False)

        qc_df = pd.DataFrame(qc_rows)
        if predictions_by_deph:
            pooled = classification_metrics(pd.concat(predictions_by_deph.values(), ignore_index=True))
            pooled["DEPH"] = "ALL"
            qc_df = pd.concat([qc_df, pd.DataFrame([pooled])], ignore_index=True)
        if not qc_df.empty:
            qc_df = qc_df[["DEPH", "N_QC", "Precision", "Recall", "F1", "AP", "FDR",
                           "TP", "FP", "TN", "FN"]]
        qc_df.to_excel(writer, sheet_name="LSTM_Interval_QC_Metrics", index=False)

    print(f"Excel saved to: {excel_path.resolve()}")



### Main

# Main function that implements all the aformentioned procedures
def main():
    print("Starting LSTM prediction-interval + stuck-value QC...")
    print(f"Test start={TEST_START}; CI_N={CI_N}, CI_ALPHA={CI_ALPHA}; "
          f"min half-width=pre-test MAD-calibrated; stuck={STUCK_ENABLED}, "
          f"N={STUCK_N}, tol={STUCK_TOLERANCE}")
    scaler = find_scaler()
    model = load_uploaded_model()
    window_size = get_window_size(model)
    print(f"Model window size: {window_size}; horizon: 1")
    all_data = load_historical_data()
    predictions_by_deph = {}
    for deph in sorted(all_data.loc[(all_data["DEPH"] > 0) & all_data["VALUE"].notna(), "DEPH"].dropna().unique()):
        deph_all = all_data[all_data["DEPH"] == deph].sort_values("TIME").reset_index(drop=True)
        prepared = prepare_prediction_windows(deph_all[["TIME", "TEMP"]], window_size, scaler)
        predictions = predict(prepared, model, scaler, window_size)
        try:
            test_predictions = add_interval_stuck_qc(predictions, deph_all, TEST_START, model, scaler, window_size)
        except ValueError as exc:
            print(f"DEPH {deph}: skipped: {exc}")
            continue
        meta = deph_all.loc[deph_all["TIME"] >= TEST_START, ["TIME", "VALUE_QC", "REFERENCE_TARGET", "REFERENCE_QC_LABEL"]]
        test_predictions = test_predictions.merge(meta, left_on="ts", right_on="TIME", how="left").drop(columns="TIME")
        test_predictions = test_predictions[test_predictions["REFERENCE_TARGET"].isin([0, 1])].reset_index(drop=True)
        if test_predictions.empty:
            continue
        predictions_by_deph[deph] = test_predictions
        qc = classification_metrics(test_predictions)
        print(f"DEPH {deph}: N={qc['N_QC']}, Precision={qc['Precision']:.4f}, Recall={qc['Recall']:.4f}, F1={qc['F1']:.4f}, AP={qc['AP']:.4f}, FDR={qc['FDR']:.4f}")
    if not predictions_by_deph:
        print("No evaluable test rows found.")
        return
    pooled = classification_metrics(pd.concat(predictions_by_deph.values(), ignore_index=True))
    print("\nFINAL LSTM-INTERVAL + STUCK QC TEST METRICS (all DEPH pooled)")
    for metric in ["N_QC", "Precision", "Recall", "F1", "AP", "FDR", "TP", "FP", "TN", "FN"]:
        print(f"{metric:10}: {pooled[metric]}")
    write_results_excel(OVERALL_EXCEL_PATH, predictions_by_deph)


if __name__ == "__main__":
    main()
