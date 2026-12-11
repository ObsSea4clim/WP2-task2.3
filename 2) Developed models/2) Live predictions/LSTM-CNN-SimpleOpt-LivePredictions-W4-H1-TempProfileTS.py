# ObsSea4Clim - Grant ID 101136548 - WP2 Task 2.3 - HCMR/IO
# Sea temperature live predictions with CIs using CNN or LSTM (W = 4, H = 1)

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
from sklearn.metrics import (mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score)
warnings.filterwarnings("ignore")


### Config

# Define the Copernicus Marine dataset and buoy identifier
DATASET_ID = "cmems_obs-ins_med_phybgcwav_mynrt_na_irr"
BUOY_ID = "6101031"

# Define the start date and duration of the experiment
#START_DATE = (datetime.today() - timedelta(days=1)).strftime("%Y-%m-%d")
START_DATE = "2026-10-01"
TOTAL_DAYS_TO_RUN = 10

# Define the accepted reference QC flags and maximum temporal gap for input windows predictive model
TEMP_QC_ACCEPTED = [1, 2]
MAX_STEP_GAP_HOURS = 4.0

# Define the rolling residual window, quantile level and scaling factor
CI_N = 30
CI_ALPHA = 0.05
CI_K = 2

# Define the block bootstrap parameters for metric uncertainty
BOOTSTRAP_N = 1000
BOOTSTRAP_CI_LOW = 2.5
BOOTSTRAP_CI_HIGH = 97.5
BOOTSTRAP_RANDOM_STATE = 42
BOOTSTRAP_BLOCK_SIZE = 10

# Define the working directory and output file paths
WORKING_DIR = Path(".")
DOWNLOAD_DIR = Path("./downloads")
OVERALL_EXCEL_PATH = WORKING_DIR / f"buoy_{BUOY_ID}_results_2.xlsx"


### Functions

# Generate sequence of dates for the experiment
def date_range(start_date, total_days):
    start = datetime.strptime(start_date, "%Y-%m-%d")
    for i in range(total_days):
        yield start + timedelta(days=i)

# Define file filter for the selected buoy and date
def file_filter_for_date(buoy_id, date_obj):
    return f"*GL_TS_MO_{buoy_id}_{date_obj.strftime('%Y%m%d')}.nc"

# Define expected local file path
def expected_local_file(buoy_id, date_obj):
    return DOWNLOAD_DIR / f"GL_TS_MO_{buoy_id}_{date_obj.strftime('%Y%m%d')}.nc"

# Download daily buoy observations from Copernicus Marine
def download_daily_file(date_obj):
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    file_filter = file_filter_for_date(BUOY_ID, date_obj)
    expected_file = expected_local_file(BUOY_ID, date_obj)

    print(f"\nDownloading {file_filter}...")

    try:
        copernicusmarine.get(
            dataset_id=DATASET_ID,
            filter=file_filter,
            output_directory=DOWNLOAD_DIR,
            no_directories=True,
            overwrite=True,
        )

        if expected_file.exists():
            print(f"Downloaded: {expected_file}")
            return expected_file

        matches = list(DOWNLOAD_DIR.glob(f"*{BUOY_ID}_{date_obj.strftime('%Y%m%d')}.nc"))
        if matches:
            print(f"Downloaded: {matches[0]}")
            return matches[0]

        print(f"No file found for {date_obj.date()}")
        return None

    except Exception as e:
        print(f"Download failed for {date_obj.date()}: {e}")
        return None

# Read NetCDF observations and filter temperatures using reference QC flags
def preprocess_file(nc_path):
    with xr.open_dataset(nc_path) as ds:
        df = ds.to_dataframe().reset_index()

    df["TIME"] = pd.to_datetime(df["TIME"])
    df["DEPH"] = pd.to_numeric(df["DEPH"], errors="coerce")
    df["TEMP"] = pd.to_numeric(df["TEMP"], errors="coerce")
    df.loc[~df["TEMP_QC"].isin(TEMP_QC_ACCEPTED), "TEMP"] = np.nan

    return df[["TIME", "DEPH", "TEMP"]].sort_values(["DEPH", "TIME"]).reset_index(drop=True)

# Combine downloaded observations 
def load_all_downloaded_data():
    all_files = sorted(DOWNLOAD_DIR.glob(f"*GL_TS_MO_{BUOY_ID}_*.nc"))
    frames = []

    for file in all_files:
        try:
            frames.append(preprocess_file(file))
        except Exception as e:
            print(f"Skipping {file.name}: {e}")

    if not frames:
        return pd.DataFrame(columns=["TIME", "DEPH", "TEMP"])

    data = pd.concat(frames, ignore_index=True)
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

        scaled_predictions = np.asarray(
            model.predict(X, batch_size=1, verbose=0)
        ).reshape(-1, 1)

        predictions = np.asarray(
            scaler.inverse_transform(scaled_predictions)
        ).reshape(-1).astype(float)

        actual = (
            pd.to_numeric(output.loc[valid_mask, "actual"], errors="coerce")
            .to_numpy(dtype=float)
        )

        output.loc[valid_mask, "predicted"] = predictions
        output.loc[valid_mask, "error"] = actual - predictions

    return output[["ts", "actual", "predicted", "error", "valid_window", "skip_reason"]]

# Estimate symmetric prediction intervals using rolling absolute residuals
def add_prediction_intervals(predictions_df, prior_errors=None):
    output = predictions_df.copy()
    output["CI_lower"] = np.nan
    output["CI_upper"] = np.nan
    output["inside_CI"] = np.nan

    history = [] if prior_errors is None else [float(x) for x in prior_errors if pd.notna(x)]

    for idx in output.index:
        pred = output.at[idx, "predicted"]

        if pd.notna(pred) and history:
            errors = np.asarray(history[-CI_N:], dtype=float)
            halfwidth = CI_K * float(np.quantile(np.abs(errors), 1 - CI_ALPHA / 2))
            output.at[idx, "CI_lower"] = float(pred - halfwidth)
            output.at[idx, "CI_upper"] = float(pred + halfwidth)

        actual = output.at[idx, "actual"]
        ci_lower = output.at[idx, "CI_lower"]
        ci_upper = output.at[idx, "CI_upper"]
        if pd.notna(actual) and pd.notna(ci_lower) and pd.notna(ci_upper):
            output.at[idx, "inside_CI"] = int(ci_lower <= actual <= ci_upper)

        current_error = output.at[idx, "error"]
        if pd.notna(current_error):
            history.append(float(current_error))

    return output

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
    overall_rows = []

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for deph, predictions in predictions_by_deph.items():
            label = deph_label(deph)
            predictions.to_excel(writer, sheet_name=f"DEPH_{label}"[:31], index=False)

            daily = daily_metrics(predictions)
            daily.to_excel(writer, sheet_name=f"Daily_{label}"[:31], index=False)

            overall = calculate_metrics(predictions)
            overall.update(bootstrap_metric_ci(predictions))
            overall["DEPH"] = deph
            overall_rows.append(overall)

        overall_df = pd.DataFrame(overall_rows)
        if not overall_df.empty:
            overall_df = overall_df[[
                "DEPH", "N",
                "R2", "R2_CI_lower", "R2_CI_upper",
                "RMSE", "RMSE_CI_lower", "RMSE_CI_upper",
                "MSE", "MSE_CI_lower", "MSE_CI_upper",
                "MAE", "MAE_CI_lower", "MAE_CI_upper",
                "MAPE", "MAPE_CI_lower", "MAPE_CI_upper",
                "Accuracy_%", "Accuracy_%_CI_lower", "Accuracy_%_CI_upper"
            ]]
        overall_df.to_excel(writer, sheet_name="Overall_Metrics", index=False)

    print(f"Excel saved to: {excel_path.resolve()}")

# Combine daily prediction results and update the cumulative file
def append_to_overall_excel(new_predictions_by_deph):
    combined_by_deph = {}

    if OVERALL_EXCEL_PATH.exists():
        existing = pd.ExcelFile(OVERALL_EXCEL_PATH)
        for sheet_name in existing.sheet_names:
            if not sheet_name.startswith("DEPH_"):
                continue

            old = pd.read_excel(OVERALL_EXCEL_PATH, sheet_name=sheet_name)
            old["ts"] = pd.to_datetime(old["ts"])
            combined_by_deph[sheet_name[5:]] = old

    for deph, new_predictions in new_predictions_by_deph.items():
        key = deph_label(deph)
        new_predictions = new_predictions.copy()
        new_predictions["ts"] = pd.to_datetime(new_predictions["ts"])

        if key in combined_by_deph:
            combined = pd.concat([combined_by_deph[key], new_predictions], ignore_index=True)
        else:
            combined = new_predictions

        combined_by_deph[key] = (
            combined.drop_duplicates(subset=["ts"], keep="last")
            .sort_values("ts")
            .reset_index(drop=True)
        )

    ordered = {float(key): predictions for key, predictions in combined_by_deph.items()}
    write_results_excel(OVERALL_EXCEL_PATH, ordered)


### Main

# Main function that implements all the aformentioned procedures
def main():
    print("Starting operational SST Horizon-1 prediction pipeline...")

    scaler = find_scaler()
    model = load_uploaded_model()
    window_size = get_window_size(model)
    print(f"Model window size: {window_size}; horizon: 1")

    for current_date in date_range(START_DATE, TOTAL_DAYS_TO_RUN):
        print(f"\nProcessing {current_date.date()}...")

        nc_file = download_daily_file(current_date)
        if nc_file is None:
            print(f"Skipping {current_date.date()}: no daily file.")
            continue

        all_data = load_all_downloaded_data()
        if all_data.empty:
            print(f"Skipping {current_date.date()}: no data available.")
            continue

        day_start = pd.Timestamp(current_date)
        day_end = day_start + pd.Timedelta(days=1)
        predictions_by_deph = {}

        for deph in sorted(all_data.loc[all_data["DEPH"] > 0, "DEPH"].dropna().unique()):
            deph_data = all_data[all_data["DEPH"] == deph][["TIME", "TEMP"]].copy()

            prepared = prepare_prediction_windows(deph_data, window_size, scaler)
            predictions = predict(prepared, model, scaler, window_size)

            predictions = predictions[
                (predictions["ts"] >= day_start) &
                (predictions["ts"] < day_end)
            ].reset_index(drop=True)

            prior_errors = []
            if OVERALL_EXCEL_PATH.exists():
                sheet_name = f"DEPH_{deph_label(deph)}"[:31]
                try:
                    old = pd.read_excel(OVERALL_EXCEL_PATH, sheet_name=sheet_name)
                    old["ts"] = pd.to_datetime(old["ts"])
                    prior_errors = (
                        old.loc[old["ts"] < day_start, "error"]
                        .dropna()
                        .astype(float)
                        .tolist()
                    )
                except (ValueError, KeyError):
                    prior_errors = []

            predictions = add_prediction_intervals(predictions, prior_errors)

            if not predictions.empty:
                predictions_by_deph[deph] = predictions
                print(
                    f"DEPH {deph}: {len(predictions)} SST values, "
                    f"{predictions['predicted'].notna().sum()} predictions"
                )

        if not predictions_by_deph:
            print(f"No positive-DEPH SST rows found for {current_date.date()}.")
            continue

        daily_excel_path = (
            WORKING_DIR /
            f"buoy_{BUOY_ID}_h1_{current_date.strftime('%Y-%m-%d')}.xlsx"
        )

        write_results_excel(daily_excel_path, predictions_by_deph)
        append_to_overall_excel(predictions_by_deph)


if __name__ == "__main__":
    main()