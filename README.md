# WP2-task2.3

Within the framework of the ObsSea4Clim project, Task 2.3 of Work Package 2 investigates the application of artificial intelligence (AI) and machine learning (ML) methods to the prediction and quality control (QC) of ocean observations. This repository accompanies the task deliverable and provides supplementary plots and videos, model training notebooks, trained model files, and Python implementations for near-real-time temperature prediction, uncertainty quantification and AI-based quality control of in situ temperature observations with anomaly scores. 

## Repository structure

```text
WP2-task2.3/
├── 1) Plots and videos/
├── 2) Developed models/
│   ├── 1) Model training/
│   │   ├── Data/
│   │   ├── CNN-SimpleOpt-W4-H1.ipynb
│   │   ├── LSTM-SimpleOpt-W4-H1.ipynb
│   │   ├── MultivariateCNN-SimpleOpt-W32-H8.ipynb
│   │   └── MultivariateLSTM-SimpleOpt-W32-H8.ipynb
│   ├── 2) Live predictions/
│   │   ├── LSTM-CNN-SimpleOpt-LivePredictions-*.py
│   │   ├── data_scaler.pkl
│   │   ├── hypermodel_LSTM_fit_4.json
│   │   └── hypermodel_LSTM.weights.h5
│   └── 3) AI-QC with anomaly scores/
│       ├── LSTM-CNN-SimpleOpt-AnomalyScoreQC-W4-H1-TempProfileTS.py
│       ├── MO_TS_MO_ATHOS.nc
│       ├── data_scaler.pkl
│       ├── hypermodel_LSTM_fit_4.json
│       └── hypermodel_LSTM.weights.h5
└── README.md
```

## 1. Plots and videos

Supplementary visualizations of the developed one-dimensional (1D) and two-dimensional (2D) models. 

## 2. Developed models

### 2.1. Installation and requirements

The notebooks and scripts are implemented in Python using Keras, scikit-learn and the libraries listed below. It is recommended to install the dependencies in a dedicated Python environment.

Install the required packages:

```bash
python -m pip install numpy pandas xarray netCDF4 h5py scipy scikit-learn joblib tensorflow keras keras-tuner matplotlib plotly openpyxl copernicusmarine gdown jupyterlab
```

For optional neural network architecture diagrams, install `pydot` and Graphviz (the system application):

```bash
python -m pip install pydot
```

For the live prediction application, configure access to Copernicus Marine using your own account credentials. 

Run each notebook or script from its respective directory. Input data and model paths can be adjusted in the configuration section. Use a Keras environment compatible with the supplied trained model files and a scikit-learn version compatible with the supplied scaler.

### 2.2. Model training

The [Model training](2%29%20Developed%20models/1%29%20Model%20training/) directory contains four Jupyter notebooks implementing CNN (Convolutional Neural Network) and LSTM (Long Short-Term Memory) models for sea surface temperature (SST) prediction. The notebooks include data preprocessing, chronological training/validation/testing splits, hyperparameter optimization using Hyperband, model training, predictions and evaluation.

| Notebook | Expected inputs | Outputs |
|---|---|---|
| `CNN-SimpleOpt-W4-H1.ipynb` | Historical SST observations; four consecutive daily SST values (W = 4). | One-day-ahead SST predictions (H = 1), trained CNN, scaler, evaluation metrics and visualizations. |
| `LSTM-SimpleOpt-W4-H1.ipynb` | Historical SST observations; four consecutive daily SST values (W = 4). | One-day-ahead SST predictions (H = 1), trained LSTM, scaler, evaluation metrics and visualizations. |
| `MultivariateCNN-SimpleOpt-W32-H8.ipynb` | Historical 3-hourly SST, mean sea level pressure (MSL) and wind speed; 32 consecutive time steps (W = 32). | SST predictions for eight 3-hourly time steps (H = 8; 24 hours), trained CNN, scaler, per-horizon metrics and visualizations. |
| `MultivariateLSTM-SimpleOpt-W32-H8.ipynb` | Historical 3-hourly SST, mean sea level pressure (MSL) and wind speed; 32 consecutive time steps (W = 32). | SST predictions for eight 3-hourly time steps (H = 8; 24 hours), trained LSTM, scaler, per-horizon metrics and visualizations. |

**Input data**

- W4–H1 notebooks: `cmems_SST_MED_SST_L4_REP_OBSERVATIONS_010_021_1668706671579.nc` (NetCDF; variables `time` and `analysed_sst`). The notebooks include a download step when the file is unavailable locally.
- W32–H8 notebooks: `data-Athos-1992-2022-hourly.csv` (CSV; columns `time`, `sst`, `msl` and `w_speed`). Hourly observations after 1 January 2002 are aggregated to 3-hourly means.

Use the datasets in the `Data/` directory, where provided. Set the notebook's `data_file` path to the appropriate local file (e.g. `Path("Data/data-Athos-1992-2022-hourly.csv")`), or place the file beside the notebook.

Run the cells sequentially to train and evaluate a model. Set `run_training = False` to skip model training if the required saved model architecture and weights are already available at the configured paths.

**Generated files:** model architecture (`.json`), best validation weights (`.weights.h5`), full trained model (`.keras` and SavedModel export), training history (`.json`), normalization scaler (`.pkl`), and CSV files containing input windows, test predictions and evaluation metrics. The notebooks also display training-loss curves and prediction visualizations.

### 2.3. Live predictions

The [Live predictions](2%29%20Developed%20models/2%29%20Live%20predictions/) directory contains the Python script beginning with `LSTM-CNN-SimpleOpt-LivePredictions-`, implementing near-real-time one-step-ahead temperature prediction using a previously trained CNN or LSTM model (W = 4, H = 1).

**Expected inputs**

- A Copernicus Marine account and access to the configured in situ dataset.
- The buoy identifier, start date and experiment duration defined in the script.
- The corresponding trained model and normalization scaler. The directory includes an example LSTM model comprising:
  - `data_scaler.pkl`
  - `hypermodel_LSTM_fit_4.json`
  - `hypermodel_LSTM.weights.h5`

The script automatically retrieves daily NetCDF observations from Copernicus Marine, accepts reference QC flags 1 and 2, and excludes incomplete prediction windows and windows with temporal gaps exceeding four hours.

**Outputs**

- Downloaded NetCDF observations in `downloads/`.
- Daily and cumulative Excel files containing observed and predicted temperatures, prediction residuals, symmetric prediction intervals, interval coverage indicators, daily and overall evaluation metrics, and bootstrap confidence intervals (CIs) for the overall prediction metrics.
- Predictions are generated independently for each available positive measurement depth.

Prediction intervals use up to 30 previously available absolute residuals, the 97.5th percentile and a scaling factor of 2. Metric uncertainty is estimated using 95% block bootstrap CIs (1,000 iterations, blocks of 10 consecutive prediction–observation pairs). 

Run the Python script from this directory using `python` followed by its filename.

### 2.4. Quality control

The [Quality control](2%29%20Developed%20models/3%29%20AI-QC%20with%20anomaly%20scores/) directory contains the script `LSTM-CNN-SimpleOpt-AnomalyScoreQC-W4-H1-TempProfileTS.py`, implementing AI-based QC using rolling anomaly scores, stuck-value detection and recursive one-step-ahead predictions.

**Expected inputs**

- A historical temperature-profile NetCDF file containing `TIME`, `DEPH`, `TEMP` and `TEMP_QC` (for the Athos example: `MO_TS_MO_ATHOS.nc`).
- The test-period start date and QC configuration parameters defined in the script.
- The trained model and its corresponding scaler, supplied in the same format as in Section 2.3.

Run the script from its directory:

```bash
python LSTM-CNN-SimpleOpt-AnomalyScoreQC-W4-H1-TempProfileTS.py
```

The script initializes its anomaly score calibration using the pre-test period and evaluates observations sequentially during the test period. Reference QC flags are used for historical calibration and evaluation, not for individual test-period QC decisions. Observations classified as bad are temporarily replaced by predictions in subsequent model input windows, with a maximum of two consecutive substitutions.

**Outputs**

- An Excel file containing the observed and predicted temperatures, prediction intervals, residuals, anomaly scores, stuck-value indicators and assigned QC classifications for each measurement depth.
- Prediction performance metrics and their 95% bootstrap confidence intervals.
- QC classification metrics for each measurement depth and across all depths, including Precision, Recall, F1-score, Average Precision, FDR and confusion matrix counts.

The diagnostic prediction intervals use the 97.5th percentile of up to 30 previous absolute residuals with a scaling factor of 2. During testing, the interval history is updated with residuals of observations classified as good that also lie within the current interval. Prediction intervals are diagnostic only and do not determine QC classification. Bootstrap confidence intervals quantify prediction performance, not classification metrics.

### 2.5. Model and scaler files

The live prediction and QC scripts search their working directory for exactly one scaler (`.pkl` or `.joblib`) and either one complete trained model (`.keras` or `.h5`) or one model architecture (`.json`) and its corresponding weights (`.weights.h5`). To use a different model (e.g. a model trained on Antarctic in order to implement live predictions or QC in a buoy located in Antarctic), replace these files with the matching model and scaler (we suggest to be careful in mixing scalers from one training experiment with a model from another location, and also horizon and model training in different temporal resolutions, even though this was examined in the deliverable).

## References and acknowledgements

The methods and experimental configurations are described in the WP2 Task 2.3 deliverable of the ObsSea4Clim project. Data used in the experiments are free-accessed. Please refer to the deliverable and relevant data-provider terms for further information.
