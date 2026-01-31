# Wine Quality Prediction with MLflow

This project implements a machine learning pipeline using **ElasticNet** regression to predict wine quality. It leverages **MLflow** for experiment tracking, model logging, and model registry, and is configured to log to a remote AWS EC2 MLflow server.

## Overview

The `app.py` script performs the following steps:
1.  Loads the wine quality dataset (Hardcoded path: `D:\wine_dataset_mlops_mlflow_dagsrob.csv`).
2.  Splits the data into training and testing sets.
3.  Trains an **ElasticNet** linear regression model.
4.  Evaluates the model using RMSE, MAE, and R2 score.
5.  Logs parameters (`alpha`, `l1_ratio`) and metrics to MLflow.
6.  Registers the trained model as `ElasticNetModel` to a remote MLflow Tracking Server hosted on AWS.

## Requirements

The following Python packages are required:
-   `mlflow`
-   `scikit-learn`
-   `boto3`
-   `numpy`
-   `pandas`

## Installation

1.  Clone the repository.
2.  Install the dependencies using `pip`:

```bash
pip install -r requirements.txt
```

## Configuration

### Dataset
The script expects a CSV file located at:
`D:\wine_dataset_mlops_mlflow_dagsrob.csv`

Ensure you have this file locally or update the `data_path` in `app.py` line 28 to point to your dataset location.

### MLflow Remote Server
The script is configured to report to an AWS EC2 instance:
`ec2-16-171-170-115.eu-north-1.compute.amazonaws.com:5000/`

Ensure you have connectivity to this server or update the `remote_server_uri` in `app.py` line 66 to your own MLflow server (or execute using a local tracking URI).

## Usage

Run the script from the command line, optionally providing `alpha` and `l1_ratio` parameters for the ElasticNet model.

```bash
python app.py [alpha] [l1_ratio]
```

**Defaults:**
-   `alpha`: 0.5
-   `l1_ratio`: 0.5

### Example

```bash
python app.py 0.6 0.2
```

## Features

-   **Model**: ElasticNet Regression
-   **Eval Metrics**: RMSE, MAE, R-squared
-   **Tracking**: MLflow (Remote AWS Server)
-   **Model Registry**: Automatically registers the model as "ElasticNetModel".
