"""
Model Training Pipeline
=======================
Trains and evaluates ML classification models for customer churn prediction.

Workflow:
  1. Locate the latest processed training data (training_sets > processed > raw fallback)
  2. Load and clean the data (drop ID columns, coerce types, select numeric features)
  3. Split into train/test sets with stratification to preserve churn class balance
  4. Train the selected classifier (RandomForest or LogisticRegression)
  5. Evaluate on the held-out test set (accuracy, precision, recall, F1)
  6. Log all params, metrics, and the model artifact to MLflow
  7. Persist the trained model to disk via joblib

Usage:
  python src/build_model.py --model_type random_forest
  python src/build_model.py --model_type logistic_regression
"""

import argparse
import os
from datetime import datetime
from typing import Dict

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from utils.logger import get_logger, PIPELINE_NAMES


class TrainCustomModel:
    """
    Orchestrates end-to-end model training for churn prediction.

    Attributes:
        logger:               Pipeline-specific logger instance.
        features_path:        Base directory for raw feature files (env-configurable).
        model_dir:            Directory where trained model files are saved.
        mlflow_tracking_uri:  URI for the MLflow tracking server.
        available_models:     Registry of supported sklearn classifiers.
    """

    def __init__(self) -> None:
        # Set up pipeline logger
        self.logger = get_logger(PIPELINE_NAMES['BUILD_MODEL'])

        # Feature data path — override via FEATURES_PATH environment variable
        self.features_path = os.environ.get('FEATURES_PATH', 'data/raw')

        # Ensure model output directory exists
        self.model_dir = "data/models"
        os.makedirs(self.model_dir, exist_ok=True)

        # Configure MLflow — defaults to a local file store if no URI is set
        self.mlflow_tracking_uri = os.environ.get(
            'MLFLOW_TRACKING_URI', 'file:///tmp/mlflow-runs')
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        mlflow.set_experiment("Customer Churn Prediction")

        # Supported classifiers — both use class_weight='balanced' to handle churn imbalance
        self.available_models = {
            "random_forest": RandomForestClassifier(
                n_estimators=100, random_state=42, class_weight='balanced'
            ),
            "logistic_regression": LogisticRegression(
                random_state=42, class_weight='balanced', max_iter=1000
            )
        }

    def get_latest_training_data(self) -> str:
        """
        Locate the most recent training CSV, checking directories in priority order:
          1. data/processed/training_sets/  (preferred — fully transformed)
          2. data/processed/               (fallback — cleaned but not transformed)
          3. data/raw/                     (last resort — raw CSV)

        Returns:
            str: Absolute path to the latest suitable CSV file.

        Raises:
            FileNotFoundError: If no CSV files exist in any of the above locations.
        """
        import glob

        # Priority 1: fully transformed training sets
        training_sets_dir = "data/processed/training_sets"
        if os.path.exists(training_sets_dir):
            files = glob.glob(os.path.join(training_sets_dir, "*.csv"))
            if files:
                latest = max(files, key=os.path.getctime)
                self.logger.info(f"Using latest training data: {latest}")
                return latest

        # Priority 2: cleaned/processed data
        processed_dir = "data/processed"
        if os.path.exists(processed_dir):
            files = glob.glob(os.path.join(processed_dir, "cleaned_data*.csv"))
            if files:
                latest = max(files, key=os.path.getctime)
                self.logger.info(f"Using latest processed data: {latest}")
                return latest

        # Priority 3: raw ingested CSV as a last resort
        files = glob.glob(os.path.join(self.features_path, "customer_churn_*.csv"))
        if files:
            latest = max(files, key=os.path.getctime)
            self.logger.info(f"Using latest raw data: {latest}")
            return latest

        raise FileNotFoundError("No training data files found in any directory")

    def load_and_split_data(self, feature_file: str) -> tuple:
        """
        Load a CSV, apply minimal cleaning, and split into train/test sets.

        Cleaning steps applied here (without altering business logic):
          - Drop 'customerID' — non-informative string identifier
          - Coerce 'TotalCharges' to numeric and fill blanks with 0
          - Retain only numeric columns as model features
          - Binary-encode the 'Churn' target: Yes→1, No→0

        Args:
            feature_file (str): Path to the input CSV file.

        Returns:
            tuple: (X_train, X_test, y_train, y_test) ready for sklearn.
        """
        self.logger.info(f"Loading data from {feature_file}...")

        if not os.path.exists(feature_file):
            self.logger.error(f"Feature data file not found at: {feature_file}")
            raise FileNotFoundError(f"Feature data file not found at: {feature_file}")

        df = pd.read_csv(feature_file)

        # Remove customer ID — it's a string identifier with no predictive value
        if 'customerID' in df.columns:
            self.logger.info("Dropping 'customerID' column.")
            df = df.drop('customerID', axis=1)

        # TotalCharges may contain blank strings; coerce to float and fill NaNs with 0
        if 'TotalCharges' in df.columns:
            self.logger.info("Cleaning 'TotalCharges' column.")
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            df['TotalCharges'].fillna(0, inplace=True)

        # Use only numeric columns as features (categorical encoding handled upstream)
        self.logger.info("Selecting only numeric features for training.")
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        features = [col for col in numeric_cols if col != 'Churn']
        X = df[features]

        # Encode the churn target variable from text labels to binary integers
        target_col = 'Churn'
        y = df[target_col]
        if y.dtype == 'object':
            self.logger.info(f"Converting target '{target_col}' to binary (1/0).")
            y = y.apply(lambda x: 1 if x == 'Yes' else 0)

        self.logger.info(f"Training with {len(X.columns)} features: {X.columns.tolist()}")

        # Stratify to preserve churn class ratio in both splits
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    def evaluate_model(self, model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Score the trained model on the held-out test set.

        Args:
            model:              Fitted sklearn classifier.
            X_test (DataFrame): Test feature matrix.
            y_test (Series):    True target labels for the test set.

        Returns:
            Dict[str, float]: accuracy, precision, recall, and f1_score.
        """
        self.logger.info("Evaluating model performance...")
        y_pred = model.predict(X_test)

        metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1_score":  f1_score(y_test, y_pred)
        }
        return metrics

    def train_model(self, model_type: str):
        """
        Full training run: load data → train → evaluate → log to MLflow → save artifact.

        Args:
            model_type (str): Key into self.available_models
                              ('random_forest' or 'logistic_regression').
        """
        if model_type not in self.available_models:
            self.logger.error(
                f"Invalid model_type '{model_type}'. "
                f"Available options: {list(self.available_models.keys())}"
            )
            return

        # Resolve latest available training data automatically
        feature_file = self.get_latest_training_data()

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_filename = f"logreg_model_{timestamp}.joblib"
            model_path = os.path.join(self.model_dir, model_filename)

            X_train, X_test, y_train, y_test = self.load_and_split_data(feature_file)

            # Start an MLflow run to track this training experiment
            with mlflow.start_run() as run:
                run_id = run.info.run_id
                self.logger.info(f"Starting MLflow Run ID: {run_id}")

                print("\n" + "=" * 50)
                print(f"  Training Model: {model_type.replace('_', ' ').title()}")
                print("=" * 50)

                model = self.available_models[model_type]
                self.logger.info(f"Training '{model_type}' model...")
                model.fit(X_train, y_train)

                # Compute performance metrics on the test set
                metrics = self.evaluate_model(model, X_test, y_test)

                # Log hyperparameters, metrics, and the full model to MLflow
                self.logger.info("Logging experiment to MLflow...")
                mlflow.log_param("model_type", model_type)
                mlflow.log_param("features_used", list(X_train.columns))
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(model, "model")

                # Print a summary to stdout for quick review
                print("\n--- Training Complete ---")
                print(f"Model Type:    {model_type}")
                print(f"MLflow Run ID: {run_id}")
                print("\n--- Performance Metrics ---")
                for metric, value in metrics.items():
                    print(f"  {metric.capitalize()}: {value:.4f}")
                print("\n" + "=" * 50)

                # Persist the trained model weights to disk
                self.logger.info(
                    f"Model saved at {model_path}"
                )
                joblib.dump(model, model_path)

                print(
                    f"\nTo view this run, start the MLflow UI with:\n"
                    f"mlflow ui --backend-store-uri {self.mlflow_tracking_uri}"
                )

        except FileNotFoundError as e:
            self.logger.error(f"Process stopped: {e}")
        except Exception as e:
            self.logger.error(
                f"Unexpected error during model training: {e}", exc_info=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a customer churn prediction model."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="random_forest",
        help="Model type to train: 'random_forest' or 'logistic_regression'."
    )
    args = parser.parse_args()

    training_pipeline = TrainCustomModel()
    training_pipeline.train_model(args.model_type)
