#!/usr/bin/env python3
"""
Main Pipeline Runner
====================
Single entry-point to execute the complete customer churn ML pipeline.

Pipeline stages run in order:
  Step 2  — Data Ingestion         : Fetch raw data from CSV + Hugging Face API
  Step 2.1— Version raw data       : DVC snapshot after ingestion
  Step 3  — Raw Data Storage       : Catalog and organize raw files
  Step 4  — Data Validation        : Schema checks, null detection, range assertions
  Step 5  — Data Preparation       : Cleaning, encoding, feature engineering, scaling
  Step 5.1— Version cleaned data   : DVC snapshot after preparation
  Step 6  — Data Transformation    : Build training-ready feature sets
  Step 6.1— Version transformed    : DVC snapshot after transformation
  Step 7  — Feature Store          : Populate the centralized feature registry
  Step 8  — Final versioning       : DVC snapshot for the complete pipeline state
  Step 9  — Model Training         : Train classifier and log results to MLflow

Usage:
    python main_pipeline.py
"""

import sys

# Make the src/ package importable without modifying PYTHONPATH externally
sys.path.append('src')

from src.data_ingestion import DataIngestionPipeline
from src.data_validation import DataValidator
from src.raw_data_storage import RawDataStorage
from src.data_preparation import DataPreparationPipeline
from src.data_transformation_storage import DataTransformationStorage
from src.feature_store import SimpleChurnFeatureStore
from src.data_versioning import version_pipeline_step
from src.build_model import TrainCustomModel


# ------------------------------------------------------------------
# Stage runners — each function groups logically related steps and
# returns its outputs so they can be passed to the results printer.
# ------------------------------------------------------------------

def run_data_ingestion_steps():
    """
    Steps 2–3: Ingest raw data, create a DVC version snapshot, and catalog files.

    Returns:
        tuple: (ingestion_result dict, raw_version_tag str, storage_result)
    """
    print("Step 2: Running data ingestion...")
    pipeline = DataIngestionPipeline()
    ingestion_result = pipeline.run_ingestion()

    print("Step 2.1: Versioning raw data...")
    raw_version_tag = version_pipeline_step(
        "Data Ingestion",
        "Raw data from ingestion pipeline"
    )

    print("Step 3: Running raw data storage...")
    storage = RawDataStorage()
    storage_result = storage.create_data_catalog()

    return ingestion_result, raw_version_tag, storage_result


def run_data_processing_steps():
    """
    Steps 4–5: Validate data quality, clean and preprocess, then snapshot with DVC.

    Returns:
        tuple: (validation_result, preparation_result DataFrame, cleaned_version_tag)
    """
    print("Step 4: Running data validation...")
    validator = DataValidator()
    validation_result = validator.run_validation()

    print("Step 5: Running data preparation...")
    preparation = DataPreparationPipeline()
    preparation_result = preparation.run_preparation_auto()

    print("Step 5.1: Versioning cleaned data...")
    cleaned_version_tag = version_pipeline_step(
        "Data Preparation",
        "Cleaned and preprocessed data"
    )

    return validation_result, preparation_result, cleaned_version_tag


def run_transformation_steps():
    """
    Steps 6–7: Engineer features, populate the feature store, snapshot with DVC.

    Returns:
        tuple: (transformation_result, transformed_version_tag,
                populate_result, feature_store instance)
    """
    print("Step 6: Running data transformation and storage...")
    transformation = DataTransformationStorage()
    transformation_result = transformation.run_transformation_pipeline_auto()

    print("Step 6.1: Versioning transformed data...")
    transformed_version_tag = version_pipeline_step(
        "Data Transformation",
        "Transformed features for ML training"
    )

    print("Step 7: Setting up feature store...")
    feature_store = SimpleChurnFeatureStore()
    populate_result = feature_store.auto_populate_from_latest_data()

    return transformation_result, transformed_version_tag, populate_result, feature_store


def run_model_training() -> bool:
    """
    Step 9: Train the churn classifier and log the run to MLflow.

    Returns:
        bool: True if training succeeded, False if it was skipped due to an error.
    """
    print("Step 9: Starting model training pipeline...")
    try:
        model_builder = TrainCustomModel()
        model_builder.train_model(model_type="logistic_regression")
        return True
    except FileNotFoundError as e:
        print(f"Model training skipped — data not found: {str(e)}")
        return False


# ------------------------------------------------------------------
# Results summary
# ------------------------------------------------------------------

def print_pipeline_results(
    ingestion_result, storage_result, validation_result,
    preparation_result, transformation_result, populate_result,
    feature_store, raw_version_tag, cleaned_version_tag,
    transformed_version_tag, final_version_tag, model_success
):
    """Print a structured summary of all pipeline outputs to stdout."""
    print("\nPipeline completed successfully!")
    print(f"  CSV File:                 {ingestion_result['csv_file']}")
    print(f"  Hugging Face File:        {ingestion_result['huggingface_file']}")
    print(f"  Data Catalog:             {storage_result}")
    print(f"  Validation Report:        {validation_result['report_path']}")
    print(f"  Feature Store populated:  {populate_result}")
    print(f"  Feature Store Path:       {feature_store.store_path}")
    print(f"  Raw Data Version:         {raw_version_tag}")
    print(f"  Cleaned Data Version:     {cleaned_version_tag}")
    print(f"  Transformed Data Version: {transformed_version_tag}")
    print(f"  Final Pipeline Version:   {final_version_tag}")

    if model_success:
        print("  Trained models saved to:  data/models/")
    else:
        print("  Model training was skipped due to errors.")

    # Remind the user where to find per-stage log files
    log_files = [
        "logs/data_ingestion.log",
        "logs/data_validation.log",
        "logs/data_preparation.log",
        "logs/data_transformation_storage.log",
        "logs/feature_store.log",
        "logs/data_versioning.log",
    ]
    print(f"\n  Logs: {', '.join(log_files)}")


# ------------------------------------------------------------------
# Main orchestrator
# ------------------------------------------------------------------

def main() -> bool:
    """
    Run the full pipeline end-to-end.

    Returns:
        bool: True on success, False if a fatal error occurred.
    """
    print("Customer Churn Intelligence Platform — ML Pipeline")
    print("=" * 52)

    try:
        ingestion_result, raw_version_tag, storage_result = run_data_ingestion_steps()
        validation_result, preparation_result, cleaned_version_tag = run_data_processing_steps()
        transformation_result, transformed_version_tag, populate_result, feature_store = run_transformation_steps()

        print("Step 8: Final data versioning...")
        final_version_tag = version_pipeline_step(
            "Pipeline Complete",
            "Complete pipeline with all processed data"
        )

        model_success = run_model_training()

        print_pipeline_results(
            ingestion_result, storage_result, validation_result,
            preparation_result, transformation_result, populate_result,
            feature_store, raw_version_tag, cleaned_version_tag,
            transformed_version_tag, final_version_tag, model_success
        )

        # Release any database connections held by the feature store
        feature_store.close()

    except ImportError as e:
        print(f"Import error: {e}")
        print("Ensure all dependencies are installed and PYTHONPATH is set.")
        return False
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        print("Check that required data files and directories exist.")
        return False
    except Exception as e:
        print(f"Pipeline failed: {e}")
        print("Review the log files above for detailed error information.")
        return False

    return True


if __name__ == "__main__":
    SUCCESS = main()
    if not SUCCESS:
        sys.exit(1)
