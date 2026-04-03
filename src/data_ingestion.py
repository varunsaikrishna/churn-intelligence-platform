"""
Data Ingestion Pipeline
=======================
Fetches raw customer churn data from two independent sources:

  1. IBM Telco CSV  — downloaded directly from a public GitHub repository
  2. Hugging Face   — queried via the Datasets Server REST API (JSON rows)

Both files are timestamped and saved to the configured raw data directory so
downstream stages always work from immutable snapshots.  The Hugging Face
fetch includes exponential-backoff retry logic to handle transient server
errors, and falls back to the most recently cached file if all attempts fail.

Typical usage (standalone):
    python src/data_ingestion.py

Called within the full pipeline via:
    from src.data_ingestion import DataIngestionPipeline
    result = DataIngestionPipeline().run_ingestion()
"""

import glob
import json
import os
import time
from datetime import datetime

import pandas as pd
import requests

from utils.logger import get_logger, PIPELINE_NAMES

# Module-level logger — one log file per pipeline stage
logger = get_logger(PIPELINE_NAMES['DATA_INGESTION'])


class DataIngestionPipeline:
    """
    Orchestrates data ingestion from CSV and Hugging Face API sources.

    Args:
        raw_data_path (str): Directory where ingested files will be saved.
                             Created automatically if it does not exist.
    """

    def __init__(self, raw_data_path: str = "data/raw"):
        self.raw_data_path = raw_data_path
        os.makedirs(raw_data_path, exist_ok=True)

    # ------------------------------------------------------------------
    # Source 1: IBM Telco CSV
    # ------------------------------------------------------------------

    def ingest_csv_data(self) -> str:
        """
        Download the IBM Telco Customer Churn CSV from GitHub and save it locally.

        The file is named with a timestamp to prevent overwrites when the
        pipeline is re-run on the same day.

        Returns:
            str: Absolute path to the saved CSV file.

        Raises:
            Exception: If the HTTP request fails or returns a non-200 status.
        """
        try:
            logger.info("Starting CSV data ingestion...")

            # Public IBM Telco dataset hosted on GitHub
            url = (
                "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
                "/master/data/Telco-Customer-Churn.csv"
            )

            response = requests.get(url, timeout=30)

            if response.status_code == 200:
                # Timestamp the filename so each run produces a unique file
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"customer_churn_{timestamp}.csv"
                filepath = os.path.join(self.raw_data_path, filename)

                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(response.text)

                # Quick sanity check — confirm the file is a valid DataFrame
                df = pd.read_csv(filepath)
                logger.info(f"CSV ingested successfully: {filepath}")
                logger.info(f"Records: {len(df)}, Columns: {len(df.columns)}")

                return filepath
            else:
                raise Exception(f"Failed to fetch CSV: HTTP {response.status_code}")

        except Exception as e:
            logger.error(f"CSV ingestion failed: {str(e)}")
            raise

    # ------------------------------------------------------------------
    # Source 2: Hugging Face Datasets API
    # ------------------------------------------------------------------

    def ingest_huggingface_data(self) -> str | None:
        """
        Pull churn records from the Hugging Face Datasets Server API.

        Implements exponential-backoff retry (up to 3 attempts) to handle
        transient 5xx errors.  If all retries fail, the method looks for a
        previously cached file and returns that instead of raising an error —
        allowing the pipeline to continue with CSV-only data.

        Returns:
            str | None: Path to the saved JSON file, or None if unavailable.
        """
        try:
            logger.info("Starting Hugging Face data ingestion...")

            api_url = "https://datasets-server.huggingface.co/rows"
            params = {
                'dataset': 'scikit-learn/churn-prediction',
                'config':  'default',
                'split':   'train',
                'offset':  0,
                'length':  100,
            }

            # Retry with exponential backoff: wait 2^attempt seconds between tries
            max_retries = 3
            backoff = 2
            last_status = None

            for attempt in range(1, max_retries + 1):
                try:
                    response = requests.get(api_url, params=params, timeout=30)
                    last_status = response.status_code

                    if response.status_code == 200:
                        break  # Success — exit retry loop

                    logger.warning(
                        f"HF API returned HTTP {response.status_code} "
                        f"(attempt {attempt}/{max_retries})"
                    )
                except Exception as e:
                    logger.warning(
                        f"HF API request raised exception "
                        f"(attempt {attempt}/{max_retries}): {e}"
                    )

                # Wait before retrying (skip sleep on the last attempt)
                if attempt < max_retries:
                    time.sleep(backoff ** attempt)

            if last_status == 200:
                api_data = response.json()

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"huggingface_churn_{timestamp}.json"
                filepath = os.path.join(self.raw_data_path, filename)

                with open(filepath, 'w') as f:
                    json.dump(api_data, f, indent=2)

                records_count = len(api_data.get('rows', []))
                logger.info(f"Hugging Face data ingested: {filepath}")
                logger.info(f"Records fetched: {records_count}")

                return filepath
            else:
                raise Exception(f"All HF API attempts failed. Last status: {last_status}")

        except Exception as e:
            logger.error(f"Hugging Face ingestion failed: {str(e)}")

            # Graceful fallback: use the most recent cached HF file if one exists
            try:
                cached_files = glob.glob(
                    os.path.join(self.raw_data_path, "huggingface_churn_*.json")
                )
                if cached_files:
                    latest_cached = max(cached_files, key=os.path.getctime)
                    logger.warning(f"Falling back to cached HF file: {latest_cached}")
                    return latest_cached
            except Exception:
                pass

            # No cached file found — pipeline can still proceed with CSV only
            return None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run_ingestion(self) -> dict:
        """
        Execute ingestion from both sources and return a summary result dict.

        Returns:
            dict: {
                'status':           'success',
                'csv_file':         path to saved CSV,
                'huggingface_file': path to saved JSON (or None),
                'timestamp':        ISO-8601 run timestamp,
            }

        Raises:
            Exception: Propagates any unrecoverable error from CSV ingestion.
        """
        logger.info("Starting data ingestion pipeline...")

        csv_file = self.ingest_csv_data()
        hf_file  = self.ingest_huggingface_data()

        logger.info("Data ingestion completed successfully.")
        logger.info(f"CSV file:          {csv_file}")

        if hf_file:
            logger.info(f"Hugging Face file: {hf_file}")
        else:
            logger.warning("Hugging Face file unavailable — proceeding with CSV only.")

        return {
            'status':           'success',
            'csv_file':         csv_file,
            'huggingface_file': hf_file,
            'timestamp':        datetime.now().isoformat(),
        }


if __name__ == "__main__":
    pipeline = DataIngestionPipeline()
    result = pipeline.run_ingestion()
    print(f"Ingestion completed: {result}")
