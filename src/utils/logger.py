"""
Centralized Logging Utility
===========================
Provides a single, consistent logger configuration for every pipeline stage.

All loggers write to both:
  - A stage-specific log file under logs/<pipeline_name>.log
  - The console (stdout) for real-time visibility during runs

Loggers are cached by name so multiple imports of the same stage don't
create duplicate handlers or write duplicate log lines.

Usage:
    from utils.logger import get_logger, PIPELINE_NAMES

    logger = get_logger(PIPELINE_NAMES['DATA_INGESTION'])
    logger.info("Pipeline started")
    logger.error("Something went wrong")
"""

import logging
import os
from typing import Optional


class PipelineLogger:
    """
    Factory and cache for pipeline-specific loggers.

    Using a class-level cache (_loggers) ensures that calling get_logger()
    multiple times with the same name always returns the same Logger instance,
    avoiding duplicate console/file output.
    """

    # Class-level cache: {pipeline_name: logging.Logger}
    _loggers: dict = {}

    @classmethod
    def get_logger(
        cls,
        pipeline_name: str,
        log_file: Optional[str] = None
    ) -> logging.Logger:
        """
        Return an existing logger for this pipeline, or create and cache a new one.

        Args:
            pipeline_name (str): Unique name for this pipeline stage
                                 (e.g., 'data_ingestion', 'feature_store').
            log_file (str, optional): Override the default log file path.
                                      Defaults to logs/<pipeline_name>.log.

        Returns:
            logging.Logger: Fully configured logger with file + console handlers.
        """
        # Return the cached logger immediately if already configured
        if pipeline_name in cls._loggers:
            return cls._loggers[pipeline_name]

        # Resolve log file path — default to logs/<name>.log
        if log_file is None:
            log_file = f'logs/{pipeline_name}.log'

        # Create the logs directory if it doesn't exist yet
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        # Create a new logger and set its minimum level
        logger = logging.getLogger(pipeline_name)
        logger.setLevel(logging.INFO)

        # Guard against re-adding handlers if the underlying logging.Logger
        # was already partially configured (e.g., in a Jupyter/Airflow context)
        if not logger.handlers:
            formatter = logging.Formatter(
                fmt='%(asctime)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )

            # File handler — persistent record of each pipeline run
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

            # Console handler — real-time output during execution
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

        # Cache so subsequent calls skip setup entirely
        cls._loggers[pipeline_name] = logger
        return logger


def get_logger(
    pipeline_name: str,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Module-level convenience wrapper around PipelineLogger.get_logger().

    Args:
        pipeline_name (str): Unique identifier for the calling pipeline stage.
        log_file (str, optional): Custom log file path (overrides default).

    Returns:
        logging.Logger: Configured logger ready for use.
    """
    return PipelineLogger.get_logger(pipeline_name, log_file)


# ------------------------------------------------------------------
# Canonical pipeline names — use these constants everywhere to avoid
# typos and keep log filenames consistent across the codebase.
# ------------------------------------------------------------------
PIPELINE_NAMES = {
    'DATA_INGESTION':    'data_ingestion',
    'DATA_VALIDATION':   'data_validation',
    'DATA_PREPARATION':  'data_preparation',
    'DATA_TRANSFORMATION': 'data_transformation_storage',
    'FEATURE_STORE':     'feature_store',
    'RAW_DATA_STORAGE':  'raw_data_storage',
    'DATA_VERSIONING':   'data_versioning',
    'BUILD_MODEL':       'build_model',
}
