"""
Logging utilities based on loguru.
"""
import sys
from loguru import logger


def setup_logger(log_file: str = None, level: str = "INFO"):
    logger.remove()
    logger.add(sys.stdout, level=level, enqueue=True)
    if log_file is not None:
        logger.add(log_file, level=level, enqueue=True)
    return logger