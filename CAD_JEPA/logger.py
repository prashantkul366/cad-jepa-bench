"""
Centralized logging for CAD-JEPA.
Uses loguru — writes to both console and file.
"""
import os
import sys
from loguru import logger as _logger


_configured = False


def setup_logger(
    log_dir: str,
    run_name: str,
    level: str = "INFO",
    rotation: str = "100 MB",
) -> None:
    """
    Configure loguru. Call once at the start of each training script.

    Args:
        log_dir:  directory to write .log file (e.g. Drive path on Colab)
        run_name: e.g. 'jepa_stage1_seed42' — becomes the log filename
        level:    console log level
        rotation: max log file size before rotation
    """
    global _configured
    if _configured:
        return

    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{run_name}.log")

    _logger.remove()  # remove default stderr handler

    # Console — clean, coloured
    _logger.add(
        sys.stdout,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <7}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        level=level,
        colorize=True,
    )

    # File — full detail, persists to Drive
    _logger.add(
        log_path,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <7} | {name}:{line} — {message}",
        level="DEBUG",
        rotation=rotation,
        retention="30 days",
        compression="zip",
        encoding="utf-8",
    )

    _logger.info(f"Run: {run_name}")
    _logger.info(f"Log: {log_path}")
    _configured = True


def get_logger():
    return _logger