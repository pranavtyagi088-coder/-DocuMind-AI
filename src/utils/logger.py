# src/utils/logger.py
# Author: Pranav Tyagi
# Centralized logging - console + file output

import sys
from pathlib import Path
from loguru import logger

# Remove default loguru handler first
logger.remove()

# Add colorized console output
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="DEBUG"
)

# Add file output - rotates every 10MB, keeps 7 days
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

logger.add(
    log_dir / "documind_{time:YYYY-MM-DD}.log",
    rotation="10 MB",
    retention="7 days",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} | {message}",
    level="INFO"
)

# Export single app_logger instance - import this everywhere
app_logger = logger
