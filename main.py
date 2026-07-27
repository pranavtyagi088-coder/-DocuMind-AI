# main.py
# Author: Pranav Tyagi
# FastAPI server entry point - run this to start the REST API

import uvicorn
from configs.settings import get_settings
from src.utils.logger import app_logger


def start_server():
    """Starts the FastAPI application with Uvicorn ASGI server."""
    settings = get_settings()

    app_logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    app_logger.info(f"API Docs: http://localhost:{settings.api_port}/docs")

    uvicorn.run(
        "src.api.routes:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug_mode,
        log_level="info"
    )


if __name__ == "__main__":
    start_server()
