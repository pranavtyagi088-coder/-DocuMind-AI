# Dockerfile
# Author: Pranav Tyagi
# Containerizes DocuMind AI for any environment deployment

FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# Copy dependency file first (Docker layer caching optimization)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy rest of the source code
COPY . .

# Expose both ports (FastAPI + Streamlit)
EXPOSE 8000 8501

# Default command starts FastAPI server
CMD ["python", "main.py"]
