# Multi-stage Dockerfile for Counterfactual Pricing Engine

# --- Stage 1: Base & Dependencies ---
FROM python:3.10-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system compiler tools needed for C/Fortran solvers (CVXPY/OSQP/LightGBM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gfortran \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source code and processed data assets
COPY . .

# Expose Streamlit default port
EXPOSE 8501

# Healthcheck for container status
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Default Command: Launch Streamlit Dashboard
CMD ["streamlit", "run", "dashboardClaude/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
