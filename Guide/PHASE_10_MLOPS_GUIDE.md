# Phase 10 — MLOps, Testing, Docker & Deployment Guide

This guide provides step-by-step instructions and exact terminal commands to run, test, containerize, and deploy the **Counterfactual Pricing Engine**.

---

## 1. Local Environment & Package Installation

Before running test suites or pipeline scripts, ensure your virtual environment is activated and updated with MLOps dependencies.

### Windows (PowerShell)
```powershell
# Navigate to project root
cd "D:\WORK\VScode\Counterfactual Pricing"

# Activate virtual environment
.venv\Scripts\Activate.ps1

# Install / update required packages
pip install -r requirements.txt
```

---

## 2. Running Automated Testing & Code Quality Tools

### A. Run Code Linting & Formatting Check (`ruff`)
To verify code formatting and identify syntax errors or unused imports across the repository:

```powershell
# Run linting check across all scripts and tests
ruff check .
```

To automatically fix safe lint errors:
```powershell
ruff check . --fix
```

### B. Run Pytest Automated Unit & Integration Tests
To execute the complete test suite (testing schema validation, feature math, CVXPY optimizer bounds, counterfactual demand curves, and dashboard assets):

```powershell
# Run test suite with verbose output
pytest tests/ -v

# Run test suite with coverage report
pytest tests/ --cov --cov-report=term-missing
```

---

## 3. Running the Master Pipeline Orchestrator

The master pipeline orchestrator script (`data_processing/run_pipeline.py`) automates running all analytical and modeling phases sequentially.

### A. Dry Run (Verify Script Dependency Paths)
Check that all phase script files exist without executing heavy data crunching:
```powershell
python data_processing/run_pipeline.py --dry-run
```

### B. Execute Full End-to-End Pipeline (Phases 1 through 8)
Runs EDA -> Preprocessing -> Feature Engineering -> Instrument Validation -> Double ML -> Counterfactual Simulation -> Price Optimization -> Evaluation:
```powershell
python data_processing/run_pipeline.py
```
*Outputs execution logs and generates `data/processed/phase10_mlops/phase10_mlops_report.json`.*

### C. Execute a Specific Phase Only
To run a single phase (e.g., Phase 7 Price Optimization):
```powershell
python data_processing/run_pipeline.py --phase 7
```

---

## 4. Docker Containerization Instructions

Docker packages the Streamlit interactive dashboard and analysis environment into a self-contained container.

### A. Build Docker Image
Build the container image using the project `Dockerfile`:
```powershell
docker build -t counterfactual-pricing:latest .
```

### B. Run Dashboard Container Locally
Launch the Streamlit dashboard on `http://localhost:8501`:
```powershell
docker run -d -p 8501:8501 --name pricing_app counterfactual-pricing:latest
```
*Open your browser and navigate to `http://localhost:8501` to view the UI.*

To view container runtime logs:
```powershell
docker logs -f pricing_app
```

To stop and remove the container:
```powershell
docker stop pricing_app
docker rm pricing_app
```

### C. Run with Docker Compose
Using `docker-compose` simplifies service orchestration:

```powershell
# Start the Streamlit dashboard service
docker-compose up -d dashboard

# View status
docker-compose ps

# Stop service
docker-compose down
```

To run the background pipeline orchestrator inside Docker:
```powershell
docker-compose --profile tools run pipeline
```

---

## 5. Continuous Integration / Continuous Deployment (CI/CD)

The project includes a GitHub Actions workflow located at `.github/workflows/ci-cd.yml`.

### How It Works:
1. **Trigger**: Automatically runs whenever code is pushed to `main`/`master` or when a Pull Request is opened.
2. **Job 1 (`lint-and-test`)**:
   - Spawns a clean Ubuntu Linux runner.
   - Installs Python 3.10 and system dependencies (`gfortran`, `build-essential`).
   - Runs `ruff check .` to enforce formatting.
   - Runs `pytest tests/ --cov` to verify that all modeling and optimization logic passes.
3. **Job 2 (`docker-build`)**:
   - Runs after tests pass.
   - Executes `docker build` to guarantee the application image compiles cleanly without missing files or broken imports.

---

## 6. Cloud Deployment Guide

### Option A: Streamlit Community Cloud (Recommended & Free)
Streamlit Cloud offers free hosting directly connected to your GitHub repository:

1. Push your code to a public or private GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. Click **"New app"**.
4. Select your repository: `Counterfactual Pricing`
5. Set **Main file path**: `dashboardClaude/app.py`
6. Click **"Deploy!"**.
   *Streamlit Cloud will automatically install `requirements.txt` and launch your dashboard.*

### Option B: Render / Railway Container Deployment
To deploy your Docker container to cloud platforms like Render or Railway:

1. Push your repository to GitHub (including `Dockerfile` and `docker-compose.yml`).
2. Log into [Render.com](https://render.com/) or [Railway.app](https://railway.app/).
3. Create a **New Web Service** and select **Environment: Docker**.
4. Set the port to `8501`.
5. Click **Deploy Web Service**. Render/Railway will execute `docker build` and provide a public URL (e.g. `https://counterfactual-pricing.onrender.com`).
