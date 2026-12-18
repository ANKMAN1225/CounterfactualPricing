"""
Phase 10 — Master Pipeline Orchestrator (run_pipeline.py)

CLI tool to execute the full Counterfactual Pricing pipeline sequentially or selectively by phase.
Tracks phase execution duration, status, and generates data/processed/phase10_mlops/phase10_mlops_report.json.

Usage from project root:
    python data_processing/run_pipeline.py                 # Run all phases (1 to 8)
    python data_processing/run_pipeline.py --phase 5       # Run specific phase
    python data_processing/run_pipeline.py --dry-run       # Check phase prerequisites only
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# --- Configuration & Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase10_mlops"
OUTPUT_REPORT = OUTPUT_DIR / "phase10_mlops_report.json"

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("MLOpsPipeline")

# Map of phase IDs to python script paths relative to PROJECT_ROOT
PHASES = {
    "1": ("Phase 1 — EDA & Summary Stats", PROJECT_ROOT / "data_processing" / "explore_data.py"),
    "2": ("Phase 2 — Data Preprocessing", PROJECT_ROOT / "data_processing" / "preprocess_data.py"),
    "3": ("Phase 3 — Feature Engineering", PROJECT_ROOT / "data_processing" / "feature_engineering.py"),
    "4": ("Phase 4 — Instrument Validation", PROJECT_ROOT / "causal_analysis" / "instrument_validation.py"),
    "5": ("Phase 5 — Double ML Training", PROJECT_ROOT / "causal_analysis" / "double_ml_training.py"),
    "6": ("Phase 6 — Counterfactual Modeling", PROJECT_ROOT / "causal_analysis" / "counterfactual_modeling.py"),
    "7": ("Phase 7 — Price Optimization", PROJECT_ROOT / "causal_analysis" / "price_optimization.py"),
    "8": ("Phase 8 — Pipeline Evaluation", PROJECT_ROOT / "causal_analysis" / "evaluation.py"),
}


def run_phase_script(phase_id: str, desc: str, script_path: Path, dry_run: bool = False) -> dict:
    """Executes a single phase python script via subprocess."""
    logger.info(f"\n==================================================")
    logger.info(f"Starting {desc} ({script_path.name})")
    logger.info(f"==================================================")

    if not script_path.exists():
        logger.error(f"Script not found at: {script_path}")
        return {
            "phase": phase_id,
            "description": desc,
            "status": "FAILED",
            "error": f"Script missing: {script_path.name}",
            "duration_seconds": 0.0,
        }

    if dry_run:
        logger.info(f"[DRY-RUN] Script verified: {script_path.name}")
        return {
            "phase": phase_id,
            "description": desc,
            "status": "DRY_RUN_PASSED",
            "duration_seconds": 0.0,
        }

    start_time = time.time()
    try:
        cmd = [sys.executable, str(script_path)]
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, check=True, text=True, capture_output=False)
        duration = round(time.time() - start_time, 2)
        logger.info(f"✅ {desc} completed successfully in {duration}s")
        return {
            "phase": phase_id,
            "description": desc,
            "status": "SUCCESS",
            "duration_seconds": duration,
        }
    except subprocess.CalledProcessError as e:
        duration = round(time.time() - start_time, 2)
        logger.error(f"❌ {desc} failed after {duration}s with exit code {e.returncode}")
        return {
            "phase": phase_id,
            "description": desc,
            "status": "FAILED",
            "exit_code": e.returncode,
            "duration_seconds": duration,
        }


def main():
    parser = argparse.ArgumentParser(description="Master Pipeline Orchestrator for Counterfactual Pricing Engine")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4", "5", "6", "7", "8"],
        help="Specify individual phase number to run, or 'all' for full pipeline",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check script file existence without running execution",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    execution_start = datetime.now().isoformat()
    total_start_time = time.time()

    phases_to_run = list(PHASES.keys()) if args.phase == "all" else [args.phase]
    phase_results = []

    logger.info(f"Starting Counterfactual Pricing MLOps Pipeline Orchestrator...")
    logger.info(f"Target phase(s): {phases_to_run}")

    all_passed = True
    for pid in phases_to_run:
        desc, script = PHASES[pid]
        res = run_phase_script(pid, desc, script, dry_run=args.dry_run)
        phase_results.append(res)

        if res["status"] == "FAILED":
            all_passed = False
            logger.error(f"Pipeline stopped early due to failure in Phase {pid}.")
            break

    total_duration = round(time.time() - total_start_time, 2)

    report = {
        "pipeline_run": {
            "timestamp": execution_start,
            "total_duration_seconds": total_duration,
            "target_phases": phases_to_run,
            "overall_status": "SUCCESS" if all_passed else "FAILED",
            "dry_run": args.dry_run,
        },
        "phase_results": phase_results,
    }

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"\n==================================================")
    logger.info(f"Pipeline finished in {total_duration}s. Overall status: {report['pipeline_run']['overall_status']}")
    logger.info(f"Report saved to: {OUTPUT_REPORT}")
    logger.info(f"==================================================")


if __name__ == "__main__":
    main()
