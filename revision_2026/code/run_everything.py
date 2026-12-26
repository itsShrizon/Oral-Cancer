"""
End-to-end master runner for the leak-free Dataset 2 Augmented 60-20-20 reviewer suite.
Executes all training phases, isolated GPU efficiency benchmark, 5-seed Grad-CAM++ XAI
& error analysis, 5-seed controlled corruption robustness, paired statistical tests, and
generates the complete 51-comment Reviewer Response DOCX + Markdown.
"""
import subprocess
import sys
import time
from pathlib import Path

SUITE = Path(__file__).resolve().parent


def run_step(label, cmd):
    print(f"\n{'='*70}\nSTEP: {label}\n{'='*70}", flush=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-u", *cmd], cwd=SUITE)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({proc.returncode}): {label}")
    print(f"COMPLETED {label} in {(time.time()-t0)/60:.1f} min", flush=True)


def main():
    t_all = time.time()
    # Training phases (resumable; skips completed jobs)
    for phase in ["phase1", "phase2", "phase3", "phase4", "phase5", "phase6"]:
        run_step(f"Training {phase}", [str(SUITE / "run_suite.py"), "--phase", phase, "--num-workers", "4"])

    # Post-hoc benchmarks & reviewer analyses
    run_step("Isolated GPU efficiency benchmark", [str(SUITE / "benchmark_efficiency.py")])
    run_step("5-seed Grad-CAM++ XAI & Error Analysis", [str(SUITE / "run_xai_and_errors.py")])
    run_step("5-seed Controlled Corruption Robustness", [str(SUITE / "run_corruption_robustness.py")])
    run_step("Statistical Summary & Paired Tests", [str(SUITE / "run_stats_and_summary.py")])
    run_step("Build Complete 51-Comment Reviewer Response DOCX", [str(SUITE / "build_reviewer_responses_clean.py")])

    print(f"\nALL STEPS FINISHED in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
