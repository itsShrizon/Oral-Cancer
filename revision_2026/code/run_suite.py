"""
Master orchestrator for the leak-free Dataset 2 Augmented 60-20-20 reviewer suite.
Resumable: skips any job that already has COMPLETE.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SUITE = Path(__file__).resolve().parent
RUNNER = SUITE / "core" / "run_job.py"
RUNS = SUITE / "runs"
SEEDS = [42, 123, 2024, 3407, 7777]


def build_jobs(phase="all"):
    jobs = []

    # Phase 1: Proposed v2 (Triplet-SE) x 5 seeds (original mapping)
    if phase in ("all", "phase1"):
        for s in SEEDS:
            jobs.append((f"proposed_v2/seed_{s}", [
                "--backbone", "custom_efficientnet_v2", "--hub-version", "v2",
                "--seed", str(s), "--task-mode", "multitask",
            ]))

    # Phase 2: Proposed v2 x 5 seeds (clinical mapping: MC, OC only; CaS = benign)
    if phase in ("all", "phase2"):
        for s in SEEDS:
            jobs.append((f"proposed_v2_clinical/seed_{s}", [
                "--backbone", "custom_efficientnet_v2", "--hub-version", "v2",
                "--seed", str(s), "--task-mode", "multitask", "--clinical-mapping",
            ]))

    # Phase 3: Multi-task vs single-task controls x 5 seeds
    if phase in ("all", "phase3"):
        for mode in ["binary_only", "subtype_only"]:
            for s in SEEDS:
                jobs.append((f"proposed_v2_{mode}/seed_{s}", [
                    "--backbone", "custom_efficientnet_v2", "--hub-version", "v2",
                    "--seed", str(s), "--task-mode", mode,
                ]))

    # Phase 4: All 10 paper baselines at seed 42
    BASELINES = [
        ("efficientnet_b0", "efficientnet_b0", "v1", None),
        ("efficientnet_v2b2", "efficientnet_v2b2", "v1", None),
        ("efficientnet_v2b3", "efficientnet_v2b3", "v1", None),
        ("efficientnet_v2s", "efficientnet_v2s", "v1", None),
        ("inception_v3", "inception_v3", "v1", None),
        ("resnet50", "resnet50", "v1", None),
        ("densenet121", "densenet121", "v1", None),
        ("convnext_tiny", "convnext_tiny", "v1", None),
        ("swin_t", "swin_t", "v1", None),
        ("hub_v1_full", "custom_efficientnet_v2", "v1", "full"),
    ]
    if phase in ("all", "phase4"):
        for name, bb, hv, abl in BASELINES:
            args = ["--backbone", bb, "--hub-version", hv, "--seed", "42", "--task-mode", "multitask"]
            if abl is not None:
                args += ["--ablation", abl]
            jobs.append((f"baselines/{name}/seed_42", args))

    # Phase 5: All 11 matched attention & backbone controls at seed 42
    VARIANTS = [
        "identity", "triplet", "se", "parallel", "se_triplet", "triplet_kan",
        "donor", "hub_head", "donor_head", "hub_drop_last", "donor_drop_last",
    ]
    if phase in ("all", "phase5"):
        for v in VARIANTS:
            jobs.append((f"controls/{v}/seed_42", [
                "--backbone", "custom_efficientnet_v2", "--hub-version", "v2",
                "--variant", v, "--seed", "42", "--task-mode", "multitask",
            ]))

    # Phase 6: 5-seed repeats for top baselines & core matched controls
    if phase in ("all", "phase6"):
        for name, bb, hv, abl in [
            ("densenet121", "densenet121", "v1", None),
            ("efficientnet_b0", "efficientnet_b0", "v1", None),
            ("hub_v1_full", "custom_efficientnet_v2", "v1", "full"),
        ]:
            for s in SEEDS[1:]:
                args = ["--backbone", bb, "--hub-version", hv, "--seed", str(s), "--task-mode", "multitask"]
                if abl is not None:
                    args += ["--ablation", abl]
                jobs.append((f"baselines/{name}/seed_{s}", args))

        for v in ["identity", "donor", "parallel", "se_triplet", "se", "triplet"]:
            for s in SEEDS[1:]:
                jobs.append((f"controls/{v}/seed_{s}", [
                    "--backbone", "custom_efficientnet_v2", "--hub-version", "v2",
                    "--variant", v, "--seed", str(s), "--task-mode", "multitask",
                ]))

    return jobs


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all",
                        choices=["all", "phase1", "phase2", "phase3", "phase4", "phase5", "phase6"])
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    jobs = build_jobs(args.phase)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")

    status_path = SUITE / "suite_status.json"
    t_start = time.time()
    completed = 0

    for idx, (rel, extra_args) in enumerate(jobs, 1):
        out_dir = RUNS / rel
        if (out_dir / "COMPLETE.json").exists():
            completed += 1
            print(f"[{idx}/{len(jobs)}] SKIP (already complete): {rel}", flush=True)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(status_path, {
            "state": "running",
            "phase": args.phase,
            "current_job": rel,
            "index": idx,
            "total": len(jobs),
            "completed": completed,
            "elapsed_min": round((time.time() - t_start) / 60, 2),
        })
        print(f"\n[{idx}/{len(jobs)}] START: {rel}", flush=True)
        cmd = [
            sys.executable, "-u", str(RUNNER),
            "--out-dir", str(out_dir),
            "--num-workers", str(args.num_workers),
            *extra_args,
        ]
        with (out_dir / "stdout.log").open("w", encoding="utf-8") as fout, \
             (out_dir / "stderr.log").open("w", encoding="utf-8") as ferr:
            proc = subprocess.run(cmd, env=env, stdout=fout, stderr=ferr)
        if proc.returncode != 0:
            err_tail = (out_dir / "stderr.log").read_text(errors="ignore")[-1500:]
            atomic_json(status_path, {
                "state": "failed",
                "failed_job": rel,
                "returncode": proc.returncode,
                "stderr_tail": err_tail,
            })
            raise RuntimeError(f"Job failed ({proc.returncode}): {rel}\n{err_tail}")
        c = json.loads((out_dir / "COMPLETE.json").read_text())
        completed += 1
        print(
            f"[{idx}/{len(jobs)}] DONE: {rel} | bin={c['binary_acc']*100:.2f}% "
            f"| sub={c['subtype_acc']*100:.2f}% | orig_sub={c['ds2_orig_subtype_acc']*100:.2f}% "
            f"| {c['wall_time_s']/60:.1f} min",
            flush=True,
        )

    atomic_json(status_path, {
        "state": "complete",
        "phase": args.phase,
        "completed": completed,
        "total": len(jobs),
        "elapsed_min": round((time.time() - t_start) / 60, 2),
    })
    print(f"\nALL {completed}/{len(jobs)} JOBS COMPLETE in {(time.time()-t_start)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
