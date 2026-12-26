"""
Isolated GPU efficiency benchmark: parameters, MACs/FLOPs, peak VRAM, and FP32 inference latency
(batch=1 and batch=32, warmed up, synchronized) for proposed_v2, controls, and all baselines.
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

SUITE = Path(__file__).resolve().parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from models.architecture import MultiTaskOralClassifier

SPECS = [
    ("proposed_v2", "custom_efficientnet_v2", "v2", None, None),
    ("hub_v1_full", "custom_efficientnet_v2", "v1", ("bam", "triplet", "kan"), None),
    ("donor", "custom_efficientnet_v2", "v2", None, "donor"),
    ("identity", "custom_efficientnet_v2", "v2", None, "identity"),
    ("donor_head", "custom_efficientnet_v2", "v2", None, "donor_head"),
    ("efficientnet_b0", "efficientnet_b0", "v1", None, None),
    ("efficientnet_v2b2", "efficientnet_v2b2", "v1", None, None),
    ("efficientnet_v2b3", "efficientnet_v2b3", "v1", None, None),
    ("efficientnet_v2s", "efficientnet_v2s", "v1", None, None),
    ("inception_v3", "inception_v3", "v1", None, None),
    ("resnet50", "resnet50", "v1", None, None),
    ("densenet121", "densenet121", "v1", None, None),
    ("convnext_tiny", "convnext_tiny", "v1", None, None),
    ("swin_t", "swin_t", "v1", None, None),
]


def measure_latency(model, x, warmup=30, iters=100):
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return dt * 1000.0, peak_mb


def main():
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    rows = []

    for name, bb, hv, abl, var in SPECS:
        torch.cuda.empty_cache()
        model = MultiTaskOralClassifier(
            backbone=bb, num_subtypes=7, dropout=0.5, pretrained=False,
            attention_branches=abl, hub_version=hv, variant=var,
        ).to(device).eval()

        params = sum(p.numel() for p in model.parameters())
        x1 = torch.randn(1, 3, 224, 224, device=device)
        x32 = torch.randn(32, 3, 224, 224, device=device)

        with torch.inference_mode():
            with FlopCounterMode(display=False) as fc:
                _ = model(x1)
            flops = int(fc.get_total_flops())
            macs = flops // 2

        lat1_ms, mem1_mb = measure_latency(model, x1, warmup=30, iters=100)
        lat32_ms, mem32_mb = measure_latency(model, x32, warmup=15, iters=50)
        throughput_fps = 32.0 / (lat32_ms / 1000.0)

        row = {
            "model": name,
            "params": params,
            "params_m": round(params / 1e6, 3),
            "macs": macs,
            "gmacs": round(macs / 1e9, 4),
            "gflops": round(flops / 1e9, 4),
            "latency_b1_ms": round(lat1_ms, 3),
            "latency_b32_ms": round(lat32_ms, 3),
            "throughput_b32_fps": round(throughput_fps, 1),
            "peak_vram_b1_mb": round(mem1_mb, 1),
            "peak_vram_b32_mb": round(mem32_mb, 1),
        }
        rows.append(row)
        print(
            f"{name:20s} | {row['params_m']:6.3f}M | {row['gmacs']:6.3f} GMACs "
            f"| b1={row['latency_b1_ms']:6.2f}ms | b32={row['latency_b32_ms']:6.2f}ms ({row['throughput_b32_fps']:6.1f} img/s)",
            flush=True,
        )
        del model, x1, x32
        torch.cuda.empty_cache()

    out = SUITE / "efficiency_benchmark.json"
    out.write_text(json.dumps({"gpu": gpu_name, "precision": "FP32", "results": rows}, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
