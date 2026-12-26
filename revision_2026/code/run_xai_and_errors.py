"""
Post-hoc Grad-CAM++ perturbation faithfulness (Insertion/Deletion AUC vs seeded Random control)
and full error analysis (confidence margins, confusion pairs, error panels, misclassified CSV)
for all 5 seeds of proposed_v2 on the leak-free Dataset 2 Augmented 60-20-20 test set.
"""
import collections
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter

SUITE = Path(__file__).resolve().parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from data.transforms import val_transform
from models.architecture import MultiTaskOralClassifier

CLASSES = ["CaS", "CoS", "Gum", "MC", "OC", "OLP", "OT"]
SEEDS = [42, 123, 2024, 3407, 7777]
FRACTIONS = np.linspace(0, 1, 21)


class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.handle = target_layer.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self.activation = output

    def __call__(self, x, target_idx):
        self.model.zero_grad(set_to_none=True)
        _, out_s = self.model(x)
        grad = torch.autograd.grad(out_s[0, target_idx], self.activation)[0]
        a = self.activation.detach()
        g = grad.detach()
        g2 = g * g
        g3 = g2 * g
        alpha = g2 / (2 * g2 + a.sum((2, 3), keepdim=True) * g3 + 1e-6)
        alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
        weights = (alpha * torch.relu(g)).sum((2, 3), keepdim=True)
        heat = torch.relu((weights * a).sum(1, keepdim=True))
        heat = heat - heat.amin((2, 3), keepdim=True)
        heat = heat / (heat.amax((2, 3), keepdim=True) + 1e-7)
        heat = torch.nn.functional.interpolate(heat, size=(224, 224), mode="bilinear", align_corners=False)
        return heat[0, 0].cpu().numpy()

    def release(self):
        self.handle.remove()


def show_cam_on_image(rgb, heat):
    colors = plt.get_cmap("jet")(heat)[..., :3]
    return np.clip((0.5 * rgb + 0.5 * colors) * 255, 0, 255).astype(np.uint8)


def perturbation_curves(model, x, baseline, heat, target, rng):
    cells = heat.reshape(14, 16, 14, 16).mean((1, 3)).ravel()
    orders = [np.argsort(-cells, kind="stable"), rng.permutation(196)]
    imgs = []
    for order in orders:
        for insertion in [True, False]:
            for frac in FRACTIONS:
                mask = np.zeros(196, dtype=np.float32)
                mask[order[: round(frac * 196)]] = 1.0
                mask = torch.from_numpy(mask.reshape(14, 14).repeat(16, 0).repeat(16, 1)).to(x.device)[None]
                if not insertion:
                    mask = 1.0 - mask
                imgs.append(baseline + (x - baseline) * mask)
    with torch.inference_mode():
        scores = []
        for i in range(0, len(imgs), 32):
            _, out_s = model(torch.stack(imgs[i : i + 32]))
            scores.append(torch.softmax(out_s, dim=1)[:, target].cpu())
        scores = torch.cat(scores).numpy()
    return scores.reshape(4, 21)


def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    xai_dir = SUITE / "xai"
    xai_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for seed in SEEDS:
        run_dir = SUITE / "runs" / "proposed_v2" / f"seed_{seed}"
        if not (run_dir / "COMPLETE.json").exists():
            print(f"Skipping XAI for seed {seed} (not complete)")
            continue
        dst = xai_dir / f"seed_{seed}"
        dst.mkdir(parents=True, exist_ok=True)
        if (dst / "COMPLETE.json").exists():
            summary.append(json.loads((dst / "COMPLETE.json").read_text()))
            continue

        model = MultiTaskOralClassifier(
            backbone="custom_efficientnet_v2", num_subtypes=7, dropout=0.5,
            pretrained=False, hub_version="v2",
        ).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True))
        model.eval()

        paths = json.loads((run_dir / "test_prediction_paths.json").read_text())
        saved = np.load(run_dir / "test_predictions.npz")
        ys = saved["targets_subtype"]
        ps = saved["preds_subtype"]
        probs_s = saved["probs_subtype"]
        n1 = len(saved["targets_binary"]) - len(ys)
        ds2_paths = paths[n1:]
        assert len(ds2_paths) == len(ys) == 823

        cam = GradCAMPlusPlus(model, model.backbone.stage5)
        rng = np.random.default_rng(seed)
        all_curves = np.zeros((len(ys), 4, 21), dtype=np.float32)
        misclassified = []
        panel_samples = []

        for idx, img_path in enumerate(ds2_paths):
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                im224 = im.resize((224, 224))
                x = val_transform(im).unsqueeze(0).to(device)
                base = val_transform(im224.filter(ImageFilter.GaussianBlur(radius=12))).to(device)
                rgb = np.asarray(im224, dtype=np.float32) / 255.0

            pred = int(ps[idx])
            true = int(ys[idx])
            prob_vec = probs_s[idx]
            sorted_p = np.sort(prob_vec)[::-1]
            margin = float(sorted_p[0] - sorted_p[1])

            heat = cam(x, pred)
            c = perturbation_curves(model, x[0], base, heat, pred, rng)
            all_curves[idx] = c

            if pred != true:
                misclassified.append({
                    "index": idx,
                    "path": img_path,
                    "true_class": CLASSES[true],
                    "pred_class": CLASSES[pred],
                    "pred_prob": round(float(prob_vec[pred]), 4),
                    "true_prob": round(float(prob_vec[true]), 4),
                    "margin": round(margin, 4),
                })
                if seed == 42 and len(panel_samples) < 24:
                    panel_samples.append((rgb, show_cam_on_image(rgb, heat), CLASSES[true], CLASSES[pred], float(prob_vec[pred])))

        cam.release()

        # AUCs via trapezoid rule
        ins_cam = float(np.trapezoid(all_curves[:, 0, :], FRACTIONS, axis=1).mean())
        del_cam = float(np.trapezoid(all_curves[:, 1, :], FRACTIONS, axis=1).mean())
        ins_rnd = float(np.trapezoid(all_curves[:, 2, :], FRACTIONS, axis=1).mean())
        del_rnd = float(np.trapezoid(all_curves[:, 3, :], FRACTIONS, axis=1).mean())

        # Save curves and misclassified table
        np.savez_compressed(dst / "faithfulness_curves.npz", curves=all_curves, fractions=FRACTIONS)
        with (dst / "misclassified_cases.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["index", "path", "true_class", "pred_class", "pred_prob", "true_prob", "margin"])
            w.writeheader()
            w.writerows(misclassified)

        pair_counts = collections.Counter((m["true_class"], m["pred_class"]) for m in misclassified)
        top_pairs = [{"true": t, "pred": p, "count": cnt} for (t, p), cnt in pair_counts.most_common(15)]
        (dst / "confusion_pairs.json").write_text(json.dumps(top_pairs, indent=2), encoding="utf-8")

        # Save error panels for seed 42
        if seed == 42 and panel_samples:
            fig, axes = plt.subplots(4, 6, figsize=(16, 11))
            for i, (rgb, overlay, t_cls, p_cls, p_val) in enumerate(panel_samples[:12]):
                r, c_idx = divmod(i, 3)
                axes[r, c_idx * 2].imshow(rgb)
                axes[r, c_idx * 2].set_title(f"True: {t_cls}", fontsize=9)
                axes[r, c_idx * 2].axis("off")
                axes[r, c_idx * 2 + 1].imshow(overlay)
                axes[r, c_idx * 2 + 1].set_title(f"Pred: {p_cls} ({p_val:.2f})", fontsize=9)
                axes[r, c_idx * 2 + 1].axis("off")
            plt.tight_layout()
            fig.savefig(dst / "error_panels_seed42.png", dpi=150)
            plt.close(fig)

        # Save faithfulness plot for seed 42
        if seed == 42:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            ax1.plot(FRACTIONS, all_curves[:, 0, :].mean(0), label=f"Grad-CAM++ (AUC={ins_cam:.3f})", lw=2)
            ax1.plot(FRACTIONS, all_curves[:, 2, :].mean(0), "--", label=f"Random (AUC={ins_rnd:.3f})", lw=2)
            ax1.set_title("Insertion Faithfulness (Higher = Better)")
            ax1.set_xlabel("Fraction Revealed")
            ax1.set_ylabel("Predicted Class Probability")
            ax1.legend()
            ax1.grid(alpha=0.3)

            ax2.plot(FRACTIONS, all_curves[:, 1, :].mean(0), label=f"Grad-CAM++ (AUC={del_cam:.3f})", lw=2)
            ax2.plot(FRACTIONS, all_curves[:, 3, :].mean(0), "--", label=f"Random (AUC={del_rnd:.3f})", lw=2)
            ax2.set_title("Deletion Faithfulness (Lower = Better)")
            ax2.set_xlabel("Fraction Occluded")
            ax2.set_ylabel("Predicted Class Probability")
            ax2.legend()
            ax2.grid(alpha=0.3)
            plt.tight_layout()
            fig.savefig(xai_dir / "faithfulness_curves_seed42.png", dpi=150)
            plt.close(fig)

        info = {
            "seed": seed,
            "n_test": len(ys),
            "n_errors": len(misclassified),
            "insertion_auc_cam": round(ins_cam, 4),
            "insertion_auc_random": round(ins_rnd, 4),
            "insertion_gain": round(ins_cam - ins_rnd, 4),
            "deletion_auc_cam": round(del_cam, 4),
            "deletion_auc_random": round(del_rnd, 4),
            "deletion_drop": round(del_rnd - del_cam, 4),
            "mean_error_confidence": round(float(np.mean([m["pred_prob"] for m in misclassified])), 4) if misclassified else 0.0,
            "mean_error_margin": round(float(np.mean([m["margin"] for m in misclassified])), 4) if misclassified else 0.0,
            "top_confusion_pairs": top_pairs[:5],
        }
        (dst / "COMPLETE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        summary.append(info)
        print(f"XAI seed {seed}: ins={ins_cam:.4f} (rnd={ins_rnd:.4f}), del={del_cam:.4f} (rnd={del_rnd:.4f}), errs={len(misclassified)}", flush=True)

    if summary:
        agg = {
            "n_seeds": len(summary),
            "insertion_auc_cam_mean": round(float(np.mean([s["insertion_auc_cam"] for s in summary])), 4),
            "insertion_auc_cam_sd": round(float(np.std([s["insertion_auc_cam"] for s in summary], ddof=1)), 4) if len(summary) > 1 else 0.0,
            "insertion_auc_random_mean": round(float(np.mean([s["insertion_auc_random"] for s in summary])), 4),
            "deletion_auc_cam_mean": round(float(np.mean([s["deletion_auc_cam"] for s in summary])), 4),
            "deletion_auc_cam_sd": round(float(np.std([s["deletion_auc_cam"] for s in summary], ddof=1)), 4) if len(summary) > 1 else 0.0,
            "deletion_auc_random_mean": round(float(np.mean([s["deletion_auc_random"] for s in summary])), 4),
            "per_seed": summary,
        }
        (xai_dir / "xai_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(f"Saved {xai_dir / 'xai_summary.json'}")


if __name__ == "__main__":
    main()
