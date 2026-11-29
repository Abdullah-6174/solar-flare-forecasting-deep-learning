"""Grad-CAM interpretability for the dual-branch flare forecaster (Gap 3, O4).

For a sample of correctly predicted flaring test sequences, this computes
Grad-CAM attribution maps on the spatial branch (the ResNet over the most
recent magnetogram) separately for the 24 h and 48 h heads, then measures how
closely the high-attribution regions coincide with the polarity inversion line
mask. This quantifies, per horizon, whether the model attends to the
physically flare-relevant inversion line, and produces example overlay figures.

Run after training, against the trained ensemble members. No retraining.
"""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from main_train import (DualBranchFlareNet, build_loaders, CKPT_DIR,
                        best_threshold, collect_logits)
from config import PROCESSED

OUT_DIR = PROCESSED / "gradcam"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_EXAMPLES = 12          # example overlay figures to save per horizon
COMMON = 224


class GradCAM:
    """Grad-CAM on the spatial branch's last convolutional stage (layer4)."""
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        target = model.spatial.layer4
        target.register_forward_hook(self._save_activation)
        target.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def map_for(self, imgs, masks, params, horizon):
        """Return a (224,224) Grad-CAM map for one sample and one horizon."""
        self.model.zero_grad()
        logit24, logit48 = self.model(imgs, masks, params)
        target = logit24 if horizon == 24 else logit48
        target.sum().backward()
        # weight each channel by the mean gradient, combine, ReLU, upsample
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # (B,C,1,1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(COMMON, COMMON), mode="bilinear",
                            align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


def pil_proximity(cam, mask, top_frac=0.1):
    """Fraction of the highest-attribution pixels that fall on or near the PIL.
    A high value means the model's attention concentrates on the inversion
    line. Compared against the PIL's own coverage as a chance baseline."""
    mask_bin = mask > 0
    if mask_bin.sum() == 0:
        return np.nan, np.nan
    # dilate the PIL slightly so "near the line" counts, using a simple box
    from scipy import ndimage
    near = ndimage.binary_dilation(mask_bin, iterations=4)
    thr = np.quantile(cam, 1 - top_frac)
    hot = cam >= thr
    if hot.sum() == 0:
        return np.nan, float(near.mean())
    hit = (hot & near).sum() / hot.sum()      # attention-on-PIL fraction
    chance = float(near.mean())               # PIL coverage = chance baseline
    return float(hit), chance


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    train_loader, val_loader, test_loader = build_loaders(device)

    # use the first trained ensemble member for interpretability
    member_path = CKPT_DIR / "member_0_best.pt"
    if not member_path.exists():
        member_path = CKPT_DIR / "ablation_none" / "member_0_best.pt"
    model = DualBranchFlareNet().to(device)
    model.load_state_dict(torch.load(member_path, map_location=device))
    model.eval()
    cam_engine = GradCAM(model)

    for horizon in (24, 48):
        hits, chances = [], []
        saved = 0
        for imgs, masks, params, labels in test_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            params = params.to(device)
            for b in range(imgs.size(0)):
                y = labels[b, 0 if horizon == 24 else 1].item()
                if y < 0.5:                       # flaring examples only
                    continue
                im = imgs[b:b + 1]
                mk = masks[b:b + 1]
                pr = params[b:b + 1]
                cam = cam_engine.map_for(im, mk, pr, horizon)
                mask_last = mk[0, -1, 0].cpu().numpy()
                hit, chance = pil_proximity(cam, mask_last)
                if not np.isnan(hit):
                    hits.append(hit)
                    chances.append(chance)
                if saved < N_EXAMPLES:
                    _save_overlay(imgs[b, -1, 0].cpu().numpy(), mask_last, cam,
                                  horizon, saved)
                    saved += 1
        hits = np.array(hits)
        chances = np.array(chances)
        print(f"\nHorizon {horizon}h  (n={len(hits)} flaring test sequences):")
        print(f"  mean attention-on-PIL fraction : {hits.mean():.3f}")
        print(f"  mean chance baseline (PIL area) : {chances.mean():.3f}")
        print(f"  lift over chance               : "
              f"{hits.mean() - chances.mean():+.3f}")
        np.savez(OUT_DIR / f"gradcam_proximity_{horizon}h.npz",
                 hits=hits, chances=chances)
    print(f"\nsaved proximity data and {N_EXAMPLES} example overlays per horizon "
          f"to {OUT_DIR}")


def _save_overlay(image, mask, cam, horizon, idx):
    fig, ax = plt.subplots(1, 3, figsize=(11, 4))
    ax[0].imshow(image, cmap="gray"); ax[0].set_title("magnetogram")
    ax[1].imshow(image, cmap="gray")
    ax[1].imshow(cam, cmap="jet", alpha=0.5); ax[1].set_title("Grad-CAM")
    ax[2].imshow(image, cmap="gray")
    ax[2].contour(mask, colors="cyan", linewidths=0.8)
    ax[2].imshow(cam, cmap="jet", alpha=0.4)
    ax[2].set_title("attention vs PIL")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{horizon}h horizon, example {idx}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"overlay_{horizon}h_{idx}.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()