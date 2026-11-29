"""Diagnostic: run the SAME Grad-CAM method on CLEAN Cycle 24 validation data.
If attention localizes on active regions with a positive PIL lift here, the
method is correct and the poor Cycle 23 result was due to sparse data, not the
method. Also reports how much of each image is blank, quantifying sparsity."""
import numpy as np
import torch
from main_train import DualBranchFlareNet, build_loaders, CKPT_DIR
from grad_cam import GradCAM, pil_proximity

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
train_loader, val_loader, test_loader = build_loaders(device)

model = DualBranchFlareNet().to(device)
mp = CKPT_DIR / "member_0_best.pt"
if not mp.exists():
    mp = CKPT_DIR / "ablation_none" / "member_0_best.pt"
model.load_state_dict(torch.load(mp, map_location=device))
model.eval()
cam_engine = GradCAM(model)


def blank_fraction(img):
    """Fraction of near-constant (blank/padding) pixels in a frame."""
    flat = img.flatten()
    # blank = pixels within a tiny range of the modal value
    hist, edges = np.histogram(flat, bins=50)
    mode_val = 0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1])
    return float((np.abs(flat - mode_val) < 0.02).mean())


for name, loader in (("CYCLE 24 VAL (clean)", val_loader),
                     ("CYCLE 23 TEST (sparse)", test_loader)):
    for horizon in (24, 48):
        hits, chances, blanks = [], [], []
        seen = 0
        for imgs, masks, params, labels in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            params = params.to(device)
            for b in range(imgs.size(0)):
                y = labels[b, 0 if horizon == 24 else 1].item()
                if y < 0.5:
                    continue
                cam = cam_engine.map_for(imgs[b:b+1], masks[b:b+1],
                                         params[b:b+1], horizon)
                mask_last = masks[b, -1, 0].cpu().numpy()
                img_last = imgs[b, -1, 0].cpu().numpy()
                hit, chance = pil_proximity(cam, mask_last)
                if not np.isnan(hit):
                    hits.append(hit); chances.append(chance)
                blanks.append(blank_fraction(img_last))
                seen += 1
                if seen >= 60:      # sample cap for speed
                    break
            if seen >= 60:
                break
        hits = np.array(hits); chances = np.array(chances)
        blanks = np.array(blanks)
        lift = (hits.mean() - chances.mean()) if len(hits) else float("nan")
        print(f"\n{name} | {horizon}h  (n={len(hits)}):")
        print(f"  attention-on-PIL {hits.mean():.3f} | chance {chances.mean():.3f}"
              f" | lift {lift:+.3f}")
        print(f"  mean blank-pixel fraction of frames: {blanks.mean():.2f}")