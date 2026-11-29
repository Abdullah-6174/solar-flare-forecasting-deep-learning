"""Save the calibrated validation predictions and labels, so a validation
reliability diagram can be produced locally alongside the test one. Uses the
already-trained ensemble members. No retraining."""
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from main_train import (DualBranchFlareNet, build_loaders, collect_logits,
                        base_rate_correct, CKPT_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
train_loader, val_loader, test_loader = build_loaders(device)

from config import PROCESSED
member_paths = [PROCESSED / "checkpoints" / f"member_{k}_best.pt" for k in range(5)]

val_probs = [[], []]
val_labels = [None, None]
for path in member_paths:
    model = DualBranchFlareNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    val_L, val_Y = collect_logits(model, val_loader, device)
    for h in range(2):
        vp = 1.0 / (1.0 + np.exp(-val_L[h]))
        val_probs[h].append(vp)
        val_labels[h] = val_Y[h]

out = {}
for h, name in enumerate(("24h", "48h")):
    ens_val = np.mean(np.stack(val_probs[h], axis=0), axis=0)
    yv = val_labels[h]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(ens_val, yv)
    cal_val = iso.predict(ens_val)
    train_rate = 2436.0 / 10854.0
    val_rate = float(np.mean(yv))
    cal_val = base_rate_correct(cal_val, train_rate, val_rate)
    out[f"{name}_probs"] = np.array(cal_val, dtype=object)
    out[f"{name}_labels"] = np.array(yv, dtype=object)
    print(f"{name}: {len(yv)} validation sequences, "
          f"mean calibrated prob {cal_val.mean():.3f}, "
          f"base rate {yv.mean():.3f}")

np.savez(CKPT_DIR / "val_results_final.npz", **out)
print("saved validation predictions to checkpoints/val_results_final.npz")