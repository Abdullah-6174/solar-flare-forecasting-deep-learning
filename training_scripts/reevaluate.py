"""Re-run only the evaluation against the already-trained member checkpoints,
using the corrected threshold-aware evaluation. No retraining."""
import torch
from main_train import (build_loaders, evaluate_ensemble, CKPT_DIR)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    train_loader, val_loader, test_loader = build_loaders(device)
    member_paths = [CKPT_DIR / f"member_{k}_best.pt" for k in range(5)]
    evaluate_ensemble(member_paths, val_loader, test_loader, device)

if __name__ == "__main__":
    main()
    