"""Ablation study runner for the dual-branch spatiotemporal flare forecaster.

This is the full, cluster-ready pipeline. It contains the upgraded model, the
Score-Oriented Loss, a five-member deep ensemble, temperature-scaling
calibration, checkpoint-and-resume for the cluster wall-clock limit, and the
evaluation suite (TSS, HSS, BSS, ECE, reliability data, and bootstrap
confidence intervals for the small Cycle 23 test set).

WORKFLOW
--------
Right now the script runs in CONFIRM_ONLY mode. In this mode it does NOT train.
It builds the data splits, the model, and the loss, then loads one real batch
from each cycle through the finalised data loader and runs a single forward and
backward pass to prove that the loader and the architecture are wired together
correctly end to end. It then prints a confirmation and stops.

Once GPU access is granted, set CONFIRM_ONLY = False and run the script on the
cluster. Nothing else needs to change: the device is detected automatically and
training, calibration, and evaluation run in full.

The data loader (FlareSequenceDataset, region_split, compute_param_stats) is
imported unchanged from dataset.py, so this script confirms the finalised
loader as well as the architecture.
"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.isotonic import IsotonicRegression

from config import PROCESSED
from dataset import (FlareSequenceDataset, region_split, compute_param_stats)

# ===========================================================================
# CONTROL FLAGS
# ===========================================================================
CONFIRM_ONLY = False          # ablation runs always train (never confirm-only)

# Ablation variants to run in sequence, each as a SINGLE model for a fair
# like-for-like comparison. "none" is the single-model full architecture.
ABLATION_VARIANTS = ["none", "spatial", "temporal", "mask", "params"]

# The component to disable for the CURRENT run. Set automatically by the loop
# in main(); do not edit by hand.
ABLATION = "none"

# ===========================================================================
# HYPERPARAMETERS (GPU-scale; tune on the cluster)
# ===========================================================================
DIM = 256                    # shared feature dimension
VIT_DEPTH = 4                # transformer encoder layers in the temporal branch
VIT_HEADS = 8                # attention heads
FUSION_HEADS = 8             # cross-attention heads in fusion
N_FRAMES = 16

BATCH = 32                   # training batch size on GPU
CONFIRM_BATCH = 2            # tiny batch for the CPU confirmation pass
MAX_EPOCHS = 40
PATIENCE = 6
LR = 5e-4
WEIGHT_DECAY = 1e-4
N_ENSEMBLE = 1               # ablations use a SINGLE model each
SOL_ALPHA = 0.5              # blend between soft TSS and soft HSS in the loss

# Base checkpoint dir; each ablation writes to its own subfolder set in main().
CKPT_BASE = PROCESSED / "checkpoints"
CKPT_DIR = CKPT_BASE / "ablation_none"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# MODEL
# ===========================================================================
class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.short(x))


class SpatialBranch(nn.Module):
    """A ResNet-18-style network over the most recent magnetogram frame and its
    polarity inversion line mask (stacked as two channels), producing a spatial
    feature vector."""
    def __init__(self, out_dim=DIM):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1))
        self.layer1 = nn.Sequential(ResidualBlock(64, 64),
                                    ResidualBlock(64, 64))
        self.layer2 = nn.Sequential(ResidualBlock(64, 128, stride=2),
                                    ResidualBlock(128, 128))
        self.layer3 = nn.Sequential(ResidualBlock(128, 256, stride=2),
                                    ResidualBlock(256, 256))
        self.layer4 = nn.Sequential(ResidualBlock(256, 512, stride=2),
                                    ResidualBlock(512, 512))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(512, out_dim)

    def forward(self, img, mask):
        x = torch.cat([img, mask], dim=1)          # (B, 2, 224, 224)
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.pool(x).flatten(1)                # (B, 512)
        return self.proj(x)                        # (B, DIM)


class FrameEncoder(nn.Module):
    """Shared per-frame CNN that maps one frame (image + mask, two channels) to
    a single token embedding for the temporal transformer."""
    def __init__(self, dim=DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 32, 7, 4, 3, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1))
        self.proj = nn.Linear(128, dim)

    def forward(self, x):                          # (N, 2, 224, 224)
        return self.proj(self.net(x).flatten(1))   # (N, dim)


class TemporalBranch(nn.Module):
    """A Vision-Transformer-style encoder over the sequence of per-frame
    embeddings, capturing temporal evolution. A learned CLS token summarises
    the sequence."""
    def __init__(self, dim=DIM, depth=VIT_DEPTH, heads=VIT_HEADS,
                 n_frames=N_FRAMES):
        super().__init__()
        self.encoder = FrameEncoder(dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_frames + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            dropout=0.1, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, depth)

    def forward(self, imgs, masks):                # (B, T, 1, 224, 224) each
        B, T = imgs.shape[:2]
        x = torch.cat([imgs, masks], dim=2)        # (B, T, 2, 224, 224)
        x = x.view(B * T, 2, 224, 224)
        tok = self.encoder(x).view(B, T, -1)       # (B, T, dim)
        cls = self.cls.expand(B, -1, -1)           # (B, 1, dim)
        x = torch.cat([cls, tok], dim=1) + self.pos
        x = self.transformer(x)                    # (B, T+1, dim)
        return x[:, 0]                             # (B, dim) CLS summary


class DualBranchFlareNet(nn.Module):
    """Spatial branch, temporal branch, and physics-guided scalar inputs, fused
    by cross-attention, with separate 24 and 48 hour heads."""
    def __init__(self, dim=DIM, n_params=4, ablation="none"):
        super().__init__()
        self.ablation = ablation
        self.spatial = SpatialBranch(out_dim=dim)
        self.temporal = TemporalBranch(dim=dim)
        self.param_proj = nn.Sequential(
            nn.Linear(n_params, 64), nn.ReLU(inplace=True),
            nn.Linear(64, dim))
        self.cross = nn.MultiheadAttention(dim, num_heads=FUSION_HEADS,
                                           dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                 nn.Linear(dim * 2, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.head24 = nn.Sequential(nn.Linear(dim, dim // 2),
                                    nn.ReLU(inplace=True),
                                    nn.Dropout(0.2),
                                    nn.Linear(dim // 2, 1))
        self.head48 = nn.Sequential(nn.Linear(dim, dim // 2),
                                    nn.ReLU(inplace=True),
                                    nn.Dropout(0.2),
                                    nn.Linear(dim // 2, 1))

    def forward(self, imgs, masks, params):
        # imgs, masks: (B, T, 1, 224, 224) ; params: (B, T, 4)
        # Ablation: zero the named input/branch so it contributes no signal,
        # while the architecture and tensor shapes stay identical.
        if self.ablation == "mask":
            masks = torch.zeros_like(masks)
        if self.ablation == "params":
            params = torch.zeros_like(params)

        s = self.spatial(imgs[:, -1], masks[:, -1])    # (B, dim)
        t = self.temporal(imgs, masks)                 # (B, dim)
        p = self.param_proj(params[:, -1])             # (B, dim)

        if self.ablation == "spatial":
            s = torch.zeros_like(s)
        if self.ablation == "temporal":
            t = torch.zeros_like(t)

        q = s.unsqueeze(1)                             # (B, 1, dim)
        ctx = torch.stack([t, p], dim=1)               # (B, 2, dim)
        fused, _ = self.cross(q, ctx, ctx)             # (B, 1, dim)
        z = self.norm1(fused.squeeze(1) + s)           # residual + norm
        z = self.norm2(z + self.ffn(z))                # FFN + residual + norm

        logit24 = self.head24(z).squeeze(1)            # (B,)
        logit48 = self.head48(z).squeeze(1)            # (B,)
        return logit24, logit48


# ===========================================================================
# SCORE-ORIENTED LOSS
# ===========================================================================
def _soft_confusion(probs, targets, eps=1e-7):
    """Soft confusion-matrix entries. Following the score-oriented loss idea
    (Marchetti et al., 2022), the classification threshold is treated as a
    random variable; with a uniform threshold density the soft prediction for a
    sample equals its predicted probability, so the expected confusion-matrix
    entries are the sums below. This keeps the skill score differentiable."""
    tp = (probs * targets).sum()
    fn = ((1.0 - probs) * targets).sum()
    fp = (probs * (1.0 - targets)).sum()
    tn = ((1.0 - probs) * (1.0 - targets)).sum()
    return tp, fn, fp, tn


def soft_tss(probs, targets, eps=1e-7):
    tp, fn, fp, tn = _soft_confusion(probs, targets, eps)
    sensitivity = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)
    return sensitivity + specificity - 1.0


def soft_hss(probs, targets, eps=1e-7):
    tp, fn, fp, tn = _soft_confusion(probs, targets, eps)
    num = 2.0 * (tp * tn - fp * fn)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn) + eps
    return num / den


class ScoreOrientedLoss(nn.Module):
    """Differentiable surrogate that maximises a blend of the true skill
    statistic and the Heidke skill score, applied to both forecast horizons.
    Minimising this loss drives the model toward high forecast skill under
    class imbalance, rather than toward raw accuracy."""
    def __init__(self, alpha=SOL_ALPHA):
        super().__init__()
        self.alpha = alpha

    def _one(self, logits, targets):
        probs = torch.sigmoid(logits)
        tss = soft_tss(probs, targets)
        hss = soft_hss(probs, targets)
        score = self.alpha * tss + (1.0 - self.alpha) * hss
        return 1.0 - score

    def forward(self, logit24, logit48, labels):
        return self._one(logit24, labels[:, 0]) + self._one(logit48, labels[:, 1])


# ===========================================================================
# METRICS (hard, for evaluation and reporting)
# ===========================================================================
def _counts(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def tss_score(y, p, thr=0.5):
    tp, tn, fp, fn = _counts(y, p, thr)
    return tp / max(tp + fn, 1) - fp / max(fp + tn, 1)


def hss_score(y, p, thr=0.5):
    tp, tn, fp, fn = _counts(y, p, thr)
    num = 2.0 * (tp * tn - fp * fn)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    return num / den if den > 0 else 0.0

def base_rate_correct(p, train_rate, target_rate, eps=1e-6):
    """Adjust probabilities for the shift between the training prior and the
    target (operational) prior. Standard prior-correction: reweight the odds
    by the ratio of target to training base rates. Uses only known base rates,
    not test labels."""
    p = np.clip(p, eps, 1 - eps)
    odds = p / (1 - p)
    factor = (target_rate / (1 - target_rate)) / (train_rate / (1 - train_rate))
    corr_odds = odds * factor
    return corr_odds / (1 + corr_odds)


def bss_score(y, p):
    """Brier skill score relative to the climatological base-rate forecast."""
    bs = np.mean((p - y) ** 2)
    base = np.mean(y)
    bs_ref = base * (1.0 - base)
    return 1.0 - bs / bs_ref if bs_ref > 0 else 0.0


def ece_score(y, p, n_bins=10):
    """Expected calibration error over equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if m.sum() > 0:
            conf = p[m].mean()
            acc = y[m].mean()
            e += (m.sum() / len(p)) * abs(acc - conf)
    return e


def reliability_data(y, p, n_bins=10):
    """Return (bin_centre, observed_frequency, count) for a reliability diagram."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centres, freqs, counts = [], [], []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        centres.append(0.5 * (edges[i] + edges[i + 1]))
        counts.append(int(m.sum()))
        freqs.append(float(y[m].mean()) if m.sum() > 0 else np.nan)
    return np.array(centres), np.array(freqs), np.array(counts)


def bootstrap_ci(y, p, metric, n=2000, thr=0.5, seed=42):
    """Percentile bootstrap 95% confidence interval for a hard metric, for the
    small Cycle 23 test set."""
    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        vals.append(metric(y[s], p[s], thr) if metric in (tss_score, hss_score)
                    else metric(y[s], p[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ===========================================================================
# TRAINING (per model, with checkpoint and resume)
# ===========================================================================
def run_epoch(model, loader, criterion, opt, device, scaler, train=True):
    model.train() if train else model.eval()
    total = 0.0
    ys = [[], []]
    ps = [[], []]
    use_amp = scaler is not None and device.type == "cuda"
    for imgs, masks, params, labels in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        params, labels = params.to(device), labels.to(device)
        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=use_amp):
                logit24, logit48 = model(imgs, masks, params)
                loss = criterion(logit24, logit48, labels)
            if train:
                opt.zero_grad()
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
        total += loss.item() * imgs.size(0)
        for h, logit in enumerate((logit24, logit48)):
            ys[h] += labels[:, h].detach().cpu().tolist()
            ps[h] += torch.sigmoid(logit).detach().cpu().tolist()
    n = len(loader.dataset)
    t24 = tss_score(np.array(ys[0]), np.array(ps[0]))
    t48 = tss_score(np.array(ys[1]), np.array(ps[1]))
    return total / n, t24, t48


def train_one_model(member, seed, train_loader, val_loader, device):
    """Train a single ensemble member with checkpoint-and-resume. Returns the
    path to the member's best weights."""
    best_path = CKPT_DIR / f"member_{member}_best.pt"
    ckpt_path = CKPT_DIR / f"member_{member}_ckpt.pt"
    done_marker = CKPT_DIR / f"member_{member}.done"
    if done_marker.exists():
        print(f"[member {member}] already complete, skipping")
        return best_path

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DualBranchFlareNet(ablation=ABLATION).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    criterion = ScoreOrientedLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    start_epoch, best_val, bad = 0, -1e9, 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"] + 1
        best_val, bad = ck["best_val"], ck["bad"]
        print(f"[member {member}] resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, MAX_EPOCHS):
        t0 = time.time()
        tr_loss, tr24, tr48 = run_epoch(model, train_loader, criterion,
                                        opt, device, scaler, train=True)
        vl_loss, vl24, vl48 = run_epoch(model, val_loader, criterion,
                                        opt, device, scaler, train=False)
        skill = 0.5 * (vl24 + vl48)
        print(f"[member {member}] epoch {epoch:2d} | train loss {tr_loss:.3f} "
              f"TSS {tr24:.3f}/{tr48:.3f} | val loss {vl_loss:.3f} "
              f"TSS {vl24:.3f}/{vl48:.3f} | {time.time() - t0:.0f}s")

        if skill > best_val:
            best_val, bad = skill, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch, "best_val": best_val, "bad": bad},
                   ckpt_path)
        if bad >= PATIENCE:
            print(f"[member {member}] early stop at epoch {epoch}")
            break

    done_marker.touch()
    return best_path


# ===========================================================================
# CALIBRATION AND EVALUATION
# ===========================================================================
def collect_logits(model, loader, device):
    model.eval()
    L = [[], []]
    Y = [[], []]
    with torch.no_grad():
        for imgs, masks, params, labels in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            params = params.to(device)
            logit24, logit48 = model(imgs, masks, params)
            for h, logit in enumerate((logit24, logit48)):
                L[h] += logit.cpu().tolist()
                Y[h] += labels[:, h].tolist()
    return [np.array(L[0]), np.array(L[1])], [np.array(Y[0]), np.array(Y[1])]


def fit_temperature(logits, labels):
    """Fit a single temperature by minimising validation NLL (Guo et al., 2017)."""
    lg = torch.tensor(logits, dtype=torch.float32).detach()
    lb = torch.tensor(labels, dtype=torch.float32).detach()
    T = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=60)
    bce = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = bce(lg / T.clamp(min=1e-3), lb)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp(min=1e-3).item())


def best_threshold(y, p):
    """Choose the probability threshold that maximises TSS on validation."""
    best_t, best_tss = 0.5, -1.0
    for thr in np.linspace(0.01, 0.99, 99):
        s = tss_score(y, p, thr)
        if s > best_tss:
            best_tss, best_t = s, thr
    return best_t


def evaluate_ensemble(member_paths, val_loader, test_loader, device):
    """Ensemble the members, calibrate probabilities with isotonic regression
    fitted on validation, select the operating threshold on validation, then
    report the metric suite on the unseen Cycle 23 test set."""
    horizons = ("24h", "48h")
    val_probs = [[], []]
    test_probs = [[], []]
    val_labels = [None, None]
    test_labels = [None, None]

    for path in member_paths:
        model = DualBranchFlareNet(ablation=ABLATION).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        val_L, val_Y = collect_logits(model, val_loader, device)
        test_L, test_Y = collect_logits(model, test_loader, device)
        for h in range(2):
            vp = 1.0 / (1.0 + np.exp(-val_L[h]))
            tp = 1.0 / (1.0 + np.exp(-test_L[h]))
            val_probs[h].append(vp)
            test_probs[h].append(tp)
            val_labels[h] = val_Y[h]
            test_labels[h] = test_Y[h]

    print("\n================ TEST RESULTS (Cycle 23, unseen) ================")
    results = {}
    for h in range(2):
        ens_val = np.mean(np.stack(val_probs[h], axis=0), axis=0)
        ens_test = np.mean(np.stack(test_probs[h], axis=0), axis=0)
        yv, yt = val_labels[h], test_labels[h]

        # isotonic calibration fitted on validation, applied to test
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(ens_val, yv)
        cal_val = iso.predict(ens_val)
        cal_test = iso.predict(ens_test)

        # honest base-rate correction: from the rebalanced training prior to
        # the natural validation prior (no test-set quantities used)
        train_rate = 2436.0 / 10854.0          # flaring fraction in training
        val_rate = float(np.mean(yv))          # natural validation base rate
        cal_val = base_rate_correct(cal_val, train_rate, val_rate)
        cal_test = base_rate_correct(cal_test, train_rate, val_rate)

        thr = best_threshold(yv, cal_val)      # threshold on corrected val
        t = tss_score(yt, cal_test, thr)
        hh = hss_score(yt, cal_test, thr)
        b = bss_score(yt, cal_test)
        e = ece_score(yt, cal_test)
        t_ci = bootstrap_ci(yt, cal_test, tss_score, thr=thr)

        print(f"\nHorizon {horizons[h]}  (threshold {thr:.2f} on validation):")
        print(f"  TSS  {t:.3f}   95% CI [{t_ci[0]:.3f}, {t_ci[1]:.3f}]")
        print(f"  HSS  {hh:.3f}")
        print(f"  BSS  {b:.3f}")
        print(f"  ECE  {e:.3f}")
        print(f"  mean calibrated test prob {cal_test.mean():.3f} "
              f"(true base rate {yt.mean():.3f})")
        centres, freqs, counts = reliability_data(yt, cal_test)
        results[horizons[h]] = {"tss": t, "tss_ci": t_ci, "hss": hh, "bss": b,
                                "ece": e, "threshold": thr,
                                "reliability": (centres, freqs, counts),
                                "probs": cal_test, "labels": yt}
    np.savez(CKPT_DIR / "test_results.npz",
             **{f"{k}_{m}": np.array(results[k][m], dtype=object)
                for k in results for m in ("probs", "labels")})
    print("\nsaved test predictions to checkpoints/test_results.npz")
    return results

# ===========================================================================
# MAIN
# ===========================================================================
def build_loaders(device):
    bouch = pd.read_csv(PROCESSED / "boucheron_manifest_final.csv")
    smarp = pd.read_csv(PROCESSED / "smarp_manifest_final.csv")
    train_m, val_m = region_split(bouch, "NOAA_AR", val_fraction=0.2)
    mean, std = compute_param_stats(train_m)
    np.savez(CKPT_DIR / "param_stats.npz", mean=mean, std=std)

    bs = CONFIRM_BATCH if CONFIRM_ONLY else BATCH
    train_ds = FlareSequenceDataset(train_m, "cycle24", mean, std)
    val_ds = FlareSequenceDataset(val_m, "cycle24", mean, std)
    test_ds = FlareSequenceDataset(smarp, "cycle23", mean, std)
    workers = 0 if CONFIRM_ONLY else 8
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=workers, pin_memory=True,
                              persistent_workers=(workers > 0),
                              prefetch_factor=(4 if workers > 0 else None))
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=workers, pin_memory=True,
                            persistent_workers=(workers > 0),
                            prefetch_factor=(4 if workers > 0 else None))
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False,
                             num_workers=workers, pin_memory=True,
                             persistent_workers=(workers > 0),
                             prefetch_factor=(4 if workers > 0 else None))
    print(f"train {len(train_ds):,} (flaring {int(train_m['is_flaring'].sum())}) | "
          f"val {len(val_ds):,} (flaring {int(val_m['is_flaring'].sum())}) | "
          f"test {len(test_ds):,} (flaring {int(smarp['is_flaring'].sum())})")
    return train_loader, val_loader, test_loader


def confirm(train_loader, test_loader, device):
    """Verify the finalised data loader and the architecture end to end: one
    real batch from each cycle, one forward and backward pass, no training."""
    print("\n================ CONFIRMATION MODE (no training) ================")
    model = DualBranchFlareNet(ablation=ABLATION).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params:,}")
    criterion = ScoreOrientedLoss()

    # Cycle 24 training batch: forward + backward
    imgs, masks, params, labels = next(iter(train_loader))
    imgs, masks = imgs.to(device), masks.to(device)
    params, labels = params.to(device), labels.to(device)
    print(f"\nCycle 24 batch shapes:")
    print(f"  images {tuple(imgs.shape)}  masks {tuple(masks.shape)}  "
          f"params {tuple(params.shape)}  labels {tuple(labels.shape)}")
    logit24, logit48 = model(imgs, masks, params)
    loss = criterion(logit24, logit48, labels)
    loss.backward()
    grad_ok = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    print(f"  logits {tuple(logit24.shape)} / {tuple(logit48.shape)}")
    print(f"  Score-Oriented Loss value: {loss.item():.4f}")
    print(f"  backward pass gradients present: {grad_ok}")

    # Cycle 23 test batch: forward only, confirm the loader path
    model.eval()
    with torch.no_grad():
        ti, tm, tp, tl = next(iter(test_loader))
        l24, l48 = model(ti.to(device), tm.to(device), tp.to(device))
    print(f"\nCycle 23 batch shapes:")
    print(f"  images {tuple(ti.shape)}  masks {tuple(tm.shape)}  "
          f"params {tuple(tp.shape)}  labels {tuple(tl.shape)}")
    print(f"  forward logits {tuple(l24.shape)} / {tuple(l48.shape)}")

    print("\n================================================================")
    print("ARCHITECTURE AND DATA LOADER CONFIRMED.")
    print("The finalised data loader delivers correct tensors for both cycles,")
    print("the upgraded dual-branch model runs a forward pass, and the")
    print("Score-Oriented Loss produces gradients through a backward pass.")
    print("Training has NOT started. On the GPU cluster, set CONFIRM_ONLY =")
    print("False and rerun to train the full five-member ensemble, calibrate,")
    print("and evaluate on the Cycle 23 test set.")
    print("================================================================")


def run_variant(variant, device):
    """Train one single-model ablation variant and evaluate it with the same
    corrected pipeline as the headline run, into its own folder."""
    global ABLATION, CKPT_DIR
    ABLATION = variant
    CKPT_DIR = CKPT_BASE / f"ablation_{variant}"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "#" * 64)
    print(f"# ABLATION VARIANT: {variant}   (single model, N_ENSEMBLE={N_ENSEMBLE})")
    print("#" * 64)

    train_loader, val_loader, test_loader = build_loaders(device)
    seeds = [42, 123, 2024, 7, 99][:N_ENSEMBLE]
    member_paths = []
    for member, seed in enumerate(seeds):
        path = train_one_model(member, seed, train_loader, val_loader, device)
        member_paths.append(path)
    evaluate_ensemble(member_paths, val_loader, test_loader, device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("ablation variants to run:", ABLATION_VARIANTS)
    for variant in ABLATION_VARIANTS:
        run_variant(variant, device)
    print("\n================ ALL ABLATIONS COMPLETE ================")


if __name__ == "__main__":
    main()