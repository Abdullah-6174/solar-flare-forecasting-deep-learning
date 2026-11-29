"""Generate all dissertation figures and one combined results summary.

Verified against the actual result files. Run from the Results folder.
"""
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
SUMMARY = FIG / "all_results_summary.txt"
lines_out = []


def emit(s=""):
    print(s)
    lines_out.append(s)


def load_preds(fname):
    d = np.load(HERE / fname, allow_pickle=True)
    out = {}
    for h in ("24h", "48h"):
        out[h] = (np.array(d[f"{h}_probs"], dtype=float),
                  np.array(d[f"{h}_labels"], dtype=float))
    return out


def reliability_bins(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    c, f, n = [], [], []
    for i in range(n_bins):
        hi = p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        c.append(0.5 * (edges[i] + edges[i + 1]))
        n.append(int(m.sum()))
        f.append(float(y[m].mean()) if m.sum() else np.nan)
    return np.array(c), np.array(f), np.array(n)


def reliability_figures(preds, tag):
    for h in ("24h", "48h"):
        p, y = preds[h]
        c, f, n = reliability_bins(y, p)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        v = ~np.isnan(f)
        ax.plot(c[v], f[v], "o-", color="#1f77b4", label="model")
        ax.set_xlabel("mean predicted probability")
        ax.set_ylabel("observed flare frequency")
        ax.set_title(f"Reliability diagram ({tag}, {h})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(loc="upper left"); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / f"reliability_{tag}_{h}.png", dpi=150)
        plt.close(fig)
        print(f"  saved reliability_{tag}_{h}.png")


def parse_results_block(text):
    res = {}
    for h in ("24h", "48h"):
        m = re.search(
            rf"Horizon\s*{h}.*?TSS\s+([-\d.]+)\s+95% CI \[([-\d.]+),\s*([-\d.]+)\]"
            rf".*?HSS\s+([-\d.]+).*?BSS\s+([-\d.]+).*?ECE\s+([-\d.]+)",
            text, re.S)
        if m:
            res[h] = dict(tss=float(m.group(1)), ci_lo=float(m.group(2)),
                          ci_hi=float(m.group(3)), hss=float(m.group(4)),
                          bss=float(m.group(5)), ece=float(m.group(6)))
    return res


def parse_headline():
    text = (HERE / "reeval_final.txt").read_text(encoding="utf-8", errors="ignore")
    return parse_results_block(text)


def parse_ablations():
    text = (HERE / "ablations" / "ablations_log.txt").read_text(
        encoding="utf-8", errors="ignore")
    chunks = re.split(r"# ABLATION VARIANT:\s*(\w+)", text)
    variants = {}
    for i in range(1, len(chunks), 2):
        name = chunks[i]
        body = chunks[i + 1]
        variants[name] = parse_results_block(body)
    return variants


def parse_gradcam():
    d24 = np.load(HERE / "gradcam" / "gradcam_proximity_24h.npz", allow_pickle=True)
    d48 = np.load(HERE / "gradcam" / "gradcam_proximity_48h.npz", allow_pickle=True)
    out = {}
    for h, d in (("24h", d24), ("48h", d48)):
        hits = np.array(d["hits"], dtype=float)
        ch = np.array(d["chances"], dtype=float)
        out[h] = dict(n=len(hits), att=hits.mean(), chance=ch.mean(),
                      lift=hits.mean() - ch.mean())
    return out


def ablation_chart(variants):
    order = ["none", "spatial", "temporal", "mask", "params"]
    labels = ["Full", "No spatial", "No temporal", "No mask", "No params"]
    present = [v for v in order if v in variants]
    lab = [labels[order.index(v)] for v in present]
    t24 = [variants[v].get("24h", {}).get("tss", np.nan) for v in present]
    t48 = [variants[v].get("48h", {}).get("tss", np.nan) for v in present]
    x = np.arange(len(present)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, t24, w, label="24 h", color="#1f77b4")
    ax.bar(x + w / 2, t48, w, label="48 h", color="#ff7f0e")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel("True Skill Statistic (TSS)")
    ax.set_title("Ablation: TSS by component removed (single models)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "ablation_tss_chart.png", dpi=150)
    plt.close(fig)
    print("  saved ablation_tss_chart.png")


def main():
    print("Generating figures into:", FIG, "\n")
    print("Reliability diagrams:")
    reliability_figures(load_preds("test_results_final.npz"), "test")
    reliability_figures(load_preds("val_results_final.npz"), "val")

    headline = parse_headline()
    variants = parse_ablations()
    gradcam = parse_gradcam()

    print("\nAblation chart:")
    ablation_chart(variants)

    emit("=" * 78)
    emit("COMBINED RESULTS SUMMARY")
    emit("Solar flare forecasting, dual-branch spatiotemporal model")
    emit("=" * 78)

    emit("")
    emit("1. HEADLINE RESULTS  (five-member deep ensemble, Cycle 23 test)")
    emit("-" * 78)
    emit(f"{'Horizon':<10}{'TSS':>8}{'95% CI':>20}{'HSS':>8}{'BSS':>10}{'ECE':>8}")
    for h in ("24h", "48h"):
        r = headline.get(h, {})
        if r:
            ci = f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
            emit(f"{h:<10}{r['tss']:>8.3f}{ci:>20}{r['hss']:>8.3f}"
                 f"{r['bss']:>10.3f}{r['ece']:>8.3f}")

    emit("")
    emit("2. ABLATION RESULTS  (single models, Cycle 23 test)")
    emit("-" * 78)
    names = {"none": "Full (single)", "spatial": "No spatial",
             "temporal": "No temporal", "mask": "No PIL mask",
             "params": "No params"}
    emit(f"{'Variant':<16}{'24h TSS':>9}{'24h BSS':>9}{'24h ECE':>9}"
         f"{'48h TSS':>9}{'48h BSS':>9}{'48h ECE':>9}")
    for v in ["none", "spatial", "temporal", "mask", "params"]:
        if v not in variants:
            continue
        a = variants[v].get("24h", {})
        b = variants[v].get("48h", {})
        emit(f"{names[v]:<16}"
             f"{a.get('tss', float('nan')):>9.3f}"
             f"{a.get('bss', float('nan')):>9.3f}"
             f"{a.get('ece', float('nan')):>9.3f}"
             f"{b.get('tss', float('nan')):>9.3f}"
             f"{b.get('bss', float('nan')):>9.3f}"
             f"{b.get('ece', float('nan')):>9.3f}")

    emit("")
    emit("3. GRAD-CAM INTERPRETABILITY  (attention vs inversion line, test)")
    emit("-" * 78)
    emit(f"{'Horizon':<10}{'n':>6}{'attention-on-PIL':>20}{'chance':>10}{'lift':>10}")
    for h in ("24h", "48h"):
        g = gradcam.get(h, {})
        if g:
            emit(f"{h:<10}{g['n']:>6}{g['att']:>20.3f}"
                 f"{g['chance']:>10.3f}{g['lift']:>+10.3f}")

    emit("")
    emit("=" * 78)
    emit("Figures: reliability_test_24h/48h, reliability_val_24h/48h, ablation_tss_chart")
    emit("Note: headline = 5-member ensemble; ablations = single models, so")
    emit("ablation 'Full (single)' is the like-for-like ablation baseline.")
    emit("=" * 78)

    SUMMARY.write_text("\n".join(lines_out), encoding="utf-8")
    print(f"\nwrote combined summary to {SUMMARY}")


if __name__ == "__main__":
    main()