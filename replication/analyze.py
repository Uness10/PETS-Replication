"""Analysis for the PETS cartpole model-ranking replication.

Reads results/<block>/<model>/seed<N>/<timestamp>/logs.mat written by run_grid.sh,
and writes tables and figures to results/analysis/.

Usage (on any machine with numpy, scipy, matplotlib):
    python replication/analyze.py --results results

Metrics (fixed before looking at results, see the plan):
    final    mean return over the last 5 trials (primary)
    maxsofar best return seen by the last trial (the statistic of the paper's Fig. 3)
    t150     first trial whose return exceeds 150 (sample efficiency; NaN if never)
"""
import argparse
import glob
import itertools
import json
import os

import warnings

import numpy as np
from scipy import stats
from scipy.io import loadmat

MODELS = ["D", "P", "DE", "PE"]
PAPER_ORDER = ["PE", "P", "DE", "D"]  # claimed ranking, best first
PROB = {"P", "PE"}
LAST_K = 5
N_BOOT = 10000
RNG = np.random.default_rng(0)
warnings.filterwarnings("ignore", message="All-NaN slice")


def load_block(root, block):
    """Return {model: {seed: returns array}} for one block."""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, block, "*", "seed*", "*", "logs.mat"))):
        parts = os.path.normpath(path).split(os.sep)
        model, seed_dir = parts[-4], parts[-3]
        if not os.path.exists(os.path.join(os.path.dirname(os.path.dirname(path)), "DONE")):
            print("  skipping unfinished run", path)
            continue
        rets = np.asarray(loadmat(path)["returns"]).ravel().astype(float)
        out.setdefault(model, {})[int(seed_dir[4:])] = rets
    return out


def metrics(rets):
    above = np.nonzero(rets > 150)[0]
    return {
        "final": float(np.mean(rets[-LAST_K:])),
        "maxsofar": float(np.max(rets)),
        "t150": float(above[0] + 1) if len(above) else float("nan"),
        "ntrials": int(len(rets)),
    }


def boot_ci(x, n=N_BOOT):
    x = np.asarray(x)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    means = RNG.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def cohens_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else float("nan")


def ranking_stability(finals, n=N_BOOT):
    """Share of bootstrap resamples (seeds resampled per model) in which each hypothesis holds."""
    models = [m for m in MODELS if m in finals]
    h1 = h2 = h3 = 0
    for _ in range(n):
        mean = {m: RNG.choice(finals[m], size=len(finals[m]), replace=True).mean() for m in models}
        if "D" in mean and all(mean["D"] < mean[m] for m in models if m != "D"):
            h1 += 1
        prob = [mean[m] for m in models if m in PROB]
        det = [mean[m] for m in models if m not in PROB]
        if prob and det and min(prob) > max(det):
            h2 += 1
        if all(m in mean for m in PAPER_ORDER) and all(
                mean[PAPER_ORDER[i]] > mean[PAPER_ORDER[i + 1]] for i in range(3)):
            h3 += 1
    return {"H1_D_last": h1 / n, "H2_prob_beats_det": h2 / n, "H3_full_order": h3 / n}


def summarize(block, data, outdir):
    rows, finals = [], {}
    for m in MODELS:
        if m not in data:
            continue
        per_seed = {s: metrics(r) for s, r in sorted(data[m].items())}
        f = np.array([v["final"] for v in per_seed.values()])
        finals[m] = f
        lo, hi = boot_ci(f)
        rows.append({
            "block": block, "model": m, "n_seeds": len(f),
            "final_mean": float(f.mean()), "final_std": float(f.std(ddof=1)) if len(f) > 1 else float("nan"),
            "final_ci_lo": lo, "final_ci_hi": hi,
            "maxsofar_mean": float(np.mean([v["maxsofar"] for v in per_seed.values()])),
            "t150_median": float(np.nanmedian([v["t150"] for v in per_seed.values()])),
            "ntrials": sorted({v["ntrials"] for v in per_seed.values()}),
            "per_seed_final": {str(s): v["final"] for s, v in per_seed.items()},
        })

    pairs = []
    for a, b in itertools.combinations([m for m in MODELS if m in finals], 2):
        fa, fb = finals[a], finals[b]
        if len(fa) < 2 or len(fb) < 2:
            continue
        t = stats.ttest_ind(fa, fb, equal_var=False)
        u = stats.mannwhitneyu(fa, fb, alternative="two-sided")
        pairs.append({"a": a, "b": b, "mean_diff": float(fa.mean() - fb.mean()),
                      "welch_p": float(t.pvalue), "mwu_p": float(u.pvalue), "cohens_d": cohens_d(fa, fb)})
    if pairs:
        for key in ("welch_p", "mwu_p"):
            adj = holm(np.array([p[key] for p in pairs]))
            for p, v in zip(pairs, adj):
                p[key + "_holm"] = float(v)

    result = {"block": block, "models": rows, "pairs": pairs,
              "ranking_stability": ranking_stability(finals) if len(finals) > 1 else {}}
    with open(os.path.join(outdir, "summary_%s.json" % block), "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== %s ===" % block)
    print("%-4s %3s %16s %22s %10s %8s" % ("model", "n", "final mean+-std", "95% CI", "max-so-far", "t150"))
    for r in rows:
        print("%-5s %3d %8.1f +- %5.1f   [%6.1f, %6.1f] %10.1f %8.1f" % (
            r["model"], r["n_seeds"], r["final_mean"], r["final_std"], r["final_ci_lo"], r["final_ci_hi"],
            r["maxsofar_mean"], r["t150_median"]))
    for p in pairs:
        print("  %-2s vs %-2s diff %+7.1f  d %+5.2f  Welch p(Holm) %.3f  MWU p(Holm) %.3f" % (
            p["a"], p["b"], p["mean_diff"], p["cohens_d"], p["welch_p_holm"], p["mwu_p_holm"]))
    if result["ranking_stability"]:
        print("  bootstrap share:", result["ranking_stability"])
    return result, finals


def plot(block_data, block_finals, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"D": "#9e9e9e", "P": "#1f77b4", "DE": "#ff7f0e", "PE": "#2ca02c"}

    for block, data in block_data.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        for m in MODELS:
            if m not in data:
                continue
            n = min(len(r) for r in data[m].values())
            arr = np.stack([r[:n] for r in data[m].values()])
            x = np.arange(1, n + 1)
            mu, sd = arr.mean(0), arr.std(0)
            ax.plot(x, mu, label="%s (n=%d)" % (m, len(arr)), color=colors[m])
            ax.fill_between(x, mu - sd, mu + sd, color=colors[m], alpha=0.15)
        ax.set_xlabel("Trial")
        ax.set_ylabel("Episode return (max 200)")
        ax.set_title("Cartpole learning curves: %s (mean +- std over seeds)" % block)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "curves_%s.png" % block), dpi=200)
        plt.close(fig)

    blocks = list(block_finals)
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.8 / max(1, len(blocks))
    for j, block in enumerate(blocks):
        finals = block_finals[block]
        for i, m in enumerate(MODELS):
            if m not in finals:
                continue
            f = finals[m]
            xpos = i + (j - (len(blocks) - 1) / 2) * width
            lo, hi = boot_ci(f)
            ax.bar(xpos, f.mean(), width, color=colors[m], alpha=1.0 if j == 0 else 0.5,
                   label=block if i == 0 else None, edgecolor="black", linewidth=0.5)
            if not np.isnan(lo):
                ax.errorbar(xpos, f.mean(), yerr=[[f.mean() - lo], [hi - f.mean()]], color="black", capsize=3)
            ax.scatter(np.full(len(f), xpos), f, color="black", s=8, zorder=3)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Final reward (mean of last %d trials)" % LAST_K)
    ax.set_title("Final reward by model (bars: mean, whiskers: 95% bootstrap CI)")
    ax.legend(title="Block")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "final_reward_bars.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--blocks", nargs="*", default=["clean", "noise", "control"])
    args = ap.parse_args()
    outdir = os.path.join(args.results, "analysis")
    os.makedirs(outdir, exist_ok=True)

    block_data, block_finals = {}, {}
    for block in args.blocks:
        data = load_block(args.results, block)
        if not data:
            continue
        if block == "control":  # control runs are named D_E, P_E, ...; map back to model names
            data = {k.replace("_E", ""): v for k, v in data.items()}
        _, finals = summarize(block, data, outdir)
        block_data[block], block_finals[block] = data, finals

    if "clean" in block_finals and "noise" in block_finals:
        print("\n=== noise effect (clean - noise), 95% bootstrap CI ===")
        drops = {}
        for m in MODELS:
            if m in block_finals["clean"] and m in block_finals["noise"]:
                c, n = block_finals["clean"][m], block_finals["noise"][m]
                boots = (RNG.choice(c, (N_BOOT, len(c))).mean(1) - RNG.choice(n, (N_BOOT, len(n))).mean(1))
                drops[m] = boots
                print("  %-2s drop %6.1f  [%6.1f, %6.1f]" % (m, c.mean() - n.mean(),
                                                              np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
        det = [drops[m] for m in drops if m not in PROB]
        prob = [drops[m] for m in drops if m in PROB]
        if det and prob:
            inter = np.mean(det, axis=0) - np.mean(prob, axis=0)
            print("  H4 interaction (det drop - prob drop): %.1f [%.1f, %.1f], share > 0: %.3f" % (
                inter.mean(), np.percentile(inter, 2.5), np.percentile(inter, 97.5), (inter > 0).mean()))

    if block_finals:
        plot(block_data, block_finals, outdir)
        print("\nWrote tables and figures to", outdir)
    else:
        print("No finished runs found under", args.results)


if __name__ == "__main__":
    main()
