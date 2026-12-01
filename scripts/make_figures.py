"""Make all report figures and summary tables from results/ and checkpoints/.

    python scripts/make_figures.py

Writes figures/*.png (300 dpi) and *.pdf, sized for an IEEE two-column paper
(single column 3.5 in, full width 7.16 in), plus results/summary_*.csv.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.models import CONFIGS  # noqa: E402

RES, CK, FIG = Path("results"), Path("checkpoints"), Path("figures")

# Palette checked with a colorblind-safety validator (all pairs); markers are a
# second cue so no series is identified by color alone.
STYLE = {
    "rf21":    dict(color="#2a78d6", marker="o", label="CNN RF 21"),
    "rf41":    dict(color="#1baf7a", marker="s", label="CNN RF 41"),
    "rf81":    dict(color="#e34948", marker="^", label="CNN RF 81"),
    "dil65":   dict(color="#eda100", marker="D", label="Dilated RF 65"),
    "wiener":  dict(color="#52514e", marker="", ls="--", label="Wiener (true PSF)"),
    "blurred": dict(color="#898781", marker="", ls=":", label="Blurred input"),
}
MODELS = ["rf21", "rf41", "rf81", "dil65"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.4, "lines.markersize": 3.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


def load_rows():
    rows = list(csv.DictReader(open(RES / "per_image.csv")))
    for r in rows:
        for k in ["extent", "measured_extent", "noise", "psnr", "ssim", "band_rel_error",
                  "band_energy_ratio", "band_frac", "mc_psnr", "unc_mean", "unc_err_corr"]:
            r[k] = float(r[k]) if r.get(k, "") not in ("", "nan") else np.nan
    return rows


def load_erf():
    erf = {}
    for m in MODELS:
        p = CK / m / "summary.json"
        if p.exists():
            erf[m] = json.loads(p.read_text())["erf95_trained"]
    return erf


def agg(rows, method, group, shape, key="psnr", x="extent", noise=None):
    d = defaultdict(list)
    for r in rows:
        if r["method"] == method and r["group"] == group and r["shape"] == shape and \
                (noise is None or abs(r["noise"] - noise) < 1e-9):
            d[r[x]].append(r[key])
    xs = sorted(d)
    mean = np.array([np.nanmean(d[v]) for v in xs])
    se = np.array([np.nanstd(d[v]) / np.sqrt(np.sum(~np.isnan(d[v]))) for v in xs])
    return np.array(xs), mean, se


def methods_present(rows):
    present = {r["method"] for r in rows}
    return [m for m in MODELS if m in present]


def plot_line(ax, xs, ys, m, se=None, **kw):
    st = STYLE[m]
    ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st.get("ls", "-"),
            label=st["label"], markeredgecolor="#fcfcfb", markeredgewidth=0.5, **kw)
    if se is not None and m in MODELS:
        ax.fill_between(xs, ys - 1.96 * se, ys + 1.96 * se, color=st["color"], alpha=0.12, lw=0)


def shade_beyond_training(ax):
    ax.axvspan(81, ax.get_xlim()[1], color="#f0efec", zorder=0, lw=0)
    ax.text(83, ax.get_ylim()[1], "beyond\ntraining", va="top", ha="left", fontsize=6.5, color=MUTED)


def bottom_legend(fig, ax, ncol=6):
    """One shared legend under the panels (keeps plot areas clear)."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(ncol, len(l)), frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.27)


def clean_image_axes(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


# ------------------------------------------------------------------ figures

def fig_erf():
    """Effective receptive fields of the trained models."""
    ms = [m for m in MODELS if (CK / m / "erf_map.npy").exists()]
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(7.16, 1.9))
    size = max(np.load(CK / m / "erf_map.npy").shape[0] for m in ms)
    for ax, m in zip(np.atleast_1d(axes), ms):
        e = np.load(CK / m / "erf_map.npy")
        pad = (size - e.shape[0]) // 2
        e = np.pad(e, pad)
        s = json.loads((CK / m / "summary.json").read_text())
        ax.imshow(e / e.max(), cmap="Blues", vmin=0, vmax=1)
        c = size // 2
        for diam, ls, lab in [(s["rf"], "--", "theoretical RF"), (s["erf95_trained"], "-", "effective RF (95%)")]:
            ax.add_patch(plt.Circle((c, c), diam / 2, fill=False, ls=ls, lw=0.9, color=INK, label=lab))
        ax.set_title(f"{STYLE[m]['label']}\nRF {s['rf']} px, ERF {s['erf95_trained']:.0f} px")
        clean_image_axes(ax)
    np.atleast_1d(axes)[0].legend(loc="lower left", bbox_to_anchor=(0, -0.32), ncol=2, frameon=False)
    save(fig, "fig_erf")


def fig_severity(rows, erf):
    """Main result: PSNR vs blur size, Gaussian and motion."""
    ms = methods_present(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
    for ax, shape in zip(axes, ["gaussian", "motion"]):
        for m in ["blurred", "wiener"] + ms:
            xs, ys, se = agg(rows, m, "sweep", shape)
            plot_line(ax, xs, ys, m, se)
        ax.set_xlabel("blur extent (px, 95% energy diameter)")
        ax.set_title(f"{shape.capitalize()} blur")
        ax.set_xlim(0, 116)
        shade_beyond_training(ax)
    axes[0].set_ylabel("PSNR on image center (dB)")
    bottom_legend(fig, axes[1])
    save(fig, "fig_severity")


def fig_gain_vs_ratio(rows, erf):
    """Hypothesis plot: gain over the blurred input vs blur extent / ERF."""
    ms = [m for m in methods_present(rows) if m in erf]
    if not ms:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    for ax, shape in zip(axes, ["gaussian", "motion"]):
        xs, yb, _ = agg(rows, "blurred", "sweep", shape)
        for m in ms:
            _, ym, se = agg(rows, m, "sweep", shape)
            plot_line(ax, xs / erf[m], ym - yb, m, se)
        ax.axvline(1.0, color=INK, lw=0.7, ls="--")
        ax.axhline(0.0, color=MUTED, lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("blur extent / effective receptive field")
        ax.set_title(f"{shape.capitalize()} blur")
    axes[0].set_ylabel("PSNR gain over blurred input (dB)")
    bottom_legend(fig, axes[1])
    save(fig, "fig_gain_vs_ratio")


def fig_band(rows):
    """Error in the frequencies the blur removed (hallucination indicator)."""
    ms = methods_present(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=False)
    for ax, key, ttl in [(axes[0], "band_rel_error", "Relative error in suppressed band"),
                         (axes[1], "band_energy_ratio", "Energy put into suppressed band")]:
        for m in ["wiener"] + ms:
            xs, ys, se = agg(rows, m, "sweep", "gaussian", key)
            ok = ~np.isnan(ys)
            plot_line(ax, xs[ok], ys[ok], m, se[ok])
        ax.set_xlabel("Gaussian blur extent (px)")
        ax.set_title(ttl)
        ax.set_xlim(0, 116)
        shade_beyond_training(ax)
    axes[0].axhline(1.0, color=MUTED, lw=0.6)
    axes[0].set_ylabel("error / true energy")
    axes[1].axhline(1.0, color=MUTED, lw=0.6)
    axes[1].set_ylabel("predicted / true energy")
    bottom_legend(fig, axes[1])
    save(fig, "fig_band")


def fig_uncertainty(rows, erf):
    """Does MC-dropout uncertainty track error? (a) scatter, (b) selective prediction."""
    ms = [m for m in methods_present(rows)
          if not np.all(np.isnan([r["unc_mean"] for r in rows if r["method"] == m]))]
    if not ms:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    # (a) mean uncertainty vs MSE for one model, coloured by blur extent / ERF
    m0 = "rf41" if "rf41" in ms else ms[0]
    rr = [r for r in rows if r["method"] == m0 and r["group"] == "sweep"]
    mse = np.array([10 ** (-r["mc_psnr"] / 10) for r in rr])
    unc = np.array([r["unc_mean"] for r in rr])
    ratio = np.array([r["measured_extent"] / erf.get(m0, 1) for r in rr])
    sc = axes[0].scatter(unc, mse, c=np.log2(ratio), cmap="RdBu_r", vmin=-2, vmax=2, s=4, lw=0)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("mean MC-dropout std"); axes[0].set_ylabel("MSE of MC mean")
    rho = np.corrcoef(np.log(unc), np.log(mse))[0, 1]
    axes[0].set_title(f"{STYLE[m0]['label']}: uncertainty vs error (r = {rho:.2f}, log-log)")
    cb = fig.colorbar(sc, ax=axes[0], pad=0.01)
    cb.set_label("log2(blur extent / ERF)")
    cb.outline.set_visible(False)
    # (b) risk-coverage over all stress-test images
    for m in ms:
        rr = [r for r in rows if r["method"] == m]
        mse = np.array([10 ** (-r["mc_psnr"] / 10) for r in rr])
        unc = np.array([r["unc_mean"] for r in rr])
        order = np.argsort(unc)
        cov = np.arange(1, len(order) + 1) / len(order)
        risk = np.cumsum(mse[order]) / np.arange(1, len(order) + 1)
        plot_line(axes[1], cov, 10 * np.log10(1 / risk), m, markevery=max(1, len(cov) // 8))
        best = np.cumsum(np.sort(mse)) / np.arange(1, len(mse) + 1)
        axes[1].plot(cov, 10 * np.log10(1 / best), color=STYLE[m]["color"], lw=0.7, ls=":")
    axes[1].set_xlabel("fraction of images kept (lowest uncertainty first)")
    axes[1].set_ylabel("PSNR of kept images (dB, from mean MSE)")
    axes[1].set_title("Selective prediction (dotted: oracle ordering by true error)")
    axes[1].legend(loc="upper right", frameon=False)
    save(fig, "fig_uncertainty")


def fig_noise_shape(rows):
    ms = methods_present(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    # (a) noise: average over Gaussian & motion at extent 25
    for m in ["blurred", "wiener"] + ms:
        ys_all = []
        for shape in ["gaussian", "motion"]:
            d = defaultdict(list)
            for r in rows:
                if r["method"] == m and r["group"] == "noise" and r["shape"] == shape and r["extent"] == 25:
                    d[r["noise"]].append(r["psnr"])
            xs = sorted(d)
            ys_all.append([np.mean(d[v]) for v in xs])
        if xs:
            plot_line(axes[0], np.array(xs), np.mean(ys_all, axis=0), m)
    axes[0].axvspan(0.01, 0.052, color="#f0efec", zorder=0, lw=0)
    axes[0].set_xlabel("noise std (training max 0.01)")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("Noise shift (blur extent 25 px)")
    # (b) unseen disk blur vs Gaussian at the same extent: PSNR gain over input
    for m in ["wiener"] + ms:
        xs, yd, se = agg(rows, m, "shape", "disk")
        _, yb, _ = agg(rows, "blurred", "shape", "disk")
        plot_line(axes[1], xs, yd - yb, m, se)
    axes[1].axhline(0, color=MUTED, lw=0.6)
    axes[1].set_xlabel("disk blur extent (px), never seen in training")
    axes[1].set_ylabel("PSNR gain over input (dB)")
    axes[1].set_title("Blur-shape shift (defocus disk)")
    bottom_legend(fig, axes[0])
    save(fig, "fig_noise_shape")


def fig_examples():
    files = [("sweep_gaussian_25", "Gaussian 25 px"), ("sweep_gaussian_65", "Gaussian 65 px"),
             ("sweep_motion_81", "Motion 81 px"), ("sweep_gaussian_97", "Gaussian 97 px (beyond training)")]
    files = [(f, t) for f, t in files if (RES / "examples" / f"{f}.npz").exists()]
    if not files:
        return
    idx = 0
    z0 = np.load(RES / "examples" / f"{files[0][0]}.npz")
    ms = [m for m in MODELS if f"{m}_{idx}" in z0]
    cols = ["sharp", "blurred", "wiener"] + ms
    names = ["Sharp", "Blurred", "Wiener"] + [STYLE[m]["label"] for m in ms]
    fig, axes = plt.subplots(len(files), len(cols), figsize=(7.16, 1.25 * len(files) + 0.2))
    axes = np.atleast_2d(axes)
    for i, (f, t) in enumerate(files):
        z = np.load(RES / "examples" / f"{f}.npz")
        s = z[f"sharp_{idx}"]
        for j, c in enumerate(cols):
            img = z[f"{c}_{idx}"]
            axes[i, j].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
            for sp in axes[i, j].spines.values():
                sp.set_visible(False)
            if c != "sharp":
                p = 10 * np.log10(1 / np.mean((img - s) ** 2))
                axes[i, j].text(2, 124, f"{p:.1f} dB", color="white", fontsize=6.5, va="bottom",
                                bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1))
            if i == 0:
                axes[i, j].set_title(names[j], fontsize=7.5)
        axes[i, 0].set_ylabel(t, fontsize=7)
    fig.subplots_adjust(wspace=0.03, hspace=0.06)
    save(fig, "fig_examples")


def fig_uncertainty_maps():
    f = RES / "examples" / "sweep_gaussian_65.npz"
    if not f.exists():
        return
    z = np.load(f)
    ms = [m for m in MODELS if f"{m}_unc_0" in z]
    if not ms:
        return
    fig, axes = plt.subplots(2, len(ms), figsize=(7.16, 3.7))
    axes = np.atleast_2d(axes)
    s = z["sharp_0"]
    vmax_e = max(np.percentile(np.abs(z[f"{m}_0"] - s), 99) for m in ms)
    vmax_u = max(np.percentile(z[f"{m}_unc_0"], 99) for m in ms)
    for j, m in enumerate(ms):
        a = axes[0, j].imshow(np.abs(z[f"{m}_0"] - s), cmap="magma", vmin=0, vmax=vmax_e)
        b = axes[1, j].imshow(z[f"{m}_unc_0"], cmap="magma", vmin=0, vmax=vmax_u)
        axes[0, j].set_title(STYLE[m]["label"])
        for ax in axes[:, j]:
            clean_image_axes(ax)
    axes[0, 0].set_ylabel("|error|")
    axes[1, 0].set_ylabel("MC-dropout std")
    fig.colorbar(a, ax=axes[0, :].tolist(), shrink=0.8, pad=0.01).outline.set_visible(False)
    fig.colorbar(b, ax=axes[1, :].tolist(), shrink=0.8, pad=0.01).outline.set_visible(False)
    save(fig, "fig_uncertainty_maps")


def fig_training():
    ms = [m for m in MODELS if (CK / m / "history.csv").exists()]
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for m in ms:
        h = list(csv.DictReader(open(CK / m / "history.csv")))
        plot_line(ax, [int(r["iter"]) / 1000 for r in h], [float(r["val_psnr"]) for r in h], m)
    ax.set_xlabel("training iteration (thousands)")
    ax.set_ylabel("validation PSNR (dB)")
    ax.legend(frameon=False)
    save(fig, "fig_training")


# ------------------------------------------------------------------ tables

def tables(rows, erf):
    ms = methods_present(rows)
    out = []
    for m in ["blurred", "wiener"] + ms:
        rr = [r for r in rows if r["method"] == m]
        def mean(f, key="psnr"):
            v = [r[key] for r in rr if f(r)]
            return round(float(np.nanmean(v)), 2) if v else ""
        in_d = lambda r: r["group"] == "sweep" and r["in_train_range"] == "True"
        row = {"method": m, "erf95": round(erf[m], 1) if m in erf else "",
               "psnr_in_range": mean(in_d), "ssim_in_range": mean(in_d, "ssim"),
               "psnr_beyond_81px": mean(lambda r: r["group"] == "sweep" and r["extent"] > 81),
               "psnr_high_noise": mean(lambda r: r["group"] == "noise" and r["noise"] > 0.01),
               "psnr_disk": mean(lambda r: r["group"] == "shape")}
        if m in MODELS:
            row["unc_err_pixel_corr"] = mean(lambda r: True, "unc_err_corr")
        out.append(row)
    keys = list(out[-1])
    with open(RES / "summary_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(out)
    print("saved", RES / "summary_table.csv")
    for r in out:
        print(r)


def _rank(a):
    r = np.empty(len(a))
    r[np.argsort(a, kind="stable")] = np.arange(len(a))
    return r


def spearman(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(_rank(a[ok]), _rank(b[ok]))[0, 1])


def gain_curve(rows, m, shape):
    xs, ym, _ = agg(rows, m, "sweep", shape)
    _, yb, _ = agg(rows, "blurred", "sweep", shape)
    return xs, ym - yb


def hypotheses(rows, erf):
    """Check H1-H3 and the tolerance criteria exactly as written in the report
    (criteria fixed before the final run). Writes results/hypotheses.json."""
    ms = methods_present(rows)
    out = {"H1": {}, "H2": {}, "H3": {}, "tolerance": {}}
    # H1: knee = first extent after the peak where gain < 0.5 * peak gain
    for m in [m for m in ["rf21", "rf41", "rf81"] if m in ms]:
        for shape in ["gaussian", "motion"]:
            xs, g = gain_curve(rows, m, shape)
            p = int(np.argmax(g))
            after = [i for i in range(p + 1, len(xs)) if g[i] < 0.5 * g[p]]
            knee = float(xs[after[0]]) if after else None
            ratio = knee / erf[m] if (knee is not None and m in erf) else None
            out["H1"][f"{m}_{shape}"] = {"peak_gain_db": round(float(g[p]), 2), "peak_extent": float(xs[p]),
                                         "knee_extent": knee, "erf": round(erf.get(m, np.nan), 1),
                                         "knee_over_erf": None if ratio is None else round(ratio, 2),
                                         "supported": ratio is not None and 0.5 <= ratio <= 2}
    # H2: largest extent with >= 1 dB gain, dilated vs plain model with same params
    for shape in ["gaussian", "motion"]:
        res = {}
        for m in [m for m in ["rf21", "dil65"] if m in ms]:
            xs, g = gain_curve(rows, m, shape)
            ok = xs[g >= 1.0]
            res[m] = float(ok.max()) if len(ok) else 0.0
        if len(res) == 2:
            res["supported"] = res["dil65"] > res["rf21"]
        out["H2"][shape] = res
    # H3: image-level Spearman(uncertainty, MSE) and selective prediction at 80 % coverage
    for m in ms:
        rr = [r for r in rows if r["method"] == m and not np.isnan(r["unc_mean"])]
        if not rr:
            continue
        mse = np.array([10 ** (-r["mc_psnr"] / 10) for r in rr])
        unc = np.array([r["unc_mean"] for r in rr])
        n80 = int(round(0.8 * len(mse)))
        keep = np.argsort(unc)[:n80]
        oracle = np.sort(mse)[:n80]
        p_all = 10 * np.log10(1 / mse.mean())
        p80 = 10 * np.log10(1 / mse[keep].mean())
        rho = spearman(unc, mse)
        out["H3"][m] = {"spearman_unc_mse": round(rho, 3),
                        "pixel_corr_mean": round(float(np.nanmean([r["unc_err_corr"] for r in rr])), 3),
                        "psnr_all": round(p_all, 2), "psnr_keep80": round(p80, 2),
                        "psnr_keep80_oracle": round(10 * np.log10(1 / oracle.mean()), 2),
                        "gain_keep80_db": round(p80 - p_all, 2),
                        "supported": rho >= 0.5 and (p80 - p_all) >= 0.5}
    # tolerance: conditions where a model is worse than its input on average; cost of 2x noise
    for m in ms:
        worse = []
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["method"] in (m, "blurred"):
                by[r["cond_id"]][r["method"]].append(r["psnr"])
        meta = {r["cond_id"]: (r["group"], r["shape"], r["extent"], r["noise"]) for r in rows}
        for cid, d in by.items():
            if m in d and np.mean(d[m]) < np.mean(d["blurred"]):
                worse.append({"condition": meta[cid], "gain_db": round(float(np.mean(d[m]) - np.mean(d["blurred"])), 2)})
        cost = []
        for shape in ["gaussian", "motion"]:
            for e in [9, 25, 49]:
                v = {nz: np.mean([r["psnr"] for r in rows if r["method"] == m and r["group"] == "noise"
                                  and r["shape"] == shape and r["extent"] == e and abs(r["noise"] - nz) < 1e-9] or [np.nan])
                     for nz in [0.01, 0.02]}
                cost.append(v[0.01] - v[0.02])
        out["tolerance"][m] = {"conditions_worse_than_input": worse,
                               "mean_cost_of_2x_noise_db": round(float(np.nanmean(cost)), 2),
                               "within_tolerance": not worse and np.nanmean(cost) <= 1.0}
    (RES / "hypotheses.json").write_text(json.dumps(out, indent=1, default=str))
    print("saved", RES / "hypotheses.json")
    return out


def main():
    global RES, CK, FIG
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--figs", default="figures")
    a = ap.parse_args()
    RES, CK, FIG = Path(a.results), Path(a.ckpt), Path(a.figs)
    erf = load_erf()
    fig_erf()
    fig_training()
    if not (RES / "per_image.csv").exists():
        print("no results/per_image.csv yet; run scripts/evaluate.py")
        return
    rows = load_rows()
    fig_severity(rows, erf)
    fig_gain_vs_ratio(rows, erf)
    fig_band(rows)
    fig_uncertainty(rows, erf)
    fig_noise_shape(rows)
    fig_examples()
    fig_uncertainty_maps()
    tables(rows, erf)
    hypotheses(rows, erf)


if __name__ == "__main__":
    main()
