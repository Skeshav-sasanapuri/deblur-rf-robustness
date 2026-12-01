"""Make all report figures and summary tables from results/ and checkpoints/.

    python scripts/make_figures.py [--results results --ckpt checkpoints --figs figures]

All figures are one IEEE column wide (3.5 in); multi-panel figures stack
their panels vertically. Writes figures/*.png (300 dpi) and *.pdf, plus
results/summary_table.csv and results/hypotheses.json.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RES, CK, FIG = Path("results"), Path("checkpoints"), Path("figures")
COL = 3.5  # IEEE column width in inches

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
INK, MUTED, GRID, SHADE = "#0b0b0b", "#898781", "#e1e0d9", "#f0efec"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.3, "lines.markersize": 3.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


PSNR_CAP = 60.0


def load_rows():
    rows = list(csv.DictReader(open(RES / "per_image.csv")))
    for r in rows:
        for k in ["extent", "measured_extent", "noise", "psnr", "ssim", "band_rel_error",
                  "band_energy_ratio", "band_frac", "mc_psnr", "unc_mean", "unc_err_corr"]:
            r[k] = float(r[k]) if r.get(k, "") not in ("", "nan") else np.nan
        # one test crop (0839) is saturated white; with zero noise a model can match it
        # exactly (PSNR = inf), so PSNR is capped at 60 dB (MSE floor 1e-6)
        for k in ["psnr", "mc_psnr"]:
            if not np.isnan(r[k]):
                r[k] = min(r[k], PSNR_CAP)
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
    se = np.array([np.nanstd(d[v]) / np.sqrt(max(1, np.sum(~np.isnan(d[v])))) for v in xs])
    return np.array(xs), mean, se


def agg_gain(rows, method, group, shape, x="extent", noise=None):
    """Mean PSNR gain over the blurred input and its standard error, paired per image
    (the gain is a per-image difference, so its spread is much smaller than the PSNR's)."""
    ref = {(r[x], r["image"]): r["psnr"] for r in rows if r["method"] == "blurred" and r["group"] == group
           and r["shape"] == shape and (noise is None or abs(r["noise"] - noise) < 1e-9)}
    d = defaultdict(list)
    for r in rows:
        if r["method"] == method and r["group"] == group and r["shape"] == shape and \
                (noise is None or abs(r["noise"] - noise) < 1e-9):
            d[r[x]].append(r["psnr"] - ref[(r[x], r["image"])])
    xs = sorted(d)
    mean = np.array([np.nanmean(d[v]) for v in xs])
    se = np.array([np.nanstd(d[v]) / np.sqrt(max(1, np.sum(~np.isnan(d[v])))) for v in xs])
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


def shade_beyond_training(ax, label=True):
    ax.axvspan(81, ax.get_xlim()[1], color=SHADE, zorder=0, lw=0)
    if label:
        ax.text(0.985, 0.97, "beyond\ntraining", transform=ax.transAxes, va="top", ha="right",
                fontsize=6.5, color=MUTED)


def bottom_legend(fig, ax, ncol=3):
    """One shared legend under the panels (keeps plot areas clear)."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(ncol, len(l)), frameon=False,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handlelength=2.2)


def clean_image_axes(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


# ------------------------------------------------------------------ figures

def fig_erf():
    """Effective receptive fields of the trained models (2 x 2)."""
    ms = [m for m in MODELS if (CK / m / "erf_map.npy").exists()]
    if not ms:
        return
    n = len(ms)
    rows_ = 1 if n <= 2 else 2
    cols_ = int(np.ceil(n / rows_))
    fig, axes = plt.subplots(rows_, cols_, figsize=(COL, 1.75 * rows_ + 0.25))
    axes = np.atleast_1d(axes).ravel()
    size = max(np.load(CK / m / "erf_map.npy").shape[0] for m in ms)
    for ax, m in zip(axes, ms):
        e = np.load(CK / m / "erf_map.npy")
        e = np.pad(e, (size - e.shape[0]) // 2)
        s = json.loads((CK / m / "summary.json").read_text())
        ax.imshow(e / e.max(), cmap="Blues", vmin=0, vmax=1)
        c = size // 2
        for diam, ls, lab in [(s["rf"], "--", "theoretical RF"), (s["erf95_trained"], "-", "effective RF (95%)")]:
            ax.add_patch(plt.Circle((c, c), diam / 2, fill=False, ls=ls, lw=0.9, color=INK, label=lab))
        ax.set_title(f"{STYLE[m]['label']}: ERF {s['erf95_trained']:.0f} px", fontsize=7.5, loc="center",
                     fontweight="normal")
        clean_image_axes(ax)
    for ax in axes[n:]:
        ax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    fig.subplots_adjust(wspace=0.05, hspace=0.18)
    save(fig, "fig_erf")


def fig_severity(rows):
    """Main result: PSNR vs blur size, (a) Gaussian, (b) motion."""
    ms = methods_present(rows)
    fig, axes = plt.subplots(2, 1, figsize=(COL, 4.3), sharex=True)
    for ax, shape, tag in zip(axes, ["gaussian", "motion"], ["(a)", "(b)"]):
        for m in ["blurred", "wiener"] + ms:
            xs, ys, se = agg(rows, m, "sweep", shape)
            if len(xs):
                plot_line(ax, xs, ys, m, se)
        ax.set_xlim(0, 116)
        shade_beyond_training(ax)
        ax.set_title(f"{tag} {shape.capitalize()} blur")
        ax.set_ylabel("PSNR (dB)")
    axes[1].set_xlabel("blur extent (px, 95% energy diameter)")
    fig.subplots_adjust(hspace=0.25)
    bottom_legend(fig, axes[1])
    save(fig, "fig_severity")


def fig_gain_vs_ratio(rows, erf):
    """Hypothesis plot: gain over the blurred input vs blur extent / ERF."""
    ms = [m for m in methods_present(rows) if m in erf]
    if not ms:
        return
    fig, axes = plt.subplots(2, 1, figsize=(COL, 4.1), sharex=True)
    for ax, shape, tag in zip(axes, ["gaussian", "motion"], ["(a)", "(b)"]):
        for m in ms:
            xs, g, se = agg_gain(rows, m, "sweep", shape)
            plot_line(ax, xs / erf[m], g, m, se)
        ax.axvline(1.0, color=INK, lw=0.7, ls="--")
        ax.axhline(0.0, color=MUTED, lw=0.6)
        ax.set_xscale("log")
        ax.set_title(f"{tag} {shape.capitalize()} blur")
        ax.set_ylabel("gain over input (dB)")
    axes[1].set_xlabel("blur extent / effective receptive field")
    fig.subplots_adjust(hspace=0.25)
    bottom_legend(fig, axes[1], ncol=4)
    save(fig, "fig_gain_vs_ratio")


def fig_band(rows):
    """Error and energy in the frequencies the blur removed (Gaussian sweep)."""
    ms = methods_present(rows)
    fig, axes = plt.subplots(2, 1, figsize=(COL, 4.1), sharex=True)
    for ax, key, ttl, yl in [(axes[0], "band_rel_error", "(a) Error in the suppressed band", "error / true energy"),
                             (axes[1], "band_energy_ratio", "(b) Energy put into the suppressed band",
                              "predicted / true energy")]:
        for m in ["wiener"] + ms:
            xs, ys, se = agg(rows, m, "sweep", "gaussian", key)
            ok = ~np.isnan(ys)
            if ok.any():
                plot_line(ax, xs[ok], ys[ok], m, se[ok])
        ax.axhline(1.0, color=MUTED, lw=0.6)
        ax.set_xlim(0, 116)
        shade_beyond_training(ax, label=ax is axes[0])
        ax.set_title(ttl)
        ax.set_ylabel(yl)
    axes[1].set_xlabel("Gaussian blur extent (px)")
    fig.subplots_adjust(hspace=0.25)
    bottom_legend(fig, axes[1])
    save(fig, "fig_band")


def fig_uncertainty(rows, erf):
    """(a) image-level uncertainty vs error, (b) selective prediction."""
    ms = [m for m in methods_present(rows)
          if not np.all(np.isnan([r["unc_mean"] for r in rows if r["method"] == m]))]
    if not ms:
        return
    fig, axes = plt.subplots(2, 1, figsize=(COL, 4.6))
    m0 = "rf41" if "rf41" in ms else ms[0]
    rr = [r for r in rows if r["method"] == m0 and r["group"] == "sweep"]
    mse = np.array([10 ** (-r["mc_psnr"] / 10) for r in rr])
    unc = np.array([r["unc_mean"] for r in rr])
    ratio = np.array([r["measured_extent"] / erf.get(m0, 1) for r in rr])
    sc = axes[0].scatter(unc, mse, c=np.log2(ratio), cmap="RdBu_r", vmin=-3, vmax=3, s=3, lw=0)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # avoid overlapping labels
    axes[0].set_xlabel("mean MC-dropout std (per image)")
    axes[0].set_ylabel("MSE")
    axes[0].set_title(f"(a) {STYLE[m0]['label']}, blur sweep: Spearman $\\rho$ = {spearman(unc, mse):.2f}")
    cb = fig.colorbar(sc, ax=axes[0], pad=0.02, fraction=0.05)
    cb.set_label("log2(extent / ERF)", fontsize=7)
    cb.outline.set_visible(False)
    for m in ms:
        rr = [r for r in rows if r["method"] == m]
        mse = np.array([10 ** (-r["mc_psnr"] / 10) for r in rr])
        unc = np.array([r["unc_mean"] for r in rr])
        cov = np.arange(1, len(mse) + 1) / len(mse)
        risk = np.cumsum(mse[np.argsort(unc)]) / np.arange(1, len(mse) + 1)
        plot_line(axes[1], cov, 10 * np.log10(1 / risk), m, markevery=max(1, len(cov) // 8))
        best = np.cumsum(np.sort(mse)) / np.arange(1, len(mse) + 1)
        axes[1].plot(cov, 10 * np.log10(1 / best), color=STYLE[m]["color"], lw=0.7, ls=":")
    # below ~10% coverage the kept set is a handful of near-perfect images (PSNR > 60 dB),
    # which squashes the useful part of the plot, so show 10-100% coverage
    axes[1].set_xlim(0.1, 1.0)
    lo = min(l.get_ydata()[-1] for l in axes[1].get_lines())
    hi = max(np.interp(0.1, l.get_xdata(), l.get_ydata()) for l in axes[1].get_lines())
    axes[1].set_ylim(lo - 0.5, hi + 1)
    axes[1].set_xlabel("fraction of images kept (most certain first)")
    axes[1].set_ylabel("PSNR of kept set (dB)")
    axes[1].set_title("(b) Selective prediction (dotted: oracle by true error)")
    fig.subplots_adjust(hspace=0.55)
    bottom_legend(fig, axes[1], ncol=4)
    save(fig, "fig_uncertainty")


def fig_noise_shape(rows):
    ms = methods_present(rows)
    fig, axes = plt.subplots(2, 1, figsize=(COL, 4.1))
    for m in ["blurred", "wiener"] + ms:
        ys_all, xs = [], []
        for shape in ["gaussian", "motion"]:
            d = defaultdict(list)
            for r in rows:
                if r["method"] == m and r["group"] == "noise" and r["shape"] == shape and r["extent"] == 25:
                    d[r["noise"]].append(r["psnr"])
            xs = sorted(d)
            ys_all.append([np.mean(d[v]) for v in xs])
        if xs:
            plot_line(axes[0], np.array(xs), np.mean(ys_all, axis=0), m)
    axes[0].axvspan(0.01, 0.052, color=SHADE, zorder=0, lw=0)
    axes[0].text(0.985, 0.97, "beyond training", transform=axes[0].transAxes, ha="right", va="top",
                 fontsize=6.5, color=MUTED)
    axes[0].set_xlabel("noise std")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("(a) Noise shift, blur extent 25 px")
    for m in ["wiener"] + ms:
        xs, g, se = agg_gain(rows, m, "shape", "disk")
        if len(xs):
            plot_line(axes[1], xs, g, m, se)
    axes[1].axhline(0, color=MUTED, lw=0.6)
    axes[1].set_xlabel("disk (defocus) blur extent (px)")
    axes[1].set_ylabel("gain over input (dB)")
    axes[1].set_title("(b) Unseen blur shape: disk")
    fig.subplots_adjust(hspace=0.55)
    bottom_legend(fig, axes[0])
    save(fig, "fig_noise_shape")


EXAMPLE_SETS = [("sweep_gaussian_25", "Gauss. 25"), ("sweep_gaussian_65", "Gauss. 65"),
                ("sweep_motion_81", "Motion 81"), ("sweep_gaussian_97", "Gauss. 97*")]


def fig_examples(idx=0):
    """Rows = methods, columns = conditions (fits one column)."""
    sets = [(f, t) for f, t in EXAMPLE_SETS if (RES / "examples" / f"{f}.npz").exists()]
    if not sets:
        return
    z0 = np.load(RES / "examples" / f"{sets[0][0]}.npz")
    ms = [m for m in MODELS if f"{m}_{idx}" in z0]
    rows_ = ["sharp", "blurred", "wiener"] + ms
    names = ["Sharp", "Blurred", "Wiener"] + [STYLE[m]["label"].replace("Dilated", "Dil.") for m in ms]
    w = COL / (len(sets) + 0.35)
    fig, axes = plt.subplots(len(rows_), len(sets), figsize=(COL, w * len(rows_) + 0.15))
    axes = np.atleast_2d(axes)
    for j, (f, t) in enumerate(sets):
        z = np.load(RES / "examples" / f"{f}.npz")
        s = z[f"sharp_{idx}"]
        for i, c in enumerate(rows_):
            img = z[f"{c}_{idx}"]
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            clean_image_axes(ax)
            if c != "sharp":
                p = 10 * np.log10(1 / np.mean((img - s) ** 2))
                ax.text(3, 125, f"{p:.1f}", color="white", fontsize=6, va="bottom",
                        bbox=dict(facecolor="black", alpha=0.6, lw=0, pad=0.8))
            if i == 0:
                ax.set_title(t, fontsize=7, loc="center", fontweight="normal")
            if j == 0:
                ax.set_ylabel(names[i], fontsize=6.5, rotation=90)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, "fig_examples")


def fig_uncertainty_maps(fname="sweep_gaussian_65", idx=0):
    f = RES / "examples" / f"{fname}.npz"
    if not f.exists():
        return
    z = np.load(f)
    ms = [m for m in MODELS if f"{m}_unc_{idx}" in z]
    if not ms:
        return
    s = z[f"sharp_{idx}"]
    w = COL / 2.25
    fig, axes = plt.subplots(len(ms), 2, figsize=(COL, w * len(ms) + 0.3))
    axes = np.atleast_2d(axes)
    vmax_e = max(np.percentile(np.abs(z[f"{m}_{idx}"] - s), 99) for m in ms)
    vmax_u = max(np.percentile(z[f"{m}_unc_{idx}"], 99) for m in ms)
    for i, m in enumerate(ms):
        a = axes[i, 0].imshow(np.abs(z[f"{m}_{idx}"] - s), cmap="magma", vmin=0, vmax=vmax_e)
        b = axes[i, 1].imshow(z[f"{m}_unc_{idx}"], cmap="magma", vmin=0, vmax=vmax_u)
        axes[i, 0].set_ylabel(STYLE[m]["label"], fontsize=7)
        for ax in axes[i]:
            clean_image_axes(ax)
    axes[0, 0].set_title("|error|", loc="center", fontweight="normal")
    axes[0, 1].set_title("MC-dropout std", loc="center", fontweight="normal")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.colorbar(a, ax=axes[:, 0].tolist(), orientation="horizontal", pad=0.01, fraction=0.03, aspect=25).outline.set_visible(False)
    fig.colorbar(b, ax=axes[:, 1].tolist(), orientation="horizontal", pad=0.01, fraction=0.03, aspect=25).outline.set_visible(False)
    save(fig, "fig_uncertainty_maps")


def fig_training():
    ms = [m for m in MODELS if (CK / m / "history.csv").exists()]
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for m in ms:
        h = list(csv.DictReader(open(CK / m / "history.csv")))
        plot_line(ax, [int(r["iter"]) / 1000 for r in h], [float(r["val_psnr"]) for r in h], m)
    ax.set_xlabel("training iteration (thousands)")
    ax.set_ylabel("validation PSNR (dB)")
    ax.legend(frameon=False, ncol=2)
    save(fig, "fig_training")


# ------------------------------------------------------------------ tables & hypotheses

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
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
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
    meta = {r["cond_id"]: (r["group"], r["shape"], r["extent"], r["noise"]) for r in rows}
    for m in ms:
        worse = []
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["method"] in (m, "blurred"):
                by[r["cond_id"]][r["method"]].append(r["psnr"])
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
                               "within_tolerance": (not worse) and bool(np.nanmean(cost) <= 1.0)}
    (RES / "hypotheses.json").write_text(json.dumps(out, indent=1, default=str))
    print("saved", RES / "hypotheses.json")
    return out


def main():
    global RES, CK, FIG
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
    fig_severity(rows)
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
