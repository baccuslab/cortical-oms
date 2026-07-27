#!/usr/bin/env python3


import os
import re
import pickle

import numpy as np
import pandas as pd
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Polygon as MplPolygon, Circle
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d, gaussian_filter, zoom
from scipy import stats
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ── Paths ────────────────────────────────────────────────────────────────────
HOME = os.path.expanduser("~")

# Stimulus / RF overlay + biology firing-rate source (panels A and E).
JAVIER_OMS = os.path.join(HOME, "javier_oms")
OMS_DIR = os.path.join(JAVIER_OMS, "oms")
CNN_PKL = os.path.join(JAVIER_OMS, "cnn_oms_results.pkl")
BIO_H5 = os.path.join(OMS_DIR, "oms_diamond_50hz_reconstructed.h5")
BIO_CSV = os.path.join(OMS_DIR, "qro.csv")
BIO_CELLS = os.path.join(OMS_DIR, "oms_cells.txt")

# Model scatter pkls (sf07_v2 sources): cortical IRF-centered, retinal original.
IRF_DIR = os.path.join(JAVIER_OMS, "sweep_irf_centered")
RET_24_DIR = os.path.join(HOME, "quick_checks", "oms_24_r15_2026-05-19")

# Retina raw-data source (scatter col 3 + trace panel).
RET_H5 = os.path.join(HOME, "retinal_oms", "26-05-15-oms.h5")
RET_RATE_KEY = "firing_rate_10ms"

OUT_DIR = os.path.join(HOME, "Science_OMS_Figs", "refined_figs")
OUT_STEM = os.path.join(OUT_DIR, "refined_oms_figure_frmode")


# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 14,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DM_CLR = "#c0392b"     # red   – differential motion / drift-preferring
GM_CLR = "#2980b9"     # blue  – global motion / jitter-preferring
RET_CLR = "#1565C0"    # blue  – retinal model markers
CRT_CLR = "#D32F2F"    # red   – cortical model markers
BLACK = "k"
GM_TRACE_CLR = "#2ca02c"  # green – GM dashed trace (distinct from black DM)

# Stimulus rendering size, shared by the RF overlay and the synthetic frames.
DISP_H, DISP_W = 100, 100

# Cortical cells kept for the example traces / RF overlay live in cnn pkl.
CELL_INCLUDE = {
    "cortical_charmander": [2, 5, 6, 10, 11, 12, 14],
}

# Model scatter source models (stem, display label).
COR_MODELS = [
    ("kizaru_gamma_d3", "Kizaru"),
    ("goldroger_select", "Goldroger"),
    ("updated_charmander", "Charmander"),
    ("rocks", "Rocks"),
]
RET_MODELS = [
    ("best_ns1", "NS1"),
    ("updated_ns1", "Updated NS1"),
]

BIO_DEAD_ZONE_IDS = {214, 261, 243, 268, 288, 300, 297, 259, 413, 305}
BIO_DEAD_THRESHOLD = 0.2
RET_CENTER_CELLS = [
    "cell01", "cell02", "cell04", "cell05", "cell07", "cell09", "cell10",
    "cell11", "cell13", "cell14", "cell16", "cell19", "cell21", "cell26",
    "cell27", "cell28", "cell29", "cell32", "cell33", "cell34", "cell35",
    "cell36", "cell37", "cell38", "cell40", "cell41", "cell42", "cell44",
]


def contrast(dm_mean, gm_mean):
    """Rate-based OMS index, (DM - GM) / (DM + GM)."""
    return (dm_mean - gm_mean) / (dm_mean + gm_mean + 1e-8)


def classify_stim(name):
    """Return (motion, stim_type) for a trial name."""
    if "Diff" in name or "Continuous_DM" in name:
        motion = "DM"
    elif "Global" in name or "Continuous_GM" in name:
        motion = "GM"
    else:
        motion = "other"
    if "Grating" in name and "Drift" in name:
        stype = "drift"
    elif "Grating" in name and "Jitter" in name:
        stype = "jitter"
    else:
        stype = "other"
    return motion, stype


def parse_grating(name):
    """Return (center_ori, surround_ori, spatial_freq) or (None, None, None)."""
    m = re.search(r"C(\d+)S(\d+)_SF([\d.]+)", name)
    if m:
        return int(m.group(1)), int(m.group(2)), float(m.group(3))
    return None, None, None


def load_bio_trials():
    """Load the cortex trial table annotated with motion / stim-type / grating."""
    trials = pd.read_csv(BIO_CSV)
    trials = trials[trials["Type"] != "Blank Screen"].copy()
    trials["motion"], trials["stype"] = zip(*trials["Name"].apply(classify_stim))
    trials["c_ori"], trials["s_ori"], trials["sf"] = zip(
        *trials["Name"].apply(parse_grating))
    return trials


def build_matched_pairs(trials, stype):
    """Match each DM trial to its unique GM counterpart at the same grating."""
    dm_rows = trials[(trials["stype"] == stype) & (trials["motion"] == "DM")]
    gm_rows = trials[(trials["stype"] == stype) & (trials["motion"] == "GM")]
    pairs = []
    for _, dr in dm_rows.iterrows():
        key = (dr["c_ori"], dr["s_ori"], dr["sf"])
        match = gm_rows[(gm_rows["c_ori"] == key[0])
                        & (gm_rows["s_ori"] == key[1])
                        & (gm_rows["sf"] == key[2])]
        if len(match) == 1:
            pairs.append((dr.name, match.iloc[0].name, key))
    return pairs

def per_cell_mean_omsi(records):
    """All-condition mean drift/jitter OMSI per cell, from a 24-cond pkl."""
    drift, jitter = [], []
    for r in records:
        dm_d = np.asarray(r["drift_dm_stds"], dtype=float)
        gm_d = np.asarray(r["drift_gm_stds"], dtype=float)
        dm_j = np.asarray(r["jitter_dm_stds"], dtype=float)
        gm_j = np.asarray(r["jitter_gm_stds"], dtype=float)
        drift.append(float(np.nanmean(contrast(dm_d, gm_d))))
        jitter.append(float(np.nanmean(contrast(dm_j, gm_j))))
    return np.array(drift), np.array(jitter)


def load_model_omsi(models, directory, name_fmt):
    """Concatenate per-cell OMSI across a set of model pkls; drop NaN cells."""
    drift, jitter = [], []
    for stem, _ in models:
        path = os.path.join(directory, name_fmt.format(stem=stem))
        if not os.path.exists(path):
            print(f"  MISSING {path}")
            continue
        with open(path, "rb") as f:
            d, j = per_cell_mean_omsi(pickle.load(f))
        drift.append(d)
        jitter.append(j)
        print(f"  {stem:25s} n={len(d)}")
    d = np.concatenate(drift) if drift else np.array([])
    j = np.concatenate(jitter) if jitter else np.array([])
    keep = ~(np.isnan(d) | np.isnan(j))
    return d[keep], j[keep]


def load_bio_median_omsi():
    """Per-cell median OMSI across matched conditions for valid V1 cortex cells."""
    with open(BIO_CELLS) as fh:
        all_ci = [int(x) for x in fh.readline().split("#")[0].split(",") if x.strip()]

    with h5py.File(BIO_H5, "r") as f:
        cluster_ids = f["meta/cluster_ids"][:]
        stim_frames = f["data/series_002/epoch_001/signals/stimulus_frames"][:]
        fr_all = f["data/series_002/epoch_001/firing_rates"][:]

    ci_to_id = {ci: cluster_ids[ci] for ci in all_ci}
    trials = load_bio_trials()
    bins = {idx: (np.searchsorted(stim_frames, int(r["Start_Frame"])),
                  np.searchsorted(stim_frames, int(r["End_Frame"]), side="right"))
            for idx, r in trials.iterrows()}
    pairs = {st: build_matched_pairs(trials, st) for st in ("drift", "jitter")}

    def segments(ci, has_dead, stim_pairs):
        fr = fr_all[ci]
        dm_segs, gm_segs = [], []
        for dm_i, gm_i, _ in stim_pairs:
            ds, de = bins[dm_i]
            gs, ge = bins[gm_i]
            dm_tr, gm_tr = fr[ds:de], fr[gs:ge]
            if has_dead and (dm_tr.mean() < BIO_DEAD_THRESHOLD
                             or gm_tr.mean() < BIO_DEAD_THRESHOLD):
                continue
            dm_segs.append(dm_tr)
            gm_segs.append(gm_tr)
        return dm_segs, gm_segs

    drift, jitter = [], []
    for ci in all_ci:
        has_dead = ci_to_id[ci] in BIO_DEAD_ZONE_IDS
        per_cell = {}
        for label in ("drift", "jitter"):
            dm_segs, gm_segs = segments(ci, has_dead, pairs[label])
            if not dm_segs:
                per_cell = None
                break
            per_cell[label] = float(np.median(
                [contrast(d.mean(), g.mean()) for d, g in zip(dm_segs, gm_segs)]))
        if per_cell is not None:
            drift.append(per_cell["drift"])
            jitter.append(per_cell["jitter"])
    print(f"  V1 cortex: n={len(drift)}")
    return np.array(drift), np.array(jitter)


def load_retina_median_omsi():
    """Per-cell median OMSI across matched conditions for center retina cells."""
    def trial_key(name):
        if "OMS_Grating" not in name:
            return None
        motion = "DM" if "Diff" in name else ("GM" if "Global" in name else None)
        stim = "drift" if "Drift" in name else ("jitter" if "Jitter" in name else None)
        m = re.search(r"C(\d+)S(\d+)_SF([\d.]+)", name)
        if motion is None or stim is None or m is None:
            return None
        return (stim, motion,
                (int(m.group(1)), int(m.group(2)), float(m.group(3))))

    with h5py.File(RET_H5, "r") as f:
        keyed = {trial_key(t): t for t in f["oms"].keys()
                 if trial_key(t) is not None}
        gratings = sorted({k[2] for k in keyed})
        matched = [g for g in gratings
                   if all((s, m, g) in keyed
                          for s in ("drift", "jitter") for m in ("DM", "GM"))]
        rates = {
            cell: {t: f[f"oms/{t}/response/{cell}/{RET_RATE_KEY}"][:] for t in keyed.values()}
            for cell in RET_CENTER_CELLS
        }

    drift, jitter = [], []
    for cell in RET_CENTER_CELLS:
        tr = rates[cell]
        per_cell = {}
        for label in ("drift", "jitter"):
            per_cell[label] = float(np.median([
                contrast(tr[keyed[(label, "DM", g)]].mean(),
                         tr[keyed[(label, "GM", g)]].mean()) for g in matched]))
        drift.append(per_cell["drift"])
        jitter.append(per_cell["jitter"])
    print(f"  Retina: n={len(drift)}, {len(matched)} matched conditions")
    return np.array(drift), np.array(jitter)


def maxabs_norm(drift, jitter):
    """Rescale a population's OMSI to [-1, 1] by its joint max |value|."""
    scale = max(np.abs(drift).max(), np.abs(jitter).max(), 1e-8)
    return drift / scale, jitter / scale


def _clean(a):
    a = np.asarray(a, dtype=float)
    return a[~np.isnan(a)]


def compare_distributions(name, a_vals, b_vals):
    """Print KS, Wasserstein, and summary stats between two 1-D samples (a vs b)."""
    m, d = _clean(a_vals), _clean(b_vals)
    ks = stats.ks_2samp(m, d)
    wass = stats.wasserstein_distance(m, d)
    # Cliff's delta (nonparametric effect size) via Mann-Whitney U.
    u = stats.mannwhitneyu(m, d, alternative="two-sided")
    cliffs = 2.0 * u.statistic / (len(m) * len(d)) - 1.0
    print(f"    {name:28s} "
          f"KS D={ks.statistic:5.3f} (p={ks.pvalue:7.4f})  "
          f"W1={wass:6.4f}  "
          f"Δmean={m.mean() - d.mean():+6.4f}  "
          f"Δmedian={np.median(m) - np.median(d):+6.4f}  "
          f"Cliff's δ={cliffs:+5.3f}  "
          f"(n_a={len(m)}, n_b={len(d)})")


def report_retina_vs_cortex(ret_model_d, ret_model_j, cor_model_d, cor_model_j,
                            bio_d, bio_j, ret_raw_d, ret_raw_j,
                            bio_norm_d, bio_norm_j, ret_norm_d, ret_norm_j):
    """Print statistical distance between retina and cortex OMSI distributions.

    Two independent comparisons, each along the drift and jitter axes:
      1) Model:    retinal CNN  vs.  cortical CNN   (24-cond mean OMSI)
      2) Raw data: retina       vs.  V1 cortex      (median OMSI)

    For the raw data we report the comparison on the plotted (max-abs-
    normalized) scale as well as on the un-normalized median OMSI.
    """
    print("\n" + "=" * 78)
    print("STATISTICAL DISTANCE: retina vs. cortex OMSI distributions")
    print("KS = two-sample Kolmogorov–Smirnov; W1 = 1-D Wasserstein (Earth-Mover)")
    print("(Δ = retina − cortex)")
    print("=" * 78)

    print("\n  Model:  Retinal CNN  vs.  Cortical CNN")
    print("  " + "-" * 74)
    compare_distributions("Drift OMS Index", ret_model_d, cor_model_d)
    compare_distributions("Jitter OMS Index", ret_model_j, cor_model_j)

    print("\n  Raw data:  Retina  vs.  V1 cortex")
    print("  " + "-" * 74)
    print("   [as plotted — max-abs-normalized]")
    compare_distributions("Drift OMS Index", ret_norm_d, bio_norm_d)
    compare_distributions("Jitter OMS Index", ret_norm_j, bio_norm_j)
    print("   [un-normalized median OMSI]")
    compare_distributions("Drift OMS Index", ret_raw_d, bio_d)
    compare_distributions("Jitter OMS Index", ret_raw_j, bio_j)
    print("=" * 78 + "\n")



def load_rf_overlay():
    with open(CNN_PKL, "rb") as f:
        grad_maps = pickle.load(f)["all_grad_maps"]
    rf_raw = grad_maps["cortical_charmander"][14]
    rf_row, rf_col, half = 40, 56, 35

    pad_r = max(half - rf_row, 0) + max(half - (rf_raw.shape[0] - rf_row), 0) + 2
    pad_c = max(half - rf_col, 0) + max(half - (rf_raw.shape[1] - rf_col), 0) + 2
    rf_pad = np.pad(rf_raw, ((pad_r, pad_r), (pad_c, pad_c)), mode="constant")
    nr, nc = rf_row + pad_r, rf_col + pad_c
    rf_crop = rf_pad[nr - half:nr + half, nc - half:nc + half]

    rf = zoom(rf_crop, (DISP_H / rf_crop.shape[0], DISP_W / rf_crop.shape[1]), order=1)
    rf = gaussian_filter(rf, sigma=3)
    return (rf - rf.min()) / (rf.max() - rf.min() + 1e-12)


def make_stim_frames():
    """Synthetic DM / GM grating frames at ~pi phase opposition."""
    cx, cy = DISP_W // 2, DISP_H // 2
    sf, phase_step, t_show = 0.05, 20 * 2 * np.pi / 900, 11
    yg, xg = np.meshgrid(np.arange(DISP_H), np.arange(DISP_W), indexing="ij")
    sp_phase = sf * 2 * np.pi * xg

    inside = (xg - cx) ** 2 + (yg - cy) ** 2 < (DISP_W // 5) ** 2
    dm = np.sin(sp_phase + t_show * phase_step)
    dm[inside] = np.sin(sp_phase - t_show * phase_step)[inside]
    gm = np.sin(sp_phase + t_show * phase_step)
    return dm, gm, (cx, cy)


def load_retina_population_traces(subtract_base=True):
    """Mean +/- SEM DM/GM jitter traces over center cells.

    subtract_base=True  -> baseline-subtracted ΔFR (original figure).
    subtract_base=False -> raw firing rate in Hz (baseline retained). The
                           reported evoked scalar is likewise (un)subtracted.
    """
    pre, tmax, bin_s, smooth = 2.0, 43.0, 0.1, 3
    edges = np.arange(-pre, tmax + bin_s, bin_s)
    centers = edges[:-1] + bin_s / 2

    with h5py.File(RET_H5, "r") as f:
        dm_t0 = float(f["oms/OMS_Checkerboard_Differential_Jitter"].attrs["pd_start_s"])
        gm_t0 = float(f["oms/OMS_Checkerboard_Global_Jitter"].attrs["pd_start_s"])

        def trace(spikes, t0):
            s = spikes[(spikes >= t0 - pre) & (spikes < t0 + tmax)] - t0
            base = ((s >= -pre) & (s < 0)).sum() / pre
            hist, _ = np.histogram(s, bins=edges)
            rate = gaussian_filter1d(hist / bin_s, smooth)
            evoked = ((s >= 0) & (s < tmax)).sum() / tmax
            if subtract_base:
                rate = rate - base
                evoked = evoked - base
            return rate, evoked

        dm, gm, dm_ev, gm_ev = [], [], [], []
        for cell in RET_CENTER_CELLS:
            spikes = f["spikes/" + cell][:]
            dp, dev = trace(spikes, dm_t0)
            gp, gev = trace(spikes, gm_t0)
            dm.append(dp); gm.append(gp); dm_ev.append(dev); gm_ev.append(gev)

    dm, gm = np.array(dm), np.array(gm)
    pval = stats.wilcoxon(dm_ev, gm_ev).pvalue
    n = len(dm)
    return {
        "t": centers,
        "dm_mu": dm.mean(0), "gm_mu": gm.mean(0),
        "dm_se": dm.std(0, ddof=1) / np.sqrt(n),
        "gm_se": gm.std(0, ddof=1) / np.sqrt(n),
        "n": n, "pval": pval,
    }


def load_cortex_cell238_traces(subtract_base=True):
    """DM/GM traces for cortex cell 238, both stim types.

    subtract_base=True  -> baseline-subtracted ΔFR (original figure).
    subtract_base=False -> raw firing rate in Hz (baseline retained).
    """
    fps, pre_s, smooth = 50, 2.0, 5
    pre = int(pre_s * fps)

    with open(BIO_CELLS) as fh:
        all_ci = [int(x) for x in fh.readline().split("#")[0].split(",") if x.strip()]
    with h5py.File(BIO_H5, "r") as f:
        cluster_ids = f["meta/cluster_ids"][:]
        stim_frames = f["data/series_002/epoch_001/signals/stimulus_frames"][:]
        fr_all = f["data/series_002/epoch_001/firing_rates"][:]
    idx = all_ci[[cluster_ids[c] for c in all_ci].index(238)]

    trials = load_bio_trials()

    def trace(stype, motion):
        row = trials[(trials["stype"] == stype) & (trials["motion"] == motion)
                     & (trials["c_ori"] == 0) & (trials["s_ori"] == 135)
                     & (trials["sf"] == 0.04)].iloc[0]
        a = np.searchsorted(stim_frames, int(row["Start_Frame"]))
        b = np.searchsorted(stim_frames, int(row["End_Frame"]), side="right")
        base = fr_all[idx, max(a - pre, 0):a].mean()
        seg = fr_all[idx, a - pre:b].astype(float)
        t = (np.arange(len(seg)) - pre) / fps
        if subtract_base:
            return t, gaussian_filter1d(seg - base, smooth), fr_all[idx, a:b].mean() - base
        return t, gaussian_filter1d(seg, smooth), fr_all[idx, a:b].mean()

    return {(st, mo): trace(st, mo)
            for st in ("drift", "jitter") for mo in ("DM", "GM")}


def panel_label(ax, letter, dx=-0.13, dy=0.03):
    ax.text(dx, 1.0 + dy, letter, transform=ax.transAxes, fontsize=15,
            fontweight="bold", va="bottom", ha="left", clip_on=False)


def draw_stim_panel(ax, frame, rf_disp, title, subtitle, arrows, center,
                    draw_boundary=False):
    cx, cy = center
    img = (frame * 127.5 + 127.5).clip(0, 255)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=[0, DISP_W, DISP_H, 0],
              aspect="equal", interpolation="bilinear", zorder=1)
    ax.imshow(rf_disp, cmap="hot", vmin=0, vmax=1, alpha=0.65,
              extent=[0, DISP_W, DISP_H, 0], aspect="equal",
              interpolation="bilinear", zorder=2)
    for x0, y0, dx, dy in arrows:
        ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="white", lw=1.5,
                                    mutation_scale=10), zorder=4)
    if draw_boundary:
        ax.add_patch(Circle((cx, cy), DISP_W // 5, fill=False,
                            edgecolor="white", linewidth=1.2, zorder=5))
    ax.text(cx + 18, cy + 20, "RF", ha="left", va="top", fontsize=13,
            color="white", fontweight="bold", zorder=5)
    ax.set_xlim(0, DISP_W)
    ax.set_ylim(DISP_H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=4)
    ax.text(0.5, -0.05, subtitle, transform=ax.transAxes, ha="center", va="top",
            fontsize=13, color="0.35", style="italic")


def draw_scatter_panel(spec, fig, title, drift_x, jitter_y, *, marker, color,
                       label, second=None):

    populations = [(drift_x, jitter_y, marker, color, label, 0.85)]
    if second is not None:
        populations.append((second["x"], second["y"], second["marker"],
                            second["color"], second["label"], 0.95))

    all_vals = np.abs(np.concatenate([p[0] for p in populations]
                                     + [p[1] for p in populations]))
    lim = max(all_vals.max() * 1.15, 0.05)

    ax = fig.add_subplot(spec)
    ax.set_aspect("equal", adjustable="box")
    divider = make_axes_locatable(ax)
    ax_top = divider.append_axes("top", size="20%", pad=0.04, sharex=ax)
    ax_right = divider.append_axes("right", size="20%", pad=0.04, sharey=ax)

    ax.add_patch(MplPolygon([(-lim, -lim), (lim, -lim), (lim, lim)],
                            closed=True, color=DM_CLR, alpha=0.07, zorder=0))
    ax.add_patch(MplPolygon([(-lim, -lim), (-lim, lim), (lim, lim)],
                            closed=True, color=GM_CLR, alpha=0.07, zorder=0))
    ax.axhline(0, color="k", lw=0.5, ls="--", alpha=0.4)
    ax.axvline(0, color="k", lw=0.5, ls="--", alpha=0.4)
    ax.plot([-lim, lim], [-lim, lim], color="0.30", lw=1.0)

    grid = np.linspace(-lim, lim, 300)
    for x, y, mk, clr, lab, alpha in populations:
        face = "none" if mk == "^" and second is not None else clr
        ax.scatter(x, y, marker=mk, s=40, alpha=alpha, zorder=4,
                   facecolors=face, edgecolors="k" if face != "none" else clr,
                   linewidths=0.8, label=f"{lab} (n={len(x)})")
        ls = "--" if (mk == "^" and second is not None) else "-"

        for vals, marg, horiz in ((x, ax_top, False), (y, ax_right, True)):
            v = np.asarray(vals, float)
            v = v[~np.isnan(v)]
            if v.size < 2 or np.std(v) == 0:
                continue
            dens = stats.gaussian_kde(v)(grid)
            if horiz:
                marg.plot(dens, grid, color=clr, lw=1.8, ls=ls)
                marg.fill_betweenx(grid, dens, color=clr, alpha=0.12, lw=0)
            else:
                marg.plot(grid, dens, color=clr, lw=1.8, ls=ls)
                marg.fill_between(grid, dens, color=clr, alpha=0.12, lw=0)

    ax.text(lim * 0.94, -lim * 0.9, "Drift-\npreferring", ha="right",
            va="center", fontsize=12, color=DM_CLR, style="italic", alpha=0.8)
    ax.text(-lim * 0.94, lim * 0.9, "Jitter-\npreferring", ha="left",
            va="center", fontsize=12, color=GM_CLR, style="italic", alpha=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Drift OMS Index", fontsize=14)
    ax.set_ylabel("Jitter OMS Index", fontsize=14)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="0.7",
              fontsize=12, handletextpad=0.4)

    ax_top.axvline(0, color="k", lw=0.5, ls="--", alpha=0.4)
    ax_top.tick_params(axis="x", labelbottom=False, labelsize=11)
    ax_top.set_ylabel("density", fontsize=11)
    ax_top.set_ylim(bottom=0)
    ax_top.set_title(title, fontsize=14, fontweight="bold", pad=6)
    ax_right.axhline(0, color="k", lw=0.5, ls="--", alpha=0.4)
    ax_right.tick_params(axis="y", labelleft=False, labelsize=11)
    ax_right.set_xlabel("density", fontsize=11)
    ax_right.set_xlim(left=0)
    for marg in (ax_top, ax_right):
        marg.spines["top"].set_visible(False)
        marg.spines["right"].set_visible(False)
    return ax



def draw_trace_panel(ax, series, title, *, with_sem=False, legend_fmt="DM/GM"):
    """Plot a DM (solid) vs GM (dashed) baseline-subtracted trace pair."""
    if with_sem:
        ax.fill_between(series["t"], series["gm_mu"] - series["gm_se"],
                        series["gm_mu"] + series["gm_se"], color=GM_TRACE_CLR,
                        alpha=0.20, lw=0)
        ax.fill_between(series["t"], series["dm_mu"] - series["dm_se"],
                        series["dm_mu"] + series["dm_se"], color="0.6",
                        alpha=0.25, lw=0)
        ax.plot(series["t"], series["dm_mu"], color=BLACK, lw=1.6, ls="-",
                label="DM")
        ax.plot(series["t"], series["gm_mu"], color=GM_TRACE_CLR, lw=1.6, ls="--",
                label="GM")
    else:
        t_dm, dm, _ = series["DM"]
        t_gm, gm, _ = series["GM"]
        ax.plot(t_dm, dm, color=BLACK, lw=1.6, ls="-", label="DM")
        ax.plot(t_gm, gm, color=GM_TRACE_CLR, lw=1.6, ls="--", label="GM")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", ls=":", lw=0.8, alpha=0.5)
    ax.axvspan(ax.get_xlim()[0], 0, color="0.93", zorder=-1, lw=0)
    ax.set_xlabel("Time from onset (s)", fontsize=14)
    ax.legend(fontsize=13, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    print("Loading model OMSI scatters…")
    ret_model_d, ret_model_j = load_model_omsi(
        RET_MODELS, RET_24_DIR, "{stem}_oms_percond_24_r15.pkl")
    cor_model_d, cor_model_j = load_model_omsi(
        COR_MODELS, IRF_DIR, "{stem}_24_oms_percond.pkl")

    print("Loading raw-data OMSI scatter…")
    bio_med_d, bio_med_j = load_bio_median_omsi()
    ret_raw_d, ret_raw_j = load_retina_median_omsi()
    bio_norm_d, bio_norm_j = maxabs_norm(bio_med_d, bio_med_j)
    ret_norm_d, ret_norm_j = maxabs_norm(ret_raw_d, ret_raw_j)

    report_retina_vs_cortex(
        ret_model_d, ret_model_j, cor_model_d, cor_model_j,
        bio_med_d, bio_med_j, ret_raw_d, ret_raw_j,
        bio_norm_d, bio_norm_j, ret_norm_d, ret_norm_j)

    print("Loading stimulus panel…")
    rf_disp = load_rf_overlay()
    dm_frame, gm_frame, (cx, cy) = make_stim_frames()

    print("Loading example traces…")
    retina_traces = load_retina_population_traces(subtract_base=True)
    cortex_traces = load_cortex_cell238_traces(subtract_base=False)

    print("Building figure…")
    fig = plt.figure(figsize=(15.5, 13.5))
    outer = gridspec.GridSpec(
        3, 1, figure=fig, height_ratios=[1.5, 3.6, 2.6], hspace=0.15,
        left=0.06, right=0.97, top=0.95, bottom=0.06)

    gs_a = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer[0], width_ratios=[1, 1, 1, 1], wspace=0.25)
    ax_a1 = fig.add_subplot(gs_a[1])
    ax_a2 = fig.add_subplot(gs_a[2])

    dm_arrows = [(cx, cy, -10, 0), (cx - 35, cy, 10, 0), (cx + 22, cy, 10, 0),
                 (cx - 35, cy - 22, 10, 0), (cx + 22, cy - 22, 10, 0)]
    gm_arrows = [(cx - 15, cy, 10, 0), (cx - 35, cy, 10, 0), (cx + 12, cy, 10, 0),
                 (cx - 35, cy - 22, 10, 0), (cx + 12, cy - 22, 10, 0)]
    draw_stim_panel(ax_a1, dm_frame, rf_disp, "Differential Motion (DM)",
                    "center ↔ surround move independently", dm_arrows, (cx, cy),
                    draw_boundary=True)
    draw_stim_panel(ax_a2, gm_frame, rf_disp, "Global Motion (GM)",
                    "center + surround move together", gm_arrows, (cx, cy))
    panel_label(ax_a1, "A", dx=-0.3)

    # ── Panel B: three OMSI scatters (UNCHANGED from the original figure). ───
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.45)
    ax_c1 = draw_scatter_panel(
        gs_c[0], fig, "Retinal CNN model", ret_model_d, ret_model_j,
        marker="^", color=RET_CLR, label="Retinal CNN")
    draw_scatter_panel(
        gs_c[1], fig, "Cortical CNN model", cor_model_d, cor_model_j,
        marker="o", color=CRT_CLR, label="Cortical CNN")
    draw_scatter_panel(
        gs_c[2], fig, "Raw data",
        bio_norm_d, bio_norm_j, marker="o", color="black", label="V1 cortex",
        second={"x": ret_norm_d, "y": ret_norm_j, "marker": "^",
                "color": "black", "label": "Retina"})
    panel_label(ax_c1, "B", dx=-0.28)

    gs_e = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[2], wspace=0.20)
    ax_e1 = fig.add_subplot(gs_e[0])
    ax_e2 = fig.add_subplot(gs_e[1])
    ax_e3 = fig.add_subplot(gs_e[2], sharey=ax_e2)

    draw_trace_panel(
        ax_e1, retina_traces, "Retina Population — JITTER", with_sem=True)
    ax_e1.set_ylabel("ΔFR (Hz)", fontsize=14)
    draw_trace_panel(
        ax_e2, {"DM": cortex_traces[("jitter", "DM")],
                "GM": cortex_traces[("jitter", "GM")]},
        "Cortical Cell — JITTER")
    ax_e2.set_ylabel("FR (Hz)", fontsize=14)
    draw_trace_panel(
        ax_e3, {"DM": cortex_traces[("drift", "DM")],
                "GM": cortex_traces[("drift", "GM")]},
        "Cortical Cell — DRIFT")
    ax_e3.tick_params(axis="y", labelleft=False)
    panel_label(ax_e1, "C", dx=-0.16)

    for ext in ("png", "svg", "pdf"):
        path = f"{OUT_STEM}.{ext}"
        print(f"Saving {path} …")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print("Done.")


if __name__ == "__main__":
    main()
