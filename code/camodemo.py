import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from scipy import ndimage
from scipy import stats
from PIL import Image

FRAMES_DIR = os.path.expanduser('~/Camo_Demo/MoCA/JPEGImages')
SEQ = 'arctic_fox_2'

RET_C = '#1f6fd0'   # retinal color (blue)
COR_C = '#d62728'   # cortical color (red)
RET_CMAP = 'Blues'  # retinal heatmap colormap (white→blue)
COR_CMAP = 'Reds'   # cortical heatmap colormap (white→red)

# Panel B (OSI/DSI) colors: both black, DSI distinguished by a hatch (so the
# two indices read in grayscale / print / CVD without relying on color).
OSI_C = '#111111'   # orientation selectivity — solid black
DSI_C = '#111111'   # direction  selectivity — black + stripes (hatch)
DIRS = np.radians([0, 45, 90, 135, 180, 225, 270, 315])


def osi_dsi_from_oridir(path):
    """Per-cell OSI and DSI from a population_ori_dir_decode.py *__oridir.npz.
    Uses the raw mean grating tuning F_raw (rectified), each cell normalized by
    its own total response — a proper, count-independent selectivity index:
      OSI = |Σ r(θ) e^{i2θ}| / Σ r(θ)   (180°-periodic, orientation)
      DSI = |Σ r(θ) e^{iθ}|  / Σ r(θ)   (360°-periodic, direction)."""
    d = np.load(path, allow_pickle=True)
    F = d['F_raw'] if 'F_raw' in d.files else d['F']
    r = np.clip(F, 0, None)
    tot = r.sum(1) + 1e-12
    osi = np.abs((r * np.exp(1j * 2 * DIRS)[None, :]).sum(1)) / tot
    dsi = np.abs((r * np.exp(1j * DIRS)[None, :]).sum(1)) / tot
    return osi, dsi


def _boot_median_se(x, n=4000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return float(np.std(np.median(x[idx], axis=1)))


def load(p):
    d = np.load(p, allow_pickle=True)
    return (d['mags'], d['boxes'].astype(float), d['motion'].astype(float),
            int(d['feat_h']), int(d['feat_w']),
            [str(x) for x in d['frame_names']])


def roi_mask(box, fh, fw):
    x0, y0, x1, y1 = box
    m = np.zeros((fh, fw), bool)
    xa, ya = max(0, int(x0)), max(0, int(y0))
    xb, yb = min(fw, int(np.ceil(x1))), min(fh, int(np.ceil(y1)))
    if xb > xa and yb > ya:
        m[ya:yb, xa:xb] = True
    return m


def n_peaks(sub, thresh_pct=80):
    if sub.size < 25 or sub.max() <= 0:
        return np.nan
    thr = np.percentile(sub, thresh_pct)
    mx = ndimage.maximum_filter(sub, size=5)
    pk = (sub == mx) & (sub >= thr)
    _, n = ndimage.label(pk, structure=np.ones((3, 3)))
    return n


def top_lump_share(sub, thresh_pct=70):
    if sub.size < 16 or sub.max() <= 0:
        return np.nan, np.nan
    m = sub >= np.percentile(sub, thresh_pct)
    lbl, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return np.nan, 0
    masses = ndimage.sum(sub, lbl, index=range(1, n + 1))
    return float(masses.max() / masses.sum()), int(n)


def coherence(patch):
    p = patch.astype(np.float64)
    if p.std() < 1e-9 or min(p.shape) < 5:
        return np.nan
    gy, gx = np.gradient(p)
    w = np.clip(p, 0, None); w = w / (w.sum() + 1e-9)
    jxx = (ndimage.gaussian_filter(gx * gx, 1) * w).sum()
    jyy = (ndimage.gaussian_filter(gy * gy, 1) * w).sum()
    jxy = (ndimage.gaussian_filter(gx * gy, 1) * w).sum()
    disc = np.sqrt(max(0.0, (jxx - jyy)**2 + 4 * jxy * jxy))
    l1 = (jxx + jyy + disc) / 2; l2 = (jxx + jyy - disc) / 2
    return float((l1 - l2) / (l1 + l2 + 1e-12))


def extent_ratio(mag, box, fh, fw, thresh_pct=80, margin=0.5):
    """Activation extent along the box's LONG axis / box long-axis length."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    vert = bh >= bw; blong = max(bw, bh)
    xa = max(0, int(x0 - bw * margin)); ya = max(0, int(y0 - bh * margin))
    xb = min(fw, int(np.ceil(x1 + bw * margin)))
    yb = min(fh, int(np.ceil(y1 + bh * margin)))
    sub = mag[ya:yb, xa:xb]
    if sub.size < 25 or sub.max() <= 0:
        return np.nan
    thr = np.percentile(sub, thresh_pct)
    ys, xs = np.where(sub >= thr)
    if len(xs) < 4:
        return np.nan
    le = (ys.max() - ys.min() + 1) if vert else (xs.max() - xs.min() + 1)
    return le / blong


def series(path):
    mags, boxes, motion, fh, fw, fnames = load(path)
    T = len(mags)
    total = np.array([mags[t].sum() for t in range(T)])
    inmass = np.array([mags[t][roi_mask(boxes[t], fh, fw)].sum() for t in range(T)])
    frac = inmass / (total + 1e-9)
    ba = np.array([roi_mask(boxes[t], fh, fw).sum() / (fh * fw) for t in range(T)])
    enrich = frac / ba
    # box-derived motion (the ANIMAL's movement: center-y + height change)
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    ch = boxes[:, 3] - boxes[:, 1]
    box_motion = np.abs(np.gradient(cy)) + np.abs(np.gradient(ch))
    npk, coh, ext, tlump = (np.full(T, np.nan) for _ in range(4))
    dil = 1.0
    for t in range(T):
        x0, y0, x1, y1 = boxes[t]
        bw, bh = x1 - x0, y1 - y0
        xa = max(0, int(x0 - bw * dil)); ya = max(0, int(y0 - bh * dil))
        xb = min(fw, int(x1 + bw * dil)); yb = min(fh, int(y1 + bh * dil))
        npk[t] = n_peaks(mags[t][ya:yb, xa:xb])
        ext[t] = extent_ratio(mags[t], boxes[t], fh, fw)
        tx0, ty0 = max(0, int(x0)), max(0, int(y0))
        tx1, ty1 = min(fw, int(np.ceil(x1))), min(fh, int(np.ceil(y1)))
        if tx1 - tx0 >= 5 and ty1 - ty0 >= 5:
            coh[t] = coherence(mags[t][ty0:ty1, tx0:tx1])
        # position-vs-structure: in-box top-lump mass share
        if tx1 - tx0 >= 4 and ty1 - ty0 >= 4:
            tlump[t], _ = top_lump_share(mags[t][ty0:ty1, tx0:tx1])
    return dict(mags=mags, boxes=boxes, motion=motion, fh=fh, fw=fw,
                total=total, frac=frac, enrich=enrich, npk=npk, coh=coh,
                ext=ext, tlump=tlump, box_motion=box_motion, fnames=fnames)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = ~(np.isnan(a) | np.isnan(b)); a, b = a[k], b[k]
    if len(a) < 4 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def ms(arr, mov):
    return (np.nanmean(arr[mov]), np.nanmean(arr[~mov]))


def grouped_bars(ax, ret_ms, cor_ms, title, ylabel):
    x = np.array([0, 1])
    w = 0.36
    ax.bar(x - w / 2, ret_ms, w, color=RET_C, label='retina')
    ax.bar(x + w / 2, cor_ms, w, color=COR_C, label='cortex')
    ax.set_xticks(x); ax.set_xticklabels(['moving', 'still'])
    ax.set_title(title, fontsize=9, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)


def _boot_median_ci(x, n=10000, seed=0):
    """Median and 95% bootstrap CI of the median (percentile method)."""
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    meds = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), \
        float(np.percentile(meds, 97.5))


def osi_dsi_panel(ax, oms_npz, nonoms_npz):
    pops = [('OMS drift', oms_npz), ('non-OMS', nonoms_npz)]
    x = np.array([0.0, 1.0]); bw = 0.62                    # wide bars, close set
    ax.axhline(0, color='k', lw=0.8, zorder=2)             # balanced reference
    lo_all, hi_all = 0.0, 0.0
    for gi, (name, npz) in enumerate(pops):
        osi, dsi = osi_dsi_from_oridir(npz)
        bias = (dsi - osi) / (dsi + osi + 1e-12)           # normalized, [-1,1]
        med, lo, hi = _boot_median_ci(bias)
        _, pw = stats.wilcoxon(bias)
        ax.bar(x[gi], med, bw, facecolor=DSI_C, edgecolor='black', lw=0.8,
               zorder=3)
        ax.errorbar(x[gi], med, yerr=[[med - lo], [hi - med]], fmt='none',
                    ecolor='#333', lw=1.1, capsize=4, zorder=4)
        sig = ('**' if pw < 0.01 else '*' if pw < 0.05 else 'n.s.')
        yl = hi + 0.02 if med >= 0 else lo - 0.02
        va = 'bottom' if med >= 0 else 'top'
        ax.text(x[gi], yl, f'{med:+.3f}\n{sig} (p={pw:.3f})', ha='center',
                va=va, fontsize=7.5, color='k',
                fontweight='bold' if pw < 0.05 else 'normal')
        lo_all = min(lo_all, lo); hi_all = max(hi_all, hi)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{n}\n(n={len(osi_dsi_from_oridir(p)[0])})'
                        for n, p in pops], fontsize=8)
    ax.set_ylabel('Direction-Bias', fontsize=9)
    ax.set_title('Direction/Orientation Bias', fontsize=9, fontweight='bold')
    # tight limits that hug the data, with extra headroom ABOVE for the OMS
    # value + p-value labels (which sit above the positive bar/CI).
    lim = max(abs(lo_all), abs(hi_all))
    ax.set_ylim(-(lim + 0.06), lim + 0.16)                 # more room on top
    ax.set_xlim(-0.62, 1.62)                               # snug around the pair
    ax.tick_params(labelsize=7)
    ax.text(0.985, 0.98, 'direction ↑', transform=ax.transAxes,
            fontsize=6.5, va='top', ha='right', color='#777')
    ax.text(0.985, 0.02, 'orientation ↓', transform=ax.transAxes,
            fontsize=6.5, va='bottom', ha='right', color='#777')
    return [Patch(facecolor=DSI_C, edgecolor='black',
                  label='(DSI − OSI)/(DSI + OSI)')]


def show_map(ax, mags, boxes, t, fh, fw, title, thresh_pct=85, cmap='hot',
             jpg=None):
    """Raw frame as backdrop, thresholded activation overlaid on top (transparent
    below `thresh_pct` so the animal shows through). Black GT box."""
    # backdrop: raw grayscale frame, resized to the feature grid
    if jpg is not None:
        img = Image.open(os.path.join(FRAMES_DIR, SEQ, jpg)).convert('L')
        img = np.array(img.resize((fw, fh)), dtype=float)
        ax.imshow(img, cmap='gray', aspect='equal', vmin=0, vmax=255)

    # activation overlay with alpha ramp: 0 below threshold → opaque at peak
    m = mags[t].astype(float)
    lo = np.percentile(m, thresh_pct); hi = m.max()
    norm = np.clip((m - lo) / (hi - lo + 1e-9), 0, 1)
    rgba = cm.get_cmap(cmap)(norm)
    rgba[..., 3] = np.clip(norm * 1.5, 0, 1)        # transparent where inactive
    ax.imshow(rgba, aspect='equal')

    x0, y0, x1, y1 = boxes[t]
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                               ec='black', fc='none', lw=1.8))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--retinal', required=True)
    ap.add_argument('--cortical', required=True)
    ap.add_argument('--motion_pct', type=float, default=60)
    ap.add_argument('--map_thresh_pct', type=float, default=85,
                    help='display threshold percentile for the RETINA maps')
    ap.add_argument('--cortex_thresh_pct', type=float, default=75,
                    help='display threshold for the CORTEX maps (lower than '
                         'retina: cortical mass is spread across lobes, so a '
                         'lower floor keeps the structure from washing out)')
    ap.add_argument('--crouched_jpg', default='00106.jpg',
                    help='shared frame for the crouched/still example. 00106 is '
                         'the most quiescent in-box cortical frame; the cortex '
                         'retains a low-level baseline texture at ALL still '
                         'frames (a real property), but the box interior is '
                         'clean here.')
    ap.add_argument('--jumping_jpg', default='00150.jpg',
                    help='shared frame shown for the jumping example. 00150 '
                         'shows the cortical multi-lobe column spanning the box '
                         '(elongated structure, in-box); 00140 is more '
                         'continuous but not elongated; 00152 fragments/drifts.')
    ap.add_argument('--oms_npz', default=os.path.expanduser(
        '~/Downloads/oridir_oms/goldroger_gamma_fconv__arctic_fox_2__oridir.npz'),
        help='oridir npz for the OMS-drift cortical population (panel B).')
    ap.add_argument('--nonoms_npz', default=os.path.expanduser(
        '~/Downloads/oridir_nonoms/goldroger_gamma_fconv__arctic_fox_2__oridir.npz'),
        help='oridir npz for the non-OMS cortical population (panel B).')
    ap.add_argument('--out', default='fig_retina_cortex.pdf')
    args = ap.parse_args()

    R = series(args.retinal); C = series(args.cortical)

    def epoch_mask(S):
        bm = S['box_motion']
        return bm >= (bm.max() * 0.20)          # in-motion frames
    Rmv = epoch_mask(R); Cmv = epoch_mask(C)

    def idx_of(S, jpg):
        try:
            return S['fnames'].index(jpg)
        except ValueError:
            n = int(''.join(filter(str.isdigit, jpg)))
            nums = [int(''.join(filter(str.isdigit, f))) for f in S['fnames']]
            return int(np.argmin([abs(x - n) for x in nums]))

    still_jpg = args.crouched_jpg
    move_jpg = args.jumping_jpg
    r_still, r_move = idx_of(R, still_jpg), idx_of(R, move_jpg)
    c_still, c_move = idx_of(C, still_jpg), idx_of(C, move_jpg)

    fig = plt.figure(figsize=(13, 6.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.15, wspace=0.12)

    tp = args.map_thresh_pct
    ctp = args.cortex_thresh_pct
    ax_a = fig.add_subplot(gs[0, 0])
    show_map(ax_a, R['mags'], R['boxes'], r_still,
             R['fh'], R['fw'], 'Retinal Model · Fox Crouched', tp, RET_CMAP, still_jpg)
    show_map(fig.add_subplot(gs[0, 1]), R['mags'], R['boxes'], r_move,
             R['fh'], R['fw'], 'Retinal Model · Fox Jumping', tp, RET_CMAP, move_jpg)
    show_map(fig.add_subplot(gs[0, 2]), C['mags'], C['boxes'], c_still,
             C['fh'], C['fw'], 'Cortical Model · Fox Crouched', tp, COR_CMAP, still_jpg)
    show_map(fig.add_subplot(gs[0, 3]), C['mags'], C['boxes'], c_move,
             C['fh'], C['fw'], 'Cortical Model · Fox Jumping', ctp, COR_CMAP, move_jpg)

    def me(arr, m):
        v = arr[m]; v = v[~np.isnan(v)]
        if not len(v):
            return np.nan, np.nan
        return float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))

    handles = []

    def rc_bar(ax, r, c, title, ylabel, ref=None):
        rv, re = r; cv, ce = c
        b1 = ax.bar([0], [rv], 0.6, yerr=[re], color=RET_C, capsize=3,
                    label='Retinal Model')
        b2 = ax.bar([1], [cv], 0.6, yerr=[ce], color=COR_C, capsize=3,
                    label='Cortical Model')
        if not handles:
            handles.extend([b1, b2])
        if ref is not None:
            ax.axhline(ref, color='k', ls='--', lw=0.7, alpha=0.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Retinal\nModel', 'Cortical\nModel'], fontsize=8)
        ax.set_title(title, fontsize=9, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=8); ax.tick_params(labelsize=7)

    row_b = gs[1, 1].get_position(fig)          # vertical extent of bottom row
    pw = 0.24                                    # panel width (fraction of fig)
    ax_b = fig.add_axes([0.5 - pw / 2, row_b.y0, pw, row_b.height])
    handles = osi_dsi_panel(ax_b, args.oms_npz, args.nonoms_npz)

    ax_a.text(-0.08, 1.10, 'A', transform=ax_a.transAxes, fontsize=16,
              fontweight='bold', va='top', ha='right')
    ax_b.text(-0.16, 1.08, 'B', transform=ax_b.transAxes, fontsize=16,
              fontweight='bold', va='top', ha='right')

    fig.legend(handles, ['Direction-Bias'],
               loc='lower center', ncol=1, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.0))

    stem = args.out.rsplit('.', 1)[0]
    for ext, dpi in [('pdf', 150), ('png', 130), ('svg', 150), ('jpg', 200)]:
        fig.savefig(f'{stem}.{ext}', dpi=dpi, bbox_inches='tight')
        print(f'figure → {stem}.{ext}')

if __name__ == '__main__':
    main()
