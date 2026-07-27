"""
7_plot_dfvc.py
--------------
Plots for the dFiring-vs-dContrib inheritance test (3conv).
Three figure types, each for {drift, jitter} x {E, I}:

  out_dfvc_bar/   : 26 channel correlations as a bar plot, x sorted by that
                    channel's OMSI for the condition (rgcN (+/-0.xx) labels),
                    zero line + neg/pos-OMSI divider.
  out_dfvc_hist/  : histogram of the 26 r-values (is anything coupling at all).
  out_dfvc_scatter/ : 26-panel grid, x=dContrib y=dFiring across 33 cells,
                    title = rgc / OMSI / r.

r = corr across the 33 cortical cells of (dContrib of channel c) vs (dFiring).
"""
import os
import numpy as np
import h5py as h5
import matplotlib.pyplot as plt
from fycus import Fycus
import _loaders as L

SF = float(os.environ.get('OMSI_SF', '0.04'))
sf_tag = f"_sf{SF:.2f}".replace('.', 'p')
fig_base = os.path.join(L.BASE_DIR, 'figures')
PAIRS = [('drift', 'drift'), ('jitter', 'jitter')]

rmsi = L.parse_retinal_omsi()
rom = {'drift': rmsi['drift'], 'jitter': rmsi['jitter']}
rgc_id = rmsi['rgc_id']

f = h5.File(os.path.join(L.BASE_DIR, 'dfvc', f'dfiring_vs_dcontrib_3conv{sf_tag}.h5'), 'r')

def get(label, sign):
    g = f[label][sign]
    return f[label]['dfiring'][:], g['dcontrib'][:], g['r'][:], g['p'][:]

# ---- bar: 26 r sorted by channel OMSI ----
def bar(label, sign):
    dfire, dcon, r, p = get(label, sign)
    om = rom[label]; order = np.argsort(om)
    rs = r[order]; oms = om[order]
    labels = [f'rgc{rgc_id[c]} ({om[c]:+.2f})' for c in order]
    n_neg = int((oms <= 0).sum())
    colors = ['#c0392b' if pp < 0.05 else '0.7' for pp in p[order]]
    F = Fycus(f'dfvc_bar_{label}_{sign}', base_path=os.path.join(fig_base, 'out_dfvc_bar'))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(rs)), rs, color=colors)
    ax.axhline(0, color='k', lw=0.8)
    ax.axvline(n_neg - 0.5, color='b', lw=1.0, ls='--')
    ax.set_xticks(range(len(rs))); ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_ylim(-1, 1)
    ax.set_xlabel(f'retinal channel (sorted by {label} OMSI ->)', fontsize=9)
    ax.set_ylabel('corr( dContrib , dFiring ) across 33 cells', fontsize=9)
    ax.set_title(f'{label} {"excitatory" if sign=="E" else "inhibitory"}: '
                 f'does dContrib track dFiring (red = p<.05)', fontsize=10)
    plt.tight_layout()
    F.XX(1.0, 1.0); F.save(f'dfvc_bar_{label}_{sign}'); plt.close()

# ---- histogram of the 26 r ----
def hist(label, sign):
    _, _, r, _ = get(label, sign)
    F = Fycus(f'dfvc_hist_{label}_{sign}', base_path=os.path.join(fig_base, 'out_dfvc_hist'))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(r, bins=np.linspace(-1, 1, 21), color='0.5', edgecolor='k')
    ax.axvline(0, color='k', lw=0.8)
    ax.axvline(r.mean(), color='r', lw=1.2, ls='--', label=f'mean {r.mean():+.2f}')
    ax.set_xlim(-1, 1); ax.legend(fontsize=8)
    ax.set_xlabel('corr( dContrib , dFiring )', fontsize=9)
    ax.set_ylabel('# retinal channels', fontsize=9)
    ax.set_title(f'{label} {"excitatory" if sign=="E" else "inhibitory"} (26 channels)', fontsize=10)
    plt.tight_layout()
    F.XX(1.0, 1.0); F.save(f'dfvc_hist_{label}_{sign}'); plt.close()

# ---- 26-panel scatter grid ----
def scatter(label, sign):
    dfire, dcon, r, p = get(label, sign); om = rom[label]
    order = np.argsort(om)
    ymin, ymax = dfire.min(), dfire.max(); ypad = 0.08 * (ymax - ymin + 1e-9)
    F = Fycus(f'dfvc_scatter_{label}_{sign}', base_path=os.path.join(fig_base, 'out_dfvc_scatter'))
    fig, axes = plt.subplots(5, 6, figsize=(16, 14), sharey=True)
    for k, c in enumerate(order):
        ax = axes.flat[k]
        ax.scatter(dcon[c], dfire, s=14, color='#2c7fb8', alpha=0.75,
                   edgecolor='none')
        ax.axvline(0, color='0.8', lw=0.6, zorder=0)
        ax.axhline(0, color='0.8', lw=0.6, zorder=0)
        ax.set_ylim(ymin - ypad, ymax + ypad)
        ax.set_title(f'rgc{rgc_id[c]} ({om[c]:+.2f})  r={r[c]:+.2f}'
                     f'{"*" if p[c]<0.05 else ""}', fontsize=8, pad=4)
        ax.tick_params(labelsize=6, length=2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        # only outer panels keep tick labels
        if k % 6 != 0:
            ax.tick_params(labelleft=False)
    for k in range(len(order), 30):
        axes.flat[k].axis('off')
    fig.suptitle(f'{label} {"excitatory" if sign=="E" else "inhibitory"}: '
                 f'ΔFiring (y) vs ΔContrib (x) across 33 cortical cells '
                 f'(channels by {label} OMSI)', fontsize=13, y=0.995)
    fig.supxlabel('ΔContrib = mean contrib(diff) − mean contrib(global)', fontsize=10)
    fig.supylabel('ΔFiring = mean firing(diff) − mean firing(global)', fontsize=10, x=0.005)
    plt.tight_layout(rect=[0.06, 0.02, 1, 0.97])
    fig.subplots_adjust(hspace=0.42, wspace=0.18, left=0.075)
    F.XX(1.0, 1.0); F.save(f'dfvc_scatter_{label}_{sign}'); plt.close()

for label, _ in PAIRS:
    for sign in ['E', 'I']:
        bar(label, sign); hist(label, sign); scatter(label, sign)
f.close()
print("Saved dfvc bar / hist / scatter (drift,jitter x E,I) = 12 figures.")
