"""
6_plot_csi.py
-------------
Plots for analysis 2 (csi = contribution OMSI). For each {drift,jitter}x{E,I}:

  out_csi_matrix/  : 26x33 csi matrix (channels x cortical cells), rows by
                     channel OMSI, cols by cortical firing OMSI, diverging at 0.
  out_csi_bar/     : 26 channel correlations r(csi, dFiring), x sorted by
                     channel OMSI (red = p<.05).
  out_csi_hist/    : histogram of the 26 r-values.
  out_csi_scatter/ : 26-panel grid, x=csi y=dFiring across 33 cells.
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

rmsi = L.parse_retinal_omsi()
rom = {'drift': rmsi['drift'], 'jitter': rmsi['jitter']}
rgc_id = rmsi['rgc_id']

co = h5.File(os.path.join(L.BASE_DIR, 'omsi', f'cortical_omsi_3conv{sf_tag}.h5'), 'r')
cluster_ids = co['cluster_ids'][:]
cort = {'drift': co['omsi_drift'][:], 'jitter': co['omsi_jitter'][:]}
co.close()

f = h5.File(os.path.join(L.BASE_DIR, 'csi', f'csi_3conv{sf_tag}.h5'), 'r')

def get(label, sign):
    g = f[label][sign]
    return f[label]['dfiring'][:], g['csi'][:], g['r'][:], g['p'][:]

# ---- csi matrix ----
def matrix(label, sign):
    _, csi, _, _ = get(label, sign)
    om = rom[label]; row_order = np.argsort(om)
    row_labels = [f'rgc{rgc_id[c]} ({om[c]:+.2f})' for c in row_order]
    n_row_neg = int((om[row_order] <= 0).sum())
    com = cort[label]; col_order = np.argsort(com); com_s = com[col_order]
    n_col_neg = int((com_s <= 0).sum())
    m = csi[np.ix_(row_order, col_order)]
    lim = np.nanmax(np.abs(csi)) or 1.0
    xt = list(range(0, len(com_s), 5)); xtl = [f'{com_s[i]:+.2f}' for i in xt]
    F = Fycus(f'csi_matrix_{label}_{sign}', base_path=os.path.join(fig_base, 'out_csi_matrix'))
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(m, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim,
                   interpolation='nearest', origin='lower')
    ax.axvline(n_col_neg - 0.5, color='k', lw=1.0, ls='--')
    ax.axhline(n_row_neg - 0.5, color='k', lw=1.0, ls='--')
    ax.set_xticks(xt); ax.set_xticklabels(xtl, fontsize=6, rotation=45)
    ax.set_yticks(range(n_ch)); ax.set_yticklabels(row_labels, fontsize=5)
    ax.set_xlabel(f'cortical cell OMSI ({label}) ->', fontsize=8)
    ax.set_ylabel(f'retinal channel (by {label} OMSI ^)', fontsize=8)
    ax.set_title(f'{label} {"excitatory" if sign=="E" else "inhibitory"}: '
                 f'contribution OMSI (csi)', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='csi = (std_diff - std_glob)/(sum)')
    plt.tight_layout()
    F.XX(1.0, 1.0); F.save(f'csi_matrix_{label}_{sign}'); plt.close()

n_ch = rgc_id.shape[0]

# ---- bar of 26 r sorted by channel OMSI ----
def bar(label, sign):
    _, _, r, p = get(label, sign)
    om = rom[label]; order = np.argsort(om)
    rs = r[order]; oms = om[order]
    labels = [f'rgc{rgc_id[c]} ({om[c]:+.2f})' for c in order]
    n_neg = int((oms <= 0).sum())
    colors = ['#c0392b' if pp < 0.05 else '0.7' for pp in p[order]]
    F = Fycus(f'csi_bar_{label}_{sign}', base_path=os.path.join(fig_base, 'out_csi_bar'))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(rs)), rs, color=colors)
    ax.axhline(0, color='k', lw=0.8)
    ax.axvline(n_neg - 0.5, color='b', lw=1.0, ls='--')
    ax.set_xticks(range(len(rs))); ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_ylim(-1, 1)
    ax.set_xlabel(f'retinal channel (sorted by {label} OMSI ->)', fontsize=9)
    ax.set_ylabel('corr( csi , dFiring ) across 33 cells', fontsize=9)
    ax.set_title(f'{label} {"excitatory" if sign=="E" else "inhibitory"}: '
                 f'does contribution-variability (csi) track dFiring (red=p<.05)', fontsize=10)
    plt.tight_layout()
    F.XX(1.0, 1.0); F.save(f'csi_bar_{label}_{sign}'); plt.close()

# ---- histogram ----
def hist(label, sign):
    _, _, r, _ = get(label, sign)
    F = Fycus(f'csi_hist_{label}_{sign}', base_path=os.path.join(fig_base, 'out_csi_hist'))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(r, bins=np.linspace(-1, 1, 21), color='0.5', edgecolor='k')
    ax.axvline(0, color='k', lw=0.8)
    ax.axvline(r.mean(), color='r', lw=1.2, ls='--', label=f'mean {r.mean():+.2f}')
    ax.set_xlim(-1, 1); ax.legend(fontsize=8)
    ax.set_xlabel('corr( csi , dFiring )', fontsize=9)
    ax.set_ylabel('# retinal channels', fontsize=9)
    ax.set_title(f'{label} {"excitatory" if sign=="E" else "inhibitory"} (26 channels)', fontsize=10)
    plt.tight_layout()
    F.XX(1.0, 1.0); F.save(f'csi_hist_{label}_{sign}'); plt.close()

# ---- scatter grid ----
def scatter(label, sign):
    dfire, csi, r, p = get(label, sign); om = rom[label]
    order = np.argsort(om)
    ymin, ymax = dfire.min(), dfire.max(); ypad = 0.08 * (ymax - ymin + 1e-9)
    F = Fycus(f'csi_scatter_{label}_{sign}', base_path=os.path.join(fig_base, 'out_csi_scatter'))
    fig, axes = plt.subplots(5, 6, figsize=(16, 14), sharey=True)
    for k, c in enumerate(order):
        ax = axes.flat[k]
        ax.scatter(csi[c], dfire, s=14, color='#2c7fb8', alpha=0.75, edgecolor='none')
        ax.axvline(0, color='0.8', lw=0.6, zorder=0)
        ax.axhline(0, color='0.8', lw=0.6, zorder=0)
        ax.set_ylim(ymin - ypad, ymax + ypad)
        ax.set_title(f'rgc{rgc_id[c]} ({om[c]:+.2f})  r={r[c]:+.2f}'
                     f'{"*" if p[c]<0.05 else ""}', fontsize=8, pad=4)
        ax.tick_params(labelsize=6, length=2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        if k % 6 != 0:
            ax.tick_params(labelleft=False)
    for k in range(len(order), 30):
        axes.flat[k].axis('off')
    fig.suptitle(f'{label} {"excitatory" if sign=="E" else "inhibitory"}: '
                 f'ΔFiring (y) vs csi (x) across 33 cortical cells '
                 f'(channels by {label} OMSI)', fontsize=13, y=0.995)
    fig.supxlabel('csi = contribution OMSI = (std_diff − std_global)/(sum)', fontsize=10)
    fig.supylabel('ΔFiring = mean firing(diff) − mean firing(global)', fontsize=10, x=0.005)
    plt.tight_layout(rect=[0.06, 0.02, 1, 0.97])
    fig.subplots_adjust(hspace=0.42, wspace=0.18, left=0.075)
    F.XX(1.0, 1.0); F.save(f'csi_scatter_{label}_{sign}'); plt.close()

for label in ['drift', 'jitter']:
    for sign in ['E', 'I']:
        matrix(label, sign); bar(label, sign); hist(label, sign); scatter(label, sign)
f.close()
print("Saved csi matrix / bar / hist / scatter (drift,jitter x E,I) = 16 figures.")
