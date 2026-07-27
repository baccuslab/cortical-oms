"""
5_csi_analysis.py
-----------------
Analysis 2 (3conv): the std / variability version, distinct from analysis 1's
mean-difference.

Contribution OMSI (csi), per retinal channel per cortical cell:
    csi = (std_diff - std_global) / (std_diff + std_global)
where std is the temporal std (over the 921 windows) of that channel's
contribution to that cell, in each condition. A positive csi means the channel's
drive to the cell fluctuates MORE under differential (object) motion than global.

Cortical side: dFiring = mean firing(diff) - mean firing(global)  (per cell).

Relationship: per retinal channel, correlate csi[c, :] vs dFiring across the 33
cortical cells -> 26 r-values.

Done for E and I separately, drift (diff_drift/global_drift) and jitter.
Saves the 26x33 csi matrix + the 26 r-values to h5.
"""
import os
import numpy as np
import h5py as h5
from scipy.stats import pearsonr
import _loaders as L

SF = float(os.environ.get('OMSI_SF', '0.04'))
sf_tag = f"_sf{SF:.2f}".replace('.', 'p')

# (label, diff_cond, global_cond)
PAIRS = [('drift', 'diff_drift', 'global_drift'),
         ('jitter', 'diff_jitter', 'global_jitter')]

# ---- cortical firing (3conv responses) ----
co = h5.File(os.path.join(L.BASE_DIR, 'omsi', f'cortical_omsi_3conv{sf_tag}.h5'), 'r')
cluster_ids = co['cluster_ids'][:]
resp = {k: co['responses'][k][:] for k in co['responses']}     # cond -> (windows, 33)
co.close()

# ---- contributions (3conv) ----
cf = h5.File(os.path.join(L.BASE_DIR, 'contributions', f'contributions_3conv{sf_tag}.h5'), 'r')
layer = list(cf.attrs['layer_names'])[0]
if isinstance(layer, bytes): layer = layer.decode()
n_ch = cf[f'cell_0000_cluster_{cluster_ids[0]}']['diff_drift'][layer]['contributions'].shape[1] // 2
n_cell = len(cluster_ids)

def std_contrib(cond):
    """temporal std of contribution over windows -> E (26, ncell), I (26, ncell)."""
    E = np.zeros((n_ch, n_cell)); I = np.zeros((n_ch, n_cell))
    for ci, cid in enumerate(cluster_ids):
        v = cf[f'cell_{ci:04d}_cluster_{cid}'][cond][layer]['contributions'][:].std(0)
        I[:, ci] = v[:n_ch]; E[:, ci] = v[n_ch:]
    return {'E': E, 'I': I}

outp = os.path.join(L.BASE_DIR, 'csi', f'csi_3conv{sf_tag}.h5')
os.makedirs(os.path.dirname(outp), exist_ok=True)

with h5.File(outp, 'w') as f:
    f.attrs['model'] = '3conv'; f.attrs['sf'] = SF
    f.create_dataset('cluster_ids', data=np.array(cluster_ids))
    for label, dc, gc in PAIRS:
        dfire = resp[dc].mean(0) - resp[gc].mean(0)           # (ncell,)
        sd = std_contrib(dc); sg = std_contrib(gc)
        g = f.require_group(label)
        g.create_dataset('dfiring', data=dfire)
        for sign in ['E', 'I']:
            den = sd[sign] + sg[sign]
            csi = np.where(den > 0, (sd[sign] - sg[sign]) / den, 0.0)   # (26, ncell)
            r = np.zeros(n_ch); p = np.zeros(n_ch)
            for c in range(n_ch):
                r[c], p[c] = pearsonr(csi[c], dfire)
            sgrp = g.require_group(sign)
            sgrp.create_dataset('csi', data=csi)
            sgrp.create_dataset('r', data=r)
            sgrp.create_dataset('p', data=p)
            print(f"{label:7s} {sign}: csi range {csi.min():+.2f}..{csi.max():+.2f}  "
                  f"| r(csi,dFiring) range {r.min():+.2f}..{r.max():+.2f}  "
                  f"|r|max={np.abs(r).max():.2f}  n sig={int((p<0.05).sum())}")
cf.close()
print(f"\nsaved {outp}")
