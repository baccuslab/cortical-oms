"""
6_dfiring_vs_dcontrib.py
------------------------
Inheritance test (3conv only): does a cortical cell's change in mean firing
across conditions (diff - global) track its change in mean contribution from a
given retinal channel?

Per cell:
  dFiring     = mean firing(diff) - mean firing(global)                 scalar
  dContrib    = mean contrib(diff) - mean contrib(global)              (26,)  per sign

Per retinal channel c: r = corr( dContrib[:, c] , dFiring ) across the 33 cells.
=> 26 r-values, separately for E and I, separately for drift and jitter.

Outputs the 26x(E/I) r-values to h5 + the per-cell dFiring/dContrib arrays.
Done twice:  drift  = diff_drift  - global_drift
             jitter = diff_jitter - global_jitter
"""
import os
import numpy as np
import h5py as h5
from scipy.stats import pearsonr
import _loaders as L

SF = float(os.environ.get('OMSI_SF', '0.04'))
sf_tag = f"_sf{SF:.2f}".replace('.', 'p')

# (label, diff_cond, global_cond, omsi_axis)
PAIRS = [('drift', 'diff_drift', 'global_drift', 'drift'),
         ('jitter', 'diff_jitter', 'global_jitter', 'jitter')]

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

def mean_contrib(cond):
    """mean contribution over windows -> E (26, ncell), I (26, ncell)."""
    E = np.zeros((n_ch, n_cell)); I = np.zeros((n_ch, n_cell))
    for ci, cid in enumerate(cluster_ids):
        v = cf[f'cell_{ci:04d}_cluster_{cid}'][cond][layer]['contributions'][:].mean(0)
        I[:, ci] = v[:n_ch]; E[:, ci] = v[n_ch:]
    return {'E': E, 'I': I}

outp = os.path.join(L.BASE_DIR, 'dfvc', f'dfiring_vs_dcontrib_3conv{sf_tag}.h5')
os.makedirs(os.path.dirname(outp), exist_ok=True)

with h5.File(outp, 'w') as f:
    f.attrs['model'] = '3conv'; f.attrs['sf'] = SF
    f.create_dataset('cluster_ids', data=np.array(cluster_ids))
    for label, dc, gc, _ in PAIRS:
        dfire = resp[dc].mean(0) - resp[gc].mean(0)           # (ncell,)
        cd = mean_contrib(dc); cg = mean_contrib(gc)
        g = f.require_group(label)
        g.create_dataset('dfiring', data=dfire)
        for sign in ['E', 'I']:
            dcon = cd[sign] - cg[sign]                         # (26, ncell)
            r = np.zeros(n_ch); p = np.zeros(n_ch)
            for c in range(n_ch):
                r[c], p[c] = pearsonr(dcon[c], dfire)
            sg = g.require_group(sign)
            sg.create_dataset('dcontrib', data=dcon)          # (26, ncell)
            sg.create_dataset('r', data=r)
            sg.create_dataset('p', data=p)
            print(f"{label:7s} {sign}: r range {r.min():+.2f}..{r.max():+.2f}  "
                  f"|r|max={np.abs(r).max():.2f}  n sig(p<.05)={int((p<0.05).sum())}")
cf.close()
print(f"\nsaved {outp}")
