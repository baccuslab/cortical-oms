import sys
import os

BOPT_SRC = '/home/yonko/bopt'
if BOPT_SRC not in sys.path:
    sys.path.insert(0, BOPT_SRC)

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, pearsonr
import torch
import bopt
import h5py

FIG_DIR  = os.path.expanduser('~/Science_OMS_Figs')
DPI      = 300
SMOOTH_SIGMA = 5

APRIL26    = '/home/yonko/april26_models4javier'
GS_MODELS  = '/home/javiercw/javier_oms/models'
CORTICAL   = os.path.expanduser('~/cortical')

DATASET_CFG = {
    'GolDRoger': (
        os.path.join(CORTICAL, 'goldroger_gamma_select_cell.pt'),
        os.path.join('/home/javiercw/javier_oms', 'GolDRoger_platinum_50hz_reconstructed.h5'),
        os.path.expanduser('~/Science_OMS_Figs_GolDRoger_cortical_select_v3'),
        'shifted',
        [2, 3, 8, 9],
    ),
    'Kizaru': (
        os.path.join(CORTICAL, 'kizaru_gamma_select_cell.pt'),
        os.path.join('/home/javiercw/javier_oms', 'kizaru_platinum_50hz_reconstructed.h5'),
        os.path.expanduser('~/Science_OMS_Figs_Kizaru_cortical_select_v3'),
        'shifted',
        [2, 3, 8, 9],
    ),
    'Rocks': (
        os.path.join(CORTICAL, 'rocks_epoch_95.pt'),               # only used on cache miss
        '/home/javiercw/javier_oms/iota_rocks_50hz.h5',            # used for D/E example neuron
        os.path.expanduser('~/Science_OMS_Figs_Rocks'),            # reuse the scp'd metrics cache
        'pm',
        [2, 3],
    ),
    'Charmander': (
        os.path.join(CORTICAL, 'select_cell_model.pt'),
        os.path.join('/home/javiercw/javier_oms', 'charmander_diamond_50hz_reconstructed.h5'),
        os.path.expanduser('~/Science_OMS_Figs_Charmander_cortical_select_v3'),
        'shifted',
        [2, 3, 8, 9],
    ),
}

ROCKS_MODEL_PATH = DATASET_CFG['Rocks'][0]
ROCKS_H5_PATH    = DATASET_CFG['Rocks'][1]
WN_SERIES        = 'series_004'
WN_EPOCH         = 'epoch_001'

MOUSE_STYLE = {
    'GolDRoger':  {'color': '#0d1b2a', 'marker': 'o'},
    'Kizaru':     {'color': '#4a90c4', 'marker': 's'},
    'Rocks':      {'color': '#4169E1', 'marker': 'D'},
    'Charmander': {'color': '#e85d04', 'marker': '^'},
}

MOUSE_HIST_STYLE = {
    'GolDRoger':  {'color': '#0d1b2a', 'hatch': None},
    'Kizaru':     {'color': '#4a90c4', 'hatch': None},
    'Rocks':      {'color': '#4169E1', 'hatch': '///'},
    'Charmander': {'color': '#e85d04', 'hatch': '...'},
}

METRIC_COLORS = {
    'split_half':   '#0d1b2a',
    'trial_avg':    '#4a90c4',
    'single_trial': '#a8d8ea',
}
METRIC_HATCH = {
    'split_half':   None,
    'trial_avg':    None,
    'single_trial': '///',
}

LABEL_SIZE       = 16
TICK_SIZE        = 13
LEGEND_SIZE      = 16
PANEL_LABEL_SIZE = 28

EXAMPLE_NEURON = '120'  
STA_N_LAGS     = 10


def load_model(model_path, device):
    """Load a torch model. weights_only=False required for bopt model objects."""
    return torch.load(model_path, map_location=torch.device(device), weights_only=False)

def _series_list_from_h5(h5_path, stimulus_key, test_series):

    allowed = {f'series_{str(n).zfill(3)}' for n in test_series}
    try:
        with h5py.File(h5_path, 'r') as f:
            if 'data' not in f:
                raise KeyError(f"'data' not in h5; top-level: {list(f.keys())}")
            root  = f['data']
            paths = []
            for series_name in sorted(root.keys()):
                if series_name not in allowed:
                    continue
                for epoch_name in sorted(root[series_name].keys()):
                    ep        = root[series_name][epoch_name]
                    has_stim  = ('stimulus' in ep and stimulus_key in ep['stimulus'])
                    has_resp  = ('resp' in ep or 'firing_rates' in ep)
                    if has_stim and has_resp:
                        paths.append(f'{series_name}/{epoch_name}')
            print(f"  Found {len(paths)} epoch(s) in test series "
                  f"{test_series} (stimulus_key='{stimulus_key}')")
            return paths if paths else [f'series_{str(test_series[0]).zfill(3)}/epoch_001']
    except Exception as e:
        print(f"  Warning: could not introspect {h5_path}: {e}")
        return [f'series_{str(test_series[0]).zfill(3)}/epoch_001']


def _split_half_mean(r_mat, n_perm=50, seed=0):

    n = r_mat.shape[0]
    if n < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_perm):
        idx = rng.permutation(n)
        h = n // 2
        a = r_mat[idx[:h]].mean(axis=0)
        b = r_mat[idx[h:2 * h]].mean(axis=0)
        if a.std() > 1e-9 and b.std() > 1e-9:
            vals.append(pearsonr(a, b)[0])
    return float(np.mean(vals)) if vals else np.nan


def compute_and_cache_metrics(name, model_path, h5_path, cache_dir, stimulus_key, test_series, device):

    cache_path = os.path.join(cache_dir, 'metrics.npy')
    if os.path.exists(cache_path):
        print(f"[{name}] Loading cached metrics ({cache_path})")
        m = np.load(cache_path, allow_pickle=True).item()
        print(f"[{name}] {len(m)} neurons")
        return m

    print(f"[{name}] Computing metrics from {model_path}")
    dev   = torch.device(device)
    model = load_model(model_path, device)
    model.eval()
    model.to(dev)

    model.dataset.h5_filepath   = h5_path
    model.dataset.stimulus_key  = stimulus_key

    series_paths = _series_list_from_h5(h5_path, stimulus_key, test_series)
    print(f"[{name}] Found {len(series_paths)} usable epoch(s) "
          f"(stimulus_key='{stimulus_key}')")
    if series_paths:
        print(f"  First: {series_paths[0]}  Last: {series_paths[-1]}")

    epoch_resps  = {}  
    epoch_preds  = {}

    for sp in series_paths:
        try:
            dataset = bopt.dataset_from_model(model, series=[sp])
            resp_d, pred_d, _ = bopt.gather_responses(model, dataset, device=dev)
        except Exception as e:
            print(f"  Skipping {sp}: {e}")
            continue

        for cid in resp_d:
            r = np.asarray(resp_d[cid]).ravel()
            p = np.asarray(pred_d[cid]).ravel()
            if cid not in epoch_resps:
                epoch_resps[cid] = {}
                epoch_preds[cid] = {}
            epoch_resps[cid][sp] = r
            epoch_preds[cid][sp] = p

    metrics = {}
    for cid in epoch_resps:
        sp_keys = list(epoch_resps[cid].keys())
        r_list  = [epoch_resps[cid][sp] for sp in sp_keys]
        p_list  = [epoch_preds[cid][sp] for sp in sp_keys]

        n   = len(r_list)
        T   = min(len(a) for a in r_list)
        r_mat = np.stack([a[:T] for a in r_list])  
        p_mat = np.stack([a[:T] for a in p_list])

        ta, _ = pearsonr(r_mat.mean(axis=0), p_mat.mean(axis=0))

        half = n // 2
        if half > 0:
            sh, _ = pearsonr(r_mat[:half].mean(axis=0),
                             r_mat[half: 2 * half].mean(axis=0))
        else:
            sh = np.nan

        sh_mean = _split_half_mean(r_mat)

        st_rs = [pearsonr(r_mat[i], p_mat[i])[0]
                 for i in range(n)
                 if not np.isnan(r_mat[i]).any() and r_mat[i].std() > 1e-9
                 and p_mat[i].std() > 1e-9]
        st_mean = float(np.mean(st_rs)) if st_rs else np.nan

        per_series = {}
        for i, sp in enumerate(sp_keys):
            r, p = r_list[i], p_list[i]
            if not np.isnan(r).any() and not np.isnan(p).any():
                per_series[sp], _ = pearsonr(r, p)
            else:
                per_series[sp] = np.nan

        metrics[str(cid)] = {
            'trial_avg':         float(ta),
            'split_half':        float(sh),
            'split_half_mean':   sh_mean,
            'single_trial_mean': st_mean,
            'per_series':        per_series,
        }

    os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_path, metrics)
    print(f"[{name}] Saved {len(metrics)} neurons → {cache_path}")

    all_series = sorted({sp for v in metrics.values() for sp in v['per_series']})
    print(f"  Per-series median trial_avg correlation:")
    for sp in all_series:
        vals = [v['per_series'][sp] for v in metrics.values()
                if not np.isnan(v['per_series'].get(sp, np.nan))]
        print(f"    {sp}: median={np.median(vals):.3f}  mean={np.mean(vals):.3f}  n={len(vals)}")

    return metrics


def load_all_metrics(device):
    all_sh, all_ta, all_st, all_shm, all_labels = [], [], [], [], []

    for name, (model_path, h5_path, cache_dir, stimulus_key, test_series) in DATASET_CFG.items():
        m = compute_and_cache_metrics(name, model_path, h5_path, cache_dir, stimulus_key, test_series, device)
        for key, val in m.items():
            all_sh.append(val['split_half'])
            all_ta.append(val['trial_avg'])
            all_st.append(val['single_trial_mean'])
            all_shm.append(val.get('split_half_mean', np.nan))
            all_labels.append(name)

    return (np.array(all_sh), np.array(all_ta), np.array(all_st),
            np.array(all_shm), np.array(all_labels))


def _load_rocks_data(device):
    """
    Faithful port of figone.py's load_rocks_data: run the voltron Rocks model
    over series 2 & 3, epochs 1-10, and vstack per-epoch responses/predictions
    into (n_trials, T) rasters keyed by cluster id. The only change from
    figone.py is overriding model.h5_filepath to the current ROCKS_H5_PATH
    (the path baked in at training time no longer exists).
    """
    import voltron.nn as vnn

    dev   = torch.device(device)
    model = torch.load(ROCKS_MODEL_PATH, map_location=dev, weights_only=False)
    model.eval()
    model.to(dev)

    if not os.path.exists(model.h5_filepath):
        print(f"  Baked-in h5 missing ({model.h5_filepath}); "
              f"falling back to {ROCKS_H5_PATH}")
        model.h5_filepath = ROCKS_H5_PATH
    else:
        print(f"  Using model's baked-in h5: {model.h5_filepath}")

    test_idxs    = [0, -1]
    early_series = [2, 3]

    s1_r, s1_m = {}, {}
    s2_r, s2_m = {}, {}
    for i, series in enumerate(early_series):
        for epoch in range(1, 11):
            test_series  = vnn.get_series(series, epoch)
            test_dataset = vnn.CorticalDataset(
                model.h5_filepath, test_series,
                clusters=model.clusters,
                num_before=model.num_before,
                num_after=model.num_after,
                stimulus_key=model.stimulus_key,
                start_idx=test_idxs[0], end_idx=test_idxs[1],
            )
            responses, predictions, _ = vnn.gather_responses(model, test_dataset, dev)
            print(f"  Series {series}, epoch {epoch}")

            target   = s1_r if i == 0 else s2_r
            target_m = s1_m if i == 0 else s2_m

            if not target:
                for (key, item), (_, item1) in zip(responses.items(), predictions.items()):
                    target[key]   = item
                    target_m[key] = item1
            else:
                for (key, item), (_, item1) in zip(responses.items(), predictions.items()):
                    target[key]   = np.vstack((target[key], item))
                    target_m[key] = np.vstack((target_m[key], item1))

    return s1_r, s1_m


def get_neuron_120(device):
    cache_resp  = os.path.expanduser('~/Science_OMS_Figs_Rocks/neuron_120_resp.npy')
    cache_model = os.path.expanduser('~/Science_OMS_Figs_Rocks/neuron_120_model.npy')

    if os.path.exists(cache_resp) and os.path.exists(cache_model):
        print("Loading neuron 120 naturalistic data from cache...")
        return np.load(cache_resp), np.load(cache_model)

    print("Cache not found — loading Rocks model for example neuron...")
    if not os.path.exists(ROCKS_MODEL_PATH) or not os.path.exists(ROCKS_H5_PATH):
        print(f"  Rocks model/h5 not available "
              f"(model={ROCKS_MODEL_PATH}, h5={ROCKS_H5_PATH}) — "
              f"example-neuron panels (D/E) will show 'data not found'.")
        return None, None

    try:
        ens_r, ens_m = _load_rocks_data(device)
    except Exception as e:
        print(f"  Could not compute Rocks example neuron ({e}) — "
              f"example-neuron panels (D/E) will show 'data not found'.")
        return None, None

    key = None
    for cand in (EXAMPLE_NEURON, str(EXAMPLE_NEURON), int(EXAMPLE_NEURON)):
        if cand in ens_r:
            key = cand
            break
    if key is None:
        print(f"ERROR: Neuron {EXAMPLE_NEURON} not found in Rocks responses. "
              f"(available keys: {list(ens_r)[:12]})")
        return None, None

    resp       = ens_r[key]
    model_pred = ens_m[key]

    os.makedirs(os.path.expanduser('~/Science_OMS_Figs_Rocks'), exist_ok=True)
    np.save(cache_resp,  resp)
    np.save(cache_model, model_pred)
    print(f"  Cached neuron {EXAMPLE_NEURON}.")
    return resp, model_pred


def compute_sta(neuron_id, n_lags=STA_N_LAGS):
    cache_path = os.path.expanduser(f'~/Science_OMS_Figs_Rocks/neuron_{neuron_id}_sta.npy')
    if os.path.exists(cache_path):
        sta = np.load(cache_path)
        best_lag = np.argmax([np.max(np.abs(sta[l])) for l in range(sta.shape[0])])
        return sta, best_lag

    with h5py.File(ROCKS_H5_PATH, 'r') as f:
        stim   = np.array(f[f'{WN_SERIES}/{WN_EPOCH}/pm'])
        spikes = np.array(f[f'{WN_SERIES}/{WN_EPOCH}/binned_spikes/{neuron_id}'])

    n_frames, h, w = stim.shape
    stim_flat = stim.reshape(n_frames, h * w).astype(np.float32).T
    stim_flat -= stim_flat.mean(axis=1, keepdims=True)
    spikes = spikes.astype(np.float32)

    sta = np.zeros((n_lags, h, w), dtype=np.float32)
    for lag in range(n_lags):
        s  = stim_flat[:, :n_frames - lag] if lag > 0 else stim_flat
        sp = spikes[lag:]                    if lag > 0 else spikes
        n_sp = sp.sum()
        if n_sp > 0:
            sta[lag] = (s @ sp / n_sp).reshape(h, w)

    os.makedirs(os.path.expanduser('~/Science_OMS_Figs_Rocks'), exist_ok=True)
    np.save(cache_path, sta)
    best_lag = np.argmax([np.max(np.abs(sta[l])) for l in range(sta.shape[0])])
    return sta, best_lag


def compute_model_gradient(neuron_id, device, n_samples=2000):
    cache_path = os.path.expanduser(f'~/Science_OMS_Figs_Rocks/neuron_{neuron_id}_gradient.npy')
    if os.path.exists(cache_path):
        return np.load(cache_path)

    dev   = torch.device(device)
    model = load_model(ROCKS_MODEL_PATH, device)
    model.eval()
    model.to(dev)

    cluster_list = list(model.dataset.which_clusters)
    try:
        unit_idx = cluster_list.index(int(neuron_id))
    except ValueError:
        unit_idx = cluster_list.index(neuron_id)

    with h5py.File(ROCKS_H5_PATH, 'r') as f:
        stim = np.array(f[f'{WN_SERIES}/{WN_EPOCH}/pm']).astype(np.float32)

    n_frames, h, w = stim.shape
    n_ch = model.dataset.window

    rng  = np.random.default_rng(42)
    idxs = rng.choice(np.arange(n_ch, n_frames),
                      size=min(n_samples, n_frames - n_ch), replace=False)

    grad_accum   = np.zeros((h, w), dtype=np.float64)
    weight_accum = 0.0

    for idx in idxs:
        inp = torch.tensor(stim[idx - n_ch: idx], dtype=torch.float32,
                           device=dev).unsqueeze(0)
        inp.requires_grad_(True)
        out = model(inp)
        act = (out[0, unit_idx] if out.dim() == 2
               else out[0, unit_idx, out.shape[2] // 2] if out.dim() == 3
               else out.flatten()[unit_idx])
        if act.item() <= 0:
            continue
        model.zero_grad()
        act.backward()
        grad         = inp.grad.detach().cpu().numpy().squeeze()
        wt           = act.item()
        grad_accum  += np.abs(grad[-1]) * wt
        weight_accum += wt

    grad_rf = grad_accum / weight_accum if weight_accum > 0 else grad_accum
    os.makedirs(os.path.expanduser('~/Science_OMS_Figs_Rocks'), exist_ok=True)
    np.save(cache_path, grad_rf)
    return grad_rf

def make_figure(device='cuda:1', sigma=SMOOTH_SIGMA):
    os.makedirs(FIG_DIR, exist_ok=True)

    sh, ta, st, shm, labels = load_all_metrics(device)

    n_total = len(ta)
    print(f"\nNaN breakdown (out of {n_total} total neurons):")
    print(f"  trial_avg NaN:      {np.isnan(ta).sum()}")
    print(f"  split_half NaN:     {np.isnan(sh).sum()}")
    print(f"  split_half_mean NaN:{np.isnan(shm).sum()}")
    print(f"  single_trial NaN:   {np.isnan(st).sum()}")

    valid = ~np.isnan(ta)
    sh, ta, st, shm, labels = sh[valid], ta[valid], st[valid], shm[valid], labels[valid]
    print(f"Total neurons (trial_avg valid): {valid.sum()}")

    #Exclude poor performing cells.
    keep = ((np.nan_to_num(shm, nan=-np.inf) > 0.1) |
            (np.nan_to_num(ta,  nan=-np.inf) > 0.1))
    n_before = len(ta)
    sh, ta, st, shm, labels = sh[keep], ta[keep], st[keep], shm[keep], labels[keep]
    print(f"Reliability gate (split_half_mean>0.1 OR trial_avg>0.1): "
          f"kept {keep.sum()} / {n_before}")
    for name in MOUSE_STYLE:
        n = (labels == name).sum()
        print(f"  {name}: {n}")

    # Rocks example neuron
    rocks_cache   = os.path.join(DATASET_CFG['Rocks'][2], 'metrics.npy')
    rocks_metrics = np.load(rocks_cache, allow_pickle=True).item()
    m120          = rocks_metrics.get(EXAMPLE_NEURON, rocks_metrics.get(int(EXAMPLE_NEURON), None))
    resp_120, model_120 = get_neuron_120(device)

    # Pre-computed RFs
    _rf_npz = os.path.expanduser(
        '~/rf_mapping/wn_rf_clustering/updated_charmander_phase1_all_cells.npz')
    RF_CELL_IDX = 9

    def _peak_frame(stack):
        return int(np.abs(stack).max(axis=(1, 2)).argmax())

    def _norm_signed(img):
        v = float(np.abs(img).max())
        return img / v if v > 1e-10 else img

    try:
        _z        = np.load(_rf_npz, allow_pickle=True)
        _bio      = _z['bio_stas'][RF_CELL_IDX]     
        _mdl      = _z['model_stas'][RF_CELL_IDX]
        sta          = _norm_signed(_bio[_peak_frame(_bio)])   
        grad_rf_sm   = _norm_signed(_mdl[_peak_frame(_mdl)])   
        _vmax_shared = 1.0                                     
        _has_rf = True
        print(f"  Panel E RFs: cell {RF_CELL_IDX} "
              f"(cluster {int(_z['cluster_ids'][RF_CELL_IDX])}) from {_rf_npz}")
    except Exception as e:
        print(f"  RF npz not found ({e}) — panels E will be blank")
        sta = grad_rf_sm = None
        _vmax_shared = 1.0
        _has_rf = False


    fig = plt.figure(figsize=(20, 15))
    gs  = fig.add_gridspec(4, 10, hspace=0.5, wspace=0.35,
                           height_ratios=[1, 1, 1, 1])


    scatter_axes = [
        fig.add_subplot(gs[0:2, 0:4]),   
        fig.add_subplot(gs[2:4, 0:4]),   
    ]
    scatter_configs = [
        (shm, ta, "Split-half reliability", "Trial-averaged r"),
        (shm, st, "Split-half reliability", "Single-trial r"),
    ]

    for ax, (xdata, ydata, xlab, ylab) in zip(scatter_axes, scatter_configs):
        for name, style in MOUSE_STYLE.items():
            mask = labels == name
            if not mask.any():
                continue
            ax.scatter(xdata[mask], ydata[mask], s=40, alpha=0.65,
                       c=style['color'], marker=style['marker'],
                       edgecolors='black', linewidths=0.8)
        lims = [-0.3, 1.0]
        ax.plot(lims, lims, 'k--', linewidth=0.8, alpha=0.4)
        ax.set_xlabel(xlab, fontsize=LABEL_SIZE)
        ax.set_ylabel(ylab, fontsize=LABEL_SIZE)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=TICK_SIZE)

    scatter_axes[0].text(-0.18, 1.08, 'A', transform=scatter_axes[0].transAxes,
                         fontsize=PANEL_LABEL_SIZE, fontweight='bold', va='top')

    ax_rm = fig.add_subplot(gs[0, 4:10])
    ax_rm.text(-0.08, 1.18, 'B', transform=ax_rm.transAxes,
               fontsize=PANEL_LABEL_SIZE, fontweight='bold', va='top')

    if resp_120 is not None and model_120 is not None and m120 is not None:
        from matplotlib.ticker import FuncFormatter
        _one_indexed = FuncFormatter(lambda x, _: str(int(x) + 1))

        ax_rm.imshow(model_120, aspect='auto', cmap='Blues', interpolation='none')
        ax_rm.yaxis.set_major_formatter(_one_indexed)
        ax_rm.set_ylabel("Trial", fontsize=LABEL_SIZE)
        ax_rm.set_title("Model Raster", fontsize=LABEL_SIZE, fontweight='bold')
        ax_rm.tick_params(labelsize=TICK_SIZE)
        ax_rm.set_xticklabels([])

        ax_rn = fig.add_subplot(gs[1, 4:10])
        ax_rn.imshow(resp_120, aspect='auto', cmap='Blues', interpolation='none')
        ax_rn.yaxis.set_major_formatter(_one_indexed)
        ax_rn.set_ylabel("Trial", fontsize=LABEL_SIZE)
        ax_rn.set_title("Neuron Raster", fontsize=LABEL_SIZE, fontweight='bold')
        ax_rn.tick_params(labelsize=TICK_SIZE)
        ax_rn.set_xticklabels([])

        ax_tr = fig.add_subplot(gs[2, 4:10])
        avg_resp  = gaussian_filter1d(resp_120.mean(axis=0).astype(float),  sigma)
        avg_model = gaussian_filter1d(model_120.mean(axis=0).astype(float), sigma)
        ax_tr.plot(avg_model, color='red',   linewidth=2, label='Model')
        ax_tr.plot(avg_resp,  color='black', linewidth=2, label='Neuron')
        ax_tr.set_ylabel("Firing rate", fontsize=LABEL_SIZE)
        ax_tr.set_title(
            f"Trial-Averaged | r={m120['trial_avg']:.3f} | Split-half={m120['split_half']:.3f}",
            fontsize=LABEL_SIZE - 1, fontweight='bold')
        ax_tr.tick_params(labelsize=TICK_SIZE)
        ax_tr.legend(frameon=False, fontsize=LEGEND_SIZE, loc='upper right')
        ax_tr.set_xticklabels([])

        ax_sta  = fig.add_subplot(gs[3, 4:7])
        ax_grad = fig.add_subplot(gs[3, 7:10])
        ax_sta.text(-0.15, 1.15, 'C', transform=ax_sta.transAxes,
                    fontsize=PANEL_LABEL_SIZE, fontweight='bold', va='top')

        if _has_rf:
            # aspect='auto' lets each RF fill its full cell (the RFs are ~76x116
            # and would otherwise sit small inside a square-ish box).
            ax_sta.imshow(sta, cmap='RdBu_r', vmin=-_vmax_shared, vmax=_vmax_shared,
                          interpolation='nearest', aspect='auto')
            ax_sta.set_title("Neuron RF (STA)", fontsize=LABEL_SIZE - 1, fontweight='bold')
            ax_grad.imshow(grad_rf_sm, cmap='RdBu_r', vmin=-_vmax_shared, vmax=_vmax_shared,
                           interpolation='nearest', aspect='auto')
            ax_grad.set_title("Model RF (STA)", fontsize=LABEL_SIZE - 1, fontweight='bold')
        else:
            for ax in (ax_sta, ax_grad):
                ax.text(0.5, 0.5, 'RF data not found', transform=ax.transAxes,
                        ha='center', va='center', fontsize=LABEL_SIZE - 2, color='gray')
        ax_sta.set_xticks([]); ax_sta.set_yticks([])
        ax_grad.set_xticks([]); ax_grad.set_yticks([])

    else:
        for row in range(4):
            ax = fig.add_subplot(gs[row, 4:10]) if row > 0 else ax_rm
            ax.text(0.5, 0.5, f'Neuron {EXAMPLE_NEURON} data not found',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=LABEL_SIZE, color='gray')
            ax.set_xticks([]); ax.set_yticks([])

    out_stem = os.path.join(FIG_DIR, 'figure_model_performance_v2')
    fig.savefig(f"{out_stem}.png", dpi=DPI, bbox_inches='tight', facecolor='white')
    fig.savefig(f"{out_stem}.pdf", dpi=DPI, bbox_inches='tight', facecolor='white')
    fig.savefig(f"{out_stem}.svg", bbox_inches='tight', facecolor='white')
    print(f"\nSaved: {out_stem}.png / .pdf / .svg")
    plt.close(fig)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Composite model performance figure v2')
    parser.add_argument('--device', type=str,   default='cuda:1')
    parser.add_argument('--sigma',  type=float, default=SMOOTH_SIGMA)
    args = parser.parse_args()

    make_figure(device=args.device, sigma=args.sigma)
