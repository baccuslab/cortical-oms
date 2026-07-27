

import os, sys, argparse, warnings, pickle
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

# ── bopt / voltron import paths  (mirrors dyballa_oms_manifold.py) ───────────
sys.path.insert(0, os.path.expanduser("~/bopt"))
sys.path.insert(0, os.path.expanduser("~/javier_oms/foghorn_imports/voltron"))
sys.path.insert(0, os.path.expanduser("~/voltron"))
sys.path.insert(0, os.path.expanduser("~/oh_omsi/model_defs"))
sys.path.insert(0, os.path.expanduser("~/linear_probe_pkg"))
sys.path.insert(0, os.path.expanduser("~/linear_probe_pkg/handoff/model_defs"))
sys.path.insert(0, os.path.expanduser("~/linear_probe_pkg/handoff"))

for _d in (os.path.expanduser("~/retinal/model_defs"),
           os.path.expanduser("~/linear_probe_pkg/model_defs"),
           os.path.expanduser("~/fc2fullyconv_handoff"),
           os.path.expanduser("~/fc2fullyconv_handoff/model_defs")):
    if os.path.isdir(_d):
        sys.path.insert(0, _d)

try:
    import shifted_model   
    import models         
except Exception as _e:
    print(f"  [import] shifted_model/models not loaded ({type(_e).__name__}: "
          f"{_e}); fine for non-dragon presets, but a dragon/ns1child unpickle "
          f"may fail at find_class.", flush=True)

try:
    import fc_to_fconv   # noqa: F401  (NS1Population, the frozen child)
    import probe_models  # noqa: F401  (probe classes; self-binds to __main__)
except Exception as _e:
    print(f"  [import] fc_to_fconv/probe_models not loaded ({type(_e).__name__}: "
          f"{_e}); ns1child/dragon probes will fail to unpickle.", flush=True)

try:
    import dragon_retina_fullyconv_child   # noqa: F401
except Exception as _e:
    print(f"  [import] dragon_retina_fullyconv_child not loaded "
          f"({type(_e).__name__}: {_e}); the kizaru_dragon_* presets will fail "
          f"to unpickle. Put dragon_retina_fullyconv_child.py on sys.path "
          f"(found via: find ~ -name dragon_retina_fullyconv_child.py).",
          flush=True)

import torch.nn.functional as _F
class RetinalCortex3Conv(nn.Module):
    def __init__(self, retinal_trunk=None, n_cortical_cells=1, target_h=100,
                 target_w=100, in_channels=9, in_hw=(29, 29)):
        super().__init__()
        self.target_h = target_h; self.target_w = target_w
        self.backbone = retinal_trunk if retinal_trunk is not None else nn.Identity()
        self.cortical_extension = nn.Identity()
        self.cortical_readout = nn.Identity()
    def forward(self, x):
        B, T, H, W = x.shape
        if H != self.target_h or W != self.target_w:
            x = x.reshape(B * T, 1, H, W)
            x = _F.interpolate(x, size=(self.target_h, self.target_w),
                               mode="bilinear", align_corners=False)
            x = x.reshape(B, T, self.target_h, self.target_w)
        fmap = self.backbone(x)
        z = self.cortical_extension(fmap)
        return self.cortical_readout(z)

class RetinalLinearProbeLinearOnly(nn.Module):
    def __init__(self, retinal_trunk=None, n_cortical_cells=1,
                 target_h=100, target_w=100):
        super().__init__()
        self.target_h = target_h; self.target_w = target_w
        self.backbone = retinal_trunk if retinal_trunk is not None else nn.Identity()
        self.linear_head = nn.Linear(1, n_cortical_cells)
    def forward(self, x):
        B, T, H, W = x.shape
        if H != self.target_h or W != self.target_w:
            x = x.reshape(B * T, 1, H, W)
            x = _F.interpolate(x, size=(self.target_h, self.target_w),
                               mode="bilinear", align_corners=False)
            x = x.reshape(B, T, self.target_h, self.target_w)
        fmap = self.backbone(x)
        return self.linear_head(fmap.mean(dim=(2, 3)))

try:
    import tensorly as tl
    from tensorly.decomposition import non_negative_parafac
    try:
        tl.set_backend("pytorch")
        _HAS_TL_TORCH = True
    except Exception:
        tl.set_backend("numpy")
        _HAS_TL_TORCH = False
    _HAS_TENSORLY = True
except ImportError:
    from sklearn.decomposition import NMF as _NMF
    _HAS_TENSORLY = False
    _HAS_TL_TORCH = False

DEFAULT_MODEL = "/home/javiercw/cortical/goldroger_gamma_full_cell.pt"
DEFAULT_H5    = "/home/javiercw/javier_oms/GolDRoger_platinum_50hz_reconstructed.h5"

_GR_H5    = "/home/javiercw/javier_oms/GolDRoger_platinum_50hz_reconstructed.h5"
_KIZ_H5   = "/home/javiercw/javier_oms/kizaru_platinum_50hz_reconstructed.h5"
_CHARM_H5 = "/home/javiercw/javier_oms/charmander_diamond_50hz_reconstructed.h5"
_NS1_H5     = "/home/javiercw/retinal/charmander_30hz_366x366_reconstructed_retina_plus.h5"
_UPD_NS1_H5 = "/home/javiercw/retinal/charmander_youssef_30hz_reconstructed_retina_plus_new.h5"
_ROCKS_H5 = "/home/javiercw/javier_oms/iota_rocks_50hz.h5"

PRESETS = {
    "goldroger_full": {
        "model":      "/home/javiercw/cortical/goldroger_gamma_full_cell.pt",
        "h5":         _GR_H5,
        "out":        os.path.expanduser("~/javier_oms/goldroger_gamma_full_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/goldroger_gamma_full_manifold_cache.pkl"),
        "model_name": "goldroger_gamma_full",
    },
    "goldroger_select": {
        "model":      "/home/javiercw/cortical/goldroger_gamma_select_cell.pt",
        "h5":         _GR_H5,
        "out":        os.path.expanduser("~/javier_oms/goldroger_gamma_select_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/goldroger_gamma_select_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/goldroger_gamma_select_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/goldroger_gamma_select_oms_percond.pkl"),
        "model_name": "goldroger_gamma_select",
    },
    "kizaru_full": {
        "model":      "/home/javiercw/cortical/kizaru_gamma_full_cell.pt",
        "h5":         _KIZ_H5,
        "out":        os.path.expanduser("~/javier_oms/kizaru_gamma_full_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/kizaru_gamma_full_manifold_cache.pkl"),
        "model_name": "kizaru_gamma_full",
    },
    "kizaru_select": {
        "model":      "/home/javiercw/cortical/kizaru_gamma_select_cell.pt",
        "h5":         _KIZ_H5,
        "out":        os.path.expanduser("~/javier_oms/kizaru_gamma_select_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/kizaru_gamma_select_manifold_cache.pkl"),
        "model_name": "kizaru_gamma_select",
    },

    "gamma_d3": {
        "model":      "/home/javiercw/javier_oms/models/sweep_kizaru/gamma_d3/best_model.pt",
        "h5":         _KIZ_H5,
        "out":        os.path.expanduser("~/javier_oms/gamma_d3_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/gamma_d3_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/gamma_d3_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/gamma_d3_oms_percond.pkl"),
        "model_name": "gamma_d3",
        "rf_snr_min": 4.0,
    },
    "updated_charmander": {
        "model":      "/home/javiercw/cortical/updated_charmander.pt",
        "h5":         _CHARM_H5,
        "out":        os.path.expanduser("~/javier_oms/updated_charmander_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/updated_charmander_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/updated_charmander_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/updated_charmander_oms_percond.pkl"),
        "model_name": "updated_charmander",
    },

    "rocks": {
        "model":      "/home/javiercw/cortical/rocks_epoch_95.pt",
        "h5":         _ROCKS_H5,
        "out":        os.path.expanduser("~/javier_oms/rocks_epoch_95_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/rocks_epoch_95_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/rocks_epoch_95_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/rocks_epoch_95_oms_percond.pkl"),
        "model_name": "rocks_epoch_95",
        "loader":     "voltron",
        "n_grad":     1098,
    },

    "ns1": {
        "model":      "/home/javiercw/retinal/best_ns1_model.pt",
        "h5":         _NS1_H5,
        "out":        os.path.expanduser("~/javier_oms/best_ns1_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/best_ns1_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/best_ns1_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/best_ns1_oms_percond.pkl"),
        "model_name": "best_ns1_model",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },

    "updated_ns1": {
        "model":      "/home/javiercw/retinal/updated_ns1_model.pt",
        "h5":         _UPD_NS1_H5,
        "out":        os.path.expanduser("~/javier_oms/updated_ns1_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/updated_ns1_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/updated_ns1_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/updated_ns1_oms_percond.pkl"),
        "model_name": "updated_ns1_model",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },

    "oh_retinal": {
        "model":      os.path.expanduser("~/oh_omsi/oh_retinal.pt"),
        "h5":         None,
        "out":        os.path.expanduser("~/javier_oms/oh_retinal_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/oh_retinal_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/oh_retinal_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/oh_retinal_oms_percond.pkl"),
        "model_name": "oh_retinal",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },
    "updated_oh_retina": {
        "model":      os.path.expanduser("~/oh_omsi/updated_oh_retina.pt"),
        "h5":         None,
        "out":        os.path.expanduser("~/javier_oms/updated_oh_retina_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/updated_oh_retina_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/updated_oh_retina_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/updated_oh_retina_oms_percond.pkl"),
        "model_name": "updated_oh_retina",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },
    "cortex3": {
        "model":      os.path.expanduser(
            "~/javier_oms/models/retinal_linear_probe/best_retinal_cortex_3conv.pt"),
        "h5":         None,
        "out":        os.path.expanduser("~/javier_oms/cortex3_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/cortex3_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/cortex3_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/cortex3_oms_percond.pkl"),
        "model_name": "cortex3",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },

    "oh_3conv": {
        "model":      os.path.expanduser(
            "~/javier_oms/10ch_oh/models/updated_best_retinal_cortex_3conv.pt"),
        "h5":         None,
        "out":        os.path.expanduser("~/javier_oms/oh_3conv_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/oh_3conv_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/oh_3conv_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/oh_3conv_oms_percond.pkl"),
        "model_name": "oh_3conv",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },
    "oh_probe": {
        "model":      os.path.expanduser(
            "~/javier_oms/10ch_oh/models/best_retinal_linear_probe_linear_only.pt"),
        "h5":         None,
        "out":        os.path.expanduser("~/javier_oms/oh_probe_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/oh_probe_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/oh_probe_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/oh_probe_oms_percond.pkl"),
        "model_name": "oh_probe",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },

    "kizaru_dragon_probe": {
        "model":      "/home/javiercw/javier_oms/models/retinal_linear_probe/"
                      "best_retinal_linear_probe_ns1child_kizaru_dragon.pt",
        "h5":         None,
        "out":        os.path.expanduser("~/javier_oms/kizaru_dragon_probe_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/kizaru_dragon_probe_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/kizaru_dragon_probe_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/kizaru_dragon_probe_oms_percond.pkl"),
        "model_name": "kizaru_dragon_probe",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },
    "kizaru_dragon_cortex3": {
        "model":      "/home/javiercw/javier_oms/models/retinal_linear_probe/"
                      "best_retinal_cortex_3conv_ns1child_kizaru_dragon.pt",
        "h5":         None,
        "out":        os.path.expanduser("~/javier_oms/kizaru_dragon_cortex3_rf_manifold.pdf"),
        "cache":      os.path.expanduser("~/javier_oms/kizaru_dragon_cortex3_manifold_cache.pkl"),
        "oms_out":    os.path.expanduser("~/javier_oms/kizaru_dragon_cortex3_oms_percond.pkl"),
        "oms_in":     os.path.expanduser("~/javier_oms/kizaru_dragon_cortex3_oms_percond.pkl"),
        "model_name": "kizaru_dragon_cortex3",
        "dyballa_24": {"center": 0, "mismatch": 90},
    },
}

NTF_RANK            = 12
OG_MODEL            = os.path.expanduser(
    "~/javier_oms/foghorn_imports/cortical/goldroger_epoch_95.pt")
OG_NTF_RANK         = 16   # Whitney: 2×ID~7 ≈ 14 → need rank ≥ 14
OG_DIFFMAP_N_COMP   = 14
NTF_MAX_ITER        = 200
NTF_TOL             = 1e-4
IAN_K               = 10
DIFFMAP_N_COMP      = 8
DIFFMAP_ALPHA       = 0.5
LID_K               = 15
MIN_UNIT_VAR        = 1e-6
LAYER_BATCH         = 256
MAX_UNITS_PER_LAYER = 4096

NUM_FRAMES    = 900
NUM_GRAY      = 50
JITTER_MAG    = 15
TEMPORAL_FREQ = 20
SEED_BASE     = 42
CENTER_RADIUS = 20      

MANIFOLD_ORI_PAIRS = [(c, s) for c in [0, 45, 90, 135] for s in [0, 45, 90, 135]]  # 16 pairs, match biology
MANIFOLD_SFS       = [0.07]   

DYBALLA_24_DEFAULT_CENTER   = 90    
DYBALLA_24_DEFAULT_MISMATCH = 135

QRO_ORI_PAIRS = [(c, s) for c in [0, 45, 90, 135] for s in [0, 45, 90, 135]]
QRO_SFS       = [0.02, 0.04]
QRO_OUTPUT_CENTER_ORI   = [0, 45, 90, 135]
QRO_OUTPUT_SURROUND_ORI = [0, 45, 90, 135]
QRO_OUTPUT_SFS          = [0.02, 0.04]
DYBALLA_SFS                 = [0.07]   
DYBALLA_OUTPUT_SFS          = [0.07]

DYBALLA_ORI_PAIRS           = [(DYBALLA_24_DEFAULT_CENTER, DYBALLA_24_DEFAULT_CENTER),
                               (DYBALLA_24_DEFAULT_CENTER, DYBALLA_24_DEFAULT_MISMATCH)]
DYBALLA_OUTPUT_CENTER_ORI   = [DYBALLA_24_DEFAULT_CENTER]
DYBALLA_OUTPUT_SURROUND_ORI = [DYBALLA_24_DEFAULT_CENTER, DYBALLA_24_DEFAULT_MISMATCH]

OUTPUT_SFS          = [0.02, 0.04, 0.06]
OUTPUT_CENTER_ORI   = [0, 45, 90, 135]       
OUTPUT_SURROUND_ORI = [0, 45, 90, 135]      

SELECTED_CELLS = [
    (11, 57),  (28, 121), (53, 199),  (83, 285),  (85, 291),  (87, 295),
    (113, 398),(117, 422),(118, 425), (123, 442), (129, 480), (130, 482),
    (139, 548),(140, 550),(141, 551), (142, 559), (143, 560), (145, 580),
    (146, 586),(147, 590),(148, 591), (153, 617), (156, 624), (157, 625),
    (159, 645),(160, 655),(161, 658), (162, 661), (166, 696), (173, 733),
    (176, 744),(177, 748),
]


def log(msg): print(msg, flush=True)

def get_model_info(model):
    """Extract window/height/width/num_cells from a voltron or bopt model."""
    if hasattr(model, "window") and hasattr(model, "height"):
        if hasattr(model, "clusters"):
            clusters = list(model.clusters)
        elif hasattr(model, "which_clusters"):
            clusters = list(model.which_clusters)
        else:
            clusters = list(range(model.num_cells))
        return {
            "window":     model.window,
            "height":     model.height,
            "width":      model.width,
            "num_cells":  model.num_cells,
            "num_before": getattr(model, "num_before", model.window // 2),
            "clusters":   clusters,
            "stim_key":   getattr(model, "stimulus_key", "static"),
            "framework":  "voltron",
            # rocks-only extras (None if absent): training-time series list and
            # global z-score stats used by the voltron STA loader.
            "series":     list(getattr(model, "series", []) or []) or None,
            "z_stats":    (list(model.z_stats) if hasattr(model, "z_stats")
                           else None),
            "identity_clusters": False,
        }
    elif hasattr(model, "dataset"):
        ds = model.dataset
        wc = getattr(ds, "which_clusters", None)
        if wc is None:
            wc = getattr(ds, "which_retina_cells", None)
        n_cells = (ds.num_cells if hasattr(ds, "num_cells")
                   else (len(wc) if wc is not None else 0))
        identity_clusters = False
        if wc is None:
            wc = list(range(n_cells))
            identity_clusters = True
            log(f"  [get_model_info] which_clusters and which_retina_cells "
                f"both None — using identity row mapping [0..{n_cells-1}]. "
                f"STA step will be skipped (cluster-ID lookup not resolvable).")
        return {
            "window":     ds.window,
            "height":     ds.height,
            "width":      ds.width,
            "num_cells":  n_cells,
            "num_before": ds.num_before,
            "clusters":   list(wc),
            "stim_key":   getattr(ds, "stimulus_key", "static"),
            "framework":  "bopt",
            "series":     None,
            "z_stats":    None,
            "identity_clusters": identity_clusters,
        }
    elif hasattr(model, "inner") and hasattr(model.inner, "readout"):
        readout = model.inner.readout
        n_cells = int(readout.n_cells)
        first_conv = None
        for m in model.inner.trunk.modules():
            if isinstance(m, nn.Conv2d):
                first_conv = m
                break
        window = int(first_conv.in_channels) if first_conv is not None else 30
        return {
            "window":     window,
            "height":     100,
            "width":      100,
            "num_cells":  n_cells,
            "num_before": window // 2,
            "clusters":   list(range(n_cells)),
            "stim_key":   "static",
            "framework":  "onehot",
            "series":     None,
            "z_stats":    None,
            "identity_clusters": True,
        }
    elif hasattr(model, "cortical_extension") and hasattr(model, "backbone"):
        first_conv = None
        for m in model.backbone.modules():
            if isinstance(m, nn.Conv2d):
                first_conv = m
                break
        window = int(first_conv.in_channels) if first_conv is not None else 30
        # n_cells = final Linear out_features
        last_lin = None
        for m in model.modules():
            if isinstance(m, nn.Linear):
                last_lin = m
        n_cells = int(last_lin.out_features) if last_lin is not None else 0
        return {
            "window":     window,
            "height":     int(getattr(model, "target_h", 100)),
            "width":      int(getattr(model, "target_w", 100)),
            "num_cells":  n_cells,
            "num_before": window // 2,
            "clusters":   list(range(n_cells)),
            "stim_key":   "static",
            "framework":  "cortex3",
            "series":     None,
            "z_stats":    None,
            "identity_clusters": True,
        }
    elif hasattr(model, "linear_head") and hasattr(model, "backbone"):
        first_conv = None
        for m in model.backbone.modules():
            if isinstance(m, nn.Conv2d):
                first_conv = m
                break
        window = int(first_conv.in_channels) if first_conv is not None else 30
        n_cells = int(model.linear_head.out_features)
        return {
            "window":     window,
            "height":     int(getattr(model, "target_h", 100)),
            "width":      int(getattr(model, "target_w", 100)),
            "num_cells":  n_cells,
            "num_before": window // 2,
            "clusters":   list(range(n_cells)),
            "stim_key":   "static",
            "framework":  "probe",
            "series":     None,
            "z_stats":    None,
            "identity_clusters": True,
        }
    raise ValueError("Unknown model framework — cannot extract metadata")

def find_wn_series(h5_path):
    entries = []
    with h5py.File(h5_path, "r") as f:
        for sk in sorted(f["data"].keys()):
            for ek in sorted(f["data"][sk].keys()):
                ep = f["data"][sk][ek]
                if ep.attrs.get("stim_type", "") == "white_noise":
                    entries.append((sk, ek))
    return entries


def compute_stas_from_h5(h5_path, cluster_ids, num_before, num_after, stim_key="static"):
    """Pool STAs over all white-noise series; returns (n_cells, window, H, W) float32."""
    window = num_before + num_after
    wn_series = find_wn_series(h5_path)
    if not wn_series:
        raise RuntimeError(f"No white_noise series found in {h5_path}")
    log(f"  White-noise series found: {wn_series}")

    with h5py.File(h5_path, "r") as f:
        all_cluster_ids = list(f["meta"]["cluster_ids"][:])
    try:
        row_idxs = [all_cluster_ids.index(cid) for cid in cluster_ids]
    except ValueError as e:
        raise RuntimeError(f"Cluster ID lookup failed: {e}\n"
                           f"  which_clusters: {cluster_ids}\n"
                           f"  meta/cluster_ids[:20]: {all_cluster_ids[:20]}")

    n_cells = len(cluster_ids)
    stas_accum   = np.zeros((n_cells,), dtype=object)
    weight_accum = np.zeros(n_cells)
    h_out = w_out = None

    for sk, ek in wn_series:
        with h5py.File(h5_path, "r") as f:
            ep = f["data"][sk][ek]
            fr_shape = ep["firing_rates"].shape
            if max(row_idxs) >= fr_shape[0]:
                log(f"  {sk}/{ek} — skip (firing_rates rows={fr_shape[0]}, need ≥{max(row_idxs)+1})")
                continue

            avail = list(ep["stimulus"].keys())
            use_key = stim_key if stim_key in avail else avail[0]
            if use_key != stim_key:
                log(f"    WARNING: '{stim_key}' missing; using '{use_key}'")

            stim_raw = ep["stimulus"][use_key][:]
            if stim_raw.ndim == 4:
                stim = stim_raw.astype(np.float32).mean(axis=-1)
            else:
                stim = stim_raw.astype(np.float32)
            stim = (stim - stim.mean()) / (stim.std() + 1e-8)
            T, H, W = stim.shape
            if h_out is None:
                h_out, w_out = H, W
                for i in range(n_cells):
                    stas_accum[i] = np.zeros((window, H, W), dtype=np.float64)

            fr = ep["firing_rates"][row_idxs, :]

        log(f"  {sk}/{ek}: stim {stim.shape}  fr {fr.shape}")
        for t in range(num_before, T - num_after):
            frame_win = stim[t - num_before: t + num_after]
            for i in range(n_cells):
                r = fr[i, t]
                if r > 0:
                    stas_accum[i] += r * frame_win
                    weight_accum[i] += r

    for i in range(n_cells):
        if weight_accum[i] > 0:
            stas_accum[i] /= weight_accum[i]

    stas = np.stack([stas_accum[i] for i in range(n_cells)]).astype(np.float32)
    log(f"  STA spike counts: min={weight_accum.min():.0f}  "
        f"max={weight_accum.max():.0f}  mean={weight_accum.mean():.0f}")
    return stas, weight_accum.tolist(), h_out, w_out


def compute_stas_from_h5_rocks(h5_path, series, cluster_ids,
                               num_before, num_after,
                               stim_key="pm", z_stats=(128, 32),
                               chunk=512):

    window = num_before + num_after
    n_cells = len(cluster_ids)
    z_mean, z_std = float(z_stats[0]), float(z_stats[1])

    stas_accum   = None
    weight_accum = np.zeros(n_cells, dtype=np.float64)
    h_out = w_out = None

    with h5py.File(h5_path, "r") as f:
        root_prefix = ("data/" if "data" in f
                       and "series_001" in f.get("data", {}) else "")
        log(f"  H5 root_prefix: '{root_prefix}'   (voltron layout)")

        for sk_ek in series:
            stim_path = f"{root_prefix}{sk_ek}/{stim_key}"
            spk_path  = f"{root_prefix}{sk_ek}/binned_spikes"
            if stim_path not in f:
                log(f"  WARN {stim_path} missing; skip"); continue
            if spk_path not in f:
                log(f"  WARN {spk_path} missing; skip");  continue

            log(f"  loading {stim_path} ...")
            stim_u8 = f[stim_path][:]               # (T, H, W) uint8
            stim = (stim_u8.astype(np.float32) - z_mean) / z_std
            T, H, W = stim.shape
            del stim_u8
            if h_out is None:
                h_out, w_out = H, W
                stas_accum = np.zeros((n_cells, window, H, W), dtype=np.float64)
            log(f"    stim {stim.shape}  z-range "
                f"({stim.min():.2f}, {stim.max():.2f})")

            # Per-cell spike datasets keyed by cluster ID (as str).
            spk_grp = f[spk_path]
            spikes = np.zeros((T, n_cells), dtype=np.float32)
            missing = []
            for ci, cid in enumerate(cluster_ids):
                key = str(int(cid))
                if key not in spk_grp:
                    missing.append(int(cid)); continue
                arr = spk_grp[key][:]
                if arr.shape[0] != T:
                    log(f"    WARN cluster {cid}: spike len {arr.shape[0]} "
                        f"!= stim T {T}; skip"); continue
                spikes[:, ci] = arr
            if missing:
                log(f"    WARN missing spike trains for cluster_ids "
                    f"{missing[:8]}{'...' if len(missing) > 8 else ''}")
            log(f"    spikes per-cell totals: min={spikes.sum(0).min():.0f} "
                f"max={spikes.sum(0).max():.0f}")

            # Chunked accumulate: stas[c,l,h,w] += sum_t r[t,c] * stim[t-nb:t+na]
            valid_t = np.arange(num_before, T - num_after)
            for c_start in range(0, len(valid_t), chunk):
                c_end = min(c_start + chunk, len(valid_t))
                n_c   = c_end - c_start
                cw = np.empty((n_c, window, H, W), dtype=np.float32)
                for k, t in enumerate(valid_t[c_start:c_end]):
                    cw[k] = stim[t - num_before: t + num_after]
                r = spikes[valid_t[c_start:c_end]]            # (n_c, n_cells)
                cw_flat = cw.reshape(n_c, -1)
                stas_accum += (r.astype(np.float64).T
                               @ cw_flat.astype(np.float64)
                              ).reshape(n_cells, window, H, W)
                weight_accum += r.sum(axis=0)

            del stim, spikes

    if stas_accum is None:
        raise RuntimeError("compute_stas_from_h5_rocks: no usable series")

    for ci in range(n_cells):
        if weight_accum[ci] > 0:
            stas_accum[ci] /= weight_accum[ci]
    stas = stas_accum.astype(np.float32)
    log(f"  STA spike counts: min={weight_accum.min():.0f}  "
        f"max={weight_accum.max():.0f}  mean={weight_accum.mean():.0f}")
    return stas, weight_accum.tolist(), h_out, w_out

def _grad_enabled_forward(model):

    ch = getattr(model, "backbone", None)
    is_ns1child = (ch is not None
                   and hasattr(ch, "readout")
                   and hasattr(model, "child_input_hw"))
    if not is_ns1child:
        return model                                   


    S = int(getattr(model, "child_input_hw", 128))

    def _resize(x):
        B, T, H, W = x.shape
        if H == S and W == S:
            return x
        x = x.reshape(B * T, 1, H, W)
        x = _F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
        return x.reshape(B, T, S, S)

    if hasattr(model, "cortical_extension") and hasattr(model, "cortical_readout"):
        ext, readout = model.cortical_extension, model.cortical_readout
        def f(x):
            return readout(ext(ch(_resize(x))))            
        return f
    if hasattr(model, "linear_head"):
        head = model.linear_head
        def f(x):
            fmap = ch(_resize(x))
            return head(fmap.mean(dim=(2, 3)))            
        return f
    return model


def compute_gradient_rfs(model, cell_indices, h, w, window, device, n_rf=256,
                         num_before=None):

    if num_before is None:
        num_before = window // 2
    log(f"  Gradient RFs: {len(cell_indices)} cells, n_rf={n_rf}, "
        f"num_before={num_before}")

    fwd = _grad_enabled_forward(model)

    np.random.seed(1)
    noise = torch.randn(n_rf, window, h, w, dtype=torch.float32) * 0.5
    grad_signed_maps = []
    grad_sq_maps     = []
    grad_snrs        = []
    for ci in cell_indices:
        acc_signed = np.zeros((window, h, w), dtype=np.float64)
        acc_sq     = np.zeros((h, w),         dtype=np.float64)
        for s in range(0, n_rf, 32):
            e = min(s + 32, n_rf)
            x = noise[s:e].to(device).requires_grad_(True)
            out = fwd(x)
            out[:, ci].sum().backward()
            g = x.grad.detach().cpu().numpy()            # (batch, window, H, W)
            acc_signed += g.mean(axis=0) * (e - s)       # (window, H, W) weighted sum
            acc_sq     += (g ** 2).mean(axis=0).max(axis=0) * (e - s)  # (H, W)
            del x, out
        acc_signed /= n_rf
        acc_sq     /= n_rf
        # SNR: causal (pre-stim) lags carry signal, acausal lags = noise floor.
        causal  = acc_signed[:num_before]
        acausal = acc_signed[num_before:]
        snr = (float(np.abs(causal).max())
               / (float(acausal.std()) + 1e-12)) if acausal.size > 0 else 0.0
        grad_snrs.append(snr)
        t_best = int(np.abs(acc_signed).sum(axis=(1, 2)).argmax())
        grad_signed_maps.append(acc_signed[t_best].astype(np.float32))
        grad_sq_maps.append(acc_sq.astype(np.float32))
        if len(grad_signed_maps) % 8 == 0:
            log(f"    {len(grad_signed_maps)}/{len(cell_indices)} done")
    return grad_signed_maps, grad_sq_maps, np.array(grad_snrs, dtype=np.float32)

def radial_power_spectrum(rf_map):

    H, W = rf_map.shape
    F = np.fft.fft2(rf_map - rf_map.mean())
    power_2d = np.abs(np.fft.fftshift(F)) ** 2
    cy, cx = H // 2, W // 2
    y, x = np.mgrid[-cy:H - cy, -cx:W - cx]
    r = np.sqrt(x ** 2 + y ** 2)
    max_r = min(cy, cx)
    freqs = np.arange(max_r) / max(H, W)
    power = np.zeros(max_r)
    for ri in range(max_r):
        mask = (r >= ri - 0.5) & (r < ri + 0.5)
        if mask.any():
            power[ri] = power_2d[mask].mean()
    return freqs, power


def _normalize_display(img):
    v = np.abs(img).max()
    return img if v < 1e-10 else img / v

class _ArtificialStimulus(Dataset):
    def __init__(self, data, window):
        self.data = data; self.window = window
    def __len__(self): return len(self.data) - self.window
    def __getitem__(self, idx): return self.data[idx:idx + self.window]


def generate_oms_grating(motion, height, width, center, center_radius,
                         spatial_freq, rotation_center, rotation_surround,
                         temporal_freq=20, num_frames=900,
                         jitter_magnitude=0, num_gray=50, seed=42):
    cx, cy = center
    tc = np.radians(rotation_center)
    ts = np.radians(rotation_surround)
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    xrc = (x - cx) * np.cos(tc) - (y - cy) * np.sin(tc) + cx
    xrs = (x - cx) * np.cos(ts) - (y - cy) * np.sin(ts) + cx
    central = (x - cx) ** 2 + (y - cy) ** 2 < center_radius ** 2
    phase_c = spatial_freq * 2 * np.pi * xrc
    phase_s = spatial_freq * 2 * np.pi * xrs
    phase_step = temporal_freq * 2 * np.pi / num_frames
    total = num_gray + num_frames
    stimulus = np.full((total, height, width), 128, dtype=np.uint8)
    if jitter_magnitude == 0:
        for f in range(num_frames):
            if motion == "differential":
                cg = np.sin(phase_c - f * phase_step)
                bg = np.sin(phase_s + f * phase_step)
                sf = (bg * 127.5 + 127.5).astype(np.uint8)
                sf[central] = (cg[central] * 127.5 + 127.5).astype(np.uint8)
            else:
                sf = (np.sin(phase_s + f * phase_step) * 127.5 + 127.5).astype(np.uint8)
            stimulus[num_gray + f] = sf
    else:
        np.random.seed(seed)
        jc = np.random.randint(-jitter_magnitude, jitter_magnitude + 1, (num_frames, 2))
        np.random.seed(seed + 1)
        js = np.random.randint(-jitter_magnitude, jitter_magnitude + 1, (num_frames, 2))
        cc = cs = 0
        for f in range(num_frames):
            cc += jc[f, 0]; cs += js[f, 1]
            cg = np.sin(phase_c - cc * phase_step)
            if motion == "differential":
                bg = np.sin(phase_s - cs * phase_step)
                sf = (bg * 127.5 + 127.5).astype(np.uint8)
                sf[central] = (cg[central] * 127.5 + 127.5).astype(np.uint8)
            else:
                sf = (cg * 127.5 + 127.5).astype(np.uint8)
            stimulus[num_gray + f] = sf
    return (stimulus.astype(np.float32) - stimulus.mean()) / 32.0


def get_capture_layers(model):

    layers = []
    _ch = getattr(model, "backbone", None)
    _is_ns1child = (_ch is not None
                    and hasattr(_ch, "readout")
                    and hasattr(model, "child_input_hw"))
    if _is_ns1child:
        _nl_objs = {id(x): x for x in _ch.modules() if isinstance(x, nn.Softplus)}
        _convs = [(n, mod) for n, mod in _ch.named_modules()
                  if isinstance(mod, nn.Conv2d) and "readout" not in n]
        if len(_nl_objs) == 1 and len(_convs) >= 2:
            # Shared-nl child: tap conv outputs for unambiguous per-stage retina.
            for _i, (_cn, _cm) in enumerate(_convs, start=1):
                layers.append((f"retina_{_i}", _cm))
        else:
            # Distinct-nl child: first Softplus = retina nonlinearity.
            _retina_nl = None
            for _m in _ch.modules():
                if isinstance(_m, nn.Softplus):
                    _retina_nl = _m
                    break
            if _retina_nl is not None:
                layers.append(("retina_1", _retina_nl))       # child's Softplus
        if not hasattr(_ch, "_retina_out_tap"):
            tap = nn.Identity()
            _ch.add_module("_retina_out_tap", tap)
            def _feed_tap(_mod, inp):
                _ch._retina_out_tap(inp[0])       # trigger tap's forward with A
                return None                       # don't alter readout's input
            _ch.readout.register_forward_pre_hook(_feed_tap)
        layers.append(("retina_out", _ch._retina_out_tap))    # output == pre-FC map A
        if hasattr(model, "cortical_extension"):
            b = 1
            for blk in model.cortical_extension:
                for m in blk.modules():
                    if isinstance(m, nn.Softplus):
                        layers.append((f"cortex_{b}", m)); b += 1
            last_lin = None
            for m in model.cortical_readout.modules():
                if isinstance(m, nn.Linear):
                    last_lin = ("fc", m)
            if last_lin is not None:
                layers.append(last_lin)
        elif hasattr(model, "linear_head"):
            layers.append(("fc", model.linear_head))
        return layers
    if hasattr(model, "cortical_extension") and hasattr(model, "backbone"):
        for name, mod in model.backbone.named_modules():
            if isinstance(mod, nn.Softplus):
                # name like "0.3","1.3","2.3" -> retina_1/2/3
                blk = name.split(".")[0]
                layers.append((f"retina_{int(blk) + 1}", mod))
        for name, mod in model.cortical_extension.named_modules():
            if isinstance(mod, nn.Softplus):
                blk = name.split(".")[0]
                layers.append((f"cortex_{int(blk) + 1}", mod))
        # fc readout (final Linear)
        last_lin = None
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                last_lin = ("fc", mod)
        if last_lin is not None:
            layers.append(last_lin)
        return layers
    if hasattr(model, "linear_head") and hasattr(model, "backbone"):
        for name, mod in model.backbone.named_modules():
            if isinstance(mod, nn.Softplus):
                blk = name.split(".")[0]
                layers.append((f"retina_{int(blk) + 1}", mod))
        layers.append(("fc", model.linear_head))
        return layers
    if hasattr(model, "layers") and isinstance(model.layers, nn.ModuleDict):
        for name, mod in model.layers.items():
            if isinstance(mod, (nn.Softplus, nn.ReLU, nn.ELU, nn.GELU, nn.Sigmoid)):
                layers.append((name, mod))
    else:
        seen = set()
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.ReLU, nn.Softplus, nn.ELU, nn.GELU, nn.Sigmoid)):
                if id(mod) not in seen:
                    layers.append((name, mod))
                    seen.add(id(mod))
        last_lin = None
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                last_lin = (name, mod)
        if last_lin and last_lin[0] not in {n for n, _ in layers}:
            layers.append(last_lin)
    return layers


def build_response_tensors(model, info, device):
    h, w   = info["height"], info["width"]
    window = info["window"]
    cx, cy = w / 2, h / 2
    skip   = max(NUM_GRAY - window, 0)

    conditions = []
    for motion, jm in [("differential", 0), ("global", 0),
                        ("differential", JITTER_MAG), ("global", JITTER_MAG)]:
        for c_ori, s_ori in MANIFOLD_ORI_PAIRS:
            for sf in MANIFOLD_SFS:
                conditions.append({
                    "motion": motion, "jm": jm, "sf": sf,
                    "c_ori": c_ori, "s_ori": s_ori,
                    "is_dm":      motion == "differential",
                    "is_jitter":  jm > 0,
                    "is_matched": c_ori == s_ori,
                })

    capture_layers = get_capture_layers(model)
    layer_names    = [n for n, _ in capture_layers]
    buffers        = {n: [] for n in layer_names}

    def make_hook(lname):
        def fn(mod, inp, out):
            a = out.detach().cpu().float()
            if a.dim() == 4:
                B, C, Ha, Wa = a.shape
                if C * Ha * Wa > MAX_UNITS_PER_LAYER:
                    target = max(1, int(np.sqrt(MAX_UNITS_PER_LAYER / max(C, 1))))
                    a = nn.functional.adaptive_avg_pool2d(a, (target, target))
                    B, C, Ha, Wa = a.shape
                a = a.permute(1, 2, 3, 0).reshape(C * Ha * Wa, B)
            elif a.dim() == 2:
                a = a.T
            else:
                a = a.reshape(-1, a.shape[0])
            buffers[lname].append(a.numpy())
        return fn

    hooks    = [mod.register_forward_hook(make_hook(n)) for n, mod in capture_layers]
    all_acts = {n: [] for n in layer_names}

    for ci, cond in enumerate(conditions):
        if ci % 6 == 0 or ci == 0:
            log(f"    cond {ci+1}/{len(conditions)}: "
                f"{'DM' if cond['is_dm'] else 'GM'} "
                f"{'jitter' if cond['is_jitter'] else 'drift'} "
                f"C{cond['c_ori']}S{cond['s_ori']} SF{cond['sf']:.2f}")
        stim = generate_oms_grating(
            motion=cond["motion"], height=h, width=w,
            center=(cx, cy), center_radius=CENTER_RADIUS,
            spatial_freq=cond["sf"],
            rotation_center=cond["c_ori"], rotation_surround=cond["s_ori"],
            temporal_freq=TEMPORAL_FREQ, num_frames=NUM_FRAMES,
            jitter_magnitude=cond["jm"], num_gray=NUM_GRAY,
            seed=SEED_BASE + ci * 10,
        )
        stim_t = torch.from_numpy(stim).float()
        loader = DataLoader(_ArtificialStimulus(stim_t, window),
                            batch_size=LAYER_BATCH, shuffle=False)
        for n in layer_names:
            buffers[n] = []
        with torch.no_grad():
            for batch in loader:
                model(batch.to(device))
        for n in layer_names:
            act = np.concatenate(buffers[n], axis=1)
            all_acts[n].append(act[:, skip:])

    for h_obj in hooks:
        h_obj.remove()

    response_tensors = {}
    for n in layer_names:
        T_min = min(a.shape[1] for a in all_acts[n])
        tensor = np.stack([a[:, :T_min] for a in all_acts[n]], axis=1)
        tensor = gaussian_filter1d(tensor, sigma=2, axis=2)
        response_tensors[n] = tensor
        log(f"    {n}: {tensor.shape[0]} units  {tensor.shape}")
    return response_tensors, conditions, layer_names


def run_ntf(tensor, rank):
    U, C, T = tensor.shape
    tnsr = np.clip(tensor, 0, None)
    if _HAS_TENSORLY:
        try:
            if _HAS_TL_TORCH:
                t_tensor = tl.tensor(torch.from_numpy(tnsr).float())
            else:
                t_tensor = tl.tensor(tnsr)
            res = non_negative_parafac(t_tensor, rank=rank,
                                       n_iter_max=NTF_MAX_ITER, tol=NTF_TOL,
                                       verbose=False)
            uf = np.array(tl.to_numpy(res.factors[0]))
            recon = np.array(tl.to_numpy(tl.cp_to_tensor(res)))
            ev = float(max(0, 1 - np.sum((tnsr - recon) ** 2) /
                           (np.sum(tnsr ** 2) + 1e-12)))
            return uf, ev
        except Exception as e:
            log(f"    tensorly nTF failed ({e}) — falling back to NMF")
    mat = tnsr.reshape(U, C * T)
    nmf = _NMF(n_components=rank, max_iter=NTF_MAX_ITER, tol=NTF_TOL,
               init="nndsvd", random_state=0)
    uf = nmf.fit_transform(mat)
    ev = float(max(0, 1 - nmf.reconstruction_err_ ** 2 / (np.sum(mat ** 2) + 1e-12)))
    return uf, ev


def build_encoding_manifold(unit_factors, n_comp=DIFFMAP_N_COMP):
    n     = unit_factors.shape[0]
    k_use = min(IAN_K, n - 2)
    nbrs  = NearestNeighbors(n_neighbors=k_use + 1, algorithm="ball_tree")
    nbrs.fit(unit_factors)
    dists, _ = nbrs.kneighbors(unit_factors)
    sigma = dists[:, k_use] + 1e-12
    D2    = cdist(unit_factors, unit_factors, metric="sqeuclidean")
    W     = np.exp(-D2 / (np.outer(sigma, sigma) + 1e-12))
    np.fill_diagonal(W, 0)
    d    = W.sum(axis=1)
    d_a  = d ** DIFFMAP_ALPHA
    Wa   = W / (np.outer(d_a, d_a) + 1e-12)
    d2   = Wa.sum(axis=1)
    P    = Wa / (d2[:, None] + 1e-12)
    sd   = np.sqrt(d2 + 1e-12)
    Psym = P * sd[:, None] / (sd[None, :] + 1e-12)
    Psym = (Psym + Psym.T) / 2
    Psym = np.clip(Psym, 0, None)
    n_eig = min(n_comp + 2, n - 1)
    try:
        evals, evecs = eigsh(Psym, k=n_eig, which="LM")
    except Exception:
        evals, evecs = np.linalg.eigh(Psym)
        evals = evals[::-1]; evecs = evecs[:, ::-1]
        evals = evals[:n_eig]; evecs = evecs[:, :n_eig]
    idx   = np.argsort(evals)[::-1]
    evals = evals[idx]; evecs = evecs[:, idx]
    evecs = evecs / (sd[:, None] + 1e-12)
    norms = np.linalg.norm(evecs, axis=0, keepdims=True) + 1e-12
    evecs = evecs / norms
    dc = evecs[:, 1:n_comp + 1] * evals[1:n_comp + 1]
    return dc, evals[1:n_comp + 1]


def estimate_lid(unit_factors):
    n     = unit_factors.shape[0]
    k_use = min(LID_K, n - 2)
    nbrs  = NearestNeighbors(n_neighbors=k_use + 1, algorithm="ball_tree")
    nbrs.fit(unit_factors)
    dists, _ = nbrs.kneighbors(unit_factors)
    r1 = dists[:, 1] + 1e-12
    r2 = dists[:, 2] + 1e-12
    ratio = r2 / r1
    ratio = ratio[ratio > 1]
    if len(ratio) == 0:
        return float("nan")
    return 1.0 / np.mean(np.log(ratio))


def compute_layer_oms(response_tensors, conditions, layer_names):
    def cond_idx(is_dm, is_jitter, is_matched=None):
        return [i for i, c in enumerate(conditions)
                if c["is_dm"] == is_dm
                and c["is_jitter"] == is_jitter
                and (is_matched is None or c["is_matched"] == is_matched)]

    dm_dr = cond_idx(True,  False)
    gm_dr = cond_idx(False, False)
    dm_jt = cond_idx(True,  True)
    gm_jt = cond_idx(False, True)
    dm_m  = cond_idx(True,  False, True)
    dm_mm = cond_idx(True,  False, False)

    def pool_std(tensor, idxs):
        return tensor[:, idxs, :].reshape(tensor.shape[0], -1).std(axis=1).mean()

    cond_keys = sorted({(c["c_ori"], c["s_ori"], c["sf"]) for c in conditions})
    def _idx_for(c_ori, s_ori, sf, is_dm, is_jitter):
        return [i for i, c in enumerate(conditions)
                if c["c_ori"] == c_ori and c["s_ori"] == s_ori and c["sf"] == sf
                and c["is_dm"] == is_dm and c["is_jitter"] == is_jitter]

    oms_per_layer = {}
    for lname in layer_names:
        t = response_tensors[lname]
        def ps(idxs): return pool_std(t, idxs)
        drift_oms   = (ps(dm_dr) - ps(gm_dr)) / (ps(dm_dr) + ps(gm_dr) + 1e-8)
        jitter_oms  = (ps(dm_jt) - ps(gm_jt)) / (ps(dm_jt) + ps(gm_jt) + 1e-8)
        ori_gate    = (ps(dm_m)  - ps(dm_mm)) / (ps(dm_m)  + ps(dm_mm) + 1e-8)

        per_cond = {}
        for (c_ori, s_ori, sf) in cond_keys:
            entry = {}
            for dyn_name, is_jit in [("drift", False), ("jitter", True)]:
                dm_i = _idx_for(c_ori, s_ori, sf, True,  is_jit)
                gm_i = _idx_for(c_ori, s_ori, sf, False, is_jit)
                if dm_i and gm_i:
                    d, g = ps(dm_i), ps(gm_i)
                    entry[dyn_name] = float((d - g) / (d + g + 1e-8))
            if entry:
                per_cond[(c_ori, s_ori, sf)] = entry

        oms_per_layer[lname] = {
            "drift_oms":         float(drift_oms),
            "jitter_oms":        float(jitter_oms),
            "ori_gating_index":  float(ori_gate),
            "per_cond":          per_cond,
        }
    return oms_per_layer


def run_manifold_analysis(model, info, device, ntf_rank=NTF_RANK,
                          n_comp=DIFFMAP_N_COMP):
    """Full Dyballa-style manifold analysis; returns results dict."""
    log("\n[manifold 1/4] Building response tensors...")
    response_tensors, conditions, layer_names = build_response_tensors(
        model, info, device)

    log("\n[manifold 2/4] nTF + encoding manifold per layer...")
    layers = {}
    for lname in layer_names:
        tensor = response_tensors[lname]
        U = tensor.shape[0]
        active = tensor.var(axis=(1, 2)) > MIN_UNIT_VAR
        n_active = int(active.sum())
        log(f"  {lname}: {n_active}/{U} active units")
        rank = min(ntf_rank, n_active - 1, tensor.shape[1] - 1)
        if n_active < 2 * rank or rank < 2:
            log(f"    → skip (too few active units)")
            layers[lname] = {"skipped": True, "n_active": n_active}
            continue
        t_act = tensor[active]

        # Per-unit OMS for manifold colouring
        def pidx(is_dm, is_jitter):
            return [i for i, c in enumerate(conditions)
                    if c["is_dm"] == is_dm and c["is_jitter"] == is_jitter]
        dm_dr_std = t_act[:, pidx(True,  False), :].reshape(n_active, -1).std(axis=1)
        gm_dr_std = t_act[:, pidx(False, False), :].reshape(n_active, -1).std(axis=1)
        dm_jt_std = t_act[:, pidx(True,  True),  :].reshape(n_active, -1).std(axis=1)
        gm_jt_std = t_act[:, pidx(False, True),  :].reshape(n_active, -1).std(axis=1)
        unit_drift_oms  = (dm_dr_std - gm_dr_std) / (dm_dr_std + gm_dr_std + 1e-8)
        unit_jitter_oms = (dm_jt_std - gm_jt_std) / (dm_jt_std + gm_jt_std + 1e-8)
        unit_jitter_dom = unit_jitter_oms - unit_drift_oms

        dm_m_idx  = [i for i, c in enumerate(conditions) if c["is_dm"] and c["is_matched"]]
        dm_mm_idx = [i for i, c in enumerate(conditions) if c["is_dm"] and not c["is_matched"]]
        dm_m_std  = t_act[:, dm_m_idx,  :].reshape(n_active, -1).std(axis=1)
        dm_mm_std = t_act[:, dm_mm_idx, :].reshape(n_active, -1).std(axis=1)
        unit_ori_pref = (dm_m_std - dm_mm_std) / (dm_m_std + dm_mm_std + 1e-8)

        # Per-unit circular OSI and preferred orientation from DM-drift tuning curve
        # For each c_ori, average DM-drift std over all matching surround orientations and SFs
        c_ori_vals = sorted(set(c["c_ori"] for c in conditions
                                if c["is_dm"] and not c["is_jitter"]))
        tuning_mat = np.stack([
            t_act[:, [i for i, c in enumerate(conditions)
                      if c["is_dm"] and not c["is_jitter"] and c["c_ori"] == co], :]
              .reshape(n_active, -1).std(axis=1)
            for co in c_ori_vals
        ], axis=1)  # (n_active, 4)
        angles_rad = np.array([co * np.pi / 90.0 for co in c_ori_vals])
        z_vec = tuning_mat @ np.exp(1j * angles_rad)       # (n_active,) complex
        unit_osi = np.abs(z_vec) / (tuning_mat.sum(axis=1) + 1e-12)
        pref_deg = (np.degrees(np.angle(z_vec)) / 2.0) % 180.0
        unit_pref_ori = np.array([
            c_ori_vals[int(np.argmin([abs((pd - co + 90) % 180 - 90)
                                      for co in c_ori_vals]))]
            for pd in pref_deg
        ])

        log(f"    nTF rank={rank}...")
        uf, ev = run_ntf(t_act, rank=rank)
        log(f"    explained variance: {ev:.3f}")
        dc, evals = build_encoding_manifold(uf, n_comp=n_comp)
        lid = estimate_lid(uf)
        log(f"    LID={lid:.2f}")

        layers[lname] = {
            "skipped":        False,
            "n_active":       n_active,
            "unit_factors":   uf,
            "diffmap_coords": dc,
            "eigenvalues":    evals,
            "lid":            lid,
            "unit_drift_oms":  unit_drift_oms,
            "unit_jitter_oms": unit_jitter_oms,
            "unit_jitter_dom": unit_jitter_dom,
            "unit_ori_pref":   unit_ori_pref,
            "unit_osi":        unit_osi,
            "unit_pref_ori":   unit_pref_ori,
            "explained_var":   ev,
        }

    log("\n[manifold 3/4] Per-layer OMS indices...")
    layer_oms = compute_layer_oms(response_tensors, conditions, layer_names)
    for lname in layer_names:
        o = layer_oms[lname]
        log(f"  {lname:12s}  drift={o['drift_oms']:+.4f}  "
            f"jitter={o['jitter_oms']:+.4f}  "
            f"ori_gate={o['ori_gating_index']:+.4f}")

    return {
        "layer_names":  layer_names,
        "layers":       layers,
        "layer_oms":    layer_oms,
        "conditions":   conditions,
    }


def compute_output_oms(model, info, device, cell_indices, grad_maps=None):

    from scipy.stats import wilcoxon as _wilcoxon

    h, w   = info["height"], info["width"]
    window = info["window"]
    skip   = max(NUM_GRAY - window, 0)
    n_cells = len(cell_indices)

    # ── Extract RF centers from pre-computed gradient maps ────────────────────
    rf_centers = {}
    for j, ci in enumerate(cell_indices):
        gmap = (grad_maps[j] if grad_maps is not None and j < len(grad_maps)
                else None)
        if gmap is not None and gmap.max() > 1e-12:
            yx = np.unravel_index(gmap.argmax(), gmap.shape)
            rf_centers[ci] = (float(yx[1]), float(yx[0]))   # (cx, cy)
        else:
            rf_centers[ci] = (w / 2.0, h / 2.0)

    log(f"  [RF-OMS] Centers (first 8): "
        + "  ".join(f"c{ci}({rf_centers[ci][0]:.0f},{rf_centers[ci][1]:.0f})"
                    for ci in cell_indices[:8]))

    # ── Per-cell OMS conditions ───────────────────────────────────────────────
    per_cell = {ci: {"drift_dm": [], "drift_gm": [],
                     "jitter_dm": [], "jitter_gm": [],
                     "is_matched": []}
                for ci in cell_indices}

    n_ori_conds = len(OUTPUT_CENTER_ORI) * len(OUTPUT_SURROUND_ORI) * len(OUTPUT_SFS)
    log(f"  [RF-OMS] {n_ori_conds} ori×sf conditions × 2 dynamics × {n_cells} cells "
        f"(radius={CENTER_RADIUS}px) ...")

    cond_n = 0
    for c_ori in OUTPUT_CENTER_ORI:
        for s_ori in OUTPUT_SURROUND_ORI:
            for sf in OUTPUT_SFS:
                seed = SEED_BASE + cond_n * 10
                cond_n += 1
                is_matched = (c_ori == s_ori)
                for dynamics, jm in [("drift", 0), ("jitter", JITTER_MAG)]:
                    for ci in cell_indices:
                        cx, cy = rf_centers[ci]
                        for motion, key in [("differential", "dm"),
                                            ("global",       "gm")]:
                            stim = generate_oms_grating(
                                motion=motion, height=h, width=w,
                                center=(cx, cy),
                                center_radius=CENTER_RADIUS,
                                spatial_freq=sf,
                                rotation_center=c_ori,
                                rotation_surround=s_ori,
                                temporal_freq=TEMPORAL_FREQ,
                                num_frames=NUM_FRAMES,
                                jitter_magnitude=jm,
                                num_gray=NUM_GRAY,
                                seed=seed)
                            stim_t = torch.from_numpy(stim).float()
                            loader = DataLoader(
                                _ArtificialStimulus(stim_t, window),
                                batch_size=256, shuffle=False)
                            with torch.no_grad():
                                resp = np.concatenate(
                                    [model(b.to(device)).cpu().numpy()
                                     for b in loader], axis=0)
                            trace = resp[skip:, ci]
                            per_cell[ci][f"{dynamics}_{key}"].append(
                                float(trace.std()))
                        if dynamics == "drift":
                            per_cell[ci]["is_matched"].append(is_matched)
                if (cond_n % 2 == 0) or cond_n == n_ori_conds:
                    log(f"    cond {cond_n}/{n_ori_conds} done")

    # ── Compute per-cell OMS indices ──────────────────────────────────────────
    results = []
    for ci in cell_indices:
        pc      = per_cell[ci]
        dm_d    = np.array(pc["drift_dm"]);  gm_d = np.array(pc["drift_gm"])
        dm_j    = np.array(pc["jitter_dm"]); gm_j = np.array(pc["jitter_gm"])
        matched = np.array(pc["is_matched"], dtype=bool)

        dr_v = (dm_d - gm_d) / (dm_d + gm_d + 1e-8)
        jt_v = (dm_j - gm_j) / (dm_j + gm_j + 1e-8)

        def _ori_gate(v):
            mm = float(v[~matched].mean()) if (~matched).any() else 0.0
            m  = float(v[ matched].mean()) if  matched.any()  else 0.0
            return mm - m, mm, m

        dr_gate, dr_mm, dr_m = _ori_gate(dr_v)
        jt_gate, jt_mm, jt_m = _ori_gate(jt_v)

        results.append({
            "ci":                  ci,
            "rf_center":           rf_centers[ci],
            "drift_oms":           float(dr_v.mean()),
            "jitter_oms":          float(jt_v.mean()),
            "drift_ori_gate":      dr_gate,
            "jitter_ori_gate":     jt_gate,
            "drift_oms_mismatch":  dr_mm,
            "drift_oms_match":     dr_m,
            "ori_gate":            dr_gate,
            # per-condition arrays — shape (n_ori_conds,), indexed as
            # c_ori × s_ori × sf  (OUTPUT_CENTER_ORI × OUTPUT_SURROUND_ORI × OUTPUT_SFS)
            "drift_oms_per_cond":  dr_v,
            "jitter_oms_per_cond": jt_v,
            "drift_dm_stds":       dm_d,
            "drift_gm_stds":       gm_d,
            "jitter_dm_stds":      dm_j,
            "jitter_gm_stds":      gm_j,
            "is_matched":          matched,
            "conditions_meta":     [
                (c_ori, s_ori, sf)
                for c_ori in OUTPUT_CENTER_ORI
                for s_ori in OUTPUT_SURROUND_ORI
                for sf    in OUTPUT_SFS
            ],
        })

    dr_arr   = np.array([r["drift_oms"]      for r in results])
    jt_arr   = np.array([r["jitter_oms"]     for r in results])
    gate_arr = np.array([r["drift_ori_gate"] for r in results])
    try:   p_dr   = _wilcoxon(dr_arr,   alternative="greater").pvalue
    except: p_dr  = 1.0
    try:   p_jt   = _wilcoxon(jt_arr,   alternative="greater").pvalue
    except: p_jt  = 1.0
    log(f"  [RF-OMS] Drift:  {(dr_arr>0).sum()}/{n_cells} DM>GM  "
        f"med={np.median(dr_arr):+.4f}  p={p_dr:.4f}")
    log(f"  [RF-OMS] Jitter: {(jt_arr>0).sum()}/{n_cells} DM>GM  "
        f"med={np.median(jt_arr):+.4f}  p={p_jt:.4f}")
    return results


_RETINAL_MODELS   = {"retinal_ns1", "retinal_allstim", "retinal_wn"}
_CORTICAL_MODELS  = {"cortical_goldroger", "cortical_charmander",
                     "cortical_kizaru", "cortical_rocks",
                     "select_cell", "wide_33cells", "narrow_33cells",
                     "goldroger_style_33cells"}


def _load_ref_populations(ref_cache_path):

    if ref_cache_path is None or not os.path.exists(ref_cache_path):
        return None, None, None, None
    try:
        with open(ref_cache_path, "rb") as f:
            results = pickle.load(f)
    except Exception as e:
        log(f"  [ref cache] load failed: {e}")
        return None, None, None, None

    ns1_d, ns1_j, cort_d, cort_j = [], [], [], []
    for r in results:
        mname = r.get("model_name", "")
        orf   = r.get("output_oms_rf", [])
        if not orf:
            continue
        ds = np.array([c["drift_oms"]  for c in orf])
        js = np.array([c.get("jitter_oms", float("nan")) for c in orf])
        if mname == "retinal_ns1":
            ns1_d.append(ds); ns1_j.append(js)
        elif mname in _CORTICAL_MODELS:
            cort_d.append(ds); cort_j.append(js)

    ns1_d  = np.concatenate(ns1_d)  if ns1_d  else None
    ns1_j  = np.concatenate(ns1_j)  if ns1_j  else None
    cort_d = np.concatenate(cort_d) if cort_d else None
    cort_j = np.concatenate(cort_j) if cort_j else None
    if ns1_d is not None:
        log(f"  [ref] ns1 n={len(ns1_d)}, cortical n={len(cort_d) if cort_d is not None else 0}")
    return ns1_d, ns1_j, cort_d, cort_j


def _draw_quadrant(ax, drift, jitter, color, marker, label, size=30, alpha=0.75,
                   zorder=3):
    ax.scatter(drift, jitter, c=color, marker=marker, s=size, alpha=alpha,
               label=label, zorder=zorder, linewidths=0.3, edgecolors="k")


def _quadrant_pages(pdf, model_name, output_oms, manifold_results, ref_cache_path,
                    sel_pairs=None, grad_snrs=None, rf_snr_min=0.0):

    ns1_d, ns1_j, cort_d, cort_j = _load_ref_populations(ref_cache_path)

    # ── Per-cell scores from compute_output_oms (per-cell RF-centered) ────────
    if output_oms:
        gam_d_center = np.array([r["drift_oms"]  for r in output_oms])
        gam_j_center = np.array([r["jitter_oms"] for r in output_oms])
    else:
        gam_d_center = gam_j_center = None

    snr_mask = None
    n_below_snr = 0
    if rf_snr_min > 0 and grad_snrs is not None and gam_d_center is not None:
        snr_arr = np.asarray(grad_snrs)
        if len(snr_arr) == len(gam_d_center):
            snr_mask = snr_arr >= rf_snr_min
            n_below_snr = int((~snr_mask).sum())
            gam_d_center = gam_d_center[snr_mask]
            gam_j_center = gam_j_center[snr_mask]
        else:
            log(f"  [snr filter] WARN grad_snrs len {len(snr_arr)} != "
                f"output_oms len {len(gam_d_center)}; not filtering.")

    ln_names  = manifold_results.get("layer_names", [])
    ln_layers = manifold_results.get("layers", {})
    last_ml_name = None
    for lname in reversed(ln_names):
        if not ln_layers.get(lname, {}).get("skipped", True):
            last_ml_name = lname
            break
    ld = ln_layers.get(last_ml_name, {}) if last_ml_name else {}
    if ld and "unit_drift_oms" in ld:
        gam_d_manifold = np.asarray(ld["unit_drift_oms"])
        gam_j_manifold = np.asarray(ld["unit_jitter_oms"])
    else:
        gam_d_manifold = gam_j_manifold = None
        log(f"  [quadrant] WARN no manifold OMS at last layer "
            f"(last_ml_name={last_ml_name}); manifold panel will be empty.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    suptitle = f"{model_name} — Drift vs Jitter OMS dissociation"
    if rf_snr_min > 0:
        suptitle += f"   (grad SNR ≥ {rf_snr_min}: {n_below_snr} cells dropped)"
    fig.suptitle(
        suptitle + "\nQuadrants: above diagonal = jitter-dominant, below = drift-dominant",
        fontsize=10)

    manifold_label = last_ml_name or "output"
    titles = [
        "Center-stimulus output OMS\n(per-cell RF-centered via gradient peak)",
        f"Manifold {manifold_label} OMS\n(image-center stimulus, same OMS conditions)",
    ]
    gamma_pairs = [(gam_d_center, gam_j_center), (gam_d_manifold, gam_j_manifold)]

    for ax, title, (gam_d, gam_j) in zip(axes, titles, gamma_pairs):
        # Axis limits: clip to ±0.4 but auto-expand for gamma if needed
        lim = 0.32
        if gam_d is not None:
            lim = max(lim, np.nanpercentile(np.abs(gam_d), 97),
                      np.nanpercentile(np.abs(gam_j), 97))
            lim = min(lim, 0.8)
        lim = round(lim + 0.02, 2)

        # Background shading
        ax.axhspan(-lim, 0,   facecolor="#FFF0F0", zorder=0)
        ax.axhspan(0,    lim, facecolor="#F0F4FF", zorder=0)
        # Diagonal y=x
        ax.plot([-lim, lim], [-lim, lim], "-", color="0.35", lw=1.0, zorder=1)
        ax.axhline(0, color="0.6", lw=0.6, ls="--", zorder=1)
        ax.axvline(0, color="0.6", lw=0.6, ls="--", zorder=1)

        # Reference populations
        if ns1_d is not None:
            _draw_quadrant(ax, ns1_d, ns1_j, "#E53935", "o",
                           f"Retinal ns1 (n={len(ns1_d)})", size=40, zorder=4)
        if cort_d is not None:
            _draw_quadrant(ax, cort_d, cort_j, "#1565C0", "^",
                           f"Cortical prior (n={len(cort_d)})", size=40, zorder=4)

        # Gamma cells
        if gam_d is not None:
            n_gam = len(gam_d)
            # Small dots for all cells; highlight significant ones
            sig = (np.abs(gam_d) > 0.05) | (np.abs(gam_j) > 0.05)
            ax.scatter(gam_d[~sig], gam_j[~sig], c="#4CAF50", marker="s",
                       s=12, alpha=0.35, zorder=2, linewidths=0)
            ax.scatter(gam_d[sig], gam_j[sig], c="#1B5E20", marker="s",
                       s=28, alpha=0.85, zorder=5, linewidths=0.4,
                       edgecolors="k",
                       label=f"{model_name} (n={n_gam}, filled=|OMS|>0.05)")

        # Quadrant labels
        ax.text( lim * 0.92, -lim * 0.88, "Drift-preferring",
                 ha="right", va="bottom", fontsize=7,
                 color="#C62828", style="italic")
        ax.text(-lim * 0.92,  lim * 0.88, "Jitter-preferring",
                 ha="left", va="top", fontsize=7,
                 color="#1565C0", style="italic")

        # Counts
        if gam_d is not None:
            n_drift  = int(((gam_d > 0) & (gam_j <= gam_d)).sum())
            n_jitter = int(((gam_j > gam_d) & (gam_j > 0)).sum())
            n_both   = int(((gam_d > 0) & (gam_j > 0) & (gam_j > gam_d)).sum())
            n_neit   = int(((gam_d <= 0) & (gam_j <= 0)).sum())
            count_str = (f"{model_name}: drift={n_drift}  jitter={n_jitter}  "
                         f"both={n_both}  neither={n_neit}")
            ax.text(0, -lim * 1.14, count_str, ha="center", va="top",
                    fontsize=7, transform=ax.transData)

        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("Drift OMS Index", fontsize=9)
        ax.set_ylabel("Jitter OMS Index", fontsize=9)
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, loc="upper left",
                  framealpha=0.85, markerscale=1.0)

    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _compute_osi_from_output_oms(output_oms):
    """
    Circular orientation selectivity index and preferred orientation from
    drift_dm_stds, averaged over all surround orientations and SFs for each
    center orientation.  Uses double-angle mapping so 4 orientations (0–135°)
    tile the full circle.

    Returns
    -------
    osi      : (n,) float in [0, 1]  — 0 = flat, 1 = perfectly tuned
    pref_ori : (n,) int  — nearest sampled orientation in degrees {0, 45, 90, 135}
    """
    osi_list, pref_list = [], []
    for r in output_oms:
        dm   = r["drift_dm_stds"]
        meta = r["conditions_meta"]
        c_oris_sorted = sorted(set(m[0] for m in meta))

        tuning = np.array([
            dm[[i for i, m in enumerate(meta) if m[0] == c]].mean()
            for c in c_oris_sorted
        ])

        angles = np.array([c * np.pi / 90.0 for c in c_oris_sorted])
        z_c = np.sum(tuning * np.exp(1j * angles))
        osi = float(abs(z_c) / (tuning.sum() + 1e-12))
        pref_deg = (float(np.degrees(np.angle(z_c))) / 2.0) % 180.0
        pref_snap = c_oris_sorted[int(np.argmin(
            [abs((pref_deg - c + 90) % 180 - 90) for c in c_oris_sorted]))]

        osi_list.append(osi)
        pref_list.append(pref_snap)
    return np.array(osi_list), np.array(pref_list)


def _genuine_oms_page(pdf, model_name, output_oms, manifold_results, ref_cache_path):
    from scipy.stats import pearsonr, fisher_exact

    if not output_oms:
        return

    # ── Compute OSSI and residual per unit ────────────────────────────────────
    drift_all  = np.array([r["drift_oms"]  for r in output_oms])
    jitter_all = np.array([r["jitter_oms"] for r in output_oms])

    ossi_all = np.array([
        (lambda dm, m:
            (float(dm[~m].mean()) - float(dm[m].mean())) /
            (float(dm[~m].mean()) + float(dm[m].mean()) + 1e-8)
            if m.any() and (~m).any() else 0.0
        )(r["drift_dm_stds"], r["is_matched"])
        for r in output_oms
    ])

    mask_fin = np.isfinite(drift_all) & np.isfinite(ossi_all)

    if mask_fin.sum() >= 2 and np.std(ossi_all[mask_fin]) > 1e-9:
        m_ols, b_ols = np.polyfit(ossi_all[mask_fin], drift_all[mask_fin], 1)
    else:
        m_ols = 0.0
        b_ols = float(np.nanmean(drift_all[mask_fin])) if mask_fin.any() else 0.0
    resid_all = drift_all - (m_ols * ossi_all + b_ols)

    drift_pos  = drift_all  > 0.05
    jitter_pos = jitter_all > 0.05
    resid_pos  = resid_all  > 0            # residual drift OMS above zero

    dm_plus_idx = np.where(drift_pos)[0]
    resid_dm    = resid_all[dm_plus_idx]
    jitter_dm   = jitter_all[dm_plus_idx]

    n_gen   = int(((resid_dm > 0) & (jitter_dm > 0.05)).sum())   # genuine OMS
    n_tdep  = int(((resid_dm > 0) & (jitter_dm <= 0.05)).sum())  # temporal only
    n_jitp  = int(((resid_dm <= 0) & (jitter_dm > 0.05)).sum())  # jitter+, OSSI-explained
    n_neit  = int(((resid_dm <= 0) & (jitter_dm <= 0.05)).sum()) # neither after residual

    if len(dm_plus_idx) >= 3:
        r_sub, p_sub = pearsonr(resid_dm, jitter_dm)
        r_sub_str = f"r = {r_sub:+.3f},  p = {p_sub:.3g}"
    else:
        r_sub_str = "r = n/a"

    try:
        _, p_fish = fisher_exact([[n_gen, n_tdep], [n_jitp, n_neit]],
                                 alternative="greater")
        fish_str = f"Fisher p = {p_fish:.3g}"
    except Exception:
        fish_str = ""

    ns1_d, ns1_j, _, _ = _load_ref_populations(ref_cache_path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle(
        f"{model_name} — Is drift OMS recomputed or inherited?\n"
        "Within drift-DM+ units: do OSSI-residual drift cells also show jitter OMS?\n"
        "Genuine OMS: residual drift > 0 AND jitter > 0.05 (orientation-agnostic motion computation)",
        fontsize=9)

    lim = max(0.15,
              float(np.nanpercentile(np.abs(np.concatenate([drift_all, jitter_all])), 98)) + 0.02)
    lim = round(min(lim, 0.5), 2)

    def _scaffold(ax, title):
        ax.axhspan(-lim, 0,   facecolor="#FFF0F0", zorder=0)
        ax.axhspan(0,    lim, facecolor="#F0F4FF", zorder=0)
        ax.axhline(0, color="0.6", lw=0.6, ls="--", zorder=1)
        ax.axvline(0, color="0.6", lw=0.6, ls="--", zorder=1)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal"); ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=8)

    ax = axes[0]
    _scaffold(ax, "Full population\nresidual drift OMS vs jitter OMS")
    ax.scatter(resid_all[~drift_pos], jitter_all[~drift_pos],
               c="#BDBDBD", s=14, alpha=0.5, linewidths=0, zorder=2,
               label=f"Drift DM− (n={int((~drift_pos).sum())})")
    ax.scatter(resid_all[drift_pos], jitter_all[drift_pos],
               c="#C62828", s=30, alpha=0.85, linewidths=0.4, edgecolors="k", zorder=3,
               label=f"Drift DM+ >0.05 (n={int(drift_pos.sum())})")
    ax.set_xlabel("Residual drift OMS (after OSSI regression)", fontsize=8)
    ax.set_ylabel("Jitter OMS Index", fontsize=8)
    ax.legend(fontsize=7)
    if mask_fin.sum() >= 3:
        r_all, p_all = pearsonr(resid_all[mask_fin], jitter_all[mask_fin])
        ax.text(0.98, 0.03, f"All: r={r_all:+.3f}, p={p_all:.3g}",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=7)

    ax = axes[1]
    _scaffold(ax, f"Drift-DM+ only (n={len(dm_plus_idx)})\n"
              "residual drift vs jitter — is drift OMS recomputed?")
    colors_sub = np.where(
        (resid_dm > 0) & (jitter_dm > 0.05),  "#1B5E20",   # genuine OMS
        np.where(resid_dm > 0,                 "#E65100",   # residual drift, no jitter
        np.where(jitter_dm > 0.05,             "#1565C0",   # jitter+, OSSI-explained drift
                                               "#90A4AE"))) # neither
    ax.scatter(resid_dm, jitter_dm, c=colors_sub, s=34, alpha=0.88,
               linewidths=0.4, edgecolors="k", zorder=3)
    ax.axhline(0.05, color="#1565C0", lw=0.8, ls=":", alpha=0.6)
    # Legend proxies
    for c, lbl in [("#1B5E20", f"Genuine OMS: resid>0 + jitter>0.05  (n={n_gen})"),
                   ("#E65100", f"Temporal only: resid>0, no jitter    (n={n_tdep})"),
                   ("#1565C0", f"Jitter+, OSSI-explained drift         (n={n_jitp})"),
                   ("#90A4AE", f"Neither after residual                (n={n_neit})")]:
        ax.scatter([], [], c=c, s=28, label=lbl)
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
    ax.text(0.98, 0.03,
            f"{r_sub_str}\n{fish_str}\n"
            f"Genuine OMS: {n_gen}/{len(dm_plus_idx)} = {100*n_gen/max(len(dm_plus_idx),1):.0f}%",
            ha="right", va="bottom", transform=ax.transAxes, fontsize=7)
    ax.set_xlabel("Residual drift OMS (after OSSI regression)", fontsize=8)
    ax.set_ylabel("Jitter OMS Index", fontsize=8)

    ax = axes[2]
    _scaffold(ax, "Retinal ns1 reference (Dyballa cache)\n"
              "drift vs jitter OMS — what the retina provides")
    if ns1_d is not None:
        ns1_d   = np.clip(ns1_d, -lim, lim)
        ns1_j   = np.clip(ns1_j, -lim, lim)
        ns1_both   = (ns1_d > 0.05) & (ns1_j > 0.05)
        ns1_donly  = (ns1_d > 0.05) & (ns1_j <= 0.05)
        ns1_jonly  = (ns1_d <= 0.05) & (ns1_j > 0.05)
        ns1_neit   = ~ns1_both & ~ns1_donly & ~ns1_jonly
        for mask_r, col, lbl in [
            (ns1_both,  "#1B5E20", f"Both DM+      (n={ns1_both.sum()})"),
            (ns1_donly, "#E65100", f"Drift DM+ only (n={ns1_donly.sum()})"),
            (ns1_jonly, "#1565C0", f"Jitter DM+ only (n={ns1_jonly.sum()})"),
            (ns1_neit,  "#BDBDBD", f"Neither         (n={ns1_neit.sum()})"),
        ]:
            ax.scatter(ns1_d[mask_r], ns1_j[mask_r], c=col, s=28, alpha=0.75,
                       linewidths=0.3, edgecolors="k", zorder=3, label=lbl)
        ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
        ax.text(0.98, 0.03,
                f"n={len(ns1_d)}\nDrift DM+: {(ns1_d>0.05).sum()}  "
                f"Jitter DM+: {(ns1_j>0.05).sum()}\n"
                f"Both: {ns1_both.sum()} ({100*ns1_both.mean():.0f}%)",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=7)
    else:
        ax.text(0.5, 0.5, "No retinal reference cache found.\n"
                "(pass --ref-cache path to enable)",
                ha="center", va="center", transform=ax.transAxes, fontsize=10,
                bbox=dict(facecolor="#FFF9C4", edgecolor="#F9A825", boxstyle="round"))
    ax.set_xlabel("Drift OMS Index", fontsize=8)
    ax.set_ylabel("Jitter OMS Index", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _draw_osi_quad_page(pdf, suptitle, drift, jitter, osi, pref_ori):
    """
    Single 2×2 page: quadrant scatter colored by OSI, quadrant colored by pref_ori,
    drift OMS vs OSI scatter, and pref_ori bar chart (all vs drift-DM+ vs jitter-DM+).
    Shared helper used for both center-stimulus and manifold output_nl.
    """
    from scipy.stats import pearsonr

    ori_vals   = [0, 45, 90, 135]
    ori_colors = ["#1565C0", "#2E7D32", "#C62828", "#6A1B9A"]
    ori_labels = ["0°", "45°", "90°", "135°"]

    lim = max(0.15, float(np.nanpercentile(np.abs(np.concatenate([drift, jitter])), 97)) + 0.02)
    lim = round(min(lim, 0.5), 2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.suptitle(suptitle, fontsize=9)

    def _quad_scaffold(ax):
        ax.axhspan(-lim, 0,   facecolor="#FFF0F0", zorder=0)
        ax.axhspan(0,    lim, facecolor="#F0F4FF", zorder=0)
        ax.plot([-lim, lim], [-lim, lim], "-", color="0.35", lw=1.0, zorder=1)
        ax.axhline(0, color="0.6", lw=0.6, ls="--", zorder=1)
        ax.axvline(0, color="0.6", lw=0.6, ls="--", zorder=1)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("Drift OMS Index", fontsize=9)
        ax.set_ylabel("Jitter OMS Index", fontsize=9)
        ax.set_aspect("equal"); ax.tick_params(labelsize=7)

    ax = axes[0, 0]
    _quad_scaffold(ax)
    sc = ax.scatter(drift, jitter, c=osi, cmap="viridis", vmin=0, vmax=1,
                    s=28, alpha=0.85, zorder=3, linewidths=0.3, edgecolors="k")
    plt.colorbar(sc, ax=ax, label="OSI (circular)", fraction=0.046, pad=0.04)
    ax.set_title("Colored by OSI\n(0 = flat tuning, 1 = sharply tuned)", fontsize=8)

    ax = axes[0, 1]
    _quad_scaffold(ax)
    for ov, oc, ol in zip(ori_vals, ori_colors, ori_labels):
        mask = pref_ori == ov
        ax.scatter(drift[mask], jitter[mask], c=oc, s=28, alpha=0.85, zorder=3,
                   linewidths=0.3, edgecolors="k", label=f"{ol}  (n={mask.sum()})")
    ax.legend(fontsize=7, loc="upper left", title="Pref. ori.", title_fontsize=7)
    ax.set_title("Colored by preferred orientation\n(uniform → not orientation-gated)", fontsize=8)

    ax = axes[1, 0]
    mask = np.isfinite(drift) & np.isfinite(osi)
    if mask.sum() >= 3:
        r_val, p_val = pearsonr(drift[mask], osi[mask])
        r_str = f"r = {r_val:+.3f},  p = {p_val:.3g}"
        if mask.sum() >= 2 and np.std(drift[mask]) > 1e-9:
            m, b = np.polyfit(drift[mask], osi[mask], 1)
            xl = np.array([-lim, lim])
            ax.plot(xl, m * xl + b, "--", color="#E65100", lw=1.4, zorder=2, label="OLS fit")
    else:
        r_str = "r = n/a"
    ax.scatter(drift, osi, c="#555", s=18, alpha=0.65, linewidths=0, zorder=3)
    ax.axvline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Drift OMS Index", fontsize=9)
    ax.set_ylabel("OSI", fontsize=9)
    ax.set_title("Drift OMS vs OSI\n(correlated → orientation tuning drives OMS)", fontsize=8)
    ax.text(0.98, 0.03, f"n={mask.sum()}\n{r_str}", ha="right", va="bottom",
            transform=ax.transAxes, fontsize=7.5, color="#333")
    if mask.sum() >= 2:
        ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)

    ax = axes[1, 1]
    dm_pos  = drift  > 0.05
    jit_pos = jitter > 0.05
    width, x = 0.25, np.arange(4)
    ax.bar(x - width, [int((pref_ori == o).sum())             for o in ori_vals],
           width, label=f"All (n={len(pref_ori)})",
           color="#90A4AE", alpha=0.85, edgecolor="k", linewidth=0.4)
    ax.bar(x,         [int(((pref_ori == o) & dm_pos).sum())  for o in ori_vals],
           width, label=f"Drift DM+ >0.05 (n={int(dm_pos.sum())})",
           color="#C62828", alpha=0.85, edgecolor="k", linewidth=0.4)
    ax.bar(x + width, [int(((pref_ori == o) & jit_pos).sum()) for o in ori_vals],
           width, label=f"Jitter DM+ >0.05 (n={int(jit_pos.sum())})",
           color="#1565C0", alpha=0.85, edgecolor="k", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(ori_labels, fontsize=9)
    ax.set_xlabel("Preferred orientation (from DM tuning curve)", fontsize=9)
    ax.set_ylabel("Unit count", fontsize=9)
    ax.set_title(
        "Pref. ori. distribution: all vs DM+ subpopulations\n"
        "(uniform → no orientation gating; peaked → OTSS-like)", fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _quadrant_osi_page(pdf, model_name, output_oms, manifold_results):
    """Two PDF pages: center-stimulus OSI page, then manifold output_nl OSI page."""
    if output_oms:

        n_centers = len(set(m[0] for m in output_oms[0].get("conditions_meta", [])))
        if n_centers <= 1:
            fig, ax = plt.subplots(figsize=(8.5, 5))
            ax.axis("off")
            ax.text(0.5, 0.5,
                    f"{model_name} — OSI page skipped\n\n"
                    f"Only {n_centers} center orientation in output-OMS stim "
                    f"(--cond-set 24 / Dyballa).\n"
                    f"Circular OSI requires ≥2 center orientations to be "
                    f"informative.\n"
                    f"OSSI (matched vs mismatched) is still valid and is shown "
                    f"on the next page.",
                    ha="center", va="center", fontsize=10)
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        else:
            osi, pref_ori = _compute_osi_from_output_oms(output_oms)
            drift  = np.array([r["drift_oms"]  for r in output_oms])
            jitter = np.array([r["jitter_oms"] for r in output_oms])
            _draw_osi_quad_page(
                pdf,
                f"{model_name} — OMS quadrant colored by orientation selectivity"
                "  [center-stimulus output OMS]\n"
                "Question: are drift-DM+ units the ones with high OSI / a specific preferred orientation?",
                drift, jitter, osi, pref_ori,
            )

    ld = manifold_results.get("layers", {}).get("output_nl", {})
    if ld.get("skipped", True):
        return
    if "unit_osi" not in ld:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5,
                "Manifold OSI/pref_ori not in cache.\n"
                "Regenerate cache (delete --cache file and re-run) to enable this page.",
                ha="center", va="center", transform=ax.transAxes, fontsize=11,
                bbox=dict(facecolor="#FFF9C4", edgecolor="#F9A825", boxstyle="round"))
        ax.axis("off")
        fig.suptitle(f"{model_name} — Manifold output_nl OSI [cache needs regeneration]",
                     fontsize=9)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        return
    _draw_osi_quad_page(
        pdf,
        f"{model_name} — OMS quadrant colored by orientation selectivity"
        "  [manifold output_nl]\n"
        "Question: are drift-DM+ units the ones with high OSI / a specific preferred orientation?",
        ld["unit_drift_oms"], ld["unit_jitter_oms"],
        ld["unit_osi"],       ld["unit_pref_ori"],
    )


def _ossi_oms_page(pdf, model_name, output_oms, manifold_results):
    """
    OMS vs OSSI scatter — tests whether OMS is just OTSS (Orientation-Tuned
    Surround Suppression, Nienborg et al. 2013 / 9290.full.pdf).

    OSSI = (DM_cross − DM_iso) / (DM_cross + DM_iso)
      DM_cross: mean DM std when surround orientation ≠ center  (cross-surround)
      DM_iso  : mean DM std when surround orientation == center  (iso-surround)
      OSSI > 0: more DM drive when surrounds differ  → OTSS-like
      OSSI < 0: more DM drive when surrounds match   → reverse selectivity

    If drift OMS ≈ OTSS, Pearson r(drift_oms, OSSI) ≈ +1.
    Two panels: (1) center-stimulus output OMS  (2) manifold output_nl (OSSI = −ori_pref)
    """
    from scipy.stats import pearsonr

    # ── Center-stimulus OSSI from output_oms ─────────────────────────────────
    if output_oms:
        drift_center = np.array([r["drift_oms"] for r in output_oms])
        ossi_center  = []
        for r in output_oms:
            dm_stds  = r["drift_dm_stds"]
            matched  = r["is_matched"]
            dm_cross = float(dm_stds[~matched].mean()) if (~matched).any() else np.nan
            dm_iso   = float(dm_stds[ matched].mean()) if  matched.any()  else np.nan
            denom    = dm_cross + dm_iso
            ossi_center.append(
                (dm_cross - dm_iso) / (denom + 1e-8) if denom > 1e-8 else 0.0)
        ossi_center = np.array(ossi_center)
    else:
        drift_center = ossi_center = None

    # ── Manifold output_nl OSSI = −unit_ori_pref ─────────────────────────────
    ld = manifold_results.get("layers", {}).get("output_nl", {})
    if not ld.get("skipped", True):
        drift_manifold = ld["unit_drift_oms"]
        ossi_manifold  = -ld["unit_ori_pref"]   # matched−mismatch → invert for OSSI sign
    else:
        drift_manifold = ossi_manifold = None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(
        f"{model_name} — OMS vs OSSI (Orientation-Specific Suppression Index)\n"
        "OTSS null hypothesis: OMS is driven by orientation selectivity in the center.\n"
        "If true, drift OMS ∝ OSSI (r ≈ +1).  "
        "If false (genuine OMS), r ≈ 0.",
        fontsize=9)

    panels = [
        (drift_center,   ossi_center,   "Center-stimulus output OMS\nvs OSSI (from drift_dm_stds)"),
        (drift_manifold, ossi_manifold, "Manifold output_nl OMS\nvs OSSI (= −ori_pref)"),
    ]

    for ax, (oms_vals, ossi_vals, title) in zip(axes, panels):
        if oms_vals is None or ossi_vals is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11)
            ax.set_title(title, fontsize=8)
            continue

        mask = np.isfinite(oms_vals) & np.isfinite(ossi_vals)
        x, y = oms_vals[mask], ossi_vals[mask]

        if len(x) >= 3:
            r, p = pearsonr(x, y)
            r_str = f"r = {r:+.3f},  p = {p:.3g}"
        else:
            r_str = "r = n/a"

        xlim = max(np.abs(x).max() * 1.05, 0.05) if len(x) else 0.3
        ylim = max(np.abs(y).max() * 1.05, 0.05) if len(y) else 0.3

        if len(x) >= 2 and np.std(x) > 1e-9:
            m, b = np.polyfit(x, y, 1)
            xs = np.array([-xlim, xlim])
            ax.plot(xs, m * xs + b, "--", color="#E65100", lw=1.4, zorder=2,
                    label=f"OLS fit")

        ax.axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)
        ax.axvline(0, color="0.6", lw=0.6, ls=":", zorder=1)
        ax.scatter(x, y, c="#1B5E20", s=22, alpha=0.72, zorder=3,
                   linewidths=0.3, edgecolors="k")

        ax.set_xlim(-xlim, xlim)
        ax.set_ylim(-ylim, ylim)
        ax.set_xlabel("Drift OMS Index", fontsize=9)
        ax.set_ylabel("OSSI  (DM_cross − DM_iso) / (DM_cross + DM_iso)", fontsize=8)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=7)
        if len(x) >= 2:
            ax.legend(fontsize=7, loc="upper left", framealpha=0.85)
        ax.text(0.98, 0.03, f"n = {mask.sum()}\n{r_str}",
                ha="right", va="bottom", transform=ax.transAxes,
                fontsize=7.5, color="#333")

    plt.tight_layout(rect=[0, 0.02, 1, 0.88])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _residual_oms_page(pdf, model_name, output_oms, manifold_results):
    """
    After regressing out OSSI from drift OMS, test whether residual differential-
    motion sensitivity remains across the population.

    For each OMS source (center-stimulus, manifold output_nl):
      1. OLS: drift_oms = a·OSSI + b + ε  (OSSI is predictor)
      2. residual = drift_oms − (a·OSSI + b)
      3. Wilcoxon signed-rank test: residual > 0?
      4. Scatter: residual vs jitter_oms  (correlated → shared genuine-OMS factor)

    Layout: 2 rows (center-stimulus / manifold) × 3 columns
      Col 1 — drift OMS vs OSSI + OLS line  (what OSSI explains)
      Col 2 — residual distribution + Wilcoxon annotation
      Col 3 — residual drift OMS vs jitter OMS (test for shared genuine-OMS signal)
    """
    from scipy.stats import pearsonr, wilcoxon as _wil

    def _do_regression(oms_vals, ossi_vals):
        mask = np.isfinite(oms_vals) & np.isfinite(ossi_vals)
        if mask.sum() < 3:
            return None
        x_ossi = ossi_vals[mask]
        x_oms  = oms_vals[mask]
        # Degenerate predictor (e.g. single-condition --ori-pairs run → OSSI has
        # no variance) makes polyfit's lstsq singular ("SVD did not converge").
        # Skip the regression panel gracefully rather than crash.
        if np.std(x_ossi) < 1e-9 or np.std(x_oms) < 1e-12:
            return None
        m, b   = np.polyfit(x_ossi, x_oms, 1)
        pred   = m * x_ossi + b
        resid  = x_oms - pred
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((x_oms - x_oms.mean()) ** 2))
        r2     = 1.0 - ss_res / (ss_tot + 1e-12)
        try:
            _, p_wil = _wil(resid, alternative="greater")
        except Exception:
            p_wil = 1.0
        r_full, _ = pearsonr(x_ossi, x_oms)
        return dict(mask=mask, x_ossi=x_ossi, x_oms=x_oms,
                    m=m, b=b, resid=resid, r2=r2, r_full=r_full, p_wil=p_wil)

    # ── Assemble data for each row ────────────────────────────────────────────
    rows = []

    # Row 0: center-stimulus
    if output_oms:
        drift_c  = np.array([r["drift_oms"]  for r in output_oms])
        jitter_c = np.array([r["jitter_oms"] for r in output_oms])
        ossi_c   = []
        for r in output_oms:
            dm, matched = r["drift_dm_stds"], r["is_matched"]
            dm_cross = float(dm[~matched].mean()) if (~matched).any() else np.nan
            dm_iso   = float(dm[ matched].mean()) if  matched.any()  else np.nan
            denom    = dm_cross + dm_iso
            ossi_c.append((dm_cross - dm_iso) / (denom + 1e-8) if denom > 1e-8 else 0.0)
        ossi_c = np.array(ossi_c)
        reg_c  = _do_regression(drift_c, ossi_c)
        rows.append(("Center-stimulus", drift_c, jitter_c, ossi_c, reg_c))
    else:
        rows.append(("Center-stimulus", None, None, None, None))

    # Row 1: manifold output_nl
    ld = manifold_results.get("layers", {}).get("output_nl", {})
    if not ld.get("skipped", True):
        drift_m  = ld["unit_drift_oms"]
        jitter_m = ld["unit_jitter_oms"]
        ossi_m   = -ld["unit_ori_pref"]
        reg_m    = _do_regression(drift_m, ossi_m)
        rows.append(("Manifold output_nl", drift_m, jitter_m, ossi_m, reg_m))
    else:
        rows.append(("Manifold output_nl", None, None, None, None))

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(
        f"{model_name} — Residual OMS after regressing out OSSI\n"
        "Question: does differential-motion sensitivity survive orientation-contrast removal?\n"
        "If residual > 0 (Wilcoxon p < 0.05) → genuine motion computation beyond OTSS.",
        fontsize=9)

    col_titles = [
        "Col 1: drift OMS vs OSSI\n(OLS line; R² = variance explained by OSSI)",
        "Col 2: residual OMS distribution\n(after OSSI regression; Wilcoxon p: residual > 0?)",
        "Col 3: residual drift OMS vs jitter OMS\n(shared factor → genuine OMS signal)",
    ]
    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct, fontsize=7.5, pad=6)

    for row_i, (row_label, drift_vals, jitter_vals, ossi_vals, reg) in enumerate(rows):
        ax0, ax1, ax2 = axes[row_i, 0], axes[row_i, 1], axes[row_i, 2]
        ax0.set_ylabel(f"{row_label}\nDrift OMS", fontsize=8)

        if reg is None:
            for ax in (ax0, ax1, ax2):
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=10)
            continue

        x_ossi, x_oms, m, b = reg["x_ossi"], reg["x_oms"], reg["m"], reg["b"]
        resid, r2, r_full, p_wil = reg["resid"], reg["r2"], reg["r_full"], reg["p_wil"]
        n = len(x_oms)

        # ── Col 0: drift OMS vs OSSI ──────────────────────────────────────────
        xlim0 = max(np.abs(x_ossi).max() * 1.05, 0.05)
        ylim0 = max(np.abs(x_oms).max()  * 1.05, 0.05)
        xs = np.array([-xlim0, xlim0])
        ax0.scatter(x_ossi, x_oms, c="#555", s=16, alpha=0.6, linewidths=0,
                    zorder=3)
        ax0.plot(xs, m * xs + b, "--", color="#E65100", lw=1.6, zorder=4,
                 label=f"OLS  r={r_full:+.3f}  R²={r2:.3f}")
        ax0.axhline(0, color="0.65", lw=0.6, ls=":")
        ax0.axvline(0, color="0.65", lw=0.6, ls=":")
        ax0.set_xlim(-xlim0, xlim0); ax0.set_ylim(-ylim0, ylim0)
        ax0.set_xlabel("OSSI", fontsize=8)
        ax0.legend(fontsize=7, loc="upper left", framealpha=0.85)
        ax0.tick_params(labelsize=7)

        # ── Col 1: residual distribution ──────────────────────────────────────
        ax1.hist(resid, bins=30, color="#1B5E20", alpha=0.65, edgecolor="k",
                 linewidth=0.3, density=True)
        ax1.axvline(0,              color="k",       lw=1.0, ls="-",  zorder=4)
        ax1.axvline(resid.mean(),   color="#E65100",  lw=1.4, ls="--", zorder=5,
                    label=f"mean = {resid.mean():+.4f}")
        frac_pos = float((resid > 0).mean())
        p_str    = f"p = {p_wil:.3g}" if p_wil >= 1e-4 else f"p = {p_wil:.2e}"
        ax1.text(0.97, 0.97,
                 f"n = {n}\n{frac_pos*100:.0f}% > 0\nWilcoxon {p_str}",
                 ha="right", va="top", transform=ax1.transAxes,
                 fontsize=7.5, color="#333",
                 bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
        ax1.set_xlabel("Residual drift OMS", fontsize=8)
        ax1.set_ylabel("density", fontsize=8)
        ax1.legend(fontsize=7)
        ax1.tick_params(labelsize=7)

        # ── Col 2: residual drift OMS vs jitter OMS ──────────────────────────
        # align jitter to the same mask used for regression
        jit_masked = jitter_vals[reg["mask"]]
        mask2 = np.isfinite(jit_masked)
        rx, ry = resid[mask2], jit_masked[mask2]
        if len(rx) >= 3:
            r_rj, p_rj = pearsonr(rx, ry)
            rj_str = f"r = {r_rj:+.3f},  p = {p_rj:.3g}"
            if len(rx) >= 2 and np.std(rx) > 1e-9:
                mr, br = np.polyfit(rx, ry, 1)
                xlim2  = max(np.abs(rx).max() * 1.05, 0.05)
                xs2    = np.array([-xlim2, xlim2])
                ax2.plot(xs2, mr * xs2 + br, "--", color="#1565C0", lw=1.4, zorder=2)
        else:
            rj_str = "r = n/a"
            xlim2  = 0.1
        ax2.scatter(rx, ry, c="#7B1FA2", s=16, alpha=0.65, linewidths=0, zorder=3)
        ax2.axhline(0, color="0.65", lw=0.6, ls=":")
        ax2.axvline(0, color="0.65", lw=0.6, ls=":")
        ax2.set_xlabel("Residual drift OMS", fontsize=8)
        ax2.set_ylabel("Jitter OMS", fontsize=8)
        ax2.text(0.97, 0.03, rj_str, ha="right", va="bottom",
                 transform=ax2.transAxes, fontsize=7.5, color="#333")
        ax2.tick_params(labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _selected_cells_page(pdf, model_name, sel_pairs,
                         cell_indices, cluster_ids,
                         grad_signed, grad_sq, stas, num_before):
    """Grid page: STA + signed gradient RF (RdBu_r) for RF-validated cells."""
    ci_to_idx = {ci: i for i, ci in enumerate(cell_indices)}
    valid = [(ci, clu) for ci, clu in sel_pairs if ci in ci_to_idx]
    n_sel = len(valid)
    if n_sel == 0:
        return

    ncols = 8
    nrows = int(np.ceil(n_sel / ncols))
    fig, axes = plt.subplots(nrows * 2, ncols,
                             figsize=(ncols * 2.2, nrows * 4.2))
    if axes.ndim == 1:
        axes = axes.reshape(2, ncols)
    fig.suptitle(f"{model_name} — RF-validated cells (n={n_sel})\n"
                 "Odd rows: STA peak   Even rows: Signed gradient RF (RdBu_r)",
                 fontsize=9)

    for k, (ci, clu) in enumerate(valid):
        row, col = divmod(k, ncols)
        ax_sta = axes[row * 2,     col]
        ax_gr  = axes[row * 2 + 1, col]
        idx = ci_to_idx[ci]

        sta = stas[idx]
        bf  = int(np.abs(sta).max(axis=(1, 2)).argmax())
        sta_d = _normalize_display(sta[bf])
        ax_sta.imshow(sta_d, cmap="RdBu_r", vmin=-1, vmax=1,
                      origin="upper", aspect="equal")
        ax_sta.set_title(f"c{ci}/{clu}", fontsize=6)
        ax_sta.set_xticks([]); ax_sta.set_yticks([])

        gs_map = grad_signed[idx]
        vlim   = max(abs(float(gs_map.min())), abs(float(gs_map.max()))) + 1e-12
        ax_gr.imshow(gs_map, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                     origin="upper", aspect="equal")
        yx = np.unravel_index(grad_sq[idx].argmax(), grad_sq[idx].shape)
        ax_gr.plot(yx[1], yx[0], "k+", ms=6, lw=1.0)
        ax_gr.set_xticks([]); ax_gr.set_yticks([])

    for k in range(n_sel, nrows * ncols):
        row, col = divmod(k, ncols)
        axes[row * 2,     col].axis("off")
        axes[row * 2 + 1, col].axis("off")

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _percond_layer_oms_page(pdf, model_name, manifold_results,
                            focus_conds=None):

    layer_names = manifold_results.get("layer_names", [])
    layer_oms   = manifold_results.get("layer_oms", {})
    if not layer_names:
        return
    # Layers that actually carry a per_cond dict (old caches won't have it).
    pc_layers = [ln for ln in layer_names
                 if isinstance(layer_oms.get(ln, {}).get("per_cond"), dict)
                 and layer_oms[ln]["per_cond"]]
    if not pc_layers:
        fig, ax = plt.subplots(figsize=(8.5, 4))
        ax.axis("off")
        ax.text(0.5, 0.5,
                f"{model_name} — per-condition layer OMSI unavailable\n\n"
                "layer_oms has no 'per_cond' field.\n"
                "Regenerate the manifold cache (delete the --cache .pkl and "
                "re-run) to populate it.",
                ha="center", va="center", fontsize=10,
                bbox=dict(facecolor="#FFF9C4", edgecolor="#F9A825",
                          boxstyle="round"))
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        return

    # All condition tuples present (union across layers; they share the grid).
    all_conds = sorted(set().union(
        *[set(layer_oms[ln]["per_cond"].keys()) for ln in pc_layers]))
    sfs_present = sorted({sf for (_, _, sf) in all_conds})

    # Pick focus conditions: C45/S90 at each SF if present, else any mismatched
    # (c_ori != s_ori) pair, else everything.
    if focus_conds is None:
        focus_conds = [(45, 90, sf) for sf in sfs_present
                       if (45, 90, sf) in all_conds]
        if not focus_conds:
            focus_conds = [(c, s, sf) for (c, s, sf) in all_conds if c != s]
        if not focus_conds:
            focus_conds = list(all_conds)
    focus_set = set(focus_conds)

    xi = list(range(len(pc_layers)))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle(
        f"{model_name} — Per-condition layer-by-layer OMSI\n"
        "Faint = every (C,S,SF) condition; bold = focus conditions "
        f"(default C45/S90).  X = capture-layer order.",
        fontsize=9)

    for ax, dyn in zip(axes, ["drift", "jitter"]):
        # Faint context traces: every present condition.
        for (c_ori, s_ori, sf) in all_conds:
            ys = [layer_oms[ln]["per_cond"].get((c_ori, s_ori, sf), {}).get(dyn,
                                                                            np.nan)
                  for ln in pc_layers]
            if np.all(np.isnan(ys)):
                continue
            ax.plot(xi, ys, color="0.8", lw=0.7, alpha=0.6, zorder=1)

        # Bold focus traces with a color cycle.
        focus_sorted = sorted(focus_set)
        cmap = plt.cm.viridis(np.linspace(0, 0.9, max(len(focus_sorted), 1)))
        for k, (c_ori, s_ori, sf) in enumerate(focus_sorted):
            ys = [layer_oms[ln]["per_cond"].get((c_ori, s_ori, sf), {}).get(dyn,
                                                                            np.nan)
                  for ln in pc_layers]
            if np.all(np.isnan(ys)):
                continue
            ax.plot(xi, ys, color=cmap[k], lw=2.0, marker="o", ms=5, zorder=3,
                    label=f"C{c_ori}/S{s_ori}@SF{sf:g}")

        ax.axhline(0, color="k", ls="--", lw=0.7, alpha=0.5)
        ax.set_xticks(xi)
        ax.set_xticklabels(pc_layers, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(f"{dyn.capitalize()} OMSI (per condition)", fontsize=9)
        ax.set_title(f"{dyn.capitalize()} OMSI per layer", fontsize=9)
        ax.tick_params(labelsize=7)
        if focus_sorted:
            ax.legend(fontsize=6.5, loc="best", framealpha=0.85)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def save_pdf(out_path, model_name,
             cell_indices, cluster_ids,
             stas, sta_n_spikes, grad_signed, grad_sq,
             manifold_results, output_oms,
             num_before, ref_cache_path=None,
             grad_snrs=None, rf_snr_min=0.0):
    n_cells = len(cell_indices)
    oms_lookup = {r["ci"]: r for r in (output_oms or [])}
    layer_names = manifold_results["layer_names"]
    layer_oms   = manifold_results["layer_oms"]
    layers      = manifold_results["layers"]

    log(f"\nWriting PDF: {out_path}")
    with PdfPages(out_path) as pdf:

        # ── PER-CELL PAGES: STA + wn + gradient + wn ─────────────────────────
        if stas is None or grad_signed is None:
            log("  Skipping per-cell RF pages (manifold-only mode).")
        for idx, ci in (enumerate(cell_indices) if (stas is not None and grad_signed is not None) else []):
            sta       = stas[idx]          # (window, H, W)
            n_spk     = sta_n_spikes[idx]
            gmap_s    = grad_signed[idx]   # (H, W) signed, for display
            gmap_sq   = grad_sq[idx]       # (H, W) squared, for wavenumber + centre
            oms_info  = oms_lookup.get(ci, {})

            # Best STA frame
            fe = np.abs(sta).max(axis=(1, 2))
            bf = int(fe.argmax())
            sta_peak = sta[bf]
            t_rel    = bf - num_before

            fig = plt.figure(figsize=(14, 4.5))
            gs  = GridSpec(1, 5, figure=fig, wspace=0.4)
            fig.suptitle(
                f"{model_name}  |  model cell {ci}  cluster {cluster_ids[idx]}\n"
                f"STA peak t={t_rel:+d}  (n_spikes={n_spk:.0f})    "
                f"drift_oms={oms_info.get('drift_oms', float('nan')):+.3f}  "
                f"jitter_oms={oms_info.get('jitter_oms', float('nan')):+.3f}  "
                f"ori_gate={oms_info.get('ori_gate', float('nan')):+.3f}",
                fontsize=9)

            # Panel 0: STA peak frame
            ax0 = fig.add_subplot(gs[0])
            sta_d = _normalize_display(sta_peak)
            im = ax0.imshow(sta_d, cmap="RdBu_r", vmin=-1, vmax=1,
                            origin="upper", aspect="equal")
            plt.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
            ax0.set_title(f"STA peak (t={t_rel:+d})", fontsize=8)
            ax0.set_xticks([]); ax0.set_yticks([])

            # Panel 1: STA wavenumber spectrum
            ax1 = fig.add_subplot(gs[1])
            freqs_s, pwr_s = radial_power_spectrum(sta_peak)
            if freqs_s.size > 1:
                ax1.semilogy(freqs_s[1:], pwr_s[1:] + 1e-12, color="#E53935", lw=1.5)
                ax1.fill_between(freqs_s[1:], 1e-12, pwr_s[1:] + 1e-12,
                                 alpha=0.25, color="#E53935")
            ax1.set_xlabel("cycles / pixel", fontsize=7)
            ax1.set_ylabel("power", fontsize=7)
            ax1.set_title("STA wavenumber", fontsize=8)
            ax1.tick_params(labelsize=6)

            # Panel 2: Gradient RF (signed mean, RdBu_r)
            ax2 = fig.add_subplot(gs[2])
            vlim = max(abs(float(gmap_s.min())), abs(float(gmap_s.max()))) + 1e-12
            im2 = ax2.imshow(gmap_s, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                             origin="upper", aspect="equal")
            plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
            yx = np.unravel_index(gmap_sq.argmax(), gmap_sq.shape)
            ax2.plot(yx[1], yx[0], "k+", ms=8, lw=1.2)
            ax2.set_title("Gradient RF (signed mean ∇)", fontsize=8)
            ax2.set_xticks([]); ax2.set_yticks([])

            # Panel 3: Gradient RF wavenumber spectrum
            ax3 = fig.add_subplot(gs[3])
            freqs_g, pwr_g = radial_power_spectrum(gmap_sq)
            if freqs_g.size > 1:
                ax3.semilogy(freqs_g[1:], pwr_g[1:] + 1e-12, color="#1565C0", lw=1.5)
                ax3.fill_between(freqs_g[1:], 1e-12, pwr_g[1:] + 1e-12,
                                 alpha=0.25, color="#1565C0")
            ax3.set_xlabel("cycles / pixel", fontsize=7)
            ax3.set_ylabel("power", fontsize=7)
            ax3.set_title("Gradient RF wavenumber", fontsize=8)
            ax3.tick_params(labelsize=6)

            # Panel 4: overlay — STA with gradient contour
            ax4 = fig.add_subplot(gs[4])
            ax4.imshow(sta_d, cmap="RdBu_r", vmin=-1, vmax=1,
                       origin="upper", aspect="equal")
            gn = np.abs(gmap_s) / (np.abs(gmap_s).max() + 1e-10)
            ax4.contour(gn, levels=[0.70], colors=["k"], linewidths=[1.0])
            ax4.plot(yx[1], yx[0], "k+", ms=8, lw=1.2)
            ax4.set_title("STA + grad contour (70%)", fontsize=8)
            ax4.set_xticks([]); ax4.set_yticks([])

            plt.tight_layout(rect=[0, 0, 1, 0.88])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # ── RF-VALIDATED CELLS GRID ───────────────────────────────────────────
        if stas is not None and grad_signed is not None:
            _selected_cells_page(pdf, model_name, SELECTED_CELLS,
                                 cell_indices, cluster_ids,
                                 grad_signed, grad_sq, stas, num_before)

            # ── WAVENUMBER COMPARISON: all cells overlaid ─────────────────────
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            fig.suptitle(f"{model_name} — Wavenumber spectra (all cells)", fontsize=10)
            cmap_cells = plt.cm.tab20(np.linspace(0, 1, n_cells))
            for idx, ci in enumerate(cell_indices):
                sta_peak = stas[idx][int(np.abs(stas[idx]).max(axis=(1, 2)).argmax())]
                f_s, p_s = radial_power_spectrum(sta_peak)
                f_g, p_g = radial_power_spectrum(grad_sq[idx])
                col = cmap_cells[idx]
                if f_s.size > 1:
                    axes[0].semilogy(f_s[1:], p_s[1:] + 1e-12, color=col,
                                     lw=0.9, alpha=0.8, label=f"c{ci}")
                if f_g.size > 1:
                    axes[1].semilogy(f_g[1:], p_g[1:] + 1e-12, color=col,
                                     lw=0.9, alpha=0.8, label=f"c{ci}")
            for ax, title in zip(axes, ["STA wavenumber", "Gradient RF wavenumber"]):
                ax.set_xlabel("cycles / pixel", fontsize=8)
                ax.set_ylabel("power", fontsize=8)
                ax.set_title(title, fontsize=9)
                ax.tick_params(labelsize=7)
                if n_cells <= 20:
                    ax.legend(fontsize=5, ncol=2)
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # ── MANIFOLD GEOMETRY + OMS LAYER PROFILE ────────────────────────────
        valid_layers = [ln for ln in layer_names
                        if not layers.get(ln, {}).get("skipped", True)]
        if valid_layers:
            xi   = list(range(len(valid_layers)))
            xlbl = valid_layers

            lids    = [layers[ln]["lid"]                      for ln in valid_layers]
            evs     = [layers[ln].get("explained_var", np.nan) for ln in valid_layers]
            n_units = [layers[ln]["n_active"]                 for ln in valid_layers]
            drift   = [layer_oms[ln]["drift_oms"]             for ln in valid_layers]
            jitter  = [layer_oms[ln]["jitter_oms"]            for ln in valid_layers]
            origate = [layer_oms[ln]["ori_gating_index"]      for ln in valid_layers]

            r_dcs = []
            for ln in valid_layers:
                dc3 = layers[ln]["diffmap_coords"][:, :3]
                centroid = dc3.mean(axis=0)
                r_dcs.append(float(
                    np.sqrt(((dc3 - centroid) ** 2).sum(axis=1)).mean()))

            kw = dict(marker="o", lw=2, ms=6)
            fig, axes = plt.subplots(2, 2, figsize=(13, 10))
            fig.suptitle(f"{model_name} — Manifold geometry per layer", fontsize=11)

            # A. LID
            ax = axes[0, 0]
            ax.plot(xi, lids, color="#7B1FA2", **kw)
            ax.set_xticks(xi); ax.set_xticklabels(xlbl, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("LID (local intrinsic dimensionality)", fontsize=9)
            ax.set_title("A. LID per layer", fontsize=9)
            ax.axhline(1, color="k", ls=":", lw=0.8, alpha=0.4)
            for x, y in zip(xi, lids):
                ax.text(x, y + 0.08, f"{y:.2f}", ha="center", fontsize=7)

            # B. R_DC
            ax = axes[0, 1]
            ax.plot(xi, r_dcs, color="#E65100", **kw)
            ax.set_xticks(xi); ax.set_xticklabels(xlbl, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("R_DC — mean dist from centroid (DC1–3)", fontsize=9)
            ax.set_title("B. Manifold radius (DC1–3)", fontsize=9)
            for x, y in zip(xi, r_dcs):
                ax.text(x, y * 1.04, f"{y:.4f}", ha="center", fontsize=7)

            # C. Drift + Jitter + Ori-gate OMS
            ax = axes[1, 0]
            ax.plot(xi, drift,   color="#E53935", label="Drift OMS",  **kw)
            ax.plot(xi, jitter,  color="#1565C0", label="Jitter OMS", ls="--", **kw)
            ax.plot(xi, origate, color="#2E7D32", label="Ori-gating", ls=":",  **kw)
            ax.axhline(0, color="k", ls="--", lw=0.7, alpha=0.5)
            ax.set_xticks(xi); ax.set_xticklabels(xlbl, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("OMS / Gating Index", fontsize=9)
            ax.set_title("C. OMS indices per layer", fontsize=9)
            ax.legend(fontsize=8)

            # D. nTF EV + n_active
            ax = axes[1, 1]
            ax2 = ax.twinx()
            ax.plot(xi, evs, color="#2E7D32", **kw, label="nTF explained var")
            ax2.bar(xi, n_units, color="#90A4AE", alpha=0.35)
            ax.set_xticks(xi); ax.set_xticklabels(xlbl, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("nTF explained variance", fontsize=9, color="#2E7D32")
            ax.tick_params(axis="y", labelcolor="#2E7D32")
            ax2.set_ylabel("n_active units", fontsize=9, color="#555")
            ax.set_title("D. nTF fit quality + active units", fontsize=9)
            ax.set_ylim(max(0, min(evs) - 0.05), 1.02)

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # ── DIFFUSION MAP PER LAYER ───────────────────────────────────────────
        for lname in layer_names:
            ld = layers.get(lname, {})
            if ld.get("skipped", True):
                continue
            dc   = ld["diffmap_coords"]    # (n_active, n_comp)
            dri  = ld["unit_drift_oms"]
            jit  = ld["unit_jitter_oms"]
            ori  = ld["unit_ori_pref"]
            lid  = ld["lid"]
            ev   = ld.get("explained_var", float("nan"))

            fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
            fig.suptitle(
                f"{model_name}  |  layer: {lname}  "
                f"(n_active={ld['n_active']}, LID={lid:.2f}, nTF_EV={ev:.3f})",
                fontsize=9)

            for ax, color_vals, label, cmap in zip(
                axes,
                [dri, jit, ori],
                ["Drift OMS", "Jitter OMS", "Ori pref (matched−mis)"],
                ["RdBu_r", "RdBu_r", "PiYG"],
            ):
                sc = ax.scatter(dc[:, 0], dc[:, 1], c=color_vals, cmap=cmap,
                                s=6, alpha=0.7, vmin=-1, vmax=1)
                plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title(label, fontsize=8)
                ax.set_xlabel("DC₁", fontsize=7); ax.set_ylabel("DC₂", fontsize=7)
                ax.tick_params(labelsize=6)

            plt.tight_layout(rect=[0, 0, 1, 0.91])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # ── OUTPUT OMS SUMMARY (bars: drift, jitter, ori-gate) ───────────────
        if output_oms:
            fig, axes = plt.subplots(3, 1, figsize=(max(8, len(output_oms) * 0.22), 9),
                                     sharex=True)
            fig.suptitle(f"{model_name} — Output OMS scores (center-stimulus, all cells)",
                         fontsize=10)
            cis    = [r["ci"]         for r in output_oms]
            drift  = [r["drift_oms"]  for r in output_oms]
            jitter = [r["jitter_oms"] for r in output_oms]
            ori    = [r["ori_gate"]   for r in output_oms]
            xs     = range(len(cis))

            axes[0].bar(xs, drift,
                        color=["#E53935" if d > 0.05 else "#90A4AE" for d in drift])
            axes[0].axhline(0.05, ls="--", color="k", lw=0.7)
            axes[0].axhline(0,    ls="-",  color="k", lw=0.4)
            axes[0].set_ylabel("Drift OMS", fontsize=8)

            axes[1].bar(xs, jitter,
                        color=["#1565C0" if j > 0.05 else "#90A4AE" for j in jitter])
            axes[1].axhline(0.05, ls="--", color="k", lw=0.7)
            axes[1].axhline(0,    ls="-",  color="k", lw=0.4)
            axes[1].set_ylabel("Jitter OMS", fontsize=8)

            axes[2].bar(xs, ori,
                        color=["#2E7D32" if o > 0.10 else "#90A4AE" for o in ori])
            axes[2].axhline(0.10, ls="--", color="k", lw=0.7)
            axes[2].axhline(0,    ls="-",  color="k", lw=0.4)
            axes[2].set_ylabel("Ori-gating", fontsize=8)
            axes[2].set_xticks(list(xs))
            axes[2].set_xticklabels([f"c{c}" for c in cis],
                                    fontsize=5, rotation=90)
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # ── QUADRANT SCATTER: Drift vs Jitter OMS ────────────────────────────
        # Two panels side by side:
        #   Left  — output_oms scores (center-stimulus, all 195 cells)
        #   Right — manifold output_nl scores (non-RF-centred but full population)
        # Both overlaid with reference ns1 (red circles) and cortical (blue triangles)
        # from dyballa_oms_cache_merged.pkl when available.
        _quadrant_pages(pdf, model_name, output_oms, manifold_results, ref_cache_path,
                        grad_snrs=grad_snrs, rf_snr_min=rf_snr_min)
        _quadrant_osi_page(pdf, model_name, output_oms, manifold_results)
        _ossi_oms_page(pdf, model_name, output_oms, manifold_results)
        _residual_oms_page(pdf, model_name, output_oms, manifold_results)
        _genuine_oms_page(pdf, model_name, output_oms, manifold_results, ref_cache_path)
        # Layer-by-layer drift/jitter OMSI for individual conditions (e.g.
        # C45/S90@SF0.07). Needs a cache with the per_cond field; emits a notice
        # page for old caches.
        _percond_layer_oms_page(pdf, model_name, manifold_results)

    log(f"Saved: {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset",       default=None,
                    choices=list(PRESETS.keys()),
                    help="Named model preset; sets --model/--h5/--out/--cache/--model-name "
                         "defaults. Any explicitly passed flag still overrides.")
    ap.add_argument("--model",       default=None)
    ap.add_argument("--h5",          default=None)
    ap.add_argument("--out",         default=os.path.expanduser(
                                        "~/goldroger_gamma_rf_manifold.pdf"))
    ap.add_argument("--cache",       default=None,
                    help="pkl path; skip manifold if cache exists")
    ap.add_argument("--n-grad",      type=int, default=256)
    ap.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model-name",  default=None)
    ap.add_argument("--cell-include", type=int, nargs="+", default=None,
                    help="Cell indices to include in output OMS step (default: all)")
    ap.add_argument("--oms-out", default=None,
                    help="pkl path to save per-cell output OMS results including "
                         "per-condition arrays (drift/jitter stds per SF×ori condition)")
    ap.add_argument("--oms-in", default=None,
                    help="Load per-cell output OMS pkl instead of recomputing "
                         "(e.g. ~/javier_oms/goldroger_gamma_full_oms_percond.pkl)")
    ap.add_argument("--ref-cache", default=os.path.expanduser(
                        "~/javier_oms/dyballa_oms_cache_merged.pkl"),
                    help="Dyballa cache with ns1/cortical reference populations "
                         "for the quadrant plot (default: ~/javier_oms/dyballa_oms_cache_merged.pkl)")
    ap.add_argument("--og", action="store_true",
                    help="Run on OG GolDRoger model with corrected manifold parameters "
                         "(ntf_rank=16, diffmap_n_comp=14) to satisfy Whitney embedding "
                         "bound for the higher-ID hidden layers.")
    ap.add_argument("--ntf-rank",      type=int, default=None,
                    help="nTF decomposition rank (default: 12 for gamma, 16 for --og)")
    ap.add_argument("--diffmap-n-comp", type=int, default=None,
                    help="Number of diffusion map eigenvectors to keep "
                         "(default: 8 for gamma, 14 for --og)")
    ap.add_argument("--rf-snr-min", type=float, default=0.0,
                    help="Drop cells with gradient-RF SNR below this threshold "
                         "from the quadrant scatter (causal-peak / acausal-std, "
                         "same convention as wn_rf_clustering). 0 = no filter. "
                         "Preset can override (e.g. gamma_d3 sets rf_snr_min=4).")
    ap.add_argument("--center-radius", type=int, default=None,
                    help=f"Center disk radius in px for OMS_Grating (default "
                         f"{CENTER_RADIUS}). At SF=0.07: radius 20→2.8 cyc/disk, "
                         f"15→2.1, 12→1.7, 10→1.4. Keep ≥15 to stay ≥2 cyc.")
    ap.add_argument("--output-sfs", type=float, nargs="+", default=None,
                    help="Override the spatial frequencies (cycles/px) used for "
                         "BOTH the per-cell output OMS (OUTPUT_SFS) and the "
                         "manifold (MANIFOLD_SFS), applied AFTER the cond-set "
                         "branch. Use for small-RF models where the default SFs "
                         "give <1 cycle inside the disk — e.g. the one-hot "
                         "retinal models at --center-radius 5 need --output-sfs "
                         "0.3 to match the old radius-20/SF-0.07 cycle density "
                         "(2*r*SF cycles across the disk). Leaves ori grid intact.")
    ap.add_argument("--ori-pairs", nargs="+", default=None,
                    help="Restrict manifold + output OMS to specific (center,"
                         "surround) ori pairs, applied AFTER the cond-set branch. "
                         "Format: 'C,S' per pair, e.g. --ori-pairs 45,90 for a "
                         "single-condition manifold at C45/S90. Multiple allowed: "
                         "--ori-pairs 45,90 45,45. Single mismatched pair makes the "
                         "ori-gating index degenerate; drift/jitter OMS stay valid.")
    ap.add_argument("--cond-set", choices=["192", "24", "qro"], default="192",
                    help="Stimulus condition set for the manifold + per-cell OMS "
                         "analyses. '192' (default) = 4 motion×dyn × 16 ori-pairs "
                         "× 3 SFs at [0.04,0.06,0.08]. '24' = Dyballa 2 ori-pairs "
                         "× 3 SFs at [0.03,0.05,0.07] (4×2×3=24 conditions). "
                         "'qro' = biological qro-protocol match (128 conditions: "
                         "4 motion×dyn × 16 ori-pairs × 2 SFs at [0.02,0.04], "
                         "matching the OMS_Grating subset of ~/javier_oms/oms/"
                         "qro.csv). Output paths for 24 / qro get a '_24' / "
                         "'_qro' tag inserted before the extension so runs of "
                         "the same preset don't overwrite each other.")
    args = ap.parse_args()

    # Override stim params for 24-cond Dyballa mode (before any path resolution
    # so build_response_tensors and compute_output_oms pick up the new globals).
    # Both the manifold (build_response_tensors) and the per-cell output OMS
    # (compute_output_oms) get restricted, so both panels of the quadrant page
    # reflect the same 24-cond Dyballa probe. OSI / ori_gate become degenerate
    # under the 1-center-orientation restriction; the OSI page emits a notice
    # in that case. OSSI continues to work (matched vs mismatched contrast).
    #
    # Per-preset `dyballa_24 = {"center", "mismatch"}` overrides the default
    # (135°, 45°) anchor/mismatch — retinal presets set mismatch=90° because
    # only at that mismatch do retinal models show the expected jitter+ sign.
    if args.cond_set == "24":
        center, mismatch = DYBALLA_24_DEFAULT_CENTER, DYBALLA_24_DEFAULT_MISMATCH
        if args.preset and "dyballa_24" in PRESETS[args.preset]:
            d24 = PRESETS[args.preset]["dyballa_24"]
            center   = int(d24.get("center",   center))
            mismatch = int(d24.get("mismatch", mismatch))
        globals()["MANIFOLD_ORI_PAIRS"]   = [(center, center), (center, mismatch)]
        globals()["MANIFOLD_SFS"]         = DYBALLA_SFS
        globals()["OUTPUT_CENTER_ORI"]    = [center]
        globals()["OUTPUT_SURROUND_ORI"]  = [center, mismatch]
        globals()["OUTPUT_SFS"]           = DYBALLA_OUTPUT_SFS
        log(f"[cond-set=24] center={center}°  mismatch={mismatch}°  "
            f"SFs={DYBALLA_SFS}   (OSI degenerates, OSSI still valid)")
    elif args.cond_set == "qro":
        # Match the OMS_Grating subset of the biological qro protocol
        # (~/javier_oms/oms/qro.csv): full 4×4 ori grid × 2 SFs at the SFs
        # actually presented to the bio cells. 128 manifold conditions
        # (4 motion×dyn × 16 ori × 2 SFs) and 64 per-cell output OMS
        # conditions (4×4×2 ori×sf × 2 dyn).
        globals()["MANIFOLD_ORI_PAIRS"]   = QRO_ORI_PAIRS
        globals()["MANIFOLD_SFS"]         = QRO_SFS
        globals()["OUTPUT_CENTER_ORI"]    = QRO_OUTPUT_CENTER_ORI
        globals()["OUTPUT_SURROUND_ORI"]  = QRO_OUTPUT_SURROUND_ORI
        globals()["OUTPUT_SFS"]           = QRO_OUTPUT_SFS
        log(f"[cond-set=qro] biology-matched: 4 motion×dyn × "
            f"{len(QRO_ORI_PAIRS)} ori-pairs × {len(QRO_SFS)} SFs={QRO_SFS}")
        log(f"             manifold={4*len(QRO_ORI_PAIRS)*len(QRO_SFS)} cond  "
            f"output={len(QRO_OUTPUT_CENTER_ORI)*len(QRO_OUTPUT_SURROUND_ORI)*len(QRO_OUTPUT_SFS)}"
            f" ori×sf × 2 dyn per cell")
    else:
        log(f"[cond-set=192] manifold ori_pairs={len(MANIFOLD_ORI_PAIRS)} pairs  "
            f"SFs={MANIFOLD_SFS}")


    if args.output_sfs is not None:
        globals()["OUTPUT_SFS"]   = list(args.output_sfs)
        globals()["MANIFOLD_SFS"] = list(args.output_sfs)
        log(f"[--output-sfs] OUTPUT_SFS and MANIFOLD_SFS overridden to "
            f"{list(args.output_sfs)}")
        # Tag output/cache paths by SF so different-SF runs don't collide on the
        # same cache (the default cache name has no SF in it). e.g. _sf0.04.
        sf_tag = "_sf" + "-".join(f"{s:g}" for s in args.output_sfs)
        def _tag_sf(path):
            if path is None:
                return None
            base, ext = os.path.splitext(path)
            return f"{base}{sf_tag}{ext}"
        args.out     = _tag_sf(args.out)
        args.cache   = _tag_sf(args.cache)
        args.oms_out = _tag_sf(args.oms_out)
        if args.oms_in is not None:
            tagged_in = _tag_sf(args.oms_in)
            args.oms_in = tagged_in if os.path.exists(tagged_in) else None
        log(f"[--output-sfs] tagging output paths with '{sf_tag}' "
            f"(cache -> {os.path.basename(args.cache)})")

    if args.ori_pairs is not None:
        pairs = [tuple(int(v) for v in p.split(",")) for p in args.ori_pairs]
        globals()["MANIFOLD_ORI_PAIRS"]   = pairs
        globals()["OUTPUT_CENTER_ORI"]    = sorted({c for c, s in pairs})
        globals()["OUTPUT_SURROUND_ORI"]  = sorted({s for c, s in pairs})
        log(f"[--ori-pairs] manifold/output ori restricted to {pairs}  "
            f"(ori-gating index degenerate if no matched pair)")

    def _tag_path(path, cond_set):
        """Insert _<cond_set> before the extension when cond_set != '192'.
        192 = default = untagged (preserves existing filenames)."""
        if path is None or cond_set == "192":
            return path
        stem, ext = os.path.splitext(path)
        return f"{stem}_{cond_set}{ext}"

    loader = "bopt"
    if args.preset:
        p = PRESETS[args.preset]
        if args.model is None:
            args.model = p["model"]
        if args.h5 is None:
            args.h5 = p["h5"]
        if args.out == os.path.expanduser("~/goldroger_gamma_rf_manifold.pdf"):
            args.out = _tag_path(p["out"], args.cond_set)
        if args.cache is None:
            args.cache = _tag_path(p["cache"], args.cond_set)
        if args.model_name is None:
            args.model_name = p["model_name"]
        loader = p.get("loader", "bopt")
        # Per-preset gradient-RF sample count override (CLI --n-grad wins).
        if "n_grad" in p and args.n_grad == 256:
            args.n_grad = p["n_grad"]
        # Per-preset gradient-SNR floor (CLI --rf-snr-min wins).
        if "rf_snr_min" in p and args.rf_snr_min == 0.0:
            args.rf_snr_min = p["rf_snr_min"]
        # Per-preset output-OMS cache path (CLI --oms-out / --oms-in win). Tag
        # for cond_set so 24-cond results don't clobber 192-cond.
        if "oms_out" in p and args.oms_out is None:
            args.oms_out = _tag_path(p["oms_out"], args.cond_set)
        if "oms_in" in p and args.oms_in is None:
            tagged_in = _tag_path(p["oms_in"], args.cond_set)
            if os.path.exists(tagged_in):
                args.oms_in = tagged_in

    # Apply --center-radius override after all path resolution so the _r tag
    # appends to whatever path the preset / cond_set already built.
    if args.center_radius is not None:
        globals()["CENTER_RADIUS"] = args.center_radius
        log(f"  CENTER_RADIUS overridden via CLI → {args.center_radius} px "
            f"(default 20). Tagging output paths with _r{args.center_radius}.")
        def _tag_radius(path, r):
            if path is None: return None
            base, ext = os.path.splitext(path)
            return f"{base}_r{r}{ext}"
        args.out     = _tag_radius(args.out,     args.center_radius)
        args.cache   = _tag_radius(args.cache,   args.center_radius)
        args.oms_out = _tag_radius(args.oms_out, args.center_radius)
        # args.oms_in: only tag if user expects a radius-specific input cache
        if args.oms_in is not None:
            tagged_in = _tag_radius(args.oms_in, args.center_radius)
            args.oms_in = tagged_in if os.path.exists(tagged_in) else None

    if args.model is None:
        args.model = DEFAULT_MODEL
    if args.h5 is None:
        args.h5 = DEFAULT_H5

    if args.og:
        if args.model == DEFAULT_MODEL:          # not explicitly overridden
            args.model = OG_MODEL
        if args.ntf_rank is None:
            args.ntf_rank = OG_NTF_RANK
        if args.diffmap_n_comp is None:
            args.diffmap_n_comp = OG_DIFFMAP_N_COMP
        if args.model_name is None:
            args.model_name = "goldroger_og"
        if args.out == os.path.expanduser("~/goldroger_gamma_rf_manifold.pdf"):
            args.out = os.path.expanduser(
                "~/javier_oms/goldroger_og_rf_manifold.pdf")
        if args.cache is None:
            args.cache = os.path.expanduser(
                "~/javier_oms/goldroger_og_manifold_cache.pkl")
        if args.h5 == DEFAULT_H5:   # not explicitly overridden — skip STA for OG
            args.h5 = None
    else:
        if args.ntf_rank is None:
            args.ntf_rank = NTF_RANK
        if args.diffmap_n_comp is None:
            args.diffmap_n_comp = DIFFMAP_N_COMP

    model_name = args.model_name or os.path.splitext(os.path.basename(args.model))[0]
    log(f"Model      : {args.model}")
    log(f"H5         : {args.h5}")
    log(f"Device     : {args.device}")
    log(f"Output     : {args.out}")
    log(f"nTF rank   : {args.ntf_rank}  diffmap_n_comp: {args.diffmap_n_comp}"
        + ("  [OG mode]" if args.og else ""))

    if loader == "voltron":
        try:
            import voltron  # noqa: F401
        except ImportError as e:
            log(f"  WARN: `import voltron` failed ({e}). "
                f"sys.path includes ~/voltron and "
                f"~/javier_oms/foghorn_imports/voltron — torch.load may fail.")

    model = torch.load(args.model, map_location=args.device, weights_only=False)
    model.to(args.device).eval()
    minfo = get_model_info(model)

    window     = minfo["window"]
    h, w       = minfo["height"], minfo["width"]
    n_cells    = minfo["num_cells"]
    num_before = minfo["num_before"]
    num_after  = window - num_before
    clusters   = minfo["clusters"]
    stim_key   = minfo["stim_key"]

    log(f"Framework  : {minfo['framework']}")
    log(f"n_cells    : {n_cells}  clusters: {clusters[:8]}...")
    log(f"window     : {num_before}+{num_after}={window}  H={h}  W={w}")

    # ── STA from H5 ───────────────────────────────────────────────────────────
    cell_indices = list(range(n_cells))
    if args.h5 and os.path.exists(args.h5) and minfo.get("identity_clusters", False):
        log(f"\n[1] Skipping STA — model uses identity row mapping "
            f"(which_clusters/which_retina_cells both None); cluster-ID "
            f"lookup in compute_stas_from_h5 cannot resolve. Manifold + "
            f"gradient RF + output OMS still run normally.")
        stas         = None
        sta_n_spikes = None
    elif args.h5 and os.path.exists(args.h5):
        log(f"\n[1] Computing STAs from {args.h5} ...")
        try:
            if loader == "voltron":
                series  = minfo["series"]
                z_stats = minfo["z_stats"] or (128, 32)
                if not series:
                    raise RuntimeError(
                        "loader=voltron but model has no .series attribute — "
                        "rocks STA needs a caller-provided series list.")
                log(f"  voltron loader: {len(series)} series, "
                    f"stim_key={stim_key}, z_stats={z_stats}")
                stas, sta_n_spikes, _, _ = compute_stas_from_h5_rocks(
                    args.h5, series, clusters, num_before, num_after,
                    stim_key=stim_key, z_stats=z_stats)
            else:
                stas, sta_n_spikes, _, _ = compute_stas_from_h5(
                    args.h5, clusters, num_before, num_after,
                    stim_key=stim_key)
        except (RuntimeError, ValueError, KeyError) as e:

            log(f"\n[1] STA failed ({type(e).__name__}: {e}). "
                f"Falling back to manifold-only mode for this model.")
            stas         = None
            sta_n_spikes = None
    else:
        log(f"\n[1] Skipping STA (no H5) — manifold-only mode.")
        stas         = None
        sta_n_spikes = None

    # ── Gradient RFs ──────────────────────────────────────────────────────────
    log(f"\n[2] Computing gradient RFs (n_rf={args.n_grad}) ...")
    grad_signed, grad_sq, grad_snrs = compute_gradient_rfs(
        model, cell_indices, h, w, window, args.device,
        n_rf=args.n_grad, num_before=num_before)
    log(f"  gradient SNR  min={grad_snrs.min():.2f}  "
        f"median={float(np.median(grad_snrs)):.2f}  max={grad_snrs.max():.2f}")
    if args.rf_snr_min > 0:
        n_below = int((grad_snrs < args.rf_snr_min).sum())
        log(f"  rf_snr_min={args.rf_snr_min}: {n_below}/{len(grad_snrs)} cells "
            f"below threshold (dropped from quadrant plot)")

    # ── Manifold analysis ─────────────────────────────────────────────────────
    if args.cache and os.path.exists(args.cache):
        log(f"\n[3-4] Loading manifold from cache: {args.cache}")
        with open(args.cache, "rb") as f:
            manifold_results = pickle.load(f)
    else:
        log(f"\n[3] OMS manifold analysis...")
        manifold_results = run_manifold_analysis(model, minfo, args.device,
                                                  ntf_rank=args.ntf_rank,
                                                  n_comp=args.diffmap_n_comp)
        if args.cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache)), exist_ok=True)
            with open(args.cache, "wb") as f:
                pickle.dump(manifold_results, f)
            log(f"  Cache saved: {args.cache}")

    # ── Output OMS (step 5) ───────────────────────────────────────────────────
    if args.oms_in and os.path.exists(args.oms_in):
        log(f"\n[4] Loading output OMS from pkl: {args.oms_in}")
        with open(args.oms_in, "rb") as f:
            output_oms = pickle.load(f)
        log(f"  Loaded {len(output_oms)} cells")
    else:
        log(f"\n[4] Output OMS (per included cell)...")
        included = args.cell_include if args.cell_include else cell_indices
        included_grad = [grad_sq[i] for i in included]
        output_oms = compute_output_oms(
            model, minfo, args.device, included, grad_maps=included_grad)
    log("  Cell  drift_oms jitter_oms  ori_gate")
    for r in output_oms:
        flag = ""
        if r["drift_oms"]  > 0.05: flag += " DRIFT"
        if r["jitter_oms"] > 0.05: flag += " JITTER"
        if r["ori_gate"]   > 0.10: flag += " GATE"
        log(f"  {r['ci']:>4}  {r['drift_oms']:>+9.4f} {r['jitter_oms']:>+10.4f}  "
            f"{r['ori_gate']:>+8.4f}{flag}")
    drift_cells  = [r["ci"] for r in output_oms if r["drift_oms"]  > 0.05]
    jitter_cells = [r["ci"] for r in output_oms if r["jitter_oms"] > 0.05]
    gate_cells   = [r["ci"] for r in output_oms if r["ori_gate"]   > 0.10]
    log(f"\n  Drift OMS cells  (>0.05): {drift_cells}")
    log(f"  Jitter OMS cells (>0.05): {jitter_cells}")
    log(f"  Gating cells     (>0.10): {gate_cells}")

    if args.oms_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.oms_out)), exist_ok=True)
        with open(args.oms_out, "wb") as f:
            pickle.dump(output_oms, f)
        log(f"  OMS results saved: {args.oms_out}")

    # ── Save PDF ──────────────────────────────────────────────────────────────
    log(f"\n[5] Saving PDF...")
    save_pdf(
        out_path=args.out,
        model_name=model_name,
        cell_indices=cell_indices,
        cluster_ids=clusters,
        stas=stas,
        sta_n_spikes=sta_n_spikes,
        grad_signed=grad_signed,
        grad_sq=grad_sq,
        manifold_results=manifold_results,
        output_oms=output_oms,
        num_before=num_before,
        ref_cache_path=args.ref_cache,
        grad_snrs=grad_snrs,
        rf_snr_min=args.rf_snr_min,
    )


if __name__ == "__main__":
    main()
