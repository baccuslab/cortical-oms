
import os, sys, argparse, pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import bopt

# ── unpickle shims (identical to compare_oms_probes_vs_cnn_*_3models.py) ──────
sys.path.insert(0, os.path.expanduser("~/linear_probe_pkg"))
sys.path.insert(0, os.path.expanduser("~/linear_probe_pkg/handoff/model_defs"))
for _d in (os.path.expanduser("~/retinal/model_defs"),):
    if os.path.isdir(_d):
        sys.path.insert(0, _d)
_HANDOFF = os.path.expanduser("~/fc2fullyconv_handoff")
if os.path.isdir(_HANDOFF):
    sys.path.insert(0, os.path.join(_HANDOFF, "model_defs"))
    sys.path.insert(0, _HANDOFF)
    for _m in ("fc_to_fconv", "probe_models", "ns1_fullyconv_child"):
        sys.modules.pop(_m, None)
try:
    import shifted_model, models  # noqa: F401
except Exception:
    pass
import fc_to_fconv          # noqa: F401
import probe_models         # noqa: F401
import __main__ as _main
_main.RetinalCortex3ConvNS1Child = probe_models.RetinalCortex3ConvNS1Child
_main.RetinalLinearProbeNS1Child = probe_models.RetinalLinearProbeNS1Child

# ── Paths ─────────────────────────────────────────────────────────────────────
PROBE_DIR = os.path.expanduser("~/javier_oms/models/retinal_linear_probe")
SWEEP_DIR = os.path.expanduser("~/javier_oms/sweep_irf_centered")

# Each model maps to its end-to-end cortex pkl (defines the matched unit set `ci`).
E2E_PKL = {
    "kizaru":     os.path.join(SWEEP_DIR, "kizaru_gamma_d3_192_oms_percond.pkl"),
    "rocks":      os.path.join(SWEEP_DIR, "rocks_192_oms_percond.pkl"),
    "goldroger":  os.path.join(SWEEP_DIR, "goldroger_select_192_oms_percond.pkl"),
    "charmander": os.path.join(SWEEP_DIR, "updated_charmander_192_oms_percond.pkl"),
}
# Probe checkpoint filename per (kind, model). kind: 3conv | linear.
PROBE_FILE = {
    "3conv": {
        "kizaru":     "best_retinal_cortex_3conv_ns1child_kizaru.pt",
        "rocks":      "best_retinal_cortex_3conv_ns1child_rocks.pt",
        "goldroger":  "best_retinal_cortex_3conv_ns1child_goldroger.pt",
        "charmander": "best_retinal_cortex_3conv_ns1child_charmander.pt",
    },
    "linear": {
        "kizaru":     "best_retinal_linear_probe_ns1child_kizaru.pt",
        "rocks":      "best_retinal_linear_probe_ns1child_rocks.pt",
        "goldroger":  "best_retinal_linear_probe_ns1child_goldroger.pt",
        "charmander": "best_retinal_linear_probe_ns1child_charmander.pt",
    },
}

NUM_FRAMES, NUM_GRAY, JITTER_MAG, TEMPORAL_FREQ = 900, 50, 15, 20
SEED_BASE, CENTER_RADIUS = 42, 20
OUTPUT_CENTER_ORI   = [0, 45, 90, 135]
OUTPUT_SURROUND_ORI = [0, 45, 90, 135]
OUTPUT_SFS          = [0.02, 0.04, 0.06]     

def generate_oms_grating(motion, height, width, center, center_radius, spatial_freq,
                         rotation_center, rotation_surround, temporal_freq=TEMPORAL_FREQ,
                         num_frames=NUM_FRAMES, jitter_magnitude=0, num_gray=NUM_GRAY,
                         seed=SEED_BASE):
    cx, cy = center
    tc, ts = np.radians(rotation_center), np.radians(rotation_surround)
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
                cg = np.sin(phase_c - f * phase_step); bg = np.sin(phase_s + f * phase_step)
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


class _ArtificialStimulus(Dataset):
    def __init__(self, data, window): self.data, self.window = data, window
    def __len__(self): return len(self.data) - self.window
    def __getitem__(self, i): return self.data[i:i + self.window]


def model_window(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.Conv2d):
            return mod.in_channels
    return 30


def model_input_shape(m, default=(100, 100)):
    if hasattr(m, "child_input_hw"):
        s = int(m.child_input_hw); return (s, s)
    d = getattr(m, "dataset", None)
    if d is not None and getattr(d, "height", None) and getattr(d, "width", None):
        return (int(d.height), int(d.width))
    return default


def probe_n_units(probe, device):
    window = model_window(probe); H = W = model_input_shape(probe)[0]
    with torch.no_grad():
        y = probe(torch.zeros(1, window, H, W, device=device))
        if isinstance(y, tuple): y = y[-1]
    return int(y.shape[1])


def _make_grad_forward(probe):
    """Grad-enabled equivalent forward (no internal no_grad around frozen backbone)."""
    backbone = probe.backbone
    if hasattr(probe, "cortical_extension") and hasattr(probe, "cortical_readout"):
        ext, readout = probe.cortical_extension, probe.cortical_readout
        def f(x): return readout(ext(backbone(x)))
    elif hasattr(probe, "linear_head"):
        head = probe.linear_head
        def f(x):
            fmap = backbone(x); return head(fmap.mean(dim=(2, 3)))
    else:
        raise TypeError(f"unrecognized probe type: {type(probe).__name__}")
    return f


def grad_rf_centers(grad_fwd, cols, H, W, window, device, n_rf, batch=32):
    """Gradient-RF peak (cx,cy) per output column."""
    centers = {}
    for col in cols:
        acc = np.zeros((H, W), dtype=np.float64); done = 0
        g = torch.Generator(device="cpu").manual_seed(1000 + col)
        while done < n_rf:
            b = min(batch, n_rf - done)
            x = (torch.randn(b, window, H, W, generator=g) * 0.5).to(device).requires_grad_(True)
            out = grad_fwd(x)
            out[:, col].sum().backward()
            gsq = (x.grad.detach() ** 2).cpu().numpy()
            acc += gsq.mean(axis=0).max(axis=0) * b
            done += b
        acc /= n_rf
        yx = np.unravel_index(int(np.argmax(acc)), acc.shape)
        centers[col] = (float(yx[1]), float(yx[0]))
    return centers


def run_battery(probe, device, cols, n_rf=256):

    window = model_window(probe)
    H = W = model_input_shape(probe)[0]
    skip = max(NUM_GRAY - window, 0)
    bs = 32 if device.type == "cpu" else 256

    # RF center per column (gradient-RF peak in the probe's HxW frame).
    grad_fwd = _make_grad_forward(probe)
    print(f"  RF-centering {len(cols)} units (n_rf={n_rf}) ...", flush=True)
    centers = grad_rf_centers(grad_fwd, cols, H, W, window, device, n_rf)

    per_cell = {c: {"drift_dm": [], "drift_gm": [], "jitter_dm": [], "jitter_gm": [],
                    "is_matched": []} for c in cols}
    conditions_meta = [(co, so, sf)
                       for co in OUTPUT_CENTER_ORI
                       for so in OUTPUT_SURROUND_ORI
                       for sf in OUTPUT_SFS]
    n_cond = len(conditions_meta)
    print(f"  {n_cond} conditions × 2 dynamics × {len(cols)} units "
          f"(radius={CENTER_RADIUS}px) ...", flush=True)

    cond_n = 0
    for co in OUTPUT_CENTER_ORI:
        for so in OUTPUT_SURROUND_ORI:
            for sf in OUTPUT_SFS:
                seed = SEED_BASE + cond_n * 10
                cond_n += 1
                is_matched = (co == so)
                for dynamics, jm in [("drift", 0), ("jitter", JITTER_MAG)]:
                    for col in cols:
                        cx, cy = centers[col]
                        for motion, key in [("differential", "dm"), ("global", "gm")]:
                            stim = generate_oms_grating(
                                motion=motion, height=H, width=W, center=(cx, cy),
                                center_radius=CENTER_RADIUS, spatial_freq=sf,
                                rotation_center=co, rotation_surround=so,
                                temporal_freq=TEMPORAL_FREQ, num_frames=NUM_FRAMES,
                                jitter_magnitude=jm, num_gray=NUM_GRAY, seed=seed)
                            loader = DataLoader(
                                _ArtificialStimulus(torch.from_numpy(stim).float(), window),
                                batch_size=bs, shuffle=False)
                            out = []
                            with torch.no_grad():
                                for b in loader:
                                    y = probe(b.to(device))
                                    if isinstance(y, tuple): y = y[-1]
                                    out.append(y[:, col].cpu().numpy())
                            trace = np.concatenate(out, 0)[skip:]
                            per_cell[col][f"{dynamics}_{key}"].append(float(trace.std()))
                        if dynamics == "drift":
                            per_cell[col]["is_matched"].append(is_matched)
                if (cond_n % 6 == 0) or cond_n == n_cond:
                    print(f"    cond {cond_n}/{n_cond} done", flush=True)

    return per_cell, centers, conditions_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(E2E_PKL.keys()))
    ap.add_argument("--kind", default="3conv", choices=["3conv", "linear"],
                    help="probe family: 3conv (RetinalCortex3ConvNS1Child) or "
                         "linear (RetinalLinearProbeNS1Child)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_rf", type=int, default=256)
    ap.add_argument("--out", default=None,
                    help="output pkl (default: SWEEP_DIR/<model>_PROBE_<kind>_oms_percond.pkl)")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    probe_path = os.path.join(PROBE_DIR, PROBE_FILE[args.kind][args.model])
    e2e_pkl    = E2E_PKL[args.model]
    out = args.out or os.path.join(
        SWEEP_DIR, f"{args.model}_PROBE_{args.kind}_oms_percond.pkl")
    print(f"[{args.model}/{args.kind}] device {device}")
    print(f"  probe: {probe_path}")

    if not os.path.exists(probe_path):
        raise FileNotFoundError(f"probe checkpoint not found: {probe_path}")

    # e2e pkl defines the matched unit set: (ci head column, cluster_id).
    with open(e2e_pkl, "rb") as f:
        e2e_cells = pickle.load(f)
    cols     = [int(c["ci"]) for c in e2e_cells]
    clus_ids = [int(c["cluster_id"]) for c in e2e_cells]
    print(f"  matched units from e2e pkl: n={len(cols)} "
          f"(ci range [{min(cols)},{max(cols)}])")

    probe = torch.load(probe_path, map_location="cpu",
                       weights_only=False).eval().to(device)
    n_head = probe_n_units(probe, device)
    print(f"  probe head width = {n_head}")
    bad = [c for c in cols if c >= n_head or c < 0]
    if bad:
        raise ValueError(f"e2e ci out of range for probe head (width {n_head}): {bad}")

    per_cell, centers, conditions_meta = run_battery(probe, device, cols, n_rf=args.n_rf)

    # ── Assemble per-cell records in the e2e pkl format ──
    cells_out = []
    for col, cid in zip(cols, clus_ids):
        pc = per_cell[col]
        dm_d = np.array(pc["drift_dm"]);  gm_d = np.array(pc["drift_gm"])
        dm_j = np.array(pc["jitter_dm"]); gm_j = np.array(pc["jitter_gm"])
        matched = np.array(pc["is_matched"], dtype=bool)
        dr_v = (dm_d - gm_d) / (dm_d + gm_d + 1e-8)
        jt_v = (dm_j - gm_j) / (dm_j + gm_j + 1e-8)

        def _gate(v):
            mm = float(v[~matched].mean()) if (~matched).any() else 0.0
            m  = float(v[ matched].mean()) if  matched.any()  else 0.0
            return mm - m

        cells_out.append({
            "ci":                  col,
            "cluster_id":          cid,
            "rf_center":           centers[col],
            "drift_oms":           float(dr_v.mean()),
            "jitter_oms":          float(jt_v.mean()),
            "drift_ori_gate":      _gate(dr_v),
            "jitter_ori_gate":     _gate(jt_v),
            "ori_gate":            _gate(dr_v),
            "drift_oms_per_cond":  dr_v,
            "jitter_oms_per_cond": jt_v,
            "drift_dm_stds":       dm_d,
            "drift_gm_stds":       gm_d,
            "jitter_dm_stds":      dm_j,
            "jitter_gm_stds":      gm_j,
            "is_matched":          matched,
            "conditions_meta":     conditions_meta,
        })

    with open(out, "wb") as f:
        pickle.dump(cells_out, f)
    dr_all = np.array([c["drift_oms"] for c in cells_out])
    jt_all = np.array([c["jitter_oms"] for c in cells_out])
    print(f"  wrote {out}")
    print(f"  probe pkl: n={len(cells_out)}  mean drift {dr_all.mean():+.3f}  "
          f"jit {jt_all.mean():+.3f}  (aggregated over 48 conds)")


if __name__ == "__main__":
    main()
