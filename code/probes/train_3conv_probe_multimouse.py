"""
train_retinal_cortex_3conv_ns1child_multimouse.py
--------------------------------------------------
Multi-mouse version of train_retinal_cortex_3conv_ns1child.py.

Frozen updated_ns1 FULLY-CONVOLUTIONAL CHILD + TRAINABLE 3-conv cortical
extension + FC readout, trained to predict V1 cortical cells from four mice
(Charmander, GolDRoger, Kizaru, Rocks). Architecture/hyperparameters identical
to the single-mouse Charmander version — only the H5 file, WHICH_CLUSTERS, and
output filenames change per mouse.

Architecture (per mouse — identical):
  input (B, 30, H, W)  [resized to 128x128 so the child map is spatial]
    -> [FROZEN] NS1Population child (recompute)      -> (B, 26, 29, 29)
    -> [TRAINABLE] 3 conv blocks 26->24->24->24, kernels [7,5,3], padding 0,
                   each Conv2d -> BatchNorm2d -> Dropout(0.1) -> Softplus
                                                    -> (B, 24, 17, 17)
    -> Flatten -> Linear(24*17*17 -> n_cortical) -> Softplus  (non-negative)
Loss: Poisson NLL (log_input=False).

Run on server (one mouse at a time, optionally on different GPUs):
    python3 ~/javier_oms/train_retinal_cortex_3conv_ns1child_multimouse.py --mouse charmander
    python3 ~/javier_oms/train_retinal_cortex_3conv_ns1child_multimouse.py --mouse goldroger
    python3 ~/javier_oms/train_retinal_cortex_3conv_ns1child_multimouse.py --mouse kizaru
    python3 ~/javier_oms/train_retinal_cortex_3conv_ns1child_multimouse.py --mouse rocks

    CUDA_VISIBLE_DEVICES=1 python3 ~/javier_oms/train_retinal_cortex_3conv_ns1child_multimouse.py --mouse goldroger
"""

import os
import sys
import argparse
import numpy as np
import scipy.stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import bopt  # still required for the reconstructed-schema mice

# voltron_dataset.py is placed alongside this script (~/javier_oms/).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Standalone child + probe class defs live in the fc2fullyconv handoff bundle.
# These directories are added to sys.path if they exist; harmless if not.
for _d in (
    os.path.expanduser("~/fc2fullyconv_handoff"),               # ns1_fullyconv_child.py
    os.path.expanduser("~/fc2fullyconv_handoff/model_defs"),    # probe_models.py
    os.path.expanduser("~/retinal"),                            # legacy locations
    os.path.expanduser("~/retinal/model_defs"),
    os.path.expanduser("~/linear_probe_pkg/model_defs"),
):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

from ns1_fullyconv_child import NS1FullyConvChild
from probe_models import RetinalCortex3ConvNS1Child
from voltron_dataset import VoltronCorticalDataset


# ── Per-mouse config ──────────────────────────────────────────────────────────
H5_DIR = os.path.expanduser("~/javier_oms")

MOUSE_CONFIG = {
    "charmander": dict(
        h5=os.path.join(H5_DIR, "charmander_diamond_50hz_reconstructed.h5"),
        which_clusters=[
            29, 30, 55, 85, 107, 108, 112, 133, 134, 135,
            151, 152, 160, 162, 164, 167, 170, 180, 183, 185,
            187, 189, 194, 196, 201, 207, 210, 215, 220, 222,
            225, 227, 231,
        ],
        stimulus_key="shifted",
        schema="reconstructed",
    ),
    "goldroger": dict(
        h5=os.path.join(H5_DIR, "GolDRoger_platinum_50hz_reconstructed.h5"),
        which_clusters=[
            0, 7, 8, 11, 15, 24, 34, 37, 43, 48, 50, 57, 62, 63, 65, 67, 81, 82,
            90, 94, 95, 97, 98, 100, 103, 110, 111, 113, 121, 122, 123, 124,
            125, 126, 127, 132, 137, 147, 150, 151, 160, 165, 166, 168, 169,
            170, 173, 179, 181, 184, 189, 192, 198, 199, 203, 209, 217, 218,
            219, 220, 223, 228, 229, 232, 233, 234, 235, 237, 239, 245, 247,
            256, 262, 263, 264, 265, 266, 267, 268, 273, 276, 282, 284, 285,
            289, 291, 293, 295, 297, 302, 303, 304, 305, 307, 316, 320, 321,
            325, 334, 336, 338, 345, 346, 350, 357, 358, 359, 366, 371, 372,
            373, 377, 382, 398, 405, 412, 419, 422, 425, 427, 437, 438, 441,
            442, 445, 454, 458, 464, 472, 480, 482, 484, 509, 513, 517, 531,
            534, 535, 537, 548, 550, 551, 559, 560, 566, 580, 586, 590, 591,
            602, 603, 611, 612, 617, 620, 623, 624, 625, 638, 645, 655, 658,
            661, 662, 676, 680, 696, 703, 705, 709, 717, 724, 726, 733, 736,
            737, 744, 748, 753, 756, 757, 758, 759, 762, 784, 799, 803, 809,
            819, 829, 835, 837, 851, 867, 876,
        ],
        stimulus_key="shifted",
        schema="reconstructed",
        # Goldroger's series_008 has firing rates + signals but no `stimulus/`
        # subgroup (the test movie was not reconstructed into the H5). series_007
        # is the closest substitute: same protocol (10 epochs of ~991 frames each
        # with full stimulus, same shape (T, 72, 72, 3) and same uint8 dtype as
        # the test epoch the other mice use).
        test_series=["series_007/epoch_001"],
    ),
    "kizaru": dict(
        h5=os.path.join(H5_DIR, "kizaru_platinum_50hz_reconstructed.h5"),
        which_clusters=[
            4, 11, 12, 54, 58, 86, 105, 122, 123, 129, 143, 148, 151, 168, 170,
            175, 177, 179, 182, 186, 188, 189, 190, 191, 193, 198, 199, 202,
            215, 225, 227, 240, 244, 245, 250, 252, 253, 254, 259, 260, 263,
            270, 271, 281, 287, 290, 291, 306, 313, 316, 323, 325, 326, 329,
            331, 332, 337, 354, 355, 356, 357, 359, 367, 372, 378, 385, 389,
            392, 401, 402, 403, 404, 405, 413, 415, 418, 421, 422, 429, 434,
            436, 438, 445, 448, 451, 457, 459, 460, 467, 476, 477, 490, 495,
            498, 510, 515, 521, 528, 533, 534, 538, 542, 543, 544, 545, 556,
            558, 560, 563, 564, 565, 567, 568, 575, 578, 580, 583, 588, 589,
            590, 592, 596, 599, 604, 605, 608, 610, 611, 616, 618, 619, 622,
            623, 624, 625, 630, 631, 635, 636, 637, 638, 645, 646, 648, 649,
            650, 653, 654, 655, 656, 668, 672, 679, 684, 686, 690, 691, 692,
            693, 698, 699, 705, 706, 708, 711, 716, 719, 720, 721, 723, 724,
            725, 726, 727, 728, 736, 738, 739, 741, 742, 746, 748, 753, 754,
            755, 759, 761, 763, 764, 766, 767, 769, 770, 771, 778, 779, 781,
            785, 787, 788, 790, 792, 795, 797, 800, 801, 802, 804, 805, 807,
            808, 810, 812, 813, 816, 819, 834, 837, 838,
        ],
        stimulus_key="shifted",
        schema="reconstructed",
    ),
    "rocks": dict(
        h5=os.path.join(H5_DIR, "iota_rocks_50hz.h5"),
        which_clusters=[
            28, 30, 32, 34, 42, 48, 53, 95, 106, 120, 123, 125, 129, 132, 134,
            138, 140, 146, 156, 167, 192, 193, 209, 234, 238, 244, 254, 261,
            263, 264, 265, 266,
        ],
        # rocks H5 is the older voltron schema: no `shifted` key exists; the
        # available stimulus datasets are pm / reversed / shuffle / static. We
        # train rocks against `pm`, which is the closest analog (the same
        # eye-aligned base projection from which `shifted` is derived for the
        # reconstructed mice). Read by VoltronCorticalDataset because
        # bopt.CorticalDataset assumes the reconstructed schema (data/.../stimulus/).
        stimulus_key="pm",
        schema="voltron",
    ),
}

# Per-mouse overrides for train/test slicing fall back to these global defaults
# when not set in MOUSE_CONFIG.
#   train_series / train_idxs : long-form natural movie (~25 min @ 50 Hz),
#                               with the last 30 s held out as the default test.
#   test_series  / test_idxs  : short held-out trial epoch.


# ── Paths and global hyperparameters ──────────────────────────────────────────
# NS1FullyConvChild expects a state_dict — either raw, or wrapped under a
# 'state_dict' key. Both handled below. This file already exists in the
# fc2fullyconv handoff bundle (alongside ns1_fullyconv_child.py).
CHILD_STATE_DICT_PATH = os.path.expanduser(
    "~/fc2fullyconv_handoff/child_state_dict.pt")
SAVE_DIR              = os.path.expanduser("~/javier_oms/models/retinal_linear_probe")
os.makedirs(SAVE_DIR, exist_ok=True)

NS1_WINDOW     = 30
NS1_NUM_BEFORE = 25
NS1_NUM_AFTER  = 5
CHILD_INPUT_HW = 128      # -> child output 26 x 29 x 29

SAMPLERATE   = 50
TRAIN_SERIES = ["series_005/epoch_001", "series_006/epoch_001"]
TRAIN_IDXS   = [0, -SAMPLERATE * 30]
TEST_SERIES  = ["series_008/epoch_001"]
TEST_IDXS    = [0, -1]

SEED         = 2222
BATCH_SIZE   = 128
LR           = 1e-3
WEIGHT_DECAY = 1e-3
L1_LAMBDA    = 1e-5
NUM_EPOCHS   = 150

# Cortex hyperparameters (3 trainable conv blocks)
CORTEX_CHANNELS = [24, 24, 24]
CORTEX_KERNELS  = [7, 5, 3]      # padding 0 -> shrinks 29x29 by 6+4+2=12 -> 17x17
CORTEX_DROPOUT  = 0.1


# ── Model class is imported from probe_models (module-level def required for
#    torch.save/load pickling). See probe_models.py for the architecture.


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mouse", required=True, choices=sorted(MOUSE_CONFIG.keys()),
                    help="Which mouse to train on.")
    ap.add_argument("--device", default=None,
                    help="cuda device string, e.g. cuda:0. Default: auto-detect.")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    return ap.parse_args()


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_resp = [], []
    with torch.no_grad():
        for batch in loader:
            stim = batch[0].float().to(device)
            resp = batch[1].float()
            pred = model(stim).cpu().numpy()
            all_preds.append(pred)
            all_resp.append(resp.numpy())
    preds = np.concatenate(all_preds, axis=0)
    resps = np.concatenate(all_resp,  axis=0)
    corrs = np.array([
        scipy.stats.pearsonr(resps[:, i], preds[:, i])[0]
        for i in range(resps.shape[1])
    ])
    stats = dict(
        mean=float(np.nanmean(corrs)),
        median=float(np.nanmedian(corrs)),
        min=float(np.nanmin(corrs)),
        max=float(np.nanmax(corrs)),
    )
    return stats, corrs


def main():
    args = parse_args()
    cfg = MOUSE_CONFIG[args.mouse]
    h5_file        = cfg["h5"]
    which_clusters = cfg["which_clusters"]
    stimulus_key   = cfg["stimulus_key"]

    torch.manual_seed(SEED)
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Mouse:  {args.mouse}")
    print(f"H5:     {h5_file}")
    print(f"#cells: {len(which_clusters)}")

    # ── Load FROZEN standalone fully-conv child (recompute LayerNorm) ─────────
    print(f"\nLoading NS1FullyConvChild state_dict from {CHILD_STATE_DICT_PATH}")
    child = NS1FullyConvChild()
    _raw = torch.load(CHILD_STATE_DICT_PATH, map_location="cpu",
                      weights_only=False)
    _sd  = (_raw["state_dict"]
            if isinstance(_raw, dict) and "state_dict" in _raw else _raw)
    child.load_state_dict(_sd)
    child.eval()
    # NS1FullyConvChild is recompute-LayerNorm by construction; no mode assert.

    ret_num_before = NS1_NUM_BEFORE
    ret_num_after  = NS1_NUM_AFTER
    ret_window     = NS1_WINDOW

    with torch.no_grad():
        _dummy = torch.zeros(1, ret_window, CHILD_INPUT_HW, CHILD_INPUT_HW)
        _fmap = child(_dummy)                        # (1, 26, h', w')
        retinal_n_channels = _fmap.shape[1]          # 26 model cells
        retinal_fmap_hw    = (_fmap.shape[2], _fmap.shape[3])

    print(f"  window={ret_window}, child input {CHILD_INPUT_HW}x{CHILD_INPUT_HW} "
          f"-> child map {tuple(_fmap.shape)}  ({retinal_n_channels} cell ch into cortex)")
    print(f"  output channel -> RGC id: {child.which_retina_cells}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    schema       = cfg.get("schema", "reconstructed")
    train_series = cfg.get("train_series", TRAIN_SERIES)
    train_idxs   = cfg.get("train_idxs",   TRAIN_IDXS)
    test_series  = cfg.get("test_series",  TEST_SERIES)
    test_idxs    = cfg.get("test_idxs",    TEST_IDXS)
    DatasetCls   = (VoltronCorticalDataset if schema == "voltron"
                    else bopt.CorticalDataset)
    print(f"\nSchema: {schema}  (DatasetCls={DatasetCls.__name__})")
    print(f"  train series: {train_series}  idxs={train_idxs}")
    print(f"  test  series: {test_series}  idxs={test_idxs}")

    _common = dict(
        h5_filepath=h5_file,
        num_before=ret_num_before,
        num_after=ret_num_after,
        stimulus_key=stimulus_key,
        normalize_stimulus=True,
        global_normalize=False,
        grayscale=True,
        zero_blinks=True,
        signals=["azimuth", "locomotion"],
        normalize_signals=True,
        shuffle_signals=False,
        which_clusters=which_clusters,
        seed=SEED,
    )

    train_dataset = DatasetCls(
        **_common, series=train_series,
        start_idx=train_idxs[0], end_idx=train_idxs[1],
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)

    test_dataset = DatasetCls(
        **_common, series=test_series,
        start_idx=test_idxs[0], end_idx=test_idxs[1],
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)

    cortical_h = train_dataset.height
    cortical_w = train_dataset.width
    n_cortical = len(which_clusters)

    print(f"\nCortical dataset: H={cortical_h}, W={cortical_w}, "
          f"n_cells={n_cortical}")
    print(f"  train len: {len(train_dataset)}    test len: {len(test_dataset)}")

    model = RetinalCortex3ConvNS1Child(
        child=child,
        n_cortical_cells=n_cortical,
        child_input_hw=CHILD_INPUT_HW,
        in_channels=retinal_n_channels,
        in_hw=retinal_fmap_hw,
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    print(f"Cortex out (C,h,w): {model._cortex_out}   "
          f"FC input: {int(np.prod(model._cortex_out))}")
    print(f"Trainable params: {trainable_params:,}  "
          f"(3-conv cortex + FC readout)")

    _test_batch = torch.zeros(2, ret_window, cortical_h, cortical_w).to(device)
    with torch.no_grad():
        _out = model(_test_batch)
    assert _out.shape == (2, n_cortical)
    print(f"Dry-run passed ✓")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    loss_fn   = nn.PoissonNLLLoss(log_input=False, full=True)
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", factor=0.9, patience=5, min_lr=1e-7,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    best_corr = -np.inf
    best_path = os.path.join(
        SAVE_DIR, f"best_retinal_cortex_3conv_ns1child_{args.mouse}.pt")
    last_path = os.path.join(
        SAVE_DIR, f"last_retinal_cortex_3conv_ns1child_{args.mouse}.pt")

    print(f"\nTraining frozen-child + 3-conv cortex (Poisson NLL)  "
          f"[mouse={args.mouse}]...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            stim = batch[0].float().to(device)
            resp = batch[1].float().to(device)
            optimizer.zero_grad()
            pred = model(stim)
            loss = loss_fn(pred, resp)
            if L1_LAMBDA > 0:
                loss = loss + L1_LAMBDA * \
                    model.cortical_readout[1].weight.abs().sum()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        if epoch % 5 == 0 or epoch == 1:
            s, corrs = evaluate(model, test_loader, device)
            scheduler.step(-s["mean"])
            best_idx = int(np.nanargmax(corrs))
            print(f"Epoch {epoch:3d}/{args.epochs}  train_loss={avg_loss:.4f}  "
                  f"mean={s['mean']:.4f}  median={s['median']:.4f}  "
                  f"min={s['min']:.4f}  max={s['max']:.4f}  "
                  f"best_cell={which_clusters[best_idx]}(r={corrs[best_idx]:.4f})")
            if s["mean"] > best_corr:
                best_corr = s["mean"]
                torch.save(model, best_path)
        else:
            scheduler.step(avg_loss)

    torch.save(model, last_path)

    # ── Final evaluation ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"FINAL RESULTS — fully-conv child + 3-conv cortex  "
          f"[mouse={args.mouse}]")
    print("=" * 60)

    probe = torch.load(best_path, map_location=device, weights_only=False)
    s, per_cell = evaluate(probe, test_loader, device)

    print(f"\n  mean   = {s['mean']:.4f}")
    print(f"  median = {s['median']:.4f}")
    print(f"  min    = {s['min']:.4f}")
    print(f"  max    = {s['max']:.4f}")
    print(f"\nPer-cell correlations:")
    for cid, r in zip(which_clusters, per_cell):
        print(f"  Cell {cid:4d}: r = {r:.4f}")

    results = {
        "cluster_ids": which_clusters,
        "per_cell_corrs": per_cell.tolist(),
        "corr_by_cluster": {cid: float(r)
                            for cid, r in zip(which_clusters, per_cell)},
        "stats": s,
        "model": "cortex_3conv_ns1child",
        "mouse": args.mouse,
        "h5_file": h5_file,
        "stimulus_key": stimulus_key,
        "backbone": "updated_ns1_fullyconv_population (recompute)",
        "child_input_hw": CHILD_INPUT_HW,
    }
    out_pt  = os.path.join(SAVE_DIR,
                           f"cortex_3conv_ns1child_results_{args.mouse}.pt")
    out_npy = os.path.join(
        SAVE_DIR, f"cortex_3conv_ns1child_per_cell_corrs_{args.mouse}.npy")
    torch.save(results, out_pt)
    np.save(out_npy, np.array(per_cell))
    print(f"\nSaved to {SAVE_DIR}/")
    print(f"  {os.path.basename(out_pt)}")
    print(f"  {os.path.basename(out_npy)}")


if __name__ == "__main__":
    main()
