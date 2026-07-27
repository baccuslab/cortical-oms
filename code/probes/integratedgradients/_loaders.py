"""Minimal loader for plotting only (no torch / no model needed).
Reads omsi_per_channel.txt for retinal channel OMSI. h5 files live in ../data."""
import os, re
import numpy as np
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
BASE_DIR = os.path.abspath(BASE_DIR)
def parse_retinal_omsi():
    d, j, rgc = [], [], []
    for line in open(os.path.join(BASE_DIR, 'omsi_per_channel.txt')):
        m = re.match(r'\s*(\d+)\s+(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)', line)
        if m:
            rgc.append(int(m.group(2))); d.append(float(m.group(3))); j.append(float(m.group(4)))
    return {'drift': np.array(d), 'jitter': np.array(j), 'rgc_id': np.array(rgc)}
