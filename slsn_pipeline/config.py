"""
Early SLSN classification: MLP vs GRU   (standalone -- does NOT import model.py)
==============================================================================
Everything that used to come from model.py (loader, labels, epochs, interpolation, host features,
population flags, diagnostic plots) now lives in this file.  Random forest has been removed.

DATA (defaults, change with the command line)
  --lc_dir   lightcurves_tnsname/
  --csv      All_ZTF_TNS_objects_updated.csv
  --out      model_outputs_gr_epochs_v1.1
  --cache    parsed_dataset_cache_tabular_v1.joblib
  --host_csv all_host_features.csv

EPOCHS
  VISIT = a run of detections (g and r together, in time order) where every point is < 12 h after the
  latest previous point.  EPOCH k = the k-th visit.  Every epoch is built from real detections, so every
  epoch contains at least one REAL g or r point.  Only the FIRST epoch may have a single band.
  At step k the classifier only sees the first k epochs (causal).

LIGHT-CURVE FILL  (new rule, strictly causal -- no information from epochs > k is ever used)
  For one object seen up to epoch k, every epoch gets a g value and an r value:
    1. REAL        the band was detected in that epoch.
    2. INTERP      the band was not detected, but has a real point before AND after (both within
                   --interp_max_gap days, both among the first k epochs): straight line between them.
    3. SLOPE       otherwise, the band needs a REAL anchor point a (nearest real point of that band among the
                   first k epochs, within --interp_max_gap days).  The value follows the OTHER band's slope:
                        band(j) = band(a) + [ other(j) - other(a) ]
                   (i.e. the g-r colour measured at the anchor is held fixed).  This covers
                     - back-filling the epochs BEFORE the band's first real point
                       (only possible once that first real point is among the first k epochs), and
                     - extending the band after its last real point.
    4. MISSING     no real anchor yet (band not seen in the first k epochs), or the anchor is further than
                   --interp_max_gap days away, or the other band cannot supply a slope: value stays NaN.
  Consequence: at k=2 an epoch-1/2 g value is NaN if the first real g is at epoch 3; at k=3 it is filled.

POPULATION (decided separately at every epoch k)
  Only objects where at least one of the first k epochs needed a filled band are used.
  The fill flags are NOT used as classifier features.

OUTPUT FOLDER  (default model_outputs_gr_epochs_v1.1/)
  config.json, label_mapping.csv, epoch_cut_summary.csv
  epoch_diagnostics/   population_sizes.{csv,png}, delta_t_histogram.png, epoch_vs_days.png,
                       fill_validation.png (+ csv)   <- how well does the fill recover hidden real points
  lightcurves/<class>/ one figure per object: all epochs + one panel per epoch k showing exactly what the
                       classifier sees at that step (real points, interpolated, slope-filled)
  lightcurves_interpolated/<class>/  standalone interpolated light curve (real + interpolated + slope-filled)
  lightcurves_full/<class>/          standalone full light curve (every real detection + upper limits, nothing filled)
  hyperparameters/     random-search tables + figure
  metrics/             test_metrics.csv, per_class_metrics.csv (F1 / purity / completeness per type per epoch)
  predictions/         test-set probabilities per model and epoch
  figures/             performance vs epoch, F1 per type vs epoch, probability (confidence) vs epoch, ...
  per_epoch/epoch_XX/  confusion matrices, ROC, PR, purity/completeness vs confidence, F1 per type
"""

import os, re, json, glob, copy, argparse, warnings
import time


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def ensure_output_parent(path):
    """Create the parent directory immediately before writing an output file."""
    parent = os.path.dirname(os.path.abspath(os.fspath(path)))
    if not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
        log(f"Created output directory: {parent}")
    return path


def initialize_output_dirs(root):
    """Create all standard output folders without deleting existing results."""
    root = os.path.abspath(root)
    for folder in ("", "preprocessing", "epoch_diagnostics", "lightcurves",
                   "lightcurves_interpolated", "lightcurves_full",
                   "hyperparameters", "metrics", "predictions", "figures", "per_epoch"):
        path = os.path.join(root, folder)
        existed = os.path.isdir(path)
        os.makedirs(path, exist_ok=True)
        log(f"[{'Exists' if existed else 'Created'}] {path}")
    return root


from collections import OrderedDict
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, label_binarize
from sklearn.metrics import roc_auc_score, roc_curve, auc, precision_recall_curve, average_precision_score

try:
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    HAVE_IMBLEARN = True
except ImportError:
    HAVE_IMBLEARN = False

warnings.filterwarnings("ignore")

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 32
EPOCH_GRID = list(range(1, 16))
MIN_EPOCH_DT = 0.5          # days (12 h): a point this far after the LATEST point opens a new epoch
MIN_G_DET = 2               # object cut: >= this many g detections
MIN_R_DET = 2               # object cut: >= this many r detections
INTERP_MAX_GAP = 3.0        # days: aligned across CLI and config
MIN_SLSN_POP = 5
LC_PER_CLASS = 100
LC_PLOT_MAX_DAYS = 365
PANEL_EPOCHS = [1, 2, 3, 4, 5, 6, 8, 10]
BAND_COLORS = {0.0: "#2ca02c", 1.0: "#d62728"}
KIND_REAL, KIND_INTERP, KIND_MISSING, KIND_SLOPE = 0, 1, 3, 4
EPOCH_XLABEL = "Epoch N  (N-th g\u2013r visit)"

USE_UPPER_LIMITS = True
LIMIT_LOOKBACK_DAYS = 30.0
MIN_LIMIT_MAG = 17.5
MAX_MAG_ERR = 0.36
MIN_POINTS = 1
ALLOWED_TELESCOPES = ("ZTF",)
LC_COLUMNS = dict(mjd="MJD", mag="Mag", err="MagErr", telescope="Telescope",
                  filt="Filter", ul="UL", ignore="Ignore")

BROAD_CLASSES = ["Type_Ia", "Type_II", "Type_Ibc", "AGN", "TDE", "SLSN", "CV_Variable"]
SHORT = {"Type_Ia": "Ia", "Type_II": "II", "Type_Ibc": "Ibc", "AGN": "AGN", "TDE": "TDE", "SLSN": "SLSN",
         "CV_Variable": "CV"}
CLASS_LABELS = [SHORT[c] for c in BROAD_CLASSES]
N_CLASSES = len(BROAD_CLASSES)
SLSN_ID = BROAD_CLASSES.index("SLSN")
CLASS_COLORS = {"Type_Ia": "#1f77b4", "Type_II": "#aec7e8", "Type_Ibc": "#ff7f0e", "AGN": "#2ca02c",
                "TDE": "#d62728", "SLSN": "#9467bd", "CV_Variable": "#8c564b"}
SHORT_COLORS = {SHORT[c]: v for c, v in CLASS_COLORS.items()}

HALF_MAX_DMAG = 2.5 * np.log10(2.0)
CURATED_HOST_FEATURES = ["hostless", "host_Pcc", "host_radius", "host_separation", "host_nature",
                         "host_magnitude", "host_magnitude_g", "host_magnitude_r",
                         "closest_Pcc", "normal_separation", "deltamag_green", "deltamag_red",
                         "host_limit_g", "host_limit_r"]
REDSHIFT_FEATURES = ["redshift_use", "absmag_r", "absmag_g", "photoz", "photoz_err", "specz", "specz_err"]
HOST = set(CURATED_HOST_FEATURES) | {"deltamag_r", "deltamag_g"}
REDSHIFT = set(REDSHIFT_FEATURES)

MIN_BASELINE = 0.25
BAND_STATS = ["peak_mag", "rise_time", "dt_peak_last", "rise_slope", "decline_rate", "width", "width_censored"]
COLOR_NAMES = ["color_pair_first", "color_pair_last", "color_pair_rate", "color_peak"]
FLAG_NAMES = ["used_interp", "n_filled", "frac_filled", "last_filled", "t_last_epoch"]
DROP_FLAGS = [n for n in FLAG_NAMES if n != "t_last_epoch"]
LC_NAMES = ["n_det"] + FLAG_NAMES + [f"{s}_{b}" for b in "gr" for s in BAND_STATS] + COLOR_NAMES

MODELS = ["MLP", "GRU"]
COLORS = {"MLP": "#0072B2", "GRU": "#D55E00"}
LABEL = {"MLP": "MLP", "GRU": "RNN (GRU)"}
PANEL_TITLE = {"MLP": "MLP\n(summary features of the first k epochs)",
               "GRU": "RNN (GRU)\n(epoch-by-epoch sequence + host features)"}
GROUP_COLORS = {"Light curve": "#0072B2", "Colour": "#CC79A7", "Host": "#E69F00", "Redshift": "#009E73"}
FILL_COLORS = {"hold": "#7f7f7f", "slope": "#d95f02", "interp": "#1b9e77"}

WEIGHT_POWER = 0.5
SLSN_PURITY_TARGETS = (0.70, 0.80)

DEFAULT_HP = {
    "MLP": dict(hidden=[128, 64], dropout=0.3, lr=1e-3, wd=1e-2, smote=False, weight_power=0.5),
    "GRU": dict(hidden=64, layers=1, dropout=0.3, lr=2e-3, wd=1e-2, static=32, weight_power=0.5),
}

SEARCH_SPACE = {
    "MLP": dict(
        hidden=[[64], [128, 64], [256, 128]],
        dropout=[0.1, 0.3, 0.5],
        lr=[3e-4, 1e-3, 3e-3],
        wd=[1e-4, 1e-2],
        smote=[True, False],
        weight_power=[0.0, 0.5, 1.0],
    ),
    "GRU": dict(
        hidden=[32, 64, 128],
        layers=[1, 2],
        dropout=[0.1, 0.3, 0.5],
        lr=[5e-4, 2e-3, 5e-3],
        wd=[1e-4, 1e-2],
        static=[16, 32],
        weight_power=[0.0, 0.5, 1.0],
    ),
}


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": ":", "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, out, name, dpi=300):
    os.makedirs(out, exist_ok=True)
    fig.savefig(ensure_output_parent(os.path.join(out, name + ".png")), dpi=dpi)
    plt.close(fig)
    log(f"Saved plot: {os.path.join(out, name + chr(46) + 'png')}")


HORIZON_DAYS = [1, 2, 3, 5, 7, 10, 14, 21, 30]
FILL_METHODS = ['linear']
CONFUSION_CMAP = 'Purples'