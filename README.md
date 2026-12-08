# Early-Time SLSN Classification

This pipeline compares an MLP and a GRU for identifying superluminous supernovae (SLSNe) from early Zwicky Transient Facility light curves. The MLP uses summary features, while the GRU reads observations in time order. Both can use host and redshift metadata. The pipeline evaluates both models at several time horizons and saves predictions, metrics, and F1 plots.

## How to run

From the repository folder, install the Python dependencies.

```bash
python -m pip install -r requirements.txt
```

Put `lightcurves_tnsname/`, `All_ZTF_TNS_objects_updated.csv`, and `all_host_features.csv` in your data directory. Set `DATA_DIR` to that directory before running the pipeline.

```bash
DATA_DIR="/path/to/your/data"
python -u rnn_vs_mlp.py \
  --lc_dir "$DATA_DIR/lightcurves_tnsname" \
  --csv "$DATA_DIR/All_ZTF_TNS_objects_updated.csv" \
  --host_csv "$DATA_DIR/all_host_features.csv" \
  --out slsn_results --quick
```

Remove `--quick` for the full run. Results are written to `slsn_results/`.
