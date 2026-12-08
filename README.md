# Early SLSN classification v1.4

Run from the directory holding the catalog, light curves and host CSV:

    python -u rnn_vs_mlp_v1_4_project/rnn_vs_mlp.py --quick

Remove `--quick` for the full run. `--preprocess_only` writes the cohort, coverage and horizon reports without training.
Results go to `rnn_vs_mlp_v1.4/`. Redshift is always part of the classifier (there is no no-redshift run); `--drop_specz` removes spectroscopic redshift only.
The only fill method is `linear`; `none` and `slope` were removed.

## What happens at each time horizon (1, 2, 3, 5, 7, 10, 14, 21, 30 days)
1. Keep only points with `t <= horizon` (nothing from the future).
2. Keep only objects with at least `--min_det_horizon` (default 2) real detections by that day. They are cut from train, validation and test at that horizon.
3. Group points into 12-hour visits; combine points inside a visit per band in flux space, weighted by error.
4. Fill a missing band only by `linear` interpolation between two real points of that band within `--interp_max_gap` days (default 3); if that is not possible it stays empty.
5. Summary features (peak, rise/decline slope, colour, ...) use REAL points only. Undefined values (for example a rise slope when the first point is the peak) are NaN, not 0, and the model also receives an "observed" flag per column. The GRU sequence still contains filled values, marked by `is_interp` channels.
6. Static features: host columns plus redshift. Redshift also rescales durations by (1+z) and gives a causal absolute peak magnitude.
7. Scalers are fit on the training split only. Class weights handle imbalance.
8. `preprocessing/horizon_report.{csv,png}` shows, per day and class, how many objects are eligible, median visits, both-band fraction and how often each feature is defined.

## Outputs
All figures are saved as PNG and PDF. `training_history.csv` and `figures/training_curves_<model>_*.png` hold train and validation loss for every epoch of every final fit. Confusion matrices are purple (row-normalised, with counts).
`figures/performance_vs_day_host*.png` gives six headline metrics versus horizon for each model and fill.
`figures/day*/SLSN_PR_ROC.png` overlays the models on SLSN precision-recall and ROC curves.

## Known limits
The legacy v1.3 light-curve galleries (`--lc_plots`) depend on helpers that are not in this package and are skipped with a log message.
The new code ran end to end on synthetic data; full real-data training has not been run.
