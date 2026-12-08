from .config import *
from .diagnostics import coverage_diagnostics, detailed_test_diagnostics, diagnostic_csv, fill_diagnostics, representation_diagnostics, split_diagnostics
from .epochs import grouped_epochs
from .features import representation
from .interpolation import fill_v13, horizon_ep
from .mlp import MLP
from .plots import save_delta_t_histograms, save_epoch_timing_plot
from .report_plots import plot_f1_curves, plot_metric_grid, plot_training_curves, save_confusion, save_slsn_curves
from .preprocessing import audit_cohort, report_label_mapping
from .results import (
    bootstrap_ci, f1_bacc, macro_auc, paired_delta, prf,
    slsn_completeness_at_purity, slsn_metrics_at_threshold, slsn_pr_auc, tune_slsn_threshold,
)
from .rnn import HorizonGRU
from .training import class_weights, oversample, train_nn
from .transforms import SeqPrep, TabPrep
from .tuning import grid_trials


def _make_splits(y, n_repeats, seed):
    """Keep a stratified 20% test holdout and repeat the train/validation split."""
    splits = []
    idx = np.arange(len(y))
    outer, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    for rep in range(n_repeats):
        s_inner = seed + 100 * rep + 1
        tr, va = train_test_split(outer, test_size=0.25, stratify=y[outer], random_state=s_inner)
        splits.append((rep, tr, va, te))
    return splits


def _horizon_availability_masks(raw_list, horizon):
    """Return boolean masks over all objects up to horizon: single_band_only, both_bands, ge_3_points."""
    n = len(raw_list)
    single_band = np.zeros(n, dtype=bool)
    both_bands = np.zeros(n, dtype=bool)
    ge_3_pts = np.zeros(n, dtype=bool)
    for i, r in enumerate(raw_list):
        arr = np.asarray(r, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 5 or len(arr) == 0:
            continue
        det = arr[(arr[:, 4] == 0) & (arr[:, 0] <= horizon)]
        has_g = bool(np.any(det[:, 3] == 0))
        has_r = bool(np.any(det[:, 3] == 1))
        single_band[i] = (has_g != has_r)
        both_bands[i] = (has_g and has_r)
        ge_3_pts[i] = len(det) >= 3
    return {
        "single_band_only": single_band,
        "both_bands": both_bands,
        "ge_3_points": ge_3_pts,
    }


def main_v13():
    from sklearn.ensemble import RandomForestClassifier

    ap = argparse.ArgumentParser()
    ap.add_argument('--lc_dir', default='lightcurves_tnsname/')
    ap.add_argument('--csv', default='All_ZTF_TNS_objects_updated.csv')
    ap.add_argument('--host_csv', default='all_host_features.csv')
    ap.add_argument('--exclude')
    ap.add_argument('--cache', default='parsed_dataset_cache_tabular_v1.4.joblib')
    ap.add_argument('--seed_cache', default='parsed_dataset_cache_tabular_v1.4.joblib')
    ap.add_argument('--rebuild_cache', action='store_true')
    ap.add_argument('--out', default='rnn_vs_mlp_v1.7_results')
    ap.add_argument('--horizons', nargs='+', type=int, default=HORIZON_DAYS)
    ap.add_argument('--n_repeats', type=int, default=3)
    ap.add_argument('--n_seeds', type=int, default=1, help='training seeds per final split (default: 1)')
    ap.add_argument('--tune_seeds', type=int, default=2)
    ap.add_argument('--bootstrap_n', type=int, default=300)
    ap.add_argument('--max_epochs', type=int, default=100, help='training epochs per final fit (default: 100)')
    ap.add_argument('--tune_epochs', type=int, default=30, help='training epochs per grid candidate (default: 30)')
    ap.add_argument('--n_trials', type=int, default=27, help='maximum grid candidates per model (default: full grid of 27)')
    ap.add_argument('--patience', type=int, help='optional final-fit early-stopping patience (default: disabled)')
    ap.add_argument('--tune_day', type=int, default=5)
    ap.add_argument('--monitor', choices=['macro_f1', 'slsn_pr_auc', 'val_loss'], default='macro_f1')
    ap.add_argument('--min_points', type=int, default=1)
    ap.add_argument('--methods', nargs='+', choices=['linear'], default=['linear'])
    ap.add_argument('--all_ablations', action='store_true')
    ap.add_argument('--no_host', action='store_true')
    ap.add_argument('--min_det_horizon', type=int, default=2,
                    help='an object is used at a horizon only if it has at least this many real detections by that day')
    ap.add_argument('--no_host_missing', action='store_true')
    ap.add_argument('--no_missing_flags', action='store_true')
    ap.add_argument('--drop_specz', action='store_true')
    ap.add_argument('--rf', action='store_true')
    ap.add_argument('--skip_fill_validation', action='store_true')
    ap.add_argument('--validate_fill', action='store_true')
    ap.add_argument('--lc_plots', action='store_true')
    ap.add_argument('--interp_max_gap', type=float, default=INTERP_MAX_GAP)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--preprocess_only', action='store_true')
    ap.add_argument('--skip_lc_plots', action='store_true')
    ap.add_argument('--gallery_per_class', type=int, default=20)
    ap.add_argument('--gallery_epochs', type=int, default=5)
    ap.add_argument('--confusion_cmap', choices=['Blues', 'Purples', 'Greys', 'Greens'], default=CONFUSION_CMAP)
    args = ap.parse_args()

    if args.gallery_per_class < 0 or args.gallery_epochs < 1:
        ap.error('Invalid gallery size')
    if args.quick:
        args.n_repeats = min(args.n_repeats, 2)
        args.n_seeds = min(args.n_seeds, 2)
        args.tune_seeds = 1
        args.bootstrap_n = min(args.bootstrap_n, 100)
        args.max_epochs = min(args.max_epochs, 10)
        args.tune_epochs = min(args.tune_epochs, 10)
        args.n_trials = min(args.n_trials, 3)
    if min(args.n_repeats, args.n_seeds, args.tune_seeds, args.bootstrap_n, args.max_epochs, args.tune_epochs, args.n_trials, args.min_points) < 1 or min(args.horizons) < 0 or args.tune_day < 0:
        ap.error('Repeats, seeds, bootstrap draws, epochs, trials and min_points must be positive; days must be nonnegative')
    if args.patience is not None and args.patience < 1:
        ap.error('patience must be positive')
    if args.all_ablations:
        args.methods = list(FILL_METHODS)
    args.methods = list(dict.fromkeys(args.methods))

    started = time.monotonic()
    log("=== FIXED COHORT EXPERIMENT v1.4 ===")
    log(f"Device: {DEVICE}; output: {os.path.abspath(args.out)}")
    log(json.dumps(vars(args), indent=2))
    out = initialize_output_dirs(args.out)
    diag = os.path.join(out, 'preprocessing')
    os.makedirs(diag, exist_ok=True)
    set_style()
    json.dump(vars(args), open(ensure_output_parent(os.path.join(out, 'config.json')), 'w'), indent=2)

    df = audit_cohort(args, diag)
    y = df.target_class.to_numpy()
    raw = list(df.raw_seq)
    names = df.object_name.to_numpy()
    df[['object_name', 'true_type', 'target_class']].to_csv(ensure_output_parent(os.path.join(diag, 'cohort.csv')), index=False)
    log(f"Fixed cohort: {len(y):,} objects; class counts: {dict(zip(BROAD_CLASSES, np.bincount(y, minlength=N_CLASSES).tolist()))}")

    splits = _make_splits(y, args.n_repeats, SEED)
    rep0, tr0, va0, te0 = splits[0]
    roles0 = np.full(len(y), 'train', dtype=object)
    roles0[va0] = 'validation'
    roles0[te0] = 'test'
    pd.DataFrame(dict(object_name=names, role=roles0, cls=[BROAD_CLASSES[c] for c in y])).to_csv(
        ensure_output_parent(os.path.join(diag, 'fold_manifest.csv')), index=False
    )
    log(f"Splits: n_repeats={args.n_repeats}, n_seeds={args.n_seeds} (repeat 0: train={len(tr0):,}, val={len(va0):,}, test={len(te0):,})")
    manifest = split_diagnostics(y, roles0, names, out)

    from .new_diagnostics import grouping_audit, horizon_gallery, gap_audit, early_epoch_gallery
    grouping_audit(raw, y, tr0, out)
    log("Building anchored visit diagnostic plots")
    eps = [grouped_epochs(r, max_gap=args.interp_max_gap) for r in raw]
    report_label_mapping(df, diag)
    save_delta_t_histograms(raw, eps, y, diag, MIN_EPOCH_DT)
    save_epoch_timing_plot(eps, y, 15, diag)

    coverage = []
    errors = []
    rng_diag = np.random.default_rng(SEED)
    validation_sample = set()
    for c in range(N_CLASSES):
        ids = tr0[y[tr0] == c]
        validation_sample.update(rng_diag.choice(ids, min(100, len(ids)), replace=False))

    for h in args.horizons:
        log(f"Preprocessing day {h}: coverage and optional hidden-point fill validation")
        for i, r in enumerate(raw):
            if i % 3000 == 0:
                log(f"  Day {h}: {i:,}/{len(raw):,} objects; fill attempts={len(errors):,}")
            ep = horizon_ep(r, h, args.interp_max_gap)
            g = np.isfinite(ep['vg']).sum()
            rr = np.isfinite(ep['vr']).sum()
            coverage.append(dict(day=h, object_name=names[i], cls=BROAD_CLASSES[y[i]], g=g, r=rr, both_bands=bool(g and rr)))
            if args.skip_fill_validation or i not in validation_sample:
                continue
            for b, key in enumerate(['vg', 'vr']):
                ix = np.flatnonzero(np.isfinite(ep[key]))
                ix_all = ix.copy()
                ix = ix[np.isfinite(ep[['vr', 'vg'][b]][ix])]
                if not len(ix) or len(ix_all) < 2:
                    continue
                for j in sorted(set([ix[0], ix[len(ix) // 2], ix[-1]])):
                    hidden = copy.deepcopy(ep)
                    truth = ep[key][j]
                    hidden[key][j] = np.nan
                    phase = 'before_first_anchor' if j == ix_all[0] else ('after_last_anchor' if j == ix_all[-1] else 'interior')
                    gap = float(np.min(np.abs(ep['vt'][ix_all[ix_all != j]] - ep['vt'][j])))
                    for method in ('linear',):
                        _, v, _, _ = fill_v13(hidden, method)
                        estimate = v[b][j]
                        errors.append(dict(
                            day=h, object_name=names[i], cls=BROAD_CLASSES[y[i]],
                            band=key, phase=phase, gap=gap, method=method, error=estimate - truth,
                        ))

    cov = pd.DataFrame(coverage)
    cov.to_csv(ensure_output_parent(os.path.join(diag, 'coverage_objects.csv')), index=False)
    ct = cov.groupby(['day', 'cls']).agg(
        total=('object_name', 'size'), both_bands=('both_bands', 'sum'), g_points=('g', 'sum'), r_points=('r', 'sum')
    ).reset_index()
    ct.to_csv(ensure_output_parent(os.path.join(diag, 'coverage_by_class.csv')), index=False)
    fig, ax = plt.subplots()
    ct.pivot(index='day', columns='cls', values='total').plot(ax=ax)
    save(fig, diag, 'fixed_population_by_day')
    fig, ax = plt.subplots()
    ct.assign(fraction=ct.both_bands / ct.total).pivot(index='day', columns='cls', values='fraction').plot(ax=ax)
    save(fig, diag, 'two_band_coverage')
    coverage_diagnostics(cov, manifest, out)
    log("Coverage by horizon and class:")
    print(ct.to_string(index=False), flush=True)

    er = pd.DataFrame(errors)
    er.to_csv(ensure_output_parent(os.path.join(diag, 'fill_errors.csv')), index=False)
    if len(er):
        er['gap_bin'] = pd.cut(er.gap, [-1, 1, 3, 7, np.inf])
        er['abs_error'] = er.error.abs()
        er.groupby(['day', 'cls', 'phase', 'gap_bin', 'method'], observed=True).agg(
            attempts=('error', 'size'), recovered=('error', 'count'), mae=('abs_error', 'mean'), bias=('error', 'mean')
        ).to_csv(ensure_output_parent(os.path.join(diag, 'fill_error_summary.csv')))
        fig, ax = plt.subplots()
        er.groupby(['phase', 'method']).abs_error.mean().unstack().plot.bar(ax=ax)
        save(fig, diag, 'fill_error_by_phase')
    fill_diagnostics(er, out)

    if not args.skip_fill_validation:
        gap_audit(raw, y, validation_sample, args.horizons, out)
    if not args.skip_lc_plots:
        horizon_gallery(raw, y, names, args.horizons, args.interp_max_gap, out)
    if not args.skip_lc_plots and args.gallery_per_class:
        early_epoch_gallery(raw, y, names, roles0, args.interp_max_gap, out, args.gallery_per_class, args.gallery_epochs)
    if args.lc_plots and not args.skip_lc_plots:
        try:  # legacy v1.3 gallery: depends on helpers that are not in the v1.4 feature module
            from .lightcurves import save_lightcurve_gallery, save_standalone_lightcurves
            save_lightcurve_gallery(eps, names, y, os.path.join(out, 'lightcurves'), 5, PANEL_EPOCHS, 15)
            save_standalone_lightcurves(eps, names, y, os.path.join(out, 'lightcurves_interpolated'), os.path.join(out, 'lightcurves_full'), 5, 15)
        except (ImportError, NameError) as exc:
            log(f"Skipping legacy light-curve galleries (--lc_plots): {exc}")
    from .new_diagnostics import horizon_report, n_det_within
    horizon_report(raw, y, args.horizons, args.interp_max_gap, args.min_det_horizon, out)
    elig = {h: n_det_within(raw, h) >= args.min_det_horizon for h in set(args.horizons) | {args.tune_day}}
    log(f"Preprocessing complete: {diag}; elapsed={time.monotonic()-started:.1f}s")
    if args.preprocess_only:
        return

    for sub_dir in ('hyperparameters', 'metrics', 'predictions', 'figures', 'per_epoch'):
        os.makedirs(os.path.join(out, sub_dir), exist_ok=True)
    zlabel = 'redshift included'
    use_z = True   # redshift is always part of the classifier
    leak_cols = {'deltamag_green', 'deltamag_red', 'deltamag_g', 'deltamag_r', 'absmag_r', 'absmag_g'}
    drop_z_cols = {'specz', 'specz_err'} if args.drop_specz else set()
    host_only_cols = [c for c in CURATED_HOST_FEATURES if c in df and c not in leak_cols]
    if 'host_missing' in df.columns and 'host_missing' not in host_only_cols and not args.no_host_missing:
        host_only_cols.append('host_missing')
    z_only_cols = [c for c in REDSHIFT_FEATURES if c in df and c not in leak_cols and c not in drop_z_cols]
    if z_only_cols:
        z_df = df[z_only_cols].apply(pd.to_numeric, errors='coerce')
        pref_z_cols = [c for c in ('redshift_use', 'specz', 'photoz') if c in z_df.columns]
        if pref_z_cols:
            z_series = z_df[pref_z_cols[0]]
            for extra_col in pref_z_cols[1:]:
                z_series = z_series.fillna(z_df[extra_col])
            z_arr = z_series.to_numpy(dtype=np.float32)
        else:
            z_arr = z_df.to_numpy(dtype=np.float32)[:, 0]
    else:
        z_arr = np.full(len(y), np.nan, dtype=np.float32)

    host_mat = df[host_only_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32) if host_only_cols else np.zeros((len(y), 0), dtype=np.float32)
    z_mat = df[z_only_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32) if z_only_cols else np.zeros((len(y), 0), dtype=np.float32)

    hosts = [False, True] if args.all_ablations else [not args.no_host]
    models = ['MLP', 'GRU'] + (['RF'] if args.rf or args.all_ablations else [])
    val_rows, rows, pcs, deltas, strat_rows, loss_rows = [], [], [], [], [], []

    def get_static_matrix(use_host):
        parts = []
        if use_host and host_mat.shape[1] > 0:
            parts.append(host_mat)
        if z_mat.shape[1] > 0:
            parts.append(z_mat)
        return np.hstack(parts).astype(np.float32) if parts else np.zeros((len(y), 0), dtype=np.float32)

    def build_inputs(h, method, host, tr_idx):
        reps = [
        representation(r, h, method, args.interp_max_gap, use_filled_for_stats=False, redshift=z_arr[i])
        for i, r in enumerate(raw)]
        X = pd.DataFrame([r[0] for r in reps]).to_numpy(dtype=np.float32)
        seq = [r[1] for r in reps]
        lengths = np.array([len(v) for v in seq])
        S = np.full((len(y), max(lengths), 13), np.nan, np.float32)
        for i, v in enumerate(seq):
            S[i, :len(v)] = v

        A = get_static_matrix(host)
        B = np.hstack([X, A]) if A.shape[1] > 0 else X
        Z = TabPrep().fit(B[tr_idx]).transform(B)
        if not args.no_missing_flags:
            Z = np.hstack([Z, np.isfinite(B).astype(np.float32)])

        if A.shape[1] > 0:
            T = TabPrep().fit(A[tr_idx]).transform(A)
            if not args.no_missing_flags:
                T = np.hstack([T, np.isfinite(A).astype(np.float32)])
        else:
            T = np.zeros((len(y), 0), dtype=np.float32)

        Q = SeqPrep(binary_cols=(1, 2, 6, 7, 12)).fit(S[tr_idx]).transform(S)
        return {'MLP': [Z], 'GRU': [Q, T, lengths[:, None]], 'RF': [Z]}

    def fit_candidate(m, hp, inputs, tr_idx, va_idx, eval_dict, epochs, run_seed, patience=None, history=None):
        xs = inputs[m]
        take = lambda ix: [a[ix] for a in xs]
        wp = hp.get('weight_power', WEIGHT_POWER)
        torch.manual_seed(run_seed)
        if m == 'MLP':
            Xtr, ytr = xs[0][tr_idx], y[tr_idx]
            if hp.get('smote', False):
                Xtr, ytr = oversample(Xtr, ytr, run_seed)
                w_tr = None
            else:
                w_tr = class_weights(ytr, power=wp)
            tr_in = [Xtr]
            va_in = [xs[0][va_idx]]
            ev = {k: [xs[0][ix]] for k, ix in eval_dict.items()}
            model = MLP(xs[0].shape[1], hp['hidden'], hp['dropout'])
        else:
            ytr = y[tr_idx]
            w_tr = class_weights(ytr, power=wp)
            tr_in = take(tr_idx)
            va_in = take(va_idx)
            ev = {k: take(ix) for k, ix in eval_dict.items()}
            model = HorizonGRU(xs[1].shape[1], hp)
        return train_nn(
            model, tr_in, ytr, va_in, y[va_idx], ev, hp['lr'], hp['wd'],
            w_tr, epochs, patience, run_seed=run_seed, monitor=args.monitor, history=history,
            batch_size=hp['batch_size'],
        )

    tr_t, va_t = tr0[elig[args.tune_day][tr0]], va0[elig[args.tune_day][va0]]
    log(f"Grid search on day {args.tune_day}: train={len(tr_t):,}, val={len(va_t):,} objects with >= {args.min_det_horizon} detections")
    tune_inputs = build_inputs(args.tune_day, args.methods[0], hosts[0], tr_t)
    rng = np.random.default_rng(SEED)
    best = {}
    for m in ['MLP', 'GRU']:
        trials = grid_trials(m, args.n_trials, rng)
        results = []
        for i, hp in enumerate(trials):
            log(f"Tuning {m} trial {i+1}/{len(trials)} ({args.tune_seeds} seeds x {args.tune_epochs} epochs): {hp}")
            scores, pr_scores = [], []
            for ts in range(args.tune_seeds):
                p_va = fit_candidate(m, hp, tune_inputs, tr_t, va_t, {'val': va_t}, args.tune_epochs, SEED + ts)['val']
                scores.append(f1_bacc(y[va_t], p_va.argmax(1))[0])
                pr_scores.append(slsn_pr_auc(y[va_t], p_va))
            sel_metric = np.mean(pr_scores) if args.monitor == 'slsn_pr_auc' else np.mean(scores)
            results.append(dict(
                trial=i, is_default=i == 0,
                val_f1=float(np.mean(scores)), val_f1_sd=float(np.std(scores)),
                val_slsn_pr_auc=float(np.mean(pr_scores)),
                selection_score=float(sel_metric),
                **{k: str(v) for k, v in hp.items()},
            ))
            log(f"  Val macro_f1={np.mean(scores):.4f} +/- {np.std(scores):.4f} | SLSN PR-AUC={np.mean(pr_scores):.4f}")
        table = pd.DataFrame(results)
        best_idx = int(table.selection_score.argmax())
        best[m] = trials[best_idx]
        table['selected'] = table.index == best_idx
        table.to_csv(ensure_output_parent(os.path.join(out, 'hyperparameters', f'hp_search_{m}.csv')), index=False)
        log(f"BEST {m}: {best[m]}")
    with open(ensure_output_parent(os.path.join(out, 'hyperparameters', 'best_hparams.json')), 'w') as f:
        json.dump(best, f, indent=2)
    del tune_inputs

    total_fits = len(args.horizons) * len(args.methods) * len(hosts) * len(splits) * args.n_seeds * len(models)
    completed = 0
    log(f"Tuning complete; {total_fits} final fits across {args.n_repeats} repeats x {args.n_seeds} seeds")

    for h in args.horizons:
        val_ens_store = {}
        test_ens_store = {}
        avail_masks = _horizon_availability_masks(raw, h)
        hsplits = []
        for rep_, tr_, va_, te_ in splits:
            tr_, va_, te_ = tr_[elig[h][tr_]], va_[elig[h][va_]], te_[elig[h][te_]]
            if len(te_) and len(va_) and len(np.unique(y[tr_])) > 1:
                hsplits.append((rep_, tr_, va_, te_))
        if not hsplits:
            log(f"Day {h}: no usable split after the >= {args.min_det_horizon}-detection cut; skipped")
            continue
        log(f"Day {h}: using objects with >= {args.min_det_horizon} detections; repeat {hsplits[0][0]}: train={len(hsplits[0][1]):,}, val={len(hsplits[0][2]):,}, test={len(hsplits[0][3]):,} "
            f"(test SLSN={int((y[hsplits[0][3]] == SLSN_ID).sum())})")

        for method in args.methods:
            for host in hosts:
                mean_P_by_rep = {m: {} for m in models}
                for rep, tr_i, va_i, te_i in hsplits:
                    inputs = build_inputs(h, method, host, tr_i)
                    seed_val_probs = {m: [] for m in models}
                    seed_test_probs = {m: [] for m in models}
                    for s_idx in range(args.n_seeds):
                        run_seed = SEED + 1000 * rep + s_idx
                        for m in models:
                            completed += 1
                            log(f"Fit {completed}/{total_fits}: day={h}, fill={method}, host={host}, rep={rep}, seed={run_seed}, model={m}")
                            if m == 'RF':
                                Z = inputs[m][0]
                                rf = RandomForestClassifier(
                                    n_estimators=100, class_weight='balanced', random_state=run_seed, n_jobs=-1
                                ).fit(Z[tr_i], y[tr_i])
                                p_va = np.zeros((len(va_i), N_CLASSES))
                                p_te = np.zeros((len(te_i), N_CLASSES))
                                p_va[:, rf.classes_] = rf.predict_proba(Z[va_i])
                                p_te[:, rf.classes_] = rf.predict_proba(Z[te_i])
                            else:
                                hist = []
                                hp = best[m]
                                out_p = fit_candidate(
                                    m, hp, inputs, tr_i, va_i, {'val': va_i, 'test': te_i},
                                    args.max_epochs, run_seed, patience=args.patience, history=hist,
                                )
                                loss_rows.extend(dict(
                                    day=h, method=method, host=host, repeat=rep, seed=run_seed, model=m,
                                    lr=hp['lr'], weight_power=hp['weight_power'], batch_size=hp['batch_size'], **r,
                                ) for r in hist)
                                p_va, p_te = out_p['val'], out_p['test']

                            seed_val_probs[m].append(p_va)
                            seed_test_probs[m].append(p_te)

                            slsn_th, val_slsn_f1 = tune_slsn_threshold(y[va_i], p_va)
                            te_slsn_pur, te_slsn_comp, te_slsn_f1_th = slsn_metrics_at_threshold(y[te_i], p_te, slsn_th)

                            pred = p_te.argmax(1)
                            f, b = f1_bacc(y[te_i], pred)
                            pr_auc = slsn_pr_auc(y[te_i], p_te)
                            comp70 = slsn_completeness_at_purity(y[te_i], p_te, 0.70)
                            comp80 = slsn_completeness_at_purity(y[te_i], p_te, 0.80)
                            f_ci, b_ci, pc_ci, pr_ci, comp_ci = bootstrap_ci(y[te_i], p_te, n=args.bootstrap_n, seed=run_seed)
                            pur, rec, fc, nt, npred = prf(y[te_i], pred)
                            rows.append(dict(
                                day=h, method=method, host=host, repeat=rep, seed=run_seed, model=m,
                                n_test=len(te_i), macro_f1=f, f1_lo=f_ci[0], f1_hi=f_ci[1],
                                balanced_accuracy=b, bacc_lo=b_ci[0], bacc_hi=b_ci[1],
                                macro_auc=macro_auc(y[te_i], p_te),
                                slsn_pr_auc=pr_auc, slsn_pr_lo=pr_ci[0], slsn_pr_hi=pr_ci[1],
                                slsn_comp_at_pur70=comp70, slsn_comp70_lo=comp_ci[0.70][0], slsn_comp70_hi=comp_ci[0.70][1],
                                slsn_comp_at_pur80=comp80, slsn_comp80_lo=comp_ci[0.80][0], slsn_comp80_hi=comp_ci[0.80][1],
                                slsn_val_threshold=slsn_th, val_slsn_f1=val_slsn_f1,
                                test_slsn_purity_th=te_slsn_pur, test_slsn_comp_th=te_slsn_comp, test_slsn_f1_th=te_slsn_f1_th,
                            ))
                            pcs.extend(dict(
                                day=h, method=method, host=host, repeat=rep, seed=run_seed, model=m,
                                cls=c, f1=fc[j], f1_lo=pc_ci[0, j], f1_hi=pc_ci[1, j],
                                purity=pur[j], completeness=rec[j], n_true=nt[j], n_pred=npred[j],
                            ) for j, c in enumerate(BROAD_CLASSES))

                            # Stratified test evaluation by horizon data availability
                            for stratum_name, full_mask in avail_masks.items():
                                sub_sel = full_mask[te_i]
                                n_sub = int(sub_sel.sum())
                                if n_sub == 0:
                                    continue
                                y_sub = y[te_i][sub_sel]
                                p_sub = p_te[sub_sel]
                                pred_sub = p_sub.argmax(1)
                                f_s, b_s = f1_bacc(y_sub, pred_sub)
                                pr_s = slsn_pr_auc(y_sub, p_sub)
                                strat_rows.append(dict(
                                    day=h, stratum=stratum_name, method=method, host=host,
                                    repeat=rep, seed=run_seed, model=m, n_sub=n_sub,
                                    n_slsn=int((y_sub == SLSN_ID).sum()),
                                    macro_f1=f_s, balanced_accuracy=b_s, slsn_pr_auc=pr_s,
                                ))

                    for m in models:
                        p_va_ens = np.mean(seed_val_probs[m], axis=0)
                        p_te_ens = np.mean(seed_test_probs[m], axis=0)
                        mean_P_by_rep[m][rep] = p_te_ens
                        val_ens_store[(method, host, m, rep)] = p_va_ens
                        test_ens_store[(method, host, m, rep)] = p_te_ens
                        val_f1_ens = f1_bacc(y[va_i], p_va_ens.argmax(1))[0]
                        val_pr_ens = slsn_pr_auc(y[va_i], p_va_ens)
                        val_rows.append(dict(
                            day=h, method=method, host=host, repeat=rep, model=m,
                            val_macro_f1=val_f1_ens, val_slsn_pr_auc=val_pr_ens,
                        ))
                        if rep == hsplits[0][0]:
                            pd.DataFrame(p_te_ens, columns=BROAD_CLASSES).assign(object_name=names[te_i], true=y[te_i]).to_csv(
                                ensure_output_parent(os.path.join(out, 'predictions', f'day{h}_{method}_host{host}_{m}.csv')), index=False
                            )

                    if 'MLP' in mean_P_by_rep and 'GRU' in mean_P_by_rep:
                        for metric_name in ('macro_f1', 'slsn_pr_auc'):
                            lo, hi, delta = paired_delta(
                                y[te_i], mean_P_by_rep['MLP'][rep], mean_P_by_rep['GRU'][rep],
                                n=args.bootstrap_n, seed=SEED + rep, metric=metric_name,
                            )
                            deltas.append(dict(
                                comparison='GRU_vs_MLP', metric=metric_name, day=h,
                                method=method, host=host, other_method=method, other_host=host,
                                repeat=rep, lo=lo, hi=hi, delta=delta,
                            ))

                for filename, data in [
                    ('test_metrics', rows), ('per_class_metrics', pcs),
                    ('paired_bootstrap', deltas), ('val_metrics', val_rows), ('stratified_metrics', strat_rows), ('training_history', loss_rows),
                ]:
                    pd.DataFrame(data).to_csv(ensure_output_parent(os.path.join(out, filename + '.csv')), index=False)

                rep_ref, te_ref = hsplits[0][0], hsplits[0][3]
                p0_dict = {m: mean_P_by_rep[m][rep_ref] for m in models}
                folder = os.path.join(out, 'figures', f'day{h}_{method}_host{host}')
                for m, p in p0_dict.items():
                    detailed_test_diagnostics(y[te_ref], p, m, h, method, host, out)
                    save_confusion(y[te_ref], p.argmax(1), f'{m} | day {h} | fill: {method}', folder, f'{m}_confusion')
                save_slsn_curves(y[te_ref], p0_dict, f'SLSN detection | day {h} | fill: {method}', folder, 'SLSN_PR_ROC')

        if len(hosts) == 2:
            for method in args.methods:
                for m in models:
                    for rep, _, _, te_i in hsplits:
                        for metric_name in ('macro_f1', 'slsn_pr_auc'):
                            lo, hi, delta = paired_delta(
                                y[te_i], test_ens_store[(method, False, m, rep)], test_ens_store[(method, True, m, rep)],
                                n=args.bootstrap_n, seed=SEED + rep, metric=metric_name,
                            )
                            deltas.append(dict(
                                comparison=f'{m}_host_on_vs_off', metric=metric_name, day=h,
                                method=method, host=True, other_method=method, other_host=False,
                                repeat=rep, lo=lo, hi=hi, delta=delta,
                            ))

    tab = pd.DataFrame(rows)
    pc = pd.DataFrame(pcs)
    if len(tab):
        plot_f1_curves(tab, pc, out)
        for host in hosts:
            plot_metric_grid(tab, pc, out, host, zlabel)
        if loss_rows:
            plot_training_curves(pd.DataFrame(loss_rows), out)
    for filename, data in [
        ('test_metrics', rows), ('per_class_metrics', pcs),
        ('paired_bootstrap', deltas), ('val_metrics', val_rows), ('stratified_metrics', strat_rows), ('training_history', loss_rows),
    ]:
        diagnostic_csv(pd.DataFrame(data), os.path.join(out, 'metrics'), filename)
    log(f"DONE: {completed}/{total_fits} final fits; elapsed={(time.monotonic()-started)/60:.1f} min; output={out}")

    log(f"ALL DONE: elapsed={(time.monotonic()-started)/60:.1f} min; output={out}")
