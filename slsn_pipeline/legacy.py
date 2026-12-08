from .config import *
from .epochs import build_epochs, passes_cut, report_epoch_cut
from .interpolation import epoch_flags, save_fill_validation
from .lightcurves import save_lightcurve_gallery, save_standalone_lightcurves
from .plots import fig_confidence_vs_epoch, fig_confusion, fig_f1_bars, fig_f1_mlp_vs_gru, fig_hp, fig_per_type_vs_epoch, fig_performance, fig_pr, fig_prob_vs_epoch, fig_roc, fig_threshold, report_population_sizes, save_delta_t_histograms, save_epoch_timing_plot
from .preprocessing import _norm_name, load_dataset_from_folders, prepare_broad_multiclass_labels, report_label_mapping
from .results import bootstrap_ci, f1_bacc, macro_auc, prf
from .training import fit_nn
from .tuning import make_split, prepare, tune

def main():
    ap = argparse.ArgumentParser(description="Early SLSN classification: MLP vs GRU (standalone, causal g-r fill)")
    # ---- data files (hard-coded defaults, no model.py) ----
    ap.add_argument("--lc_dir", default="lightcurves_tnsname/")
    ap.add_argument("--csv", default="All_ZTF_TNS_objects_updated.csv")
    ap.add_argument("--out", default="model_outputs_gr_epochs_v1.2")
    ap.add_argument("--cache", default="parsed_dataset_cache_tabular_v1.joblib")
    ap.add_argument("--host_csv", default="all_host_features.csv")
    ap.add_argument("--exclude", default=None, help="text file with object names to drop")
    # ---- epochs / fill ----
    ap.add_argument("--epochs", type=int, nargs="+", default=list(EPOCH_GRID))
    ap.add_argument("--min_epoch_dt", type=float, default=MIN_EPOCH_DT)
    ap.add_argument("--min_g", type=int, default=MIN_G_DET)
    ap.add_argument("--min_r", type=int, default=MIN_R_DET)
    ap.add_argument("--interp_max_gap", type=float, default=INTERP_MAX_GAP,
                    help="max days between a filled epoch and the real anchor point of that band (use 1e9 for no limit)")
    ap.add_argument("--min_slsn", type=int, default=MIN_SLSN_POP)
    ap.add_argument("--no_z", action="store_true", help="drop redshift features")
    # ---- training ----
    ap.add_argument("--test_size", type=float, default=0.20)
    ap.add_argument("--val_size", type=float, default=0.15)
    ap.add_argument("--tune_k", type=int, default=5, help="epoch step used for the hyper-parameter search")
    ap.add_argument("--n_trials", type=int, default=12, help="configs per model (trial 0 = default)")
    ap.add_argument("--tune_seeds", type=int, default=2)
    ap.add_argument("--tune_epochs", type=int, default=60)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--skip_tune", action="store_true")
    ap.add_argument("--quick", action="store_true", help="few trials, short training, few light curves")
    # ---- diagnostics ----
    ap.add_argument("--lc_per_class", type=int, default=LC_PER_CLASS, help="light-curve figures per type")
    ap.add_argument("--skip_lc_plots", action="store_true")
    ap.add_argument("--skip_fill_val", action="store_true")
    ap.add_argument("--fill_val_per_class", type=int, default=300)
    args = ap.parse_args()
    if args.quick:
        args.n_trials, args.tune_seeds, args.tune_epochs, args.max_epochs = 5, 1, 40, 60
        args.lc_per_class, args.fill_val_per_class = min(args.lc_per_class, 5), min(args.fill_val_per_class, 60)

    out = args.out
    D_DIAG, D_HP, D_MET, D_PRED = (os.path.join(out, s) for s in ("epoch_diagnostics", "hyperparameters", "metrics", "predictions"))
    D_FIG, D_PER, D_LC = (os.path.join(out, s) for s in ("figures", "per_epoch", "lightcurves"))
    D_LC_INTERP, D_LC_FULL = os.path.join(out, "lightcurves_interpolated"), os.path.join(out, "lightcurves_full")
    for d in (out, D_DIAG, D_HP, D_MET, D_PRED, D_FIG, D_PER):
        os.makedirs(d, exist_ok=True)
    set_style()
    json.dump(vars(args), open(ensure_output_parent(os.path.join(out, "config.json")), "w"), indent=2)

    # ------------------------------------------------------------------ load + epochs
    exclude = None
    if args.exclude:
        with open(args.exclude) as fh:
            exclude = {_norm_name(l) for l in fh.read().split() if l.strip()}
    df = load_dataset_from_folders(args.lc_dir, args.csv, args.cache, args.host_csv, n_jobs=-1)
    report_label_mapping(df, out)
    df_lab, _ = prepare_broad_multiclass_labels(df, exclude_names=exclude)
    y_pre = df_lab["target_class"].values.astype(int)
    ep_all = [build_epochs(r, args.min_epoch_dt, args.interp_max_gap) for r in df_lab["raw_seq"]]
    keep = np.array([passes_cut(e, args.min_g, args.min_r) for e in ep_all])
    report_epoch_cut(ep_all, y_pre, keep, args, out)
    raw_all = list(df_lab["raw_seq"])
    df_lab = df_lab[keep].reset_index(drop=True)
    ep_list = [e for e, kp in zip(ep_all, keep) if kp]
    raw_list = [r for r, kp in zip(raw_all, keep) if kp]
    y_all = df_lab["target_class"].values.astype(int)
    names = df_lab["object_name"].values
    split = make_split(y_all, args.test_size, args.val_size)
    flags = {k: epoch_flags(ep_list, k) for k in args.epochs}
    print(f"[*] {len(y_all)} objects after cut | train/val/test = "
          f"{(split == 0).sum()}/{(split == 1).sum()}/{(split == 2).sum()}")
    print("[*] class counts:", dict(zip(CLASS_LABELS, np.bincount(y_all, minlength=N_CLASSES))))

    # ------------------------------------------------------------------ diagnostics (no classifier needed)
    report_population_sizes(flags, y_all, args.epochs, D_DIAG)
    save_delta_t_histograms(raw_list, ep_list, y_all, D_DIAG, args.min_epoch_dt)
    save_epoch_timing_plot(ep_list, y_all, max(args.epochs), D_DIAG)
    if not args.skip_fill_val:
        save_fill_validation(ep_list, y_all, D_DIAG, max(args.epochs), args.fill_val_per_class)
    if not args.skip_lc_plots:
        save_lightcurve_gallery(ep_list, names, y_all, D_LC, args.lc_per_class, PANEL_EPOCHS, max(args.epochs))
        save_standalone_lightcurves(ep_list, names, y_all, D_LC_INTERP, D_LC_FULL, args.lc_per_class, max(args.epochs))

    # ------------------------------------------------------------------ hyper-parameter search (validation only)
    best = dict(DEFAULT_HP)
    if not args.skip_tune:
        k_t = args.tune_k if args.tune_k in args.epochs else args.epochs[len(args.epochs) // 2]
        Dt, why = prepare(k_t, ep_list, df_lab, y_all, split, flags, args)
        if Dt is None:
            print(f"[tune] skipped ({why}); using defaults")
        else:
            best, tables = tune(Dt, args, D_HP)
            fig_hp(tables, k_t, D_FIG)

    # ------------------------------------------------------------------ final training / test evaluation at every k
    te_global = np.where(split == 2)[0]
    pos = np.full(len(y_all), -1)
    pos[te_global] = np.arange(len(te_global))
    y_te_global = y_all[te_global]
    res = {m: {} for m in MODELS}
    P_by_epoch = {m: {} for m in MODELS}
    rows, pc_rows = [], []
    for k in args.epochs:
        D, why = prepare(k, ep_list, df_lab, y_all, split, flags, args)
        if D is None:
            print(f"[k={k:>2}] skipped ({why})")
            continue
        yte, gte = D["y"][D["te"]], D["idx"][D["te"]]
        msg = []
        for m in MODELS:
            P = fit_nn(m, best[m], D, SEED, args.max_epochs)["test"]
            pred = P.argmax(1)
            pur, rec, f1c, n_true, n_pred = prf(yte, pred)
            f1, bacc = f1_bacc(yte, pred)
            (f_lo, f_hi), (b_lo, b_hi), pc_ci = bootstrap_ci(yte, P)
            res[m][k] = dict(y=yte, P=P, f1=f1c, f1_lo=pc_ci[0], f1_hi=pc_ci[1], n_true=n_true)
            arr = np.full((len(te_global), N_CLASSES), np.nan)
            arr[pos[gte]] = P
            P_by_epoch[m][k] = arr
            rows.append(dict(model=m, epoch=k, n_train=len(D["tr"]), n_test=len(yte), accuracy=float((pred == yte).mean()),
                             balanced_accuracy=bacc, macro_f1=f1, f1_lo=f_lo, f1_hi=f_hi, bacc_lo=b_lo, bacc_hi=b_hi,
                             macro_auc=macro_auc(yte, P)))
            for c, cname in enumerate(BROAD_CLASSES):
                pc_rows.append(dict(model=m, epoch=k, cls=cname, n_true=int(n_true[c]), n_pred=int(n_pred[c]),
                                    purity=pur[c], completeness=rec[c], f1=f1c[c], f1_lo=pc_ci[0][c], f1_hi=pc_ci[1][c]))
            pdf = pd.DataFrame(P, columns=[f"P_{c}" for c in BROAD_CLASSES])
            pdf.insert(0, "pred", [BROAD_CLASSES[i] for i in pred]); pdf.insert(0, "true", [BROAD_CLASSES[i] for i in yte])
            pdf.insert(0, "object_name", names[gte])
            pdf["confidence"] = P.max(1)
            pdf.to_csv(ensure_output_parent(os.path.join(D_PRED, f"test_probabilities_{m}_epoch_{k:02d}.csv")), index=False)
            msg.append(f"{m} F1={f1:.3f}")
        print(f"[k={k:>2}] train/val/test={len(D['tr'])}/{len(D['va'])}/{len(yte)} (SLSN {D['n_sl']}) | " + " | ".join(msg))
        dk = os.path.join(D_PER, f"epoch_{k:02d}")
        fig_confusion(res, k, dk); fig_roc(res, k, dk); fig_pr(res, k, dk); fig_threshold(res, k, dk); fig_f1_bars(res, k, dk)

    if not rows:
        raise SystemExit("No epoch step had enough objects.")

    # ------------------------------------------------------------------ summary tables + figures
    table, pc = pd.DataFrame(rows), pd.DataFrame(pc_rows)
    table.to_csv(ensure_output_parent(os.path.join(D_MET, "test_metrics.csv")), index=False)
    pc.to_csv(ensure_output_parent(os.path.join(D_MET, "per_class_metrics.csv")), index=False)
    for m in MODELS:
        pc[pc.model == m].pivot(index="epoch", columns="cls", values="f1")[BROAD_CLASSES].to_csv(
            ensure_output_parent(os.path.join(D_MET, f"f1_per_type_by_epoch_{m}.csv")))
    ks = sorted(res[MODELS[0]])
    fig_performance(table, ks, D_FIG)
    fig_per_type_vs_epoch(pc, D_FIG)
    fig_f1_mlp_vs_gru(pc, D_FIG)
    prob_tabs = [fig_prob_vs_epoch(P_by_epoch[m], y_te_global, m, D_FIG) for m in MODELS]
    pd.concat(prob_tabs).to_csv(ensure_output_parent(os.path.join(D_MET, "prob_true_type_vs_epoch.csv")), index=False)
    fig_confidence_vs_epoch(res, ks, D_FIG).to_csv(ensure_output_parent(os.path.join(D_MET, "confidence_summary.csv")), index=False)
    print(f"\nDone. Everything is in '{out}/'  (figures/, per_epoch/, lightcurves/, lightcurves_interpolated/, lightcurves_full/, epoch_diagnostics/, metrics/, predictions/)")


legacy_main = main

