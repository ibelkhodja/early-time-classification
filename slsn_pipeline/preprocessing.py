from .config import *


def _norm_name(name):
    s = str(name).strip().lower()
    for pre in ("sn", "at"):
        if s.startswith(pre) and len(s) > len(pre) and s[len(pre)].isdigit():
            return s[len(pre):]
    return s


def _find_discovery_mjd_series(df_meta):
    """Return a float Series of discovery MJDs if a recognizable discovery-date column exists, else None."""
    candidates = [
        "disc_mjd", "discovery_mjd", "tns_disc_mjd", "mjd_disc", "discoverydate_mjd",
    ]
    for col in candidates:
        if col in df_meta.columns:
            return pd.to_numeric(df_meta[col], errors="coerce")
    date_candidates = [
        "discovery_date", "disc_date", "tns_discovery_date", "discoverydate",
    ]
    for col in date_candidates:
        if col in df_meta.columns:
            dt = pd.to_datetime(df_meta[col], errors="coerce", utc=True)
            if dt.notna().any():
                return (dt.astype("int64") / 86_400_000_000_000.0) + 40587.0
    return None


def _extract_t0_and_pre_ul(raw):
    """Extract pre-t0 upper-limit summary from raw [t, mag, err, band, ul]."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < 5 or len(raw) == 0:
        return dict(n_pre_ul=0, min_pre_ul_dt=np.nan, deepest_pre_ul_mag=np.nan)
    is_ul = raw[:, 4] > 0.5
    pre = raw[is_ul & (raw[:, 0] < 0.0)]
    if len(pre) == 0:
        return dict(n_pre_ul=0, min_pre_ul_dt=np.nan, deepest_pre_ul_mag=np.nan)
    return dict(
        n_pre_ul=int(len(pre)),
        min_pre_ul_dt=float(np.min(pre[:, 0])),
        deepest_pre_ul_mag=float(np.max(pre[:, 1])),
    )


def _has_two_det_within_30d(raw):
    """Check whether a light curve has >= 2 quality detections within a sliding 30-day window."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < 5 or len(raw) < 2:
        return False
    det_t = np.sort(raw[raw[:, 4] == 0, 0])
    if len(det_t) < 2:
        return False
    right = np.searchsorted(det_t, det_t + 30.0, side="right") - 1
    return bool(np.any((right - np.arange(len(det_t))) >= 1))


def read_lightcurve_file(path, use_limits=True):
    c = LC_COLUMNS
    with open(path, "r") as fh:
        lines = fh.read().splitlines()
    header_idx = next((i for i, l in enumerate(lines) if l.strip().startswith(c["mjd"])), None)
    if header_idx is None:
        return None
    df = pd.read_csv(path, sep=r"\s+", skiprows=header_idx, engine="python")
    if len(df) == 0:
        return None
    mjd = pd.to_numeric(df[c["mjd"]], errors="coerce")
    mag = pd.to_numeric(df[c["mag"]], errors="coerce")
    err = pd.to_numeric(df[c["err"]], errors="coerce")
    band = df[c["filt"]].astype(str).str.lower().str[-1].map({"g": 0.0, "r": 1.0})
    is_ul = df[c["ul"]].astype(str).str.strip().str.lower().eq("true")
    common = (~df[c["ignore"]].astype(str).str.strip().str.lower().eq("true")) & mjd.notna() & mag.notna() & band.notna()
    if ALLOWED_TELESCOPES:
        common &= df[c["telescope"]].astype(str).str.upper().isin([t.upper() for t in ALLOWED_TELESCOPES])
    det = common & (~is_ul) & err.notna() & (err > 0) & (err <= MAX_MAG_ERR)
    if det.sum() == 0:
        return None
    lim = (common & is_ul & (mag >= MIN_LIMIT_MAG)) if use_limits else (common & False)
    t0 = float(mjd[det].min())
    sel = det | lim
    t = (mjd[sel].values - t0).astype(np.float32)
    m = mag[sel].values.astype(np.float32)
    e = np.where(det[sel].values, err[sel].values, 0.0).astype(np.float32)
    b = band[sel].values.astype(np.float32)
    ul = lim[sel].values.astype(np.float32)
    keep = t >= -LIMIT_LOOKBACK_DAYS
    t, m, e, b, ul = t[keep], m[keep], e[keep], b[keep], ul[keep]
    order = np.argsort(t, kind="stable")
    raw = np.stack([t[order], m[order], e[order], b[order], ul[order]], axis=-1).astype(np.float32)
    return dict(raw=raw, n_det=int((ul == 0).sum()), t0_mjd=t0)


def process_object(name, lc_path, label_dict, disc_mjd_dict=None):
    lc = read_lightcurve_file(lc_path, use_limits=USE_UPPER_LIMITS)
    if lc is None or lc["n_det"] < MIN_POINTS:
        return None
    norm = _norm_name(name)
    raw_type = str(label_dict.get(name, label_dict.get(norm, ""))).strip()
    disc_mjd = disc_mjd_dict.get(norm, np.nan) if disc_mjd_dict else np.nan
    t0_minus_disc = (lc["t0_mjd"] - disc_mjd) if (np.isfinite(lc.get("t0_mjd", np.nan)) and np.isfinite(disc_mjd)) else np.nan
    return {
        "object_name": name,
        "raw_seq": lc["raw"],
        "n_det": lc["n_det"],
        "true_type": raw_type,
        "t0_mjd": lc.get("t0_mjd", np.nan),
        "disc_mjd": disc_mjd,
        "t0_minus_disc_days": t0_minus_disc,
    }


def _build_dataset(lc_dir, csv_path, cache_path, n_jobs=-1):
    print(f"[*] Loading metadata CSV: {csv_path}")
    df_meta = pd.read_csv(csv_path)
    label_dict = {}
    disc_series = _find_discovery_mjd_series(df_meta)
    disc_mjd_dict = {}
    for idx_row, row in df_meta.iterrows():
        nm, tp = str(row["name"]).strip(), str(row["type"]).strip()
        norm = _norm_name(nm)
        label_dict[nm] = tp
        label_dict[norm] = tp
        if disc_series is not None and np.isfinite(disc_series.iloc[idx_row]):
            disc_mjd_dict[norm] = float(disc_series.iloc[idx_row])
    lc_files = {_norm_name(os.path.splitext(os.path.basename(p))[0]): p
                for p in glob.glob(os.path.join(lc_dir, "*.txt"))}
    print(f"[*] Parsing {len(lc_files)} light curve files in parallel...")
    results = Parallel(n_jobs=n_jobs, batch_size=50, verbose=5)(
        delayed(process_object)(n, lc_files[n], label_dict, disc_mjd_dict) for n in lc_files)
    records = [r for r in results if r is not None]
    joblib.dump(records, ensure_output_parent(cache_path), compress=3)
    print(f"[*] Cached {len(records)} objects to {cache_path}")
    return pd.DataFrame(records)


def attach_host_features(df, host_csv):
    """Merge host catalog without fabricating hostless=0 or host_Pcc=1 on unmatched objects."""
    if host_csv and os.path.exists(host_csv):
        hf_df = pd.read_csv(host_csv, low_memory=False)
        hf_df["_key"] = hf_df["object_name"].map(_norm_name)
        hf_df = hf_df.drop_duplicates("_key")
        base = df.copy()
        base["_key"] = base["object_name"].map(_norm_name).values
        out = base.merge(hf_df.drop(columns=["object_name"], errors="ignore"), on="_key", how="left").drop(columns="_key")
        host_cols_present = [c for c in CURATED_HOST_FEATURES if c in out.columns]
        if host_cols_present:
            matched_mask = out[host_cols_present].notna().any(axis=1).values
        else:
            matched_mask = np.zeros(len(out), dtype=bool)
        out["host_matched"] = matched_mask.astype(np.float32)
        out["host_missing"] = (~matched_mask).astype(np.float32)
        print(f"[*] Host features merged from {host_csv}: {int(matched_mask.sum())}/{len(out)} objects matched (unmatched left as NaN)")
        return out
    raise FileNotFoundError(f"[!] Host feature CSV not found at '{host_csv}'. Please provide a valid path.")


def load_dataset_from_folders(lc_dir, csv_path, cache_path, host_csv, n_jobs=-1):
    if os.path.exists(cache_path):
        print(f"[*] Loading cached dataset: {cache_path}")
        df = pd.DataFrame(joblib.load(cache_path))
    else:
        df = _build_dataset(lc_dir, csv_path, cache_path, n_jobs=n_jobs)
    return attach_host_features(df, host_csv)


def map_broad_class(raw_type):
    """Map a raw TNS type string to one of BROAD_CLASSES, or None (= dropped)."""
    if not isinstance(raw_type, str):
        return None
    u = raw_type.strip().upper()
    if u in ("", "-", "NAN", "NONE"):
        return None
    if "AGN" in u or "QSO" in u or "BL LAC" in u or "BLAZAR" in u:
        return "AGN"
    if "TDE" in u or "TIDAL" in u:
        return "TDE"
    if "SLSN" in u or "SUPERLUMINOUS" in u:
        return "SLSN"
    if re.search(r"\bCV\b|CATACLYSMIC|\bNOVA\b|VARSTAR|VARIABLE|\bVAR\b|\bSTAR\b", u):
        return "CV_Variable"
    if "CCSN" in u or "CORE-COLLAPSE" in u or "CORE COLLAPSE" in u:
        return "Type_II"
    t = re.sub(r"^(SN|TYPE)[\s_]*", "", u)
    tok = t.split()[0] if t.split() else ""
    if re.match(r"^IIB($|[^A-Z])", tok):
        return "Type_Ibc"
    if tok.startswith("II"):
        return "Type_II"
    if re.match(r"^I[BC]N?($|[^A-Z])", tok):
        return "Type_Ibc"
    if re.match(r"^(IA|1A)X?($|[^A-Z])", tok):
        return "Type_Ia"
    return None


def report_label_mapping(df, out_dir):
    raw = df["true_type"].fillna("").astype(str).str.strip()
    rows = []
    for rt, n in raw.value_counts().items():
        cls = map_broad_class(rt)
        rows.append({"raw_type": rt if rt else "<empty>", "n_objects": int(n), "mapped_to": cls if cls else "DROPPED"})
    table = pd.DataFrame(rows).sort_values(["mapped_to", "n_objects"], ascending=[True, False])
    n_drop = int(table.loc[table["mapped_to"] == "DROPPED", "n_objects"].sum())
    print(f"[*] Label mapping: used {len(raw) - n_drop} / {len(raw)} objects, dropped {n_drop}  (see label_mapping.csv)")
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(ensure_output_parent(os.path.join(out_dir, "label_mapping.csv")), index=False)
    return table


def prepare_broad_multiclass_labels(df, exclude_names=None):
    class_to_id = {c: i for i, c in enumerate(BROAD_CLASSES)}
    if exclude_names:
        df = df[~df["object_name"].map(_norm_name).isin(exclude_names)]
    labels = [class_to_id[map_broad_class(t)] if map_broad_class(t) in class_to_id else -1 for t in df["true_type"]]
    df = df.copy()
    df["target_class"] = labels
    return df[df["target_class"] != -1].reset_index(drop=True), class_to_id


def audit_t0_and_leakage(df, out_dir):
    """Audit t=0 vs discovery offset, pre-t0 upper limits, and host/specz match rates per class."""
    os.makedirs(out_dir, exist_ok=True)
    ul_stats = pd.DataFrame([_extract_t0_and_pre_ul(r) for r in df["raw_seq"]])
    aud = pd.DataFrame({
        "object_name": df["object_name"],
        "cls": df["target_class"].map(lambda i: BROAD_CLASSES[int(i)]),
        "t0_mjd": df.get("t0_mjd", pd.Series(np.nan, index=df.index)),
        "disc_mjd": df.get("disc_mjd", pd.Series(np.nan, index=df.index)),
        "t0_minus_disc_days": df.get("t0_minus_disc_days", pd.Series(np.nan, index=df.index)),
        "host_matched": df.get("host_matched", pd.Series(np.nan, index=df.index)),
        "has_specz": df["specz"].notna().astype(float) if "specz" in df.columns else np.nan,
        "n_pre_ul": ul_stats["n_pre_ul"],
        "min_pre_ul_dt": ul_stats["min_pre_ul_dt"],
        "deepest_pre_ul_mag": ul_stats["deepest_pre_ul_mag"],
    })
    aud.to_csv(ensure_output_parent(os.path.join(out_dir, "t0_and_leakage_audit_objects.csv")), index=False)

    summary = aud.groupby("cls", observed=False).agg(
        n_objects=("object_name", "size"),
        host_match_rate=("host_matched", "mean"),
        specz_rate=("has_specz", "mean"),
        frac_with_pre_ul=("n_pre_ul", lambda s: float((s > 0).mean())),
        median_pre_ul=("n_pre_ul", "median"),
        n_with_disc_offset=("t0_minus_disc_days", lambda s: int(np.isfinite(s).sum())),
        median_t0_minus_disc_d=("t0_minus_disc_days", "median"),
        q10_t0_minus_disc_d=("t0_minus_disc_days", lambda s: float(np.nanpercentile(s, 10)) if np.isfinite(s).any() else np.nan),
        q90_t0_minus_disc_d=("t0_minus_disc_days", lambda s: float(np.nanpercentile(s, 90)) if np.isfinite(s).any() else np.nan),
    ).reset_index()
    summary.to_csv(ensure_output_parent(os.path.join(out_dir, "t0_and_leakage_summary_by_class.csv")), index=False)
    log("Host match rate, specz rate, pre-t0 upper limits, and (t0 - discovery) summary by class:")
    print(summary.to_string(index=False), flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(summary["cls"], summary["host_match_rate"], color="#0072B2", alpha=0.85, label="Host match rate")
    if summary["specz_rate"].notna().any():
        axes[0].plot(summary["cls"], summary["specz_rate"], "o--", color="#D55E00", label="specz present rate")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Fraction of cohort")
    axes[0].set_title("Host & specz coverage by class")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend()

    pre_ul_by_cls = [aud.loc[aud["cls"] == c, "n_pre_ul"].to_numpy() for c in BROAD_CLASSES]
    axes[1].boxplot(pre_ul_by_cls, tick_labels=CLASS_LABELS, showfliers=False)
    axes[1].set_ylabel("Pre-t0 upper limits per object")
    axes[1].set_title(f"Pre-t0 upper limits (lookback <= {LIMIT_LOOKBACK_DAYS:.0f} d)")
    fig.tight_layout()
    save(fig, out_dir, "host_specz_and_pre_ul_audit")

    disc_valid = aud[np.isfinite(aud["t0_minus_disc_days"])]
    if len(disc_valid) > 0:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        groups = [disc_valid.loc[disc_valid["cls"] == c, "t0_minus_disc_days"].to_numpy() for c in BROAD_CLASSES]
        groups_nonempty = [g for g in groups if len(g) > 0]
        labels_nonempty = [CLASS_LABELS[i] for i, g in enumerate(groups) if len(g) > 0]
        if groups_nonempty:
            ax.boxplot(groups_nonempty, tick_labels=labels_nonempty, showfliers=False)
            ax.axhline(0.0, color="k", ls="--", lw=1, label="TNS discovery date")
            ax.set_ylabel("t0 (first det) - TNS discovery [days]")
            ax.set_title("Does t=0 start near discovery across classes?")
            ax.legend()
            fig.tight_layout()
            save(fig, out_dir, "t0_minus_discovery_by_class")

    return summary


def audit_cohort(args, out):
    log(f"Reading catalog: {args.csv}")
    meta = pd.read_csv(args.csv)
    log(f"Catalog rows: {len(meta):,}")
    labels = dict(zip(meta.name.map(_norm_name), meta.type))
    disc_series = _find_discovery_mjd_series(meta)
    disc_mjd_dict = {}
    if disc_series is not None:
        for idx_row, nm in enumerate(meta.name):
            if np.isfinite(disc_series.iloc[idx_row]):
                disc_mjd_dict[_norm_name(nm)] = float(disc_series.iloc[idx_row])
    files = {_norm_name(os.path.splitext(os.path.basename(p))[0]): p for p in sorted(glob.glob(os.path.join(args.lc_dir, '*.txt')))}
    policy = dict(
        version='1.4',
        max_mag_err=MAX_MAG_ERR,
        telescopes=tuple(ALLOWED_TELESCOPES),
        use_limits=USE_UPPER_LIMITS,
        lookback=LIMIT_LOOKBACK_DAYS,
        min_limit_mag=MIN_LIMIT_MAG,
        min_points=getattr(args, 'min_points', 1),
    )
    cached = {}
    entries = {}
    if os.path.isfile(args.cache) and not args.rebuild_cache:
        log(f"Loading cache: {args.cache}")
        payload = joblib.load(args.cache)
        if isinstance(payload, dict) and payload.get('policy') == policy and payload.get('version') == '1.4':
            entries = payload['entries']
        else:
            log('Cache policy changed; rebuilding from source')
    elif os.path.isfile(args.seed_cache) and not args.rebuild_cache:
        log(f"Seeding from legacy cache: {args.seed_cache}")
        for rec in pd.DataFrame(joblib.load(args.seed_cache)).to_dict('records'):
            raw = np.asarray(rec['raw_seq'])
            if raw.ndim == 2 and raw.shape[1] == 5 and np.any(raw[:, 4] == 0):
                cached[_norm_name(rec['object_name'])] = dict(raw=raw, n_det=int((raw[:, 4] == 0).sum()), t0_mjd=np.nan)
        log(f"Legacy seed objects: {len(cached):,}; assumes identical photometry cuts")
    hits = misses = 0
    fresh = {}
    for number, (name, path) in enumerate(files.items(), 1):
        st = os.stat(path)
        signature = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
        old = entries.get(name)
        if old is not None and old['signature'] == signature:
            fresh[name] = old
            hits += 1
        elif name in cached:
            fresh[name] = dict(signature=signature, lc=cached[name], error='')
            hits += 1
        else:
            misses += 1
            try:
                lc = read_lightcurve_file(path, USE_UPPER_LIMITS)
                fresh[name] = dict(signature=signature, lc=lc, error='')
            except Exception as exc:
                fresh[name] = dict(signature=signature, lc=None, error=str(exc))
        if number == 1 or number % 3000 == 0 or number == len(files):
            log(f"Cache scan {number:,}/{len(files):,} | reused={hits:,} | parsed={misses:,}")
    persisted = {n: e for n, e in fresh.items() if not e['error']}
    if not files:
        raise FileNotFoundError(f"No photometry files found in {args.lc_dir}")
    if misses or cached or not os.path.isfile(args.cache) or persisted.keys() != entries.keys():
        os.makedirs(os.path.dirname(os.path.abspath(args.cache)), exist_ok=True)
        tmp = args.cache + '.tmp'
        joblib.dump(dict(version='1.4', policy=policy, entries=persisted), ensure_output_parent(tmp), compress=3)
        os.replace(tmp, args.cache)
        log(f"Saved cache: {args.cache} | {len(persisted):,} entries")
    log(f"Photometry loading complete: {hits:,} cache hits; {misses:,} source files parsed")
    exclude = set()
    if args.exclude:
        with open(args.exclude) as f:
            exclude = {_norm_name(x) for x in f.read().split()}
    audit = []
    records = []
    min_pts = getattr(args, 'min_points', 1)
    candidates = sorted(set(labels) | set(files))
    log(f"Unique catalog names={len(labels):,}; photometry names={len(files):,}; exclusions={len(exclude):,}")
    for number, name in enumerate(candidates, 1):
        if number == 1 or number % 3000 == 0 or number == len(candidates):
            log(f"Audit {number:,}/{len(candidates):,} | retained so far={len(records):,}")
        typ = str(labels.get(name, ''))
        cls = map_broad_class(typ)
        row = dict(
            object_name=name, cls=cls or 'Unmapped', in_catalog=name in labels,
            has_file=name in files, valid_detection=False, mapped=False, retained=False, error='',
        )
        if row['in_catalog'] and row['has_file']:
            entry = fresh[name]
            row['cache_hit'] = name in cached or (name in entries and entries[name] is entry)
            lc = entry['lc']
            row['error'] = entry['error']
            row['valid_detection'] = lc is not None and lc['n_det'] >= min_pts
            row['mapped'] = row['valid_detection'] and cls is not None
            row['retained'] = row['mapped'] and name not in exclude
            if row['retained']:
                disc_mjd = disc_mjd_dict.get(name, np.nan)
                t0_mjd = lc.get('t0_mjd', np.nan)
                t0_minus_disc = (t0_mjd - disc_mjd) if (np.isfinite(t0_mjd) and np.isfinite(disc_mjd)) else np.nan
                records.append(dict(
                    object_name=name, raw_seq=lc['raw'], n_det=lc['n_det'], true_type=typ,
                    t0_mjd=t0_mjd, disc_mjd=disc_mjd, t0_minus_disc_days=t0_minus_disc,
                ))
        audit.append(row)
    a = pd.DataFrame(audit)
    a.to_csv(ensure_output_parent(os.path.join(out, 'object_cut_audit.csv')), index=False)
    stages = ['in_catalog', 'has_file', 'valid_detection', 'mapped', 'retained']
    mask = np.ones(len(a), bool)
    rows = []
    prev = None
    for stage in stages:
        mask &= a[stage].values
        counts = a.loc[mask, 'cls'].value_counts()
        n = int(mask.sum())
        rows.append(dict(
            stage=stage, row_type='cutting_cut', total=n, removed=0 if prev is None else prev - n,
            **{c: int(counts.get(c, 0)) for c in BROAD_CLASSES + ['Unmapped']},
        ))
        prev = n

    # Informational (non-cutting) funnel rows on retained objects
    retained_mask = mask.copy()
    retained_names = set(a.loc[retained_mask, 'object_name'])
    rec_by_name = {r['object_name']: r for r in records}
    info_specs = [
        ('info_ge2_det_within_30d', lambda r: _has_two_det_within_30d(r['raw_seq'])),
        ('info_ge2_g_det', lambda r: int(((r['raw_seq'][:, 4] == 0) & (r['raw_seq'][:, 3] == 0)).sum()) >= 2),
        ('info_ge2_r_det', lambda r: int(((r['raw_seq'][:, 4] == 0) & (r['raw_seq'][:, 3] == 1)).sum()) >= 2),
        ('info_ge2_both_bands', lambda r: (
            int(((r['raw_seq'][:, 4] == 0) & (r['raw_seq'][:, 3] == 0)).sum()) >= 2
            and int(((r['raw_seq'][:, 4] == 0) & (r['raw_seq'][:, 3] == 1)).sum()) >= 2
        )),
    ]
    for label, pred_fn in info_specs:
        matching_names = {
            nm for nm in retained_names
            if nm in rec_by_name and pred_fn(rec_by_name[nm])
        }
        m_sub = retained_mask & a['object_name'].isin(matching_names).values
        counts = a.loc[m_sub, 'cls'].value_counts()
        rows.append(dict(
            stage=label, row_type='informational', total=int(m_sub.sum()), removed=0,
            **{c: int(counts.get(c, 0)) for c in BROAD_CLASSES + ['Unmapped']},
        ))

    tab = pd.DataFrame(rows)
    cutting_initial = float(tab.loc[tab['row_type'] == 'cutting_cut', 'total'].iloc[0])
    tab['fraction_initial'] = tab.total / max(cutting_initial, 1.0)
    tab.to_csv(ensure_output_parent(os.path.join(out, 'cut_flow.csv')), index=False)
    log("Population cut flow (unique objects):")
    print(tab.to_string(index=False), flush=True)
    cut_only = tab[tab['row_type'] == 'cutting_cut']
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(cut_only.stage, cut_only.total)
    ax.bar_label(ax.containers[0])
    ax.tick_params(axis='x', rotation=25)
    save(fig, out, 'cut_flow')
    fig, ax = plt.subplots(figsize=(11, 5))
    cut_only.set_index('stage')[BROAD_CLASSES + ['Unmapped']].plot.bar(stacked=True, ax=ax)
    save(fig, out, 'cut_flow_by_class')
    if not records:
        raise ValueError('No eligible objects')
    df = pd.DataFrame(records)
    if args.host_csv and os.path.exists(args.host_csv):
        df = attach_host_features(df, args.host_csv)
    mapped_df = prepare_broad_multiclass_labels(df)[0]
    audit_t0_and_leakage(mapped_df, out)
    return mapped_df