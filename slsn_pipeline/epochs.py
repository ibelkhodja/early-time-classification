try:                                   # works as a package (python -m pkg.main) AND as flat files
    from .config import *
except ImportError:
    from config import *

def build_epochs(raw, min_dt=MIN_EPOCH_DT, max_gap=INTERP_MAX_GAP):
    """
    Group one object's detections into EPOCHS (= visits).  raw columns: [t, mag, err, band (0=g, 1=r), is_upper_limit].
    A point >= min_dt after the LATEST previous point opens a new epoch; otherwise it joins the current epoch.
    Every epoch therefore contains >= 1 real detection (g or r).
    Returns dict: det (n,5) [t,mag,err,band,epoch_idx], lim, epoch_t (start), epoch_end, epoch_gap,
                  vt/vg/vr (per epoch: mean time, mean g mag or NaN, mean r mag or NaN), max_gap.
    """
    tol = 1e-6
    lim = raw[raw[:, 4] == 1].astype(np.float64)
    det = raw[raw[:, 4] == 0].astype(np.float64)
    out = dict(det=np.zeros((0, 5)), lim=lim, epoch_t=np.zeros(0), epoch_end=np.zeros(0), epoch_gap=np.zeros(0),
               vt=np.zeros(0), vg=np.zeros(0), vr=np.zeros(0), max_gap=max_gap)
    if len(det) == 0:
        return out
    det = det[np.argsort(det[:, 0], kind="stable")]
    ep_idx = np.zeros(len(det))
    starts, ends, gaps = [det[0, 0]], [det[0, 0]], []
    for i in range(1, len(det)):
        gap = det[i, 0] - det[i - 1, 0]
        if gap >= min_dt - tol:
            starts.append(det[i, 0]); ends.append(det[i, 0]); gaps.append(gap)
        else:
            ends[-1] = det[i, 0]
        ep_idx[i] = len(starts) - 1
    out["det"] = np.column_stack([det[:, :4], ep_idx])
    out["epoch_t"], out["epoch_end"], out["epoch_gap"] = np.asarray(starts), np.asarray(ends), np.asarray(gaps)
    K = len(starts)
    ei = ep_idx.astype(int)
    cnt = np.bincount(ei, minlength=K).astype(float)
    out["vt"] = np.bincount(ei, weights=det[:, 0], minlength=K) / cnt
    for key, code in (("vg", 0.0), ("vr", 1.0)):
        sel = det[:, 3] == code
        n_b = np.bincount(ei[sel], minlength=K).astype(float)
        s_b = np.bincount(ei[sel], weights=det[sel, 1], minlength=K)
        out[key] = np.where(n_b > 0, s_b / np.maximum(n_b, 1.0), np.nan)
    return out


def passes_cut(ep, min_g=MIN_G_DET, min_r=MIN_R_DET):
    d = ep["det"]
    return bool((d[:, 3] == 0).sum() >= min_g and (d[:, 3] == 1).sum() >= min_r)


def report_epoch_cut(ep_all, y_pre, keep, args, out_dir):
    rows = []
    med = lambda v: float(np.median(v)) if len(v) else np.nan
    for c, name in enumerate(BROAD_CLASSES):
        idx = np.where(y_pre == c)[0]
        kept = [i for i in idx if keep[i]]
        rows.append(dict(cls=name, n_before=len(idx), n_after=len(kept), frac_kept=len(kept) / max(len(idx), 1),
                         median_n_epochs=med([len(ep_all[i]["epoch_t"]) for i in kept]),
                         median_n_g=med([(ep_all[i]["det"][:, 3] == 0).sum() for i in kept]),
                         median_n_r=med([(ep_all[i]["det"][:, 3] == 1).sum() for i in kept]),
                         median_total_span_days=med([ep_all[i]["epoch_t"][-1] for i in kept])))
    tab = pd.DataFrame(rows)
    print(f"\n EPOCH CUT: >= {args.min_g} g and >= {args.min_r} r detections, epochs >= {args.min_epoch_dt * 24:.0f} h apart")
    print(f"  {'type':<13s}{'before':>8s}{'after':>8s}{'kept':>7s}{'med.epochs':>12s}{'med.span(d)':>13s}")
    for r in tab.itertuples():
        print(f"  {r.cls:<13s}{r.n_before:>8d}{r.n_after:>8d}{r.frac_kept:>7.2f}"
              f"{r.median_n_epochs:>12.1f}{r.median_total_span_days:>13.1f}")
    tab.to_csv(ensure_output_parent(os.path.join(out_dir, "epoch_cut_summary.csv")), index=False)
    return tab



def grouped_epochs(raw, window=0.5, max_gap=3.0):
    """Anchored half-open windows; preserve raw detections and band times."""
    ep=build_epochs(raw,min_dt=window,max_gap=max_gap)
    d=ep['det']; starts=[]; ends=[]
    for i,row in enumerate(d):
        t=row[0]
        if not starts or t-starts[-1]>=window:
            starts.append(t); ends.append(t)
        else: ends[-1]=t
        d[i,4]=len(starts)-1
    ep.update(epoch_t=np.array(starts),epoch_end=np.array(ends),epoch_gap=np.diff(starts))
    n=len(starts); ep['vt']=np.array([d[d[:,4]==j,0].mean() for j in range(n)])
    for b,key in enumerate(('vg','vr')):
        v=np.full(n,np.nan); s=v.copy(); bt=v.copy()
        for j in range(n):
            a=d[(d[:,4]==j)&(d[:,3]==b)]
            if not len(a): continue
            # Relative flux avoids unnecessary underflow; AB zero point cancels.
            ref=a[:,1].min(); flux=10**(-0.4*(a[:,1]-ref)); fe=flux*np.log(10)*0.4*a[:,2]
            w=1/np.maximum(fe,1e-15)**2; w/=w.sum(); f=np.sum(w*flux)
            v[j]=ref-2.5*np.log10(f); s[j]=2.5/np.log(10)*np.sqrt(np.sum((w*fe)**2))/f; bt[j]=np.sum(w*a[:,0])
        ep[key]=v; ep[key+'_err']=s; ep[key+'_time']=bt
    return ep