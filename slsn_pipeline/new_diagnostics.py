from .config import *
from .epochs import grouped_epochs
from .interpolation import horizon_ep, fill_v13


def grouping_audit(raw,y,tr,out):
    folder=os.path.join(out,'preprocessing'); rows=[]; distances=[]
    for i in tr:
        d=raw[i]; d=d[d[:,4]==0]; g=d[d[:,3]==0,0]; r=np.sort(d[d[:,3]==1,0]);
        if len(r):
            for t in g:
                j=np.searchsorted(r,t); distances.append(min(abs(t-r[max(0,j-1)]),abs(t-r[min(j,len(r)-1)]))*24)
        for hours in (1,6,12,24):
            e=grouped_epochs(raw[i],hours/24); both=np.isfinite(e['vg'])&np.isfinite(e['vr']); rows.append(dict(cls=BROAD_CLASSES[y[i]],hours=hours,epochs=len(both),paired=both.sum()))
    z=pd.DataFrame(rows); z.to_csv(os.path.join(folder,'epoch_window_objects.csv'),index=False); a=z.groupby(['cls','hours']).sum().reset_index(); a['paired_fraction']=a.paired/a.epochs; a.to_csv(os.path.join(folder,'epoch_window_summary.csv'),index=False)
    fig,ax=plt.subplots(figsize=(8,5)); a.pivot(index='hours',columns='cls',values='paired_fraction').plot(ax=ax,marker='o'); ax.set(xlabel='Grouping window (hours)',ylabel='Fraction of epochs with both bands',ylim=(0,1)); save(fig,folder,'epoch_window_coverage')
    fig,ax=plt.subplots(); ax.hist(np.asarray(distances),bins=np.geomspace(.001,10000,70)); ax.set(xscale='log',yscale='log',xlabel='Nearest g-r separation (hours)',ylabel='g detections'); save(fig,folder,'gr_separation')
    fig,ax=plt.subplots(); data=[z[(z.hours==12)&(z.cls==c)].epochs for c in BROAD_CLASSES]; ax.boxplot(data,showfliers=False); ax.set_xticks(range(1,len(CLASS_LABELS)+1)); ax.set_xticklabels(CLASS_LABELS); ax.set(yscale='log',ylabel='Epochs per object'); save(fig,folder,'epoch_counts_by_class')


def gap_audit(raw,y,ids,horizons,out):
    folder=os.path.join(out,'epoch_diagnostics'); rows=[]
    for i in sorted(ids):
        for h in horizons:
            e=horizon_ep(raw[i],h,7)
            for b,key in enumerate(('vg','vr')):
                other=('vr','vg')[b]; ix=np.flatnonzero(np.isfinite(e[key])&np.isfinite(e[other]));
                for j in sorted(set(ix[[0,len(ix)//2,-1]])) if len(ix) else []:
                    hidden=dict(e); hidden[key]=e[key].copy(); hidden[key][j]=np.nan
                    for gap in (1,3,7):
                        hidden['max_gap']=gap
                        for method in ('linear',):
                            _,v,k,s=fill_v13(hidden,method); err=v[b][j]-e[key][j]; rows.append(dict(object_index=i,cls=BROAD_CLASSES[y[i]],day=h,band=key,gap=gap,method=method,error=err,sigma=s[b][j],truth_sigma=e[key+'_err'][j]))
    z=pd.DataFrame(rows); z.to_csv(os.path.join(folder,'gap_sensitivity_cases.csv'),index=False)
    if z.empty: return
    z['abs_error']=z.error.abs(); z['pull']=z.error/np.hypot(z.sigma,z.truth_sigma); a=z.groupby(['cls','gap','method']).agg(attempts=('error','size'),recovered=('error','count'),mae=('abs_error','mean'),bias=('error','mean')).reset_index(); a['recovery']=a.recovered/a.attempts; a.to_csv(os.path.join(folder,'gap_sensitivity_summary.csv'),index=False)
    for metric in ('mae','recovery'):
        fig,ax=plt.subplots(figsize=(9,5)); a.pivot(index='gap',columns=['cls','method'],values=metric).plot(ax=ax,marker='o'); ax.set(xlabel='Maximum anchor distance (days)',ylabel=metric); ax.legend(fontsize=6,ncol=2); save(fig,folder,'gap_sensitivity_'+metric)
    fig,ax=plt.subplots(); ax.hist(z.pull.dropna(),bins=np.linspace(-5,5,41),histtype='step'); ax.set(xlabel='Residual / combined uncertainty',ylabel='Recovered points'); save(fig,folder,'fill_uncertainty_calibration')


def horizon_gallery(raw,y,names,horizons,gap,out):
    for c in range(N_CLASSES):
        for i in np.flatnonzero(y==c)[:2]:
            for h in sorted(set([min(horizons),max(horizons),min(horizons,key=lambda x:abs(x-5))])):
                e=horizon_ep(raw[i],h,gap); fig,axes=plt.subplots(1,1,figsize=(6,4)); axes=[axes]
                for ax,method in zip(axes,('linear',)):
                    t,v,k,s=fill_v13(e,method)
                    for b,color in enumerate(('green','red')):
                        for kind,marker in ((KIND_REAL,'o'),(KIND_INTERP,'s')):
                            q=k[b]==kind; times=np.where(k[b]==KIND_REAL,e[('vg','vr')[b]+'_time'],e[('vr','vg')[b]+'_time']); ax.errorbar(times[q],v[b][q],yerr=s[b][q],fmt=marker,color=color,mfc=color if kind==KIND_REAL else 'none',ls='none')
                    ax.set(title=method,xlabel='Days since first detection'); ax.set_xlim(-.2,h+.2)
                axes[0].invert_yaxis(); axes[0].set_ylabel('Magnitude'); fig.suptitle(f'{names[i]} | {BROAD_CLASSES[c]} | day {h} (circle real, square linear)'); fig.tight_layout(); save(fig,os.path.join(out,'lightcurves_interpolated'),f'{names[i]}_day{h}_methods',dpi=150)


def early_epoch_gallery(raw, y, names, roles, gap, out, n_objects=20, n_epochs=5):
    """Same random training objects across methods; no data after prefix cutoff."""
    import re
    rng = np.random.default_rng(SEED)
    root = os.path.join(out, 'lightcurves_interpolated', 'early_epochs')
    os.makedirs(root, exist_ok=True)
    manifest, records = [], []
    for c in range(N_CLASSES):
        pool = np.flatnonzero((y == c) & (roles == 'train'))
        selected = rng.choice(pool, size=min(n_objects, len(pool)), replace=False)
        for i in selected:
            full = grouped_epochs(raw[i], max_gap=gap)
            n = min(n_epochs, len(full['epoch_end']))
            if not n: continue
            cutoff = full['epoch_end'][n-1]
            e = horizon_ep(raw[i], cutoff, gap)
            missing = [(b,j) for j in range(n) for b,key in enumerate(('vg','vr')) if not np.isfinite(e[key][j])]
            outputs = {m: fill_v13(e,m) for m in ('linear',)}
            target = next(((b,j) for b,j in missing if np.isfinite(outputs['linear'][1][b][j])), missing[0] if missing else None)
            manifest.append(dict(object_name=names[i], cls=BROAD_CLASSES[c], split=roles[i], epochs=n, cutoff_day=cutoff, missing_slots=len(missing), target_epoch=target[1]+1 if target else None, target_band=('g','r')[target[0]] if target else None))
            folder = os.path.join(root, re.sub(r'[^\w.-]', '_', BROAD_CLASSES[c]))
            stem = re.sub(r'[^\w.-]', '_', str(names[i])) + '_' + str(i)
            for method,(_,v,k,s) in outputs.items():
                for b,key in enumerate(('vg','vr')):
                    for j in range(n):
                        records.append(dict(object_name=names[i], cls=BROAD_CLASSES[c], epoch=j+1, method=method, band=key[-1], time=e[key+'_time'][j] if k[b][j]==KIND_REAL else e[('vr','vg')[b]+'_time'][j], magnitude=v[b][j], sigma=s[b][j], kind=int(k[b][j])))
            for closeup in (False, True):
                if closeup and target is None: continue
                fig,axes=plt.subplots(1,1,figsize=(6.5,4.5)); axes=[axes]
                for ax,(method,(_,v,k,s)) in zip(axes,outputs.items()):
                    for b,key in enumerate(('vg','vr')):
                        color=('#16865b','#c43b43')[b]
                        times=np.where(k[b]==KIND_REAL,e[key+'_time'],e[('vr','vg')[b]+'_time'])
                        for kind,marker,label in ((KIND_REAL,'o','real'),(KIND_INTERP,'s','linear')):
                            q=k[b]==kind
                            if q.any(): ax.errorbar(times[q],v[b][q],yerr=s[b][q],fmt=marker,color=color,mfc=color if kind==KIND_REAL else 'white',ls='none',capsize=2,label=f'{key[-1]} {label}')
                    if target:
                        b,j=target; key=('vg','vr')[b]; tx=e[('vr','vg')[b]+'_time'][j]
                        ax.axvline(tx,color='0.5',ls=':',lw=1)
                        if closeup:
                            ax.set_xlim(tx-gap-.5,tx+gap+.5)
                            # Mark the target and report whether it was reconstructed.
                            if np.isfinite(v[b][j]): ax.scatter([tx],[v[b][j]],s=150,facecolors='none',edgecolors='black',linewidths=1.2)
                            ax.text(.03,.03,f'E{j+1} {key[-1]}: '+(f'{v[b][j]:.3f} mag' if np.isfinite(v[b][j]) else 'missing'),transform=ax.transAxes,fontsize=9)
                    ax.set(title=f'{method.title()} | {sum(np.sum(a==KIND_INTERP) for a in k)} filled',xlabel='Days since first detection')
                    ax.legend(fontsize=8,loc='best'); ax.grid(alpha=.15)
                axes[0].invert_yaxis(); axes[0].set_ylabel('Magnitude')
                fig.suptitle(f'{names[i]} | {BROAD_CLASSES[c]} | first {n} epochs | cutoff {cutoff:.2f} d')
                fig.tight_layout(); save(fig,folder,stem+('_missing_point' if closeup else '_first_epochs'),dpi=180)
        log(f'Early epoch gallery: {BROAD_CLASSES[c]}: {len(selected)} selected')
    pd.DataFrame(manifest).to_csv(os.path.join(root,'sample_manifest.csv'),index=False)
    pd.DataFrame(records).to_csv(os.path.join(root,'photometry_by_method.csv'),index=False)


def n_det_within(raw_list, horizon):
    """Number of real detections (not upper limits) with t <= horizon, per object."""
    out = np.zeros(len(raw_list), dtype=int)
    for i, r in enumerate(raw_list):
        a = np.asarray(r)
        out[i] = int(((a[:, 4] == 0) & (a[:, 0] <= horizon)).sum())
    return out


def horizon_report(raw, y, horizons, gap, min_det, out):
    """
    What the classifier actually has at each time horizon (one row per day x class):
      eligible        objects with >= min_det real detections by that day (only these are trained/tested)
      n_visits        median number of 12-hour visits
      both_bands      fraction of eligible objects with a real g AND a real r visit
      rise/decline/colour  fraction of eligible objects for which that feature is DEFINED from real points
    """
    from .features import representation
    folder = os.path.join(out, 'preprocessing'); rows = []
    for h in horizons:
        nd = n_det_within(raw, h)
        for c in range(N_CLASSES):
            idx = np.flatnonzero(y == c)
            el = idx[nd[idx] >= min_det]
            vis, both, rise, dec, col = [], [], [], [], []
            for i in el:
                tab, _ = representation(raw[i], h, 'linear', gap, use_filled_for_stats=False)
                vis.append(tab['n_epochs']); both.append(tab['n_real_g'] > 0 and tab['n_real_r'] > 0)
                rise.append(np.isfinite(tab['rise_slope_g']) or np.isfinite(tab['rise_slope_r']))
                dec.append(np.isfinite(tab['decline_rate_g']) or np.isfinite(tab['decline_rate_r']))
                col.append(np.isfinite(tab['color_last']))
            m = lambda v: float(np.mean(v)) if len(v) else np.nan
            rows.append(dict(day=h, cls=BROAD_CLASSES[c], n_total=len(idx), eligible=len(el), frac_eligible=len(el) / max(len(idx), 1),
                             median_detections=float(np.median(nd[el])) if len(el) else np.nan,
                             median_visits=float(np.median(vis)) if vis else np.nan,
                             both_bands=m(both), rise_defined=m(rise), decline_defined=m(dec), colour_defined=m(col)))
        log(f"Horizon report: day {h} done")
    z = pd.DataFrame(rows); z.to_csv(ensure_output_parent(os.path.join(folder, 'horizon_report.csv')), index=False)
    print(z.to_string(index=False), flush=True)
    from .report_plots import _save, _day_axis
    days = sorted(set(horizons))
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharex=True)
    for c, name in enumerate(BROAD_CLASSES):
        d = z[z.cls == name].sort_values('day'); col = CLASS_COLORS[name]; lw = 2.6 if name == 'SLSN' else 1.5
        axes[0].plot(d.day, d.eligible, '-o', ms=4, color=col, lw=lw, label=SHORT[name])
        axes[1].plot(d.day, d.median_visits, '-o', ms=4, color=col, lw=lw)
        axes[2].plot(d.day, d.both_bands, '-o', ms=4, color=col, lw=lw)
    allv = z.groupby('day').apply(lambda g: pd.Series({k: np.average(g[k].fillna(0), weights=g.eligible.clip(lower=1)) for k in ('rise_defined', 'decline_defined', 'colour_defined')}), include_groups=False) if len(z) else None
    if allv is not None:
        for k, lab, cc in (('rise_defined', 'rise slope', '#0072B2'), ('decline_defined', 'decline rate', '#D55E00'), ('colour_defined', 'colour g-r', '#6a3d9a')):
            axes[3].plot(allv.index, allv[k], '-o', ms=4, color=cc, lw=2, label=lab)
    axes[0].set(yscale='log', ylabel=f'Objects with ≥{min_det} detections', title='Eligible objects')
    axes[1].set(ylabel='Median number of visits', title='12-hour visits so far')
    axes[2].set(ylabel='Fraction with real g and r', ylim=(0, 1.02), title='Both bands observed')
    axes[3].set(ylabel='Fraction of eligible objects', ylim=(0, 1.02), title='Feature defined (real points only)')
    for ax in axes:
        _day_axis(ax, days)
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    axes[0].yaxis.set_major_formatter(ScalarFormatter()); axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(ncol=2, frameon=False, fontsize=8); axes[3].legend(frameon=False)
    fig.suptitle('What the classifier has at each time horizon', fontsize=13, fontweight='bold'); fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, folder, 'horizon_report')
    return z
