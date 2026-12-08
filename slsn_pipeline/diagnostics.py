from .config import *

def diagnostic_csv(df, folder, name):
    df.to_csv(ensure_output_parent(os.path.join(folder, name+'.csv')), index=False)


def split_diagnostics(y, roles, names, out):
    folder=os.path.join(out,'preprocessing')
    manifest=pd.DataFrame(dict(object_name=names,role=roles,cls=[BROAD_CLASSES[c] for c in y]))
    counts=pd.crosstab(manifest.cls,manifest.role).reindex(index=BROAD_CLASSES,columns=['train','validation','test'],fill_value=0)
    counts['total']=counts.sum(axis=1)
    diagnostic_csv(counts.reset_index(),folder,'split_class_counts')
    log('Class counts by split:'); print(counts.to_string(),flush=True)
    for scale in ['linear','log']:
        fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(N_CLASSES)
        for j,(role,color) in enumerate(zip(['train','validation','test'],['#0072B2','#E69F00','#009E73'])):
            v=counts[role].to_numpy(); bars=ax.bar(x+(j-1)*.25,v,.24,label=role.capitalize(),color=color)
            ax.bar_label(bars,labels=[f'{n:,}' if n else '0' for n in v],padding=3,fontsize=8)
        ax.set(xticks=x,xticklabels=CLASS_LABELS,ylabel='Number of transients',title='Fixed cohort: class distribution by split',yscale=scale); ax.legend(); ax.margins(y=.2); fig.tight_layout(); save(fig,folder,'split_class_counts_'+scale)
    fig,ax=plt.subplots(figsize=(9,4)); counts[['train','validation','test']].div(counts.total.replace(0,np.nan),axis=0).plot.bar(stacked=True,ax=ax,color=['#0072B2','#E69F00','#009E73']); ax.set(ylabel='Fraction of class',xlabel='',ylim=(0,1)); fig.tight_layout(); save(fig,folder,'split_class_fractions')
    return manifest


def coverage_diagnostics(cov, manifest, out):
    folder=os.path.join(out,'preprocessing'); c=cov.merge(manifest[['object_name','role']],on='object_name',validate='many_to_one'); c['n_points']=c.g+c.r
    c['coverage']=np.select([(c.g>0)&(c.r>0),c.g>0,c.r>0],['Both','g only','r only'],default='Neither')
    diagnostic_csv(c.groupby(['day','cls','role','coverage']).size().rename('objects').reset_index(),folder,'coverage_by_split')
    for role in ['train','validation','test']:
        d=c[c.role==role]; fig,axes=plt.subplots(1,2,figsize=(12,4))
        for cls in BROAD_CLASSES:
            z=d[d.cls==cls].groupby('day'); axes[0].plot(z.n_points.median(),'-o',label=SHORT[cls],color=CLASS_COLORS[cls]); axes[1].plot(z.both_bands.mean(),'-o',color=CLASS_COLORS[cls])
        axes[0].set(ylabel='Median real detection timestamps',xlabel='Days since first detection'); axes[1].set(ylabel='Fraction with both bands',xlabel='Days since first detection',ylim=(0,1)); axes[0].legend(ncol=2); fig.suptitle(role.capitalize()); fig.tight_layout(); save(fig,folder,'coverage_'+role)
    for h in sorted(c.day.unique()):
        d=c[c.day==h]; fig,ax=plt.subplots(figsize=(9,4)); bins=np.geomspace(1,max(2,d.n_points.max()+1),20)
        for cls in BROAD_CLASSES:
            ax.hist(d.loc[d.cls==cls,'n_points'],bins=bins,histtype='step',label=SHORT[cls],color=CLASS_COLORS[cls])
        ax.set(xscale='log',yscale='log',xlabel='Real detection timestamps per object',ylabel='Objects',title=f'Day {h}'); ax.legend(ncol=2); fig.tight_layout(); save(fig,folder,f'detection_hist_day{h}')


def fill_diagnostics(er,out):
    if er.empty: return
    folder=os.path.join(out,'epoch_diagnostics'); d=er.copy(); d['abs_error']=d.error.abs(); d['recovered']=d.error.notna(); d['gap_bin']=pd.cut(d.gap,[-1,1,3,7,np.inf]); d['sq_error']=d.error**2
    summary=d.groupby(['day','cls','band','phase','gap_bin','method'],observed=True).agg(attempts=('error','size'),recovered=('recovered','sum'),mae=('abs_error','mean'),bias=('error','mean'),mse=('sq_error','mean')).reset_index(); summary['rmse']=np.sqrt(summary.pop('mse')); summary['recovery_rate']=summary.recovered/summary.attempts; diagnostic_csv(summary,folder,'fill_validation_detailed')
    for key in ['cls','phase','gap_bin','day']:
        fig,axes=plt.subplots(1,2,figsize=(12,4)); z=d.groupby([key,'method'],observed=True)
        z.abs_error.mean().unstack().plot.bar(ax=axes[0]); z.recovered.mean().unstack().plot.bar(ax=axes[1]); axes[0].set_ylabel('MAE (mag; recovered only)'); axes[1].set(ylabel='Recovery fraction',ylim=(0,1)); fig.tight_layout(); save(fig,folder,'fill_quality_by_'+key)
    fig,ax=plt.subplots(figsize=(8,4)); finite=d.error.dropna(); lim=max(.1,float(finite.abs().quantile(.99))) if len(finite) else 1
    for method,z in d.groupby('method'): ax.hist(z.error.dropna(),bins=np.linspace(-lim,lim,50),histtype='step',label=method)
    ax.set(xlabel='Estimated minus observed magnitude (central 99% range)',ylabel='Recovered points',yscale='log'); ax.legend(); fig.tight_layout(); save(fig,folder,'fill_residuals')


def representation_diagnostics(reps,y,roles,h,method,host,out):
    folder=os.path.join(out,'preprocessing','features'); frame=pd.DataFrame([r[0] for r in reps]); miss=frame.assign(cls=[BROAD_CLASSES[c] for c in y],role=roles).groupby(['cls','role']).agg(lambda x: 1-np.isfinite(x).mean()); diagnostic_csv(miss.reset_index(),folder,f'day{h}_{method}_host{host}_missingness')
    fig,ax=plt.subplots(figsize=(12,6)); im=ax.imshow(miss.to_numpy(),aspect='auto',vmin=0,vmax=1,cmap='viridis'); ax.set_xticks(range(len(miss.columns)),miss.columns,rotation=90,fontsize=7); ax.set_yticks(range(len(miss)),[f'{SHORT[c]} / {r}' for c,r in miss.index],fontsize=7); fig.colorbar(im,ax=ax,label='Missing fraction'); fig.tight_layout(); save(fig,folder,f'day{h}_{method}_host{host}_missingness',dpi=150)
    fig,ax=plt.subplots(figsize=(8,5))
    for key in ('color_real_last','color_last'):
        a=frame[key].dropna(); ax.hist(a,bins=np.linspace(-2,3,51),histtype='step',label=key)
    ax.set(xlabel='g-r (mag)',ylabel='Objects'); ax.legend(); save(fig,folder,f'day{h}_{method}_host{host}_colour_distribution',dpi=150)
    seq=[r[1][:-1] for r in reps]; rows=[]
    for i,a in enumerate(seq):
        for b,band in enumerate('gr'):
            real=int(a[:,5*b+1].sum()); avail=int(a[:,5*b+2].sum()); rows.append(dict(cls=BROAD_CLASSES[y[i]],role=roles[i],band=band,real=real,filled=avail-real,missing=len(a)-avail))
    z=pd.DataFrame(rows).groupby(['cls','role','band']).sum().reset_index(); diagnostic_csv(z,folder,f'day{h}_{method}_host{host}_fill_counts')
    fig,ax=plt.subplots(figsize=(10,4)); z=z.groupby(['cls','band'])[['real','filled','missing']].sum(); z.div(z.sum(axis=1),axis=0).plot.bar(stacked=True,ax=ax,color=['#009E73','#E69F00','#999999']); ax.set(ylabel='Fraction of band slots',ylim=(0,1)); fig.tight_layout(); save(fig,folder,f'day{h}_{method}_host{host}_fill_fraction',dpi=150)


def detailed_test_diagnostics(y,p,m,h,method,host,out):
    from sklearn.metrics import confusion_matrix, brier_score_loss
    folder=os.path.join(out,'per_epoch',f'day{h}_{method}_host{host}',m); pred=p.argmax(1); cm=confusion_matrix(y,pred,labels=np.arange(N_CLASSES)); diagnostic_csv(pd.DataFrame(cm,columns=CLASS_LABELS).assign(true_class=CLASS_LABELS),folder,'confusion_counts')
    fig,axes=plt.subplots(1,2,figsize=(12,5)); rows=[]
    for j,c in enumerate(BROAD_CLASSES):
        truth=y==j
        if not truth.any() or truth.all(): continue
        fpr,tpr,_=roc_curve(truth,p[:,j]); precision,recall,_=precision_recall_curve(truth,p[:,j]); a=auc(fpr,tpr); ap=average_precision_score(truth,p[:,j]); axes[0].plot(fpr,tpr,color=CLASS_COLORS[c],label=f'{SHORT[c]} ({a:.2f})'); axes[1].plot(recall,precision,color=CLASS_COLORS[c],label=f'{SHORT[c]} ({ap:.2f})'); rows.append(dict(cls=c,auc=a,average_precision=ap,brier=brier_score_loss(truth,p[:,j])))
    axes[0].plot([0,1],[0,1],'--',color='gray'); axes[0].set(xlabel='False positive rate',ylabel='True positive rate'); axes[1].set(xlabel='Completeness',ylabel='Purity');
    for ax in axes: ax.legend(fontsize=8); ax.set(xlim=(0,1),ylim=(0,1))
    fig.suptitle(f'{m} | day {h} | {method} | host={host}'); fig.tight_layout(); save(fig,folder,'multiclass_roc_pr',dpi=150); diagnostic_csv(pd.DataFrame(rows),folder,'class_auc_ap_brier')
    truth=y==SLSN_ID; thresholds=np.linspace(0,1,101); rows=[]
    for t in thresholds:
        sel=p[:,SLSN_ID]>=t; tp=(sel&truth).sum(); fp=(sel&~truth).sum(); fn=(~sel&truth).sum(); rows.append(dict(threshold=t,purity=tp/(tp+fp) if tp+fp else np.nan,completeness=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),selected=int(sel.sum())))
    z=pd.DataFrame(rows); diagnostic_csv(z,folder,'SLSN_thresholds'); fig,ax=plt.subplots(figsize=(7,4)); z.plot(x='threshold',y=['purity','completeness','f1'],ax=ax); ax.set(ylabel='Score',ylim=(0,1)); fig.tight_layout(); save(fig,folder,'SLSN_thresholds',dpi=150)
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist(p[truth,SLSN_ID],bins=np.linspace(0,1,21),histtype='step',density=True,label='SLSN'); ax.hist(p[~truth,SLSN_ID],bins=np.linspace(0,1,21),histtype='step',density=True,label='Other'); ax.set(xlabel='SLSN score',ylabel='Density'); ax.legend(); fig.tight_layout(); save(fig,folder,'SLSN_score_distribution',dpi=150)

