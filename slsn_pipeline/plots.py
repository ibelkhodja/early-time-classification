from .config import *

def fig_hp(tables, k, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, kind in zip(axes, MODELS):
        df = tables[kind].sort_values("val_f1", ascending=False).reset_index(drop=True)
        ax.errorbar(range(len(df)), df.val_f1, yerr=df.val_f1_sd, fmt="o", color=COLORS[kind], capsize=2, ms=5)
        d = df[df.is_default]
        ax.plot(d.index, d.val_f1, "s", mfc="none", mec="k", ms=10, label="Default config")
        ax.plot(0, df.val_f1[0], "*", color="gold", mec="k", ms=14, label="Selected")
        ax.set_xlabel("Configuration (ranked)"); ax.set_title(f"{kind} hyper-parameter search")
    axes[0].set_ylabel("Validation macro F1"); axes[0].legend(loc="lower left")
    fig.suptitle(f"Random search at $k={k}$ (mean $\\pm$ SD over seeds)", fontsize=12, y=1.03)
    fig.tight_layout(); save(fig, out, "fig0_hyperparameter_search")


def fig_performance(table, ks, out):
    x = np.arange(len(ks))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for ax, (key, lo, hi, name) in zip(axes, [("macro_f1", "f1_lo", "f1_hi", "Macro F1"),
                                              ("balanced_accuracy", "bacc_lo", "bacc_hi", "Balanced accuracy")]):
        for m in MODELS:
            d = table[table.model == m].set_index("epoch").reindex(ks)
            ax.plot(x, d[key], "-o", ms=4, lw=1.8, color=COLORS[m], label=LABEL[m])
            ax.fill_between(x, d[lo], d[hi], color=COLORS[m], alpha=0.13, lw=0)
        ax.axhline(1 / N_CLASSES, color="gray", ls="--", lw=1, label="Chance (1/7)")
        ax.set_xticks(x); ax.set_xticklabels(ks); ax.set_ylim(0, 1)
        ax.set_xlabel("Number of epochs $k$"); ax.set_ylabel(name); ax.set_title(name)
    axes[0].legend(loc="upper left")
    fig.suptitle("Test-set performance (bands = bootstrap 95% CI)", fontsize=12, y=1.06)
    fig.tight_layout(); save(fig, out, "fig1_performance_vs_epoch")


def fig_per_type_vs_epoch(pc, out):
    """F1, purity and completeness of every type vs epoch, one figure per model (shaded = 95% bootstrap CI of F1)."""
    for m in MODELS:
        d = pc[pc.model == m]
        if d.empty:
            continue
        epochs = sorted(d["epoch"].unique())
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
        for ax, (col, ttl) in zip(axes, [("f1", "F1"), ("purity", "Purity (precision)"), ("completeness", "Completeness (recall)")]):
            for c in BROAD_CLASSES:
                s = d[d.cls == c].sort_values("epoch")
                if s.empty:
                    continue
                color, slsn = CLASS_COLORS[c], c == "SLSN"
                ax.plot(s["epoch"], s[col], marker="o", ms=5 if slsn else 3.5, lw=3 if slsn else 1.5, color=color,
                        label=SHORT[c], zorder=5 if slsn else 3)
                if col == "f1" and slsn:
                    ax.fill_between(s["epoch"], s["f1_lo"], s["f1_hi"], color=color, alpha=0.18, lw=0)
            ax.set_xticks(epochs); ax.set_xlabel(EPOCH_XLABEL); ax.set_ylim(-0.02, 1.05); ax.set_title(ttl)
        axes[0].set_ylabel("Fraction")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False)
        fig.suptitle(f"{LABEL[m]}: per-type scores vs epoch (test set; SLSN band = bootstrap 95% CI)",
                     fontsize=12, y=1.04)
        fig.tight_layout(rect=[0, 0.07, 1, 1]); save(fig, out, f"per_type_vs_epoch_{m}")


def fig_f1_mlp_vs_gru(pc, out):
    """One panel per true type: F1 vs epoch for MLP and RNN (GRU) with bootstrap CI."""
    epochs = sorted(pc["epoch"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True, sharey=True)
    for c, name in enumerate(BROAD_CLASSES):
        ax = axes.flat[c]
        for m in MODELS:
            s = pc[(pc.model == m) & (pc.cls == name)].sort_values("epoch")
            if s.empty:
                continue
            ax.plot(s["epoch"], s["f1"], "-o", ms=4, lw=2, color=COLORS[m], label=LABEL[m])
            ax.fill_between(s["epoch"], s["f1_lo"], s["f1_hi"], color=COLORS[m], alpha=0.15, lw=0)
        n = pc[(pc.cls == name)]["n_true"]
        ax.set_title(f"{name}  (test n = {int(n.median()) if len(n) else 0})", color=CLASS_COLORS[name])
        ax.set_xticks(epochs); ax.set_ylim(-0.02, 1.02)
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[7].axis("off"); axes.flat[7].legend(h, l, loc="center", fontsize=12)
    for ax in axes[1]:
        ax.set_xlabel(EPOCH_XLABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel("F1")
    fig.suptitle("F1 per transient type vs epoch: MLP vs RNN (GRU) (test set, shaded = bootstrap 95% CI)", fontsize=13, y=1.0)
    fig.tight_layout(); save(fig, out, "f1_per_type_MLP_vs_GRU")


def fig_prob_vs_epoch(P_by_epoch, y, model, out):
    """
    A: for every TRUE type, P(true type) of individual objects (grey), mean (+16-84% band) and median vs epoch.
    B: for every TRUE type, mean probability assigned to EACH type vs epoch.
    P_by_epoch[k] has one row per test object; NaN = the object is not in this population at epoch k.
    """
    epochs = sorted(P_by_epoch)
    rng = np.random.default_rng(SEED)
    rows = []

    def nanstat(fn, A, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(A, **kw)

    figA, axA = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey=True)
    figB, axB = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey=True)
    for c, name in enumerate(BROAD_CLASSES):
        color = CLASS_COLORS[name]
        idx = np.where(y == c)[0]
        a1, a2 = axA.flat[c], axB.flat[c]
        A = np.stack([P_by_epoch[e][idx, c] for e in epochs], axis=1) if len(idx) else np.zeros((0, len(epochs)))
        valid = np.where(np.isfinite(A).any(axis=1))[0]
        if len(valid) == 0:
            for ax in (a1, a2):
                ax.text(0.5, 0.5, "no objects", ha="center", transform=ax.transAxes); ax.set_title(name)
            continue
        A = A[valid]
        for s_ in rng.choice(len(valid), size=min(40, len(valid)), replace=False):
            a1.plot(epochs, A[s_], color="gray", alpha=0.25, lw=0.8)
        lo, hi = nanstat(np.nanpercentile, A, q=[16, 84], axis=0)
        mean_c, med_c = nanstat(np.nanmean, A, axis=0), nanstat(np.nanmedian, A, axis=0)
        a1.fill_between(epochs, lo, hi, color=color, alpha=0.22, lw=0)
        a1.plot(epochs, mean_c, color=color, lw=3, marker="o", label="mean")
        a1.plot(epochs, med_c, color="k", ls="--", lw=1.3, label="median")
        a1.set_title(f"true {name} (n={len(valid)})", color=color)
        for e, mu, md in zip(epochs, mean_c, med_c):
            rows.append(dict(model=model, cls=name, epoch=e, n=len(valid), mean_P_true=mu, median_P_true=md))
        for c2, n2 in enumerate(BROAD_CLASSES):
            mp = [nanstat(np.nanmean, P_by_epoch[e][idx, c2]) if np.isfinite(P_by_epoch[e][idx, c2]).any() else np.nan
                  for e in epochs]
            a2.plot(epochs, mp, marker="o", ms=5 if c2 == c else 3, lw=3 if c2 == c else 1.2,
                    color=CLASS_COLORS[n2], label=n2, zorder=5 if c2 == c else 3)
        a2.set_title(f"true {name} (n={len(valid)})", color=color)

    ax = axA.flat[7]
    for name in BROAD_CLASSES:
        sub = [r for r in rows if r["cls"] == name]
        if sub:
            ax.plot([r["epoch"] for r in sub], [r["mean_P_true"] for r in sub], marker="o", ms=4,
                    lw=3 if name == "SLSN" else 1.6, color=CLASS_COLORS[name], label=name)
    ax.set_title("mean P(true type), all classes"); ax.legend(fontsize=8, ncol=2)
    axB.flat[7].axis("off")
    h, l = axB.flat[0].get_legend_handles_labels()
    axB.flat[7].legend(h, l, loc="center", fontsize=11, title="probability assigned to")
    axA.flat[0].legend(fontsize=8, loc="lower right")
    for axs in (axA, axB):
        for ax in axs.flat:
            ax.set_ylim(-0.02, 1.02); ax.set_xticks(epochs)
        for ax in axs[1]:
            ax.set_xlabel("Epoch (N-th g\u2013r visit)")
        for ax in axs[:, 0]:
            ax.set_ylabel("Probability")
    figA.suptitle(f"{LABEL[model]}: probability of the TRUE type vs epoch (test set; grey = objects, band = 16-84%)",
                  fontsize=13, y=1.0)
    figB.suptitle(f"{LABEL[model]}: mean probability assigned to each type vs epoch (thick = true type)",
                  fontsize=13, y=1.0)
    figA.tight_layout(); figB.tight_layout()
    save(figA, out, f"prob_true_type_vs_epoch_{model}"); save(figB, out, f"prob_each_type_vs_epoch_{model}")
    return pd.DataFrame(rows)


def fig_confidence_vs_epoch(res, ks, out):
    """Top-class confidence (max probability) of correct vs wrong predictions at every epoch."""
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6.5 * len(MODELS), 4.6), sharey=True)
    rows = []
    for ax, m in zip(np.atleast_1d(axes), MODELS):
        for k in ks:
            if k not in res[m]:
                continue
            y, P = res[m][k]["y"], res[m][k]["P"]
            conf, ok = P.max(1), P.argmax(1) == y
            for pos, sel, col in ((k - 0.18, ok, "#2ca02c"), (k + 0.18, ~ok, "#d62728")):
                if sel.sum() > 0:
                    bp = ax.boxplot(conf[sel], positions=[pos], widths=0.3, patch_artist=True, showfliers=False,
                                    medianprops=dict(color="k"))
                    bp["boxes"][0].set(facecolor=col, alpha=0.6)
            rows.append(dict(model=m, epoch=k, n=len(y), accuracy=float(ok.mean()), mean_confidence=float(conf.mean()),
                             median_conf_correct=float(np.median(conf[ok])) if ok.any() else np.nan,
                             median_conf_wrong=float(np.median(conf[~ok])) if (~ok).any() else np.nan))
        ax.set_xticks(ks); ax.set_xticklabels(ks); ax.set_xlim(min(ks) - 0.8, max(ks) + 0.8)
        ax.set_xlabel(EPOCH_XLABEL); ax.set_title(LABEL[m], color=COLORS[m]); ax.set_ylim(0, 1.02)
    np.atleast_1d(axes)[0].set_ylabel("Confidence = max class probability")
    np.atleast_1d(axes)[-1].legend(handles=[Line2D([0], [0], marker="s", ls="", color="#2ca02c", alpha=0.6, label="correct"),
                                            Line2D([0], [0], marker="s", ls="", color="#d62728", alpha=0.6, label="wrong")],
                                   loc="lower right")
    fig.suptitle("Classifier confidence of correct vs wrong predictions, every epoch (test set)", fontsize=12, y=1.04)
    fig.tight_layout(); save(fig, out, "confidence_correct_vs_wrong_vs_epoch")
    return pd.DataFrame(rows)


def _panels(n=2, w=6.2, h=5.4, sharey=False):
    return plt.subplots(1, n, figsize=(w * n, h), sharey=sharey)


def fig_confusion(res, k, out):
    fig, axes = _panels(len(MODELS), 6.4, 5.6)
    for ax, m in zip(axes, MODELS):
        y, P = res[m][k]["y"], res[m][k]["P"]
        cm = np.bincount(y * N_CLASSES + P.argmax(1), minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES).astype(float)
        n = cm.sum(1)
        cmn = cm / np.maximum(n[:, None], 1)
        im = ax.imshow(cmn, cmap=CONFUSION_CMAP, vmin=0, vmax=1); ax.grid(False)
        for a in range(N_CLASSES):
            for b in range(N_CLASSES):
                ax.text(b, a, f"{cmn[a, b]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[a, b] > 0.55 else "black")
        ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(CLASS_LABELS, rotation=45, ha="right")
        ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels([f"{c} (n={int(v)})" for c, v in zip(CLASS_LABELS, n)])
        ax.set_xlabel("Predicted"); ax.set_title(PANEL_TITLE[m], color=COLORS[m])
    axes[0].set_ylabel("True class")
    fig.suptitle(f"Row-normalised confusion matrices, test set, epoch {k}:  MLP (left) vs RNN (right)", fontsize=12, y=1.04)
    fig.tight_layout(); save(fig, out, "confusion_matrices", dpi=200)


def fig_roc(res, k, out):
    grid = np.linspace(0, 1, 200)
    fig, axes = _panels(len(MODELS), 6.4, 5.4, sharey=True)
    for ax, m in zip(axes, MODELS):
        y, P = res[m][k]["y"], res[m][k]["P"]
        tprs = []
        for c in range(N_CLASSES):
            if 0 < (y == c).sum() < len(y):
                fpr, tpr, _ = roc_curve((y == c).astype(int), P[:, c])
                ax.plot(fpr, tpr, color=CLASS_COLORS[BROAD_CLASSES[c]], lw=2.4 if c == SLSN_ID else 1.4,
                        label=f"{CLASS_LABELS[c]} ({auc(fpr, tpr):.2f})")
                tprs.append(np.interp(grid, fpr, tpr))
        if tprs:
            mt = np.mean(tprs, 0); ax.plot(grid, mt, "k-", lw=2.4, label=f"Macro ({auc(grid, mt):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
        ax.set_title(PANEL_TITLE[m], color=COLORS[m]); ax.set_xlabel("False-positive rate")
        ax.legend(loc="lower right", fontsize=8, title="Class (AUC)", title_fontsize=8)
    axes[0].set_ylabel("True-positive rate")
    fig.suptitle(f"One-vs-rest ROC curves, test set, epoch {k}:  MLP (left) vs RNN (right)", fontsize=12, y=1.04)
    fig.tight_layout(); save(fig, out, "roc_curves", dpi=200)


def fig_pr(res, k, out):
    fig, axes = _panels(len(MODELS), 6.4, 5.4, sharey=True)
    for ax, m in zip(axes, MODELS):
        y, P = res[m][k]["y"], res[m][k]["P"]
        for c in range(N_CLASSES):
            if (y == c).sum() > 0:
                pr, rc, _ = precision_recall_curve((y == c).astype(int), P[:, c])
                ap = average_precision_score((y == c).astype(int), P[:, c])
                ax.plot(rc, pr, color=CLASS_COLORS[BROAD_CLASSES[c]], lw=2.4 if c == SLSN_ID else 1.4,
                        label=f"{CLASS_LABELS[c]} (AP {ap:.2f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
        ax.set_title(PANEL_TITLE[m], color=COLORS[m]); ax.set_xlabel("Recall (completeness)")
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("Precision (purity)")
    fig.suptitle(f"Precision-recall curves, test set, epoch {k}:  MLP (left) vs RNN (right)", fontsize=12, y=1.04)
    fig.tight_layout(); save(fig, out, "precision_recall_curves", dpi=200)


def fig_threshold(res, k, out):
    """Purity (top) and completeness (bottom) of each class as a function of the confidence threshold on P(class)."""
    th = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(2, len(MODELS), figsize=(6.4 * len(MODELS), 7.6), sharex=True, sharey=True)
    for j, m in enumerate(MODELS):
        y, P = res[m][k]["y"], res[m][k]["P"]
        for c in range(N_CLASSES):
            yt = y == c
            if yt.sum() == 0:
                continue
            sel = P[:, c][None, :] >= th[:, None]
            npred, tp = sel.sum(1), (sel & yt[None, :]).sum(1)
            pur = np.where(npred > 0, tp / np.maximum(npred, 1), np.nan)
            comp = tp / yt.sum()
            kw = dict(color=CLASS_COLORS[BROAD_CLASSES[c]], lw=2.6 if c == SLSN_ID else 1.4, label=CLASS_LABELS[c])
            axes[0, j].plot(th, pur, **kw); axes[1, j].plot(th, comp, **kw)
        axes[0, j].set_title(PANEL_TITLE[m], color=COLORS[m]); axes[1, j].set_xlabel("Confidence threshold on P(class)")
    axes[0, 0].set_ylabel("Purity (precision)"); axes[1, 0].set_ylabel("Completeness (recall)")
    axes[0, 0].legend(ncol=2, loc="lower left"); axes[0, 0].set_ylim(-0.02, 1.05)
    fig.suptitle(f"Purity & completeness vs confidence threshold, test set, epoch {k}:  MLP (top-left) vs RNN (right)", fontsize=12, y=1.0)
    fig.tight_layout(); save(fig, out, "purity_completeness_vs_confidence", dpi=200)


def fig_f1_bars(res, k, out):
    """F1 of every transient type at this epoch, MLP vs RNN (GRU), with bootstrap 95% CI."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x, w = np.arange(N_CLASSES), 0.38
    for off, m in ((-w / 2, "MLP"), (w / 2, "GRU")):
        r = res[m][k]
        f1 = np.nan_to_num(r["f1"])
        lo, hi = np.nan_to_num(r["f1_lo"]), np.nan_to_num(r["f1_hi"])
        ax.bar(x + off, f1, w, color=COLORS[m], edgecolor="black", lw=0.6, label=LABEL[m])
        ax.errorbar(x + off, f1, yerr=[np.clip(f1 - lo, 0, None), np.clip(hi - f1, 0, None)], fmt="none",
                    ecolor="black", capsize=3, lw=1)
        for xi, v, ok in zip(x + off, r["f1"], np.isfinite(r["f1"])):
            ax.text(xi, (v if ok else 0) + 0.02, f"{v:.2f}" if ok else "n/a", ha="center", va="bottom", fontsize=8)
    n = res[MODELS[0]][k]["n_true"]
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(n={int(v)})" for c, v in zip(CLASS_LABELS, n)])
    ax.set_ylim(0, 1.2); ax.set_ylabel("F1"); ax.legend(ncol=2, loc="upper right")
    ax.set_title(f"F1 per transient type, test set, epoch {k}:  MLP vs RNN (error bars = bootstrap 95% CI)")
    fig.tight_layout(); save(fig, out, "f1_per_type", dpi=200)


def report_population_sizes(flags, y, epochs, out_dir):
    rows = []
    for k in epochs:
        exists, interp = flags[k]
        for c, name in [(-1, "ALL")] + list(enumerate(BROAD_CLASSES)):
            m = np.ones(len(y), bool) if c < 0 else (y == c)
            rows.append(dict(epoch=k, cls=name, n_exist=int((exists & m).sum()), n_interpolated=int((interp & m).sum())))
    tab = pd.DataFrame(rows)
    tab.to_csv(ensure_output_parent(os.path.join(out_dir, "population_sizes.csv")), index=False)
    print(f"\n POPULATION SIZES  (objects with >= k epochs, and how many of them needed a fill)")
    print(f"  {'epoch':>5s} | {'ALL exist':>9s} {'used':>6s} | {'SLSN exist':>10s} {'used':>5s}")
    for k in epochs:
        a = tab[(tab.epoch == k) & (tab.cls == "ALL")].iloc[0]; s = tab[(tab.epoch == k) & (tab.cls == "SLSN")].iloc[0]
        print(f"  {k:>5d} | {a.n_exist:>9d} {a.n_interpolated:>6d} | {s.n_exist:>10d} {s.n_interpolated:>5d}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, name in zip(axes, ["ALL", "SLSN"]):
        d = tab[tab.cls == name]
        ax.plot(d.epoch, d.n_exist, "-o", color="k", label="exist (>= k epochs)")
        ax.plot(d.epoch, d.n_interpolated, "--s", color="#d95f02", label="used (needs fill)")
        ax.set_xticks(epochs); ax.set_xlabel(EPOCH_XLABEL); ax.set_ylabel("Objects"); ax.set_title(name)
        if name == "ALL":
            ax.set_yscale("log")
    axes[0].legend()
    fig.tight_layout(); save(fig, out_dir, "population_sizes")
    return tab


def save_delta_t_histograms(raw_list, ep_list, y, out_dir, min_dt):
    gaps = []
    for r in raw_list:
        t = np.sort(r[r[:, 4] == 0][:, 0].astype(np.float64))
        if len(t) > 1:
            gaps.append(np.diff(t))
    gaps = np.concatenate(gaps) if gaps else np.zeros(0)
    n_zero = int((gaps <= 0).sum())
    gaps = gaps[gaps > 0]
    same, new = gaps[gaps < min_dt], gaps[gaps >= min_dt]
    ep_dt = [e["epoch_gap"] for e in ep_list]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    bins = np.logspace(-3, 3.3, 90)
    ax.hist(same, bins=bins, color="#d62728", alpha=0.75, edgecolor="#7f1d1d",
            label=f"< {min_dt * 24:.0f} h: same visit (N={len(same)})")
    ax.hist(new, bins=bins, color="#1b6ca8", alpha=0.75, edgecolor="#0b3c63",
            label=f">= {min_dt * 24:.0f} h: new epoch (N={len(new)})")
    ax.axvline(min_dt, color="k", ls="--", lw=1.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\Delta t$ between consecutive detections [days]"); ax.set_ylabel("Number of intervals")
    ax.set_title("$\\Delta t$ to the latest point: same visit vs new epoch"); ax.legend(loc="upper right")
    ax.text(0.02, 0.03, f"{100 * len(same) / max(len(gaps), 1):.0f}% of consecutive points < 12 h apart (+{n_zero} identical)",
            transform=ax.transAxes, fontsize=9, va="bottom")
    ax = axes[1]
    bins2 = np.logspace(np.log10(max(min_dt, 1e-3)) - 0.02, 3.3, 55)
    rows = []
    for c, name in enumerate(BROAD_CLASSES):
        d = [ep_dt[i] for i in np.where(y == c)[0] if len(ep_dt[i])]
        if not d:
            continue
        d = np.concatenate(d)
        rows.append(dict(cls=name, n_intervals=len(d), median_dt=np.median(d), p16=np.percentile(d, 16),
                         p84=np.percentile(d, 84), min_dt=d.min()))
        ax.hist(d, bins=bins2, density=True, histtype="step", lw=2.6 if name in ("SLSN", "TDE") else 1.5,
                color=CLASS_COLORS[name], label=f"{name} (median {np.median(d):.1f} d)")
    ax.axvline(min_dt, color="k", ls="--", lw=1.6); ax.set_xscale("log")
    ax.set_xlabel(r"Epoch gap (end of epoch $k$ $\to$ start of $k+1$) [days]"); ax.set_ylabel("Normalised density")
    ax.set_title("Gap between epochs, by class"); ax.legend(fontsize=9)
    fig.tight_layout(); save(fig, out_dir, "delta_t_histogram")
    pd.DataFrame(rows).to_csv(ensure_output_parent(os.path.join(out_dir, "epoch_delta_t_by_class.csv")), index=False)


def save_epoch_timing_plot(ep_list, y, max_epoch, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5.6))
    rows = []
    for c, name in enumerate(BROAD_CLASSES):
        idx = np.where(y == c)[0]
        xs, med, lo, hi = [], [], [], []
        for N in range(1, max_epoch + 1):
            ts = np.array([ep_list[i]["epoch_t"][N - 1] for i in idx if len(ep_list[i]["epoch_t"]) >= N])
            if len(ts) == 0:
                break
            xs.append(N); med.append(np.median(ts)); lo.append(np.percentile(ts, 16)); hi.append(np.percentile(ts, 84))
            rows.append(dict(cls=name, epoch=N, n_objects=len(ts), frac_reaching=len(ts) / max(len(idx), 1),
                             median_days=med[-1], p16_days=lo[-1], p84_days=hi[-1]))
        if xs:
            ax.plot(xs, med, marker="o", ms=5, lw=3 if name == "SLSN" else 1.7, color=CLASS_COLORS[name], label=name)
            ax.fill_between(xs, lo, hi, color=CLASS_COLORS[name], alpha=0.10, lw=0)
    ax.axhspan(21, 28, color="gray", alpha=0.18, label="3-4 weeks")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_yticks([0, 1, 3, 7, 14, 21, 28, 60, 100, 300]); ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks(range(1, max_epoch + 1))
    ax.set_xlabel("Epoch number N  (N-th g\u2013r visit)"); ax.set_ylabel("Days since first detection (median, 16-84%)")
    ax.set_title("How many days do N epochs take?"); ax.legend(ncol=2, fontsize=9)
    fig.tight_layout(); save(fig, out_dir, "epoch_vs_days")
    pd.DataFrame(rows).to_csv(ensure_output_parent(os.path.join(out_dir, "epoch_vs_days.csv")), index=False)

