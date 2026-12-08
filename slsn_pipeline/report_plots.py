"""Publication-style summary figures for the v1.4 pipeline (all saved as PNG + PDF)."""
from .config import *
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

MODEL_COLOR = {"MLP": "#0072B2", "GRU": "#D55E00", "RF": "#009E73"}
F1_MODEL_STYLE = {"MLP": ("#008184", "D"), "GRU": ("#FF6244", "o"), "RF": ("#97427D", "s")}
FILL_LS = {"linear": "-", "hold": ":", "smooth": "-."}
FILL_MARK = {"linear": "o", "hold": "^", "smooth": "D"}
PURPLE = "#6a3d9a"


def _save(fig, folder, name, dpi=300):
    """Save PNG (raster) and PDF (vector) so the figure can go straight into a paper or slides."""
    os.makedirs(folder, exist_ok=True)
    fig.savefig(ensure_output_parent(os.path.join(folder, name + ".png")), dpi=dpi, bbox_inches="tight")
    fig.savefig(ensure_output_parent(os.path.join(folder, name + ".pdf")), bbox_inches="tight")
    plt.close(fig)
    log(f"Saved plot: {os.path.join(folder, name)}.png/.pdf")


def _day_axis(ax, days):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(days))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    ax.set_xlabel("Days since first detection")


def _scores_by_day(df, metric):
    """Average seeds within each split before comparing scores across splits."""
    per_rep = df.groupby(["day", "repeat"])[metric].mean()
    return per_rep.groupby(level="day")


def _mean_band(df, metric):
    g = _scores_by_day(df, metric)
    return g.mean(), g.std(ddof=0).fillna(0.0)


METRIC_LABEL = {
    "macro_f1": "Macro F$_1$", "balanced_accuracy": "Balanced accuracy", "slsn_pr_auc": "SLSN PR-AUC",
    "slsn_comp_at_pur70": "SLSN completeness at 70% purity", "macro_auc": "Macro ROC-AUC",
    "f1": "SLSN F$_1$", "purity": "SLSN purity", "completeness": "SLSN completeness",
}


def plot_metric_grid(tab, pc, out, host, tag):
    """2x3 summary: how every headline metric changes with the time horizon, per model and fill method."""
    tab = tab[tab.host == host]
    sl = pc[(pc.cls == "SLSN") & (pc.host == host)]
    panels = [(tab, "macro_f1"), (tab, "balanced_accuracy"), (tab, "slsn_pr_auc"),
              (sl, "purity"), (sl, "completeness"), (tab, "slsn_comp_at_pur70")]
    days = sorted(tab.day.unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True)
    for ax, (src, metric) in zip(axes.ravel(), panels):
        for (model, method), d in src.groupby(["model", "method"]):
            mu, sd = _mean_band(d, metric)
            ax.plot(mu.index, mu.values, color=MODEL_COLOR.get(model, "k"), ls=FILL_LS.get(method, "-"),
                    marker=FILL_MARK.get(method, "o"), ms=4.5, lw=1.8)
            ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=MODEL_COLOR.get(model, "k"), alpha=0.12, lw=0)
        ax.set_ylabel(METRIC_LABEL[metric]); ax.set_ylim(0, 1.0); _day_axis(ax, days)
        ax.set_title(METRIC_LABEL[metric], fontsize=11)
    for ax in axes[0]:
        ax.set_xlabel("")
    models = sorted(tab.model.unique()); methods = [m for m in FILL_LS if m in set(tab.method)]
    handles = [Line2D([0], [0], color=MODEL_COLOR.get(m, "k"), lw=2.2, label=m) for m in models]
    handles += [Line2D([0], [0], color="0.3", ls=FILL_LS[f], marker=FILL_MARK[f], ms=5, label=f"fill: {f}") for f in methods]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Early SLSN classification vs time horizon  |  {tag}  |  host features {'on' if host else 'off'}\n"
                 "(mean over repeats, band = ±1 s.d.; test set)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    _save(fig, os.path.join(out, "figures"), f"performance_vs_day_host{host}")


def _plot_f1_lines(ax, scores, metric, days):
    for model, runs in scores.groupby("model", sort=False):
        summary = _scores_by_day(runs, metric).agg(["mean", "min", "max"]).reindex(days)
        color, marker = F1_MODEL_STYLE[model]
        ax.fill_between(days, summary["min"], summary["max"], color=color, alpha=0.18, linewidth=0, zorder=2)
        ax.plot(
            days, summary["mean"], color=color, linestyle="-", marker=marker,
            markeredgecolor="white", markeredgewidth=0.9, markersize=6.5,
            linewidth=1.7, label=model, zorder=3,
        )

    # Keep calendar-day distances proportional, including day zero when requested.
    ax.set_xticks(days)
    ax.set_ylim(0, 1.02)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="both", color="#d9d9d9", linewidth=0.6, linestyle="-")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#303030")


@plt.rc_context({"font.family": "DejaVu Sans"})
def plot_f1_curves(tab, pc, out):
    """Save standalone test macro-F1 and seven-class F1 figures for each run condition."""
    folder = os.path.join(out, "figures")
    band_label = "Seeds averaged within each split. Shading spans the split means."
    legend_style = dict(ncol=3, frameon=True, framealpha=1, facecolor="white", edgecolor="#cccccc")
    class_names = {
        "SLSN": "Superluminous supernova",
        "Type_Ia": "Type Ia supernova",
        "Type_II": "Type II supernova",
        "Type_Ibc": "Type Ibc supernova",
        "AGN": "Active galactic nucleus",
        "TDE": "Tidal disruption event",
        "CV_Variable": "Cataclysmic / variable",
    }

    for (method, host), scores in tab.groupby(["method", "host"]):
        days = sorted(scores.day.unique())
        condition = f"{method} fill, host features {'on' if host else 'off'}"
        suffix = f"{method}_host{host}"

        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        _plot_f1_lines(ax, scores, "macro_f1", days)
        ax.set(xlabel="Days since first detection", ylabel="Macro F1")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), **legend_style)
        fig.suptitle(f"Average test macro-F1 by day\n{condition}", fontweight="bold")
        fig.supxlabel(band_label, fontsize=9)
        _save(fig, folder, f"macro_f1_by_day_{suffix}")

        by_class = pc[(pc.method == method) & (pc.host == host)]
        fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, sharey=True, layout="constrained")
        handles, labels = [], []
        for ax, (cls, title) in zip(axes.flat, class_names.items()):
            subset = by_class[by_class.cls == cls]
            _plot_f1_lines(ax, subset, "f1", days)
            ax.tick_params(axis="x", labelbottom=True, labelsize=8)
            counts = subset["n_true"]
            if counts.notna().any():
                title += f"\n{counts.min():,.0f}–{counts.max():,.0f} true cases per test split"
            ax.set_title(title, loc="left", fontsize=10)
            if not handles:
                handles, labels = ax.get_legend_handles_labels()
        for ax in axes.flat[len(class_names):]:
            ax.set_axis_off()
        axes.flat[-2].legend(handles, labels, loc="center", **legend_style)
        fig.suptitle(f"Test F1 by transient class\n{condition}", fontweight="bold")
        fig.supylabel("Class F1")
        fig.supxlabel(f"Days since first detection\n{band_label}", fontsize=10)
        _save(fig, folder, f"f1_by_transient_class_{suffix}")


def plot_training_curves(hist, out):
    """Train vs validation loss for EVERY epoch of every final fit (thin = one run, thick = mean over runs).
    The dotted line is the median epoch whose weights were kept (best validation score)."""
    for (model, method, host), d in hist.groupby(["model", "method", "host"]):
        days = sorted(d.day.unique())
        ncol = min(3, len(days)); nrow = int(np.ceil(len(days) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.9 * ncol, 3.7 * nrow), squeeze=False)
        for ax, day in zip(axes.ravel(), days):
            dd = d[d.day == day]
            for _, run in dd.groupby(["repeat", "seed"]):
                ax.plot(run.epoch, run.train_loss, color="#0072B2", alpha=0.18, lw=1)
                ax.plot(run.epoch, run.val_loss, color="#D55E00", alpha=0.18, lw=1)
            mean = dd.groupby("epoch")[["train_loss", "val_loss"]].mean()
            ax.plot(mean.index, mean.train_loss, color="#0072B2", lw=2.2, label="train")
            ax.plot(mean.index, mean.val_loss, color="#D55E00", lw=2.2, label="validation")
            best = dd.groupby(["repeat", "seed"]).best_epoch.first().median()
            ax.axvline(best, color="0.35", ls=":", lw=1.4, label=f"kept epoch (median {best:.0f})")
            ax.set_title(f"Day {int(day)}  ({dd.groupby(['repeat', 'seed']).ngroups} runs)", fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch"); ax.set_ylabel("Weighted cross-entropy")
        for ax in axes.ravel()[len(days):]:
            ax.axis("off")
        h_, l_ = axes[0, 0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"{model} training curves  |  fill: {method}  |  host features {'on' if host else 'off'}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        _save(fig, os.path.join(out, "figures"), f"training_curves_{model}_{method}_host{host}")


def save_confusion(y, pred, title, folder, name, normalize=True):
    """Purple row-normalised confusion matrix: cell text = fraction (and count)."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=np.arange(N_CLASSES)).astype(float)
    n = cm.sum(1)
    cmn = cm / np.maximum(n[:, None], 1)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    im = ax.imshow(cmn if normalize else cm, cmap=CONFUSION_CMAP, vmin=0, vmax=1 if normalize else None)
    ax.grid(False)
    for a in range(N_CLASSES):
        for b in range(N_CLASSES):
            v = cmn[a, b]
            ax.text(b, a, f"{v:.2f}\n({int(cm[a, b])})", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else "#222222")
    ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(CLASS_LABELS)
    ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels([f"{c} (n={int(v)})" for c, v in zip(CLASS_LABELS, n)])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title, fontsize=11, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Fraction of true class")
    fig.tight_layout()
    _save(fig, folder, name, dpi=200)


def save_slsn_curves(y, p_by_model, title, folder, name):
    """SLSN precision-recall and ROC, all models on the same axes."""
    from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
    truth = (y == SLSN_ID).astype(int)
    if truth.sum() == 0 or truth.sum() == len(truth):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for m, p in p_by_model.items():
        c = MODEL_COLOR.get(m, "k")
        pr, rc, _ = precision_recall_curve(truth, p[:, SLSN_ID])
        axes[0].plot(rc, pr, color=c, lw=2, label=f"{m} (AP = {average_precision_score(truth, p[:, SLSN_ID]):.2f})")
        fpr, tpr, _ = roc_curve(truth, p[:, SLSN_ID])
        axes[1].plot(fpr, tpr, color=c, lw=2, label=f"{m} (AUC = {roc_auc_score(truth, p[:, SLSN_ID]):.2f})")
    axes[0].axhline(truth.mean(), color="0.5", ls=":", lw=1, label=f"chance ({truth.mean():.3f})")
    axes[1].plot([0, 1], [0, 1], color="0.5", ls=":", lw=1)
    axes[0].set(xlabel="SLSN completeness (recall)", ylabel="SLSN purity (precision)", xlim=(0, 1), ylim=(0, 1.02), title="Precision-recall")
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1.02), title="ROC")
    for ax in axes:
        ax.legend(loc="best", frameon=False)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, folder, name, dpi=200)
