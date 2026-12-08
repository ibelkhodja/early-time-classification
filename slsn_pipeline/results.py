from .config import *


def prf(y, pred):
    """Per-class purity (precision), completeness (recall), F1 and row/column totals."""
    cm = np.bincount(y * N_CLASSES + pred, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES).astype(float)
    tp, col, row = np.diag(cm), cm.sum(0), cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pur = np.where(col > 0, tp / col, np.nan)
        rec = np.where(row > 0, tp / row, np.nan)
        den = 2 * tp + (col - tp) + (row - tp)
        f1 = np.where(den > 0, 2 * tp / den, np.nan)
    return pur, rec, f1, row, col


def f1_bacc(y, pred):
    """Macro-F1 and balanced accuracy over classes present in y."""
    labels = np.unique(y)
    _, rec, f1, _, _ = prf(y, pred)
    return float(np.nanmean(np.nan_to_num(f1[labels]))), float(np.nanmean(np.nan_to_num(rec[labels])))


def slsn_pr_auc(y, P):
    """Area under the precision-recall curve (average precision) for SLSN."""
    truth = (y == SLSN_ID).astype(int)
    if truth.sum() == 0 or truth.sum() == len(truth):
        return np.nan
    return float(average_precision_score(truth, P[:, SLSN_ID]))


def slsn_completeness_at_purity(y, P, min_purity=0.70):
    """Maximum SLSN completeness (recall) achieved at purity (precision) >= min_purity."""
    truth = (y == SLSN_ID).astype(int)
    if truth.sum() == 0:
        return np.nan
    precision, recall, _ = precision_recall_curve(truth, P[:, SLSN_ID])
    valid = precision >= min_purity
    return float(recall[valid].max()) if np.any(valid) else 0.0


def tune_slsn_threshold(y_val, P_val):
    """Select probability threshold on P(SLSN) maximizing validation SLSN F1."""
    truth = (y_val == SLSN_ID)
    if truth.sum() == 0:
        return 0.5, np.nan
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 91):
        sel = P_val[:, SLSN_ID] >= th
        tp = (sel & truth).sum()
        fp = (sel & ~truth).sum()
        fn = (~sel & truth).sum()
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th, float(best_f1)


def slsn_metrics_at_threshold(y, P, threshold):
    """Evaluate SLSN purity, completeness, and F1 at a fixed validation-selected threshold."""
    truth = (y == SLSN_ID)
    sel = P[:, SLSN_ID] >= threshold
    tp = float((sel & truth).sum())
    fp = float((sel & ~truth).sum())
    fn = float((~sel & truth).sum())
    pur = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    comp = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else np.nan
    return float(pur), float(comp), float(f1)


def macro_auc(y, P):
    a = [roc_auc_score((y == c).astype(int), P[:, c]) for c in np.unique(y) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(a)) if a else np.nan


def _stratified_indices(y, rng):
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    return np.concatenate([rng.choice(g, len(g), replace=True) for g in groups if len(g) > 0])


def bootstrap_ci(y, P, n=300, seed=SEED, purity_targets=SLSN_PURITY_TARGETS):
    """Stratified 95% bootstrap CIs for macro-F1, balanced accuracy, per-class F1, SLSN PR-AUC, and completeness@purity."""
    rng = np.random.default_rng(seed)
    pred = P.argmax(1)
    f_vals, b_vals, pc_vals, pr_vals = [], [], [], []
    comp_vals = {pt: [] for pt in purity_targets}
    for _ in range(n):
        ix = _stratified_indices(y, rng)
        mf, ba = f1_bacc(y[ix], pred[ix])
        f_vals.append(mf)
        b_vals.append(ba)
        pc_vals.append(prf(y[ix], pred[ix])[2])
        pr_vals.append(slsn_pr_auc(y[ix], P[ix]))
        for pt in purity_targets:
            comp_vals[pt].append(slsn_completeness_at_purity(y[ix], P[ix], min_purity=pt))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pc_ci = np.nanpercentile(np.array(pc_vals), [2.5, 97.5], axis=0)
        pr_ci = np.nanpercentile(np.array(pr_vals), [2.5, 97.5])
        comp_ci = {pt: np.nanpercentile(np.array(comp_vals[pt]), [2.5, 97.5]) for pt in purity_targets}
    return (
        np.percentile(f_vals, [2.5, 97.5]),
        np.percentile(b_vals, [2.5, 97.5]),
        pc_ci,
        pr_ci,
        comp_ci,
    )


def paired_delta(y, P_a, P_b, n=300, seed=SEED, metric="macro_f1"):
    """Stratified paired bootstrap 95% CI and point delta for (metric(P_b) - metric(P_a))."""
    rng = np.random.default_rng(seed)

    def score_fn(yy, PP):
        if metric == "slsn_pr_auc":
            return slsn_pr_auc(yy, PP)
        return f1_bacc(yy, PP.argmax(1))[0]

    vals = []
    for _ in range(n):
        ix = _stratified_indices(y, rng)
        vals.append(score_fn(y[ix], P_b[ix]) - score_fn(y[ix], P_a[ix]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    point = score_fn(y, P_b) - score_fn(y, P_a)
    return float(lo), float(hi), float(point)