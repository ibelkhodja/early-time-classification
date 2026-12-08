from .config import *
from .features import _band_fit_info
from .interpolation import epoch_series

def _draw_lc(ax, ep, n_ep, ylim, x_max=None, small=False):
    """
    Light curve of ONE object using only its first n_ep epochs (exactly what the classifier sees at k = n_ep).
      filled circle + error bar : real detection
      hollow diamond            : INTERPOLATED (own band, real point before and after)
      hollow triangle           : filled from the OTHER band's slope (anchored on a real point of this band)
      dotted line               : the epoch table (what goes into the features / GRU)
      star                      : peak of the epoch table      solid / dashed line: rise / decline fit
      grey band                 : epoch with several points < 12 h apart       ticks: epoch times
    """
    det, epoch_t = ep["det"], ep["epoch_t"]
    t_cut = epoch_t[n_ep] if len(epoch_t) > n_ep else np.inf
    sub = det[det[:, 4] < n_ep]
    lim = ep["lim"][ep["lim"][:, 0] < t_cut] if len(ep["lim"]) else ep["lim"]
    ms, lw = (4.5, 1.6) if small else (6, 2.0)
    ts, gs, rs, kg, kr = epoch_series(ep, n_ep)
    series = {0.0: (gs, kg), 1.0: (rs, kr)}
    for code, bn in ((0.0, "g"), (1.0, "r")):
        col = BAND_COLORS[code]
        d = sub[sub[:, 3] == code]
        if len(d):
            ax.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt="o", ms=ms, color=col, mec="black", mew=0.6,
                        ecolor=col, elinewidth=1.3, capsize=2.5, zorder=4)
        ll = lim[lim[:, 3] == code] if len(lim) else lim
        if len(ll):
            ax.plot(ll[:, 0], ll[:, 1], "v", color=col, mfc="none", ms=ms - 0.5, alpha=0.7, zorder=2)
        mb, kb = series[code]
        ok = np.isfinite(mb)
        if ok.sum() >= 2:
            ax.plot(ts[ok], mb[ok], ":", color=col, lw=1.1, alpha=0.8, zorder=3)
        for kind, marker in ((KIND_INTERP, "D"), (KIND_SLOPE, "^")):
            selk = ok & (kb == kind)
            if selk.any():
                ax.plot(ts[selk], mb[selk], marker, mfc="none", mec=col, mew=1.6, ms=ms + 1.5, ls="none", zorder=5)
        if ok.any():
            t, m = ts[ok], mb[ok]
            info = _band_fit_info(t, m)
            ax.plot(info["t_pk"], info["m_pk"], marker="*", ms=ms + 7, color=col, mec="black", mew=0.9, ls="none", zorder=6)
            if "rise" in info:
                s_, b0, t0 = info["rise"]; xs = np.array([t[0], info["t_pk"]])
                ax.plot(xs, s_ * (xs - t0) + b0, "-", color=col, lw=lw, zorder=5, label=f"{bn} rise {s_:+.3f} mag/d")
            if "decline" in info:
                s_, b0, t0 = info["decline"]; xs = np.array([info["t_pk"], t[t >= info["t_pk"]].max()])
                ax.plot(xs, s_ * (xs - t0) + b0, "--", color=col, lw=lw, zorder=5, label=f"{bn} decline {s_:+.3f} mag/d")
    tr = ax.get_xaxis_transform()
    et = epoch_t[:n_ep]
    for s0, e0 in zip(et, ep["epoch_end"][:n_ep]):
        if e0 > s0:
            ax.axvspan(s0, e0, color="gray", alpha=0.18, lw=0, zorder=0)
    ax.vlines(et, 0, 0.05, transform=tr, color="k", lw=1.2, zorder=7)
    if n_ep <= 12:
        ax.vlines(et, 0, 1, transform=tr, color="gray", lw=0.5, ls=":", zorder=1)
        for k, tt in enumerate(et):
            ax.text(tt, 1.005, str(k + 1), transform=tr, ha="center", va="bottom", fontsize=7, color="dimgray")
    allx = [a[:, 0] for a in (sub, lim) if len(a)]
    xmin = min(0.0, max(-15.0, min(a.min() for a in allx))) if allx else 0.0
    xmax = max(a.max() for a in allx) if allx else 1.0
    if x_max is not None:
        xmax = min(xmax, x_max)
    pad = max(1.5, 0.06 * (xmax - xmin))
    ax.set_xlim(xmin - pad * 0.5, xmax + pad); ax.set_ylim(*ylim)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=6.5 if small else 8, loc="best", framealpha=0.8)


def plot_object_epochs(ep, name, cls, out_path, panel_epochs, dpi=110):
    det = ep["det"]
    n_tot = len(ep["epoch_t"])
    lo, hi = (det[:, 1] - det[:, 2]).min(), (det[:, 1] + det[:, 2]).max()
    pad = 0.12 * (hi - lo) + 0.15
    ylim = (hi + pad, lo - pad)
    both = np.isfinite(ep["vg"]) & np.isfinite(ep["vr"])
    n_lead = n_tot if both.all() else int(np.argmin(both))
    panels = [N for N in panel_epochs if N <= n_tot]
    ncol = 4
    nrow_p = max(1, int(np.ceil(len(panels) / ncol)))
    fig = plt.figure(figsize=(16, 4.4 + 3.2 * nrow_p))
    gs = fig.add_gridspec(1 + nrow_p, ncol, height_ratios=[1.3] + [1] * nrow_p)
    ax0 = fig.add_subplot(gs[0, :])
    _draw_lc(ax0, ep, n_tot, ylim, x_max=LC_PLOT_MAX_DAYS)
    trunc = f" (x-axis cut at {LC_PLOT_MAX_DAYS} d)" if ep["epoch_t"][-1] > LC_PLOT_MAX_DAYS else ""
    ax0.set_title(f"All {n_tot} epochs{trunc}", fontsize=11); ax0.set_ylabel("Magnitude"); ax0.set_xlabel("Days since first detection")
    for k, N in enumerate(panels):
        ax = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        _draw_lc(ax, ep, N, ylim, small=True)
        _, gN, rN, kgN, krN = epoch_series(ep, N)
        n_int = int((kgN == KIND_INTERP).sum() + (krN == KIND_INTERP).sum())
        n_slp = int((kgN == KIND_SLOPE).sum() + (krN == KIND_SLOPE).sum())
        n_mis = int((~np.isfinite(gN)).sum() + (~np.isfinite(rN)).sum())
        fill_txt = "real pairs" if (n_int + n_slp + n_mis) == 0 else f"{n_int} interp, {n_slp} slope, {n_mis} missing"
        ax.set_title(f"epoch {N} (day {ep['epoch_t'][N - 1]:.1f}) | {fill_txt}", fontsize=8.5)
        if k % ncol == 0:
            ax.set_ylabel("Magnitude")
        if k // ncol == nrow_p - 1 or k + ncol >= len(panels):
            ax.set_xlabel("Days since first detection")
    n_g, n_r = int((det[:, 3] == 0).sum()), int((det[:, 3] == 1).sum())
    fig.suptitle(f"{name}  |  {cls}  |  {n_tot} epochs ({n_lead} leading real g\u2013r pairs), {n_g} g + {n_r} r "
                 f"detections, {len(ep['lim'])} upper limits", fontsize=13, fontweight="bold")
    handles = [Line2D([0], [0], marker="o", ls="", color=BAND_COLORS[0.0], mec="k", label="g detection"),
               Line2D([0], [0], marker="o", ls="", color=BAND_COLORS[1.0], mec="k", label="r detection"),
               Line2D([0], [0], marker="D", ls="", mfc="none", color="gray", mew=1.6, label="interpolated (own band)"),
               Line2D([0], [0], marker="^", ls="", mfc="none", color="gray", mew=1.6, label="filled with other band's slope"),
               Line2D([0], [0], color="gray", lw=1.2, ls=":", label="epoch table"),
               Line2D([0], [0], color="gray", lw=6, alpha=0.3, label="epoch with >1 point"),
               Line2D([0], [0], marker="v", ls="", mfc="none", color="gray", label="upper limit"),
               Line2D([0], [0], marker="*", ls="", color="gray", mec="k", ms=11, label="peak"),
               Line2D([0], [0], color="gray", lw=2, label="rise fit"),
               Line2D([0], [0], color="gray", lw=2, ls="--", label="decline fit")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(ensure_output_parent(out_path), dpi=dpi)
    plt.close(fig)


def _lc_job(ep, name, cls, path, panel_epochs):
    matplotlib.use("Agg")
    set_style()
    plot_object_epochs(ep, name, cls, path, panel_epochs)
    return path


def save_lightcurve_gallery(ep_list, obj_names, y, out_dir, per_class, panel_epochs, max_epoch, seed=SEED):
    """per_class random objects per type (objects with a filled band are preferred: that is what the plots are for)."""
    rng = np.random.default_rng(seed)
    jobs, manifest = [], []
    for c, cname in enumerate(BROAD_CLASSES):
        idx = np.array([i for i in np.where(y == c)[0] if len(ep_list[i]["epoch_t"]) >= 3])
        if len(idx) == 0:
            continue

        def has_fill(i):
            kk = min(len(ep_list[i]["vt"]), max_epoch)
            return not (np.isfinite(ep_list[i]["vg"][:kk]).all() and np.isfinite(ep_list[i]["vr"][:kk]).all())
        filled = np.array([has_fill(i) for i in idx])
        first = list(rng.permutation(idx[filled])); rest = list(rng.permutation(idx[~filled]))
        chosen = (first + rest)[:per_class]
        if len(chosen) < per_class:
            print(f"  [!] {cname}: only {len(chosen)} objects with >= 3 epochs (wanted {per_class})")
        folder = os.path.join(out_dir, cname)
        os.makedirs(folder, exist_ok=True)
        for i in chosen:
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(obj_names[i]))
            path = os.path.join(folder, f"{safe}_{len(ep_list[i]['epoch_t'])}ep.png")
            jobs.append((ep_list[i], obj_names[i], cname, path, panel_epochs))
            manifest.append(dict(cls=cname, object_name=obj_names[i], n_epochs=len(ep_list[i]["epoch_t"]),
                                 has_filled_band=bool(has_fill(i)), file=path))
    print(f"[*] Plotting {len(jobs)} light curves into {out_dir}/<class>/ ...")
    Parallel(n_jobs=-1, verbose=2)(delayed(_lc_job)(*j) for j in jobs)
    pd.DataFrame(manifest).to_csv(ensure_output_parent(os.path.join(out_dir, "manifest.csv")), index=False)


def plot_object_interpolated(ep, name, cls, out_path, dpi=130):
    """ONE panel: the interpolated light curve of one object (uses all of its epochs)."""
    det = ep["det"]
    n_tot = len(ep["epoch_t"])
    lo, hi = (det[:, 1] - det[:, 2]).min(), (det[:, 1] + det[:, 2]).max()
    pad = 0.12 * (hi - lo) + 0.15
    fig, ax = plt.subplots(figsize=(9, 5.2))
    _draw_lc(ax, ep, n_tot, (hi + pad, lo - pad), x_max=LC_PLOT_MAX_DAYS)
    _, gN, rN, kgN, krN = epoch_series(ep, n_tot)
    n_int = int((kgN == KIND_INTERP).sum() + (krN == KIND_INTERP).sum())
    n_slp = int((kgN == KIND_SLOPE).sum() + (krN == KIND_SLOPE).sum())
    ax.set_xlabel("Days since first detection"); ax.set_ylabel("Magnitude")
    ax.set_title(f"{name} | {cls} | interpolated light curve ({n_tot} epochs: {n_int} interpolated, {n_slp} slope-filled)",
                 fontsize=10)
    handles = [Line2D([0], [0], marker="o", ls="", color=BAND_COLORS[0.0], mec="k", label="g detection"),
               Line2D([0], [0], marker="o", ls="", color=BAND_COLORS[1.0], mec="k", label="r detection"),
               Line2D([0], [0], marker="D", ls="", mfc="none", color="gray", mew=1.6, label="interpolated (own band)"),
               Line2D([0], [0], marker="^", ls="", mfc="none", color="gray", mew=1.6, label="filled with other band's slope"),
               Line2D([0], [0], color="gray", lw=1.2, ls=":", label="epoch table (what the models see)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(ensure_output_parent(out_path), dpi=dpi); plt.close(fig)


def plot_object_full(ep, name, cls, out_path, dpi=130):
    """ONE panel: the full light curve of one object, real detections and upper limits only (no filling, no fits)."""
    det, lim = ep["det"], ep["lim"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for code, bn in ((0.0, "g"), (1.0, "r")):
        col = BAND_COLORS[code]
        d = det[det[:, 3] == code]
        if len(d):
            ax.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt="o", ms=5, color=col, mec="black", mew=0.6, ecolor=col,
                        elinewidth=1.2, capsize=2.5, label=f"{bn} ({len(d)} detections)", zorder=4)
        ll = lim[lim[:, 3] == code] if len(lim) else lim
        if len(ll):
            ax.plot(ll[:, 0], ll[:, 1], "v", color=col, mfc="none", ms=5, alpha=0.7, label=f"{bn} upper limit", zorder=2)
    ax.invert_yaxis()
    ax.set_xlabel("Days since first detection"); ax.set_ylabel("Magnitude")
    ax.set_title(f"{name} | {cls} | full light curve ({len(det)} detections)", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout(); fig.savefig(ensure_output_parent(out_path), dpi=dpi); plt.close(fig)


def _standalone_job(kind, ep, name, cls, path):
    matplotlib.use("Agg")
    set_style()
    (plot_object_interpolated if kind == "interp" else plot_object_full)(ep, name, cls, path)
    return path


def save_standalone_lightcurves(ep_list, obj_names, y, dir_interp, dir_full, per_class, max_epoch, seed=SEED):
    """per_class objects per type (objects with a filled band first). Writes BOTH plots for each chosen object."""
    rng = np.random.default_rng(seed)
    jobs = []
    for c, cname in enumerate(BROAD_CLASSES):
        idx = np.array([i for i in np.where(y == c)[0] if len(ep_list[i]["epoch_t"]) >= 3])
        if len(idx) == 0:
            continue

        def has_fill(i):
            kk = min(len(ep_list[i]["vt"]), max_epoch)
            return not (np.isfinite(ep_list[i]["vg"][:kk]).all() and np.isfinite(ep_list[i]["vr"][:kk]).all())
        filled = np.array([has_fill(i) for i in idx])
        chosen = (list(rng.permutation(idx[filled])) + list(rng.permutation(idx[~filled])))[:per_class]
        for d in (dir_interp, dir_full):
            os.makedirs(os.path.join(d, cname), exist_ok=True)
        for i in chosen:
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(obj_names[i]))
            jobs.append(("interp", ep_list[i], obj_names[i], cname, os.path.join(dir_interp, cname, f"{safe}_interpolated.png")))
            jobs.append(("full", ep_list[i], obj_names[i], cname, os.path.join(dir_full, cname, f"{safe}_full.png")))
    print(f"[*] Plotting {len(jobs)} standalone light curves into {dir_interp}/ and {dir_full}/ ...")
    Parallel(n_jobs=-1, verbose=2)(delayed(_standalone_job)(*j) for j in jobs)

