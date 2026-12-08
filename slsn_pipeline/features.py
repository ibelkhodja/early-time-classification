from .config import *
from .interpolation import fill_v13, horizon_ep

SEQ_CHANNELS = [
    "dt", "is_real_g", "is_real_r", "mag_g", "mag_r", "err_g", "err_r",
    "is_interp_g", "is_interp_r", "dmag_g", "dmag_r", "color_gr", "is_end",
]
SEQ_DIM = len(SEQ_CHANNELS)


def _distance_modulus_flat_lcdm(z, h0=70.0, om0=0.3):
    """Compute flat Lambda-CDM distance modulus mu(z) for z > 0, else NaN."""
    if z is None or not np.isfinite(z) or z <= 0.0:
        return np.nan
    z_val = float(z)
    # Gauss-Legendre quadrature for E(z') = sqrt(om0*(1+z')^3 + (1-om0)) from 0 to z_val
    nodes, weights = np.polynomial.legendre.leggauss(24)
    zp = 0.5 * z_val * (nodes + 1.0)
    wp = 0.5 * z_val * weights
    ez = np.sqrt(om0 * ((1.0 + zp) ** 3) + (1.0 - om0))
    dc_mpc = (299792.458 / h0) * float(np.sum(wp / ez))
    dl_mpc = (1.0 + z_val) * dc_mpc
    if dl_mpc <= 0.0:
        return np.nan
    return 5.0 * np.log10(dl_mpc) + 25.0


def _causal_ul_summary(raw, horizon):
    """Summarize causal upper limits (raw[:, 4] > 0.5) with time <= horizon."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 5 or len(arr) == 0:
        return {"n_ul_causal": 0.0, "dt_last_ul_causal": np.nan, "deepest_ul_mag_causal": np.nan}
    ul_mask = (arr[:, 4] > 0.5) & (arr[:, 0] <= float(horizon)) & np.isfinite(arr[:, 0])
    if not np.any(ul_mask):
        return {"n_ul_causal": 0.0, "dt_last_ul_causal": np.nan, "deepest_ul_mag_causal": np.nan}
    ul_t = arr[ul_mask, 0]
    ul_m = arr[ul_mask, 1]
    latest_t = float(np.max(ul_t))
    fin_m = ul_m[np.isfinite(ul_m)]
    deepest = float(np.max(fin_m)) if len(fin_m) > 0 else np.nan
    return {
        "n_ul_causal": float(np.sum(ul_mask)),
        "dt_last_ul_causal": float(horizon - latest_t),
        "deepest_ul_mag_causal": deepest,
    }


def _band_summary(t_arr, m_arr, e_arr, z_scale=1.0):
    """Compute causal summary statistics for one band, scaled to rest frame by z_scale = 1 / (1 + z)."""
    mask = np.isfinite(t_arr) & np.isfinite(m_arr)
    n = int(mask.sum())
    scale = float(z_scale) if (z_scale is not None and np.isfinite(z_scale) and z_scale > 0.0) else 1.0
    if n == 0:
        return {
            "n_obs": 0.0, "peak_mag": np.nan, "last_mag": np.nan,
            "rise_time": np.nan, "dt_peak_last": np.nan,
            "rise_slope": np.nan, "decline_rate": np.nan,
            "amplitude": np.nan, "curvature": np.nan, "max_fade": np.nan,
        }
    ts = t_arr[mask]
    ms = m_arr[mask]
    es = e_arr[mask] if e_arr is not None else np.zeros_like(ms)
    order = np.argsort(ts, kind="mergesort")
    ts, ms, es = ts[order], ms[order], es[order]

    peak_idx = int(np.argmin(ms))
    peak_mag = float(ms[peak_idx])
    peak_t = float(ts[peak_idx])
    last_mag = float(ms[-1])
    last_t = float(ts[-1])
    first_mag = float(ms[0])
    first_t = float(ts[0])

    rise_time = max(peak_t - first_t, 0.0) * scale
    dt_peak_last = max(last_t - peak_t, 0.0) * scale
    dt_rise_rest = max((peak_t - first_t) * scale, 0.25)
    dt_dec_rest = max((last_t - peak_t) * scale, 0.25)
    # NaN (not 0) when the quantity is undefined: 'no rise seen yet' is not the same as 'flat'
    rise_slope = float((peak_mag - first_mag) / dt_rise_rest) if peak_idx > 0 else np.nan
    decline_rate = float((last_mag - peak_mag) / dt_dec_rest) if peak_idx < (n - 1) else np.nan
    amplitude = float(np.max(ms) - np.min(ms))

    if n >= 3:
        diffs = np.diff(ms)
        dts_rest = np.maximum(np.diff(ts) * scale, 0.25)
        slopes = diffs / dts_rest
        curvature = float(np.mean(np.diff(slopes))) if len(slopes) >= 2 else np.nan
        max_fade = float(np.max(diffs))
    elif n == 2:
        curvature = np.nan
        max_fade = float(max(ms[1] - ms[0], 0.0))
    else:
        curvature = np.nan
        max_fade = np.nan

    return {
        "n_obs": float(n), "peak_mag": peak_mag, "last_mag": last_mag,
        "rise_time": rise_time, "dt_peak_last": dt_peak_last,
        "rise_slope": rise_slope, "decline_rate": decline_rate,
        "amplitude": amplitude, "curvature": curvature, "max_fade": max_fade,
    }


def representation(raw, horizon, method, max_gap, use_filled_for_stats=False, redshift=np.nan):
    """
    Build tabular feature dict and masked 13-channel sequence up to `horizon` days.
    Summary statistics (peak, slopes, colour) use REAL detections only by default (use_filled_for_stats=False);
    filled values appear only in the sequence, flagged by the is_interp channels.
    Includes causal upper limits up to `horizon`, (1 + z) rest-frame time scaling when
    redshift is available, and causal peak absolute magnitude up to `horizon`.
    """
    ep = horizon_ep(raw, horizon, max_gap)
    t, vals, kinds, sig = fill_v13(ep, method)

    has_z = redshift is not None and np.isfinite(redshift) and float(redshift) > 0.0
    z_val = float(redshift) if has_z else np.nan
    z_scale = (1.0 / (1.0 + z_val)) if has_z else 1.0
    dm = _distance_modulus_flat_lcdm(z_val) if has_z else np.nan

    ul_feats = _causal_ul_summary(raw, horizon)

    if len(t) == 0:
        tab = {
            "n_epochs": 0.0, "n_real_g": 0.0, "n_real_r": 0.0,
            "n_filled_total": 0.0, "color_last": np.nan,
            "causal_abs_peak_mag_g": np.nan,
            "causal_abs_peak_mag_r": np.nan,
            "causal_abs_peak_mag_min": np.nan,
            **ul_feats,
        }
        for b_name in ("g", "r"):
            for k_name, v_default in [
                ("n_obs", 0.0), ("peak_mag", np.nan), ("last_mag", np.nan),
                ("rise_time", np.nan), ("dt_peak_last", np.nan),
                ("rise_slope", np.nan), ("decline_rate", np.nan),
                ("amplitude", np.nan), ("curvature", np.nan), ("max_fade", np.nan),
            ]:
                tab[f"{k_name}_{b_name}"] = v_default
        seq = np.zeros((1, SEQ_DIM), dtype=np.float32)
        seq[0, -1] = 1.0
        return tab, seq

    use_filled_vals = (method != "none") and use_filled_for_stats
    g_src = vals[0] if use_filled_vals else ep["vg"]
    r_src = vals[1] if use_filled_vals else ep["vr"]
    g_t_src = np.where(kinds[0] == KIND_REAL, ep["vg_time"], t) if use_filled_vals else ep["vg_time"]
    r_t_src = np.where(kinds[1] == KIND_REAL, ep["vr_time"], t) if use_filled_vals else ep["vr_time"]
    g_e_src = sig[0] if use_filled_vals else ep["vg_err"]
    r_e_src = sig[1] if use_filled_vals else ep["vr_err"]

    sg = _band_summary(g_t_src, g_src, g_e_src, z_scale=z_scale)
    sr = _band_summary(r_t_src, r_src, r_e_src, z_scale=z_scale)

    n_real_g = float(np.isfinite(ep["vg"]).sum())
    n_real_r = float(np.isfinite(ep["vr"]).sum())
    n_filled_g = float(((kinds[0] != KIND_REAL) & np.isfinite(vals[0])).sum())
    n_filled_r = float(((kinds[1] != KIND_REAL) & np.isfinite(vals[1])).sum())

    # colour from the same source as the other statistics (real visits only unless filled values are requested)
    both_mask = np.isfinite(g_src) & np.isfinite(r_src)
    color_last = float(g_src[both_mask][-1] - r_src[both_mask][-1]) if np.any(both_mask) else np.nan

    abs_peak_g = (sg["peak_mag"] - dm) if (np.isfinite(sg["peak_mag"]) and np.isfinite(dm)) else np.nan
    abs_peak_r = (sr["peak_mag"] - dm) if (np.isfinite(sr["peak_mag"]) and np.isfinite(dm)) else np.nan
    abs_peaks = [v for v in (abs_peak_g, abs_peak_r) if np.isfinite(v)]
    abs_peak_min = float(np.min(abs_peaks)) if abs_peaks else np.nan

    tab = {
        "n_epochs": float(len(t)), "n_real_g": n_real_g, "n_real_r": n_real_r,
        "n_filled_total": n_filled_g + n_filled_r, "color_last": color_last,
        "causal_abs_peak_mag_g": abs_peak_g,
        "causal_abs_peak_mag_r": abs_peak_r,
        "causal_abs_peak_mag_min": abs_peak_min,
        **ul_feats,
    }
    for k, v in sg.items():
        tab[f"{k}_g"] = v
    for k, v in sr.items():
        tab[f"{k}_r"] = v

    n_ep = len(t)
    seq = np.zeros((n_ep + 1, SEQ_DIM), dtype=np.float32)
    for j in range(n_ep):
        dt = (float(t[j] - t[j - 1]) * z_scale) if j > 0 else 0.0
        is_rg = 1.0 if (j < len(ep["vg"]) and np.isfinite(ep["vg"][j])) else 0.0
        is_rr = 1.0 if (j < len(ep["vr"]) and np.isfinite(ep["vr"][j])) else 0.0
        mg = float(vals[0][j]) if np.isfinite(vals[0][j]) else np.nan
        mr = float(vals[1][j]) if np.isfinite(vals[1][j]) else np.nan
        eg = float(sig[0][j]) if np.isfinite(sig[0][j]) else np.nan
        er = float(sig[1][j]) if np.isfinite(sig[1][j]) else np.nan
        is_ig = 1.0 if (kinds[0][j] not in (KIND_REAL, KIND_MISSING) and np.isfinite(vals[0][j])) else 0.0
        is_ir = 1.0 if (kinds[1][j] not in (KIND_REAL, KIND_MISSING) and np.isfinite(vals[1][j])) else 0.0
        prev_g = vals[0][j - 1] if (j > 0 and np.isfinite(vals[0][j - 1])) else np.nan
        prev_r = vals[1][j - 1] if (j > 0 and np.isfinite(vals[1][j - 1])) else np.nan
        dmg = float(mg - prev_g) if (np.isfinite(mg) and np.isfinite(prev_g)) else np.nan
        dmr = float(mr - prev_r) if (np.isfinite(mr) and np.isfinite(prev_r)) else np.nan
        col = float(mg - mr) if (np.isfinite(mg) and np.isfinite(mr)) else np.nan
        seq[j, :] = [dt, is_rg, is_rr, mg, mr, eg, er, is_ig, is_ir, dmg, dmr, col, 0.0]
    seq[n_ep, -1] = 1.0
    return tab, seq