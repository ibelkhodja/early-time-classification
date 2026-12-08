from .config import *
from .epochs import grouped_epochs

KIND_HOLD, KIND_SMOOTH = 5, 6


def horizon_ep(raw, h, gap):
    """Group the detections with t <= h days into 12-hour visits (causal: nothing after day h is used)."""
    return grouped_epochs(raw[raw[:, 0] <= h], window=0.5, max_gap=gap)


def fill_v13(ep, method):
    """
    Fill missing band values at grouped visits causally within `ep`:
      - 'linear': own-band linear interpolation between the two bracketing real points, each within max_gap days
      - 'hold'  : (legacy, not in the CLI) copy the nearest observed point in the same band within max_gap
      - 'smooth': (legacy, not in the CLI) inverse-variance & Gaussian-time-kernel weighted smoothing
    The old 'slope' (cross-band colour transfer) fill was removed: it extrapolated and invented values.
    Returns (t, vals, kinds, sig) where vals, kinds, sig are 2-element lists for (g, r).
    """
    allowed = ("hold", "linear", "smooth")
    if method not in allowed:
        raise ValueError(f"Unknown fill method '{method}'; expected one of {allowed}")

    t = ep["vt"]
    real = [ep[k].copy() for k in ("vg", "vr")]
    vals = [a.copy() for a in real]
    bt = [ep[k + "_time"] for k in ("vg", "vr")]
    sig = [ep[k + "_err"].copy() for k in ("vg", "vr")]
    kinds = [np.where(np.isfinite(a), KIND_REAL, KIND_MISSING) for a in real]
    gap = float(ep.get("max_gap", INTERP_MAX_GAP))

    if len(t) == 0:
        return t, vals, kinds, sig

    for b in range(2):
        o = 1 - b
        ix = np.flatnonzero(np.isfinite(real[b]))
        if len(ix) == 0:
            continue

        for j in np.flatnonzero(~np.isfinite(real[b])):
            # Target timestamp: prefer other-band visit time if available, else epoch time t[j]
            target = bt[o][j] if (j < len(bt[o]) and np.isfinite(bt[o][j])) else t[j]

            if method == "hold":
                dists = np.abs(bt[b][ix] - target)
                k_best = int(np.argmin(dists))
                dt = float(dists[k_best])
                if dt <= gap:
                    a = int(ix[k_best])
                    vals[b][j] = real[b][a]
                    sig[b][j] = np.sqrt(sig[b][a] ** 2 + (0.08 + 0.06 * dt) ** 2)
                    kinds[b][j] = KIND_HOLD

            elif method == "smooth":
                dists = np.abs(bt[b][ix] - target)
                near = ix[dists <= gap]
                if len(near) > 0:
                    d_near = np.abs(bt[b][near] - target)
                    s_near = np.where(np.isfinite(sig[b][near]) & (sig[b][near] > 0), sig[b][near], 0.15)
                    tau = max(gap / 2.0, 0.5)
                    w = np.exp(-0.5 * (d_near / tau) ** 2) / (s_near ** 2 + 1e-4)
                    w_sum = float(np.sum(w))
                    if w_sum > 0:
                        w = w / w_sum
                        est = float(np.sum(w * real[b][near]))
                        spread = float(np.sum(w * (real[b][near] - est) ** 2))
                        prop_var = float(np.sum((w ** 2) * (s_near ** 2)))
                        vals[b][j] = est
                        sig[b][j] = np.sqrt(prop_var + spread + (0.05 * float(np.min(d_near))) ** 2 + 0.02)
                        kinds[b][j] = KIND_SMOOTH

            elif method == "linear":
                left = ix[bt[b][ix] < target]
                right = ix[bt[b][ix] > target]
                if len(left) > 0 and len(right) > 0:
                    a, z = int(left[-1]), int(right[0])
                    dl = float(target - bt[b][a])
                    dr = float(bt[b][z] - target)
                    if max(dl, dr) <= gap and (dl + dr) > 0:
                        w = dl / (dl + dr)
                        vals[b][j] = (1.0 - w) * real[b][a] + w * real[b][z]
                        sa = sig[b][a] if np.isfinite(sig[b][a]) else 0.15
                        sz = sig[b][z] if np.isfinite(sig[b][z]) else 0.15
                        sig[b][j] = np.sqrt(((1.0 - w) * sa) ** 2 + (w * sz) ** 2 + (0.05 * min(dl, dr)) ** 2)
                        kinds[b][j] = KIND_INTERP

    return t, vals, kinds, sig
