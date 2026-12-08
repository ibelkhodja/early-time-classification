from .config import *


class TabPrep:
    """median impute -> quantile transform to N(0,1)."""
    def fit(self, X):
        if X.shape[1] == 0:
            self.med = np.zeros(0, dtype=np.float64)
            self.qt = None
            return self
        med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isfinite(med), med, 0.0)
        self.qt = QuantileTransformer(
            n_quantiles=min(200, len(X)),
            output_distribution="normal",
            random_state=SEED,
        ).fit(self._imp(X))
        return self

    def _imp(self, X):
        X = X.astype(np.float64).copy()
        if X.shape[1] == 0:
            return X
        bad = ~np.isfinite(X)
        X[bad] = np.take(self.med, np.where(bad)[1])
        return X

    def transform(self, X):
        if X.shape[1] == 0:
            return np.zeros((len(X), 0), dtype=np.float32)
        return np.clip(self.qt.transform(self._imp(X)), -5, 5).astype(np.float32)


class SeqPrep:
    """Standardise continuous channels over valid steps; keep binary indicator channels in {0, 1}."""
    def __init__(self, binary_cols=(1, 2, 6, 7, 12)):
        self.binary_cols = tuple(binary_cols)

    def fit(self, S):
        n_ch = S.shape[-1]
        flat = S.reshape(-1, n_ch)
        mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0)
        self.mu = np.where(np.isfinite(mu), mu, 0.0)
        self.sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        for c in self.binary_cols:
            if 0 <= c < n_ch:
                self.mu[c] = 0.0
                self.sd[c] = 1.0
        return self

    def transform(self, S):
        return np.clip(np.nan_to_num((S - self.mu) / self.sd, nan=0.0), -6, 6).astype(np.float32)


def preprocess(D):
    tr, s = D["tr"], D["static_idx"]
    D["Z"] = TabPrep().fit(D["Xtab"][tr]).transform(D["Xtab"])
    D["T"] = TabPrep().fit(D["Xtab"][tr][:, s]).transform(D["Xtab"][:, s])
    D["S"] = SeqPrep(binary_cols=()).fit(D["Xseq"][tr]).transform(D["Xseq"])