"""WOE encoding: usa el target, así que solo debe ajustarse dentro de cada fold (Pipeline)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

OPEN_LINES = "NumberOfOpenCreditLinesAndLoans"
RE_LOANS = "NumberRealEstateLoansOrLines"

# Bins fijos tomados del EDA (variables en forma de "U"). Intervalos (a, b]:
# líneas: 0 / 1-2 / 3-5 / 6-9 / 10-19 / 20+ ; inmuebles: 0 / 1 / 2 / 3 / 4+
U_BINS = {
    OPEN_LINES: [-np.inf, 0, 2, 5, 9, 19, np.inf],
    RE_LOANS: [-np.inf, 0, 1, 2, 3, np.inf],
}


class WOEEncoder(BaseEstimator, TransformerMixin):
    """Agrega una columna `<col>_woe` por cada variable de `bins`.

    `bins[col]` es una lista de bordes fijos o un entero `q` (bordes por cuantiles,
    aprendidos en `fit`). WOE = ln(%no_impago / %impago) por bin, con suavizado aditivo
    `smoothing` para bins chicos. NaN o valores fuera de los bordes reciben WOE 0 (neutro).
    """

    def __init__(self, bins: dict, smoothing: float = 0.5, replace: bool = False):
        self.bins = bins
        self.smoothing = smoothing
        self.replace = replace

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = np.asarray(y).astype(int)
        self.edges_, self.woe_ = {}, {}
        for col, spec in self.bins.items():
            x = X[col].to_numpy(dtype=float)
            edges = self._learn_edges(x, spec)
            codes = self._bin(x, edges)
            n_bins = len(edges) - 1
            seen = codes >= 0
            bad = np.bincount(codes[seen], weights=y[seen], minlength=n_bins)
            total = np.bincount(codes[seen], minlength=n_bins)
            good = total - bad
            a = self.smoothing
            pct_good = (good + a) / (good.sum() + a * n_bins)
            pct_bad = (bad + a) / (bad.sum() + a * n_bins)
            self.edges_[col] = edges
            self.woe_[col] = np.log(pct_good / pct_bad)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, edges in self.edges_.items():
            codes = self._bin(X[col].to_numpy(dtype=float), edges)
            X[f"{col}_woe"] = np.where(codes >= 0, self.woe_[col][codes.clip(min=0)], 0.0)
        if self.replace:
            X = X.drop(columns=list(self.edges_))
        return X

    def get_feature_names_out(self, input_features=None):
        names = [c for c in self.feature_names_in_ if not (self.replace and c in self.edges_)]
        return np.asarray(names + [f"{c}_woe" for c in self.edges_], dtype=object)

    @staticmethod
    def _learn_edges(x: np.ndarray, spec) -> np.ndarray:
        if isinstance(spec, int):
            inner = np.unique(np.nanquantile(x, np.linspace(0, 1, spec + 1)[1:-1]))
            return np.concatenate([[-np.inf], inner, [np.inf]])
        return np.asarray(spec, dtype=float)

    @staticmethod
    def _bin(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Índice de bin con intervalos (a, b]; -1 para NaN o fuera de rango."""
        codes = np.searchsorted(edges, x, side="left") - 1
        out = (codes < 0) | (codes >= len(edges) - 1) | np.isnan(x)
        return np.where(out, -1, codes)
