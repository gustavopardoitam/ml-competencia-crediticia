import numpy as np
import pandas as pd

from features.woe import U_BINS, WOEEncoder

COL = "NumberOfOpenCreditLinesAndLoans"


def _u_shaped(n=5000, seed=0):
    """Impago alto en 0 líneas, bajo en 6-9, intermedio en 20+ (forma de "U")."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 30, size=n)
    p = np.select([x == 0, (x >= 6) & (x <= 9), x >= 20], [0.30, 0.03, 0.10], default=0.06)
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({COL: x}), pd.Series(y)


def test_bins_are_right_closed():
    edges = np.asarray(U_BINS[COL], dtype=float)
    codes = WOEEncoder._bin(np.array([0, 1, 2, 3, 9, 10, 20, np.nan]), edges)
    assert list(codes) == [0, 1, 1, 2, 3, 4, 5, -1]


def test_woe_recovers_u_shape():
    X, y = _u_shaped()
    enc = WOEEncoder(bins={COL: U_BINS[COL]}).fit(X, y)
    woe = enc.woe_[COL]  # WOE alto = menos riesgo
    assert woe[0] == woe.min()  # 0 líneas: el bin más riesgoso
    assert woe[3] == woe.max()  # 6-9 líneas: el menos riesgoso
    assert woe[5] < woe[3]  # repunte con 20+


def test_transform_ignores_validation_target():
    X, y = _u_shaped()
    enc = WOEEncoder(bins={COL: U_BINS[COL]}).fit(X.iloc[:4000], y.iloc[:4000])
    out = enc.transform(X.iloc[4000:])
    # transform no recibe y: el WOE del fold de validación sale solo del train
    expected = enc.woe_[COL][WOEEncoder._bin(X[COL].iloc[4000:].to_numpy(float),
                                              enc.edges_[COL])]
    np.testing.assert_allclose(out[f"{COL}_woe"].to_numpy(), expected)


def test_missing_gets_neutral_woe_and_replace_drops_original():
    X, y = _u_shaped(n=500)
    enc = WOEEncoder(bins={COL: U_BINS[COL]}, replace=True).fit(X, y)
    out = enc.transform(pd.DataFrame({COL: [np.nan, 0]}))
    assert out[f"{COL}_woe"].iloc[0] == 0.0
    assert COL not in out.columns
    assert list(enc.get_feature_names_out()) == [f"{COL}_woe"]


def test_quantile_bins_learned_in_fit():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"age": rng.uniform(20, 80, 1000)})
    y = pd.Series((rng.random(1000) < 0.1).astype(int))
    enc = WOEEncoder(bins={"age": 4}).fit(X, y)
    assert len(enc.edges_["age"]) == 5 and len(enc.woe_["age"]) == 4
