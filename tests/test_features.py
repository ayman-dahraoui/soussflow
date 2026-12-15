import numpy as np
import pandas as pd

from src.features import build_features, build_next_flow

PARAMS = {
    "target": {"column": "debit_ait_melloul", "horizon_days": 1},
    "features": {
        "rain_columns": ["pluie_tachfine"],
        "rain_windows": [3, 7],
        "flow_lags": [1, 2],
    },
}


def fake_daily(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "pluie_tachfine": rng.gamma(0.5, 4, n),
            "debit_ait_melloul": rng.gamma(0.3, 5, n),
        },
        index=idx,
    )


def test_features_ne_regardent_pas_le_futur():
    daily = fake_daily()
    t = 60
    avant = build_features(daily, PARAMS)
    modifie = daily.copy()
    modifie.iloc[t + 1 :] = 999.0  # on change tout le futur
    apres = build_features(modifie, PARAMS)
    pd.testing.assert_frame_equal(avant.iloc[: t + 1], apres.iloc[: t + 1])


def test_debit_demain_est_la_valeur_du_lendemain():
    daily = fake_daily()
    demain = build_next_flow(daily, PARAMS)
    assert demain.iloc[10] == daily["debit_ait_melloul"].iloc[11]
