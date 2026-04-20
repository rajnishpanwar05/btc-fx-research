import yaml
import pandas as pd
from pathlib import Path

from src.features.build import build_internal_features


ROOT = Path(__file__).resolve().parents[1]


def test_internal_features_align_when_prices_have_extra_row():
    with open(ROOT / "config" / "settings.yaml") as f:
        cfg = yaml.safe_load(f)

    price_index = pd.date_range("2020-01-01", periods=6, freq="D")
    return_index = price_index[1:]

    prices = pd.DataFrame({"Bitcoin": [100, 101, 102, 103, 104, 105]}, index=price_index)
    returns = pd.DataFrame({"Bitcoin": [0.01, -0.02, 0.03, 0.01, -0.01]}, index=return_index)

    feats = build_internal_features(returns, prices, cfg)

    assert feats.index.equals(returns.index)
