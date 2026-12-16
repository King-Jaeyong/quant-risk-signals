import unittest

import numpy as np
import pandas as pd

from quant import compute_risk_latest, compute_risk_series


def fixture(count=210):
    i = np.arange(count, dtype=float)
    close = 100 + i / 10 + np.sin(i / 6) * (3 + i / 100)
    opening = close + np.cos(i / 5) * 0.8
    return pd.DataFrame(dict(Date=pd.bdate_range("2025-01-01", periods=count),
                             Open=opening, High=np.maximum(opening, close) + 1,
                             Low=np.minimum(opening, close) - 1, Close=close,
                             Volume=10000 + i * 12))


class RiskTests(unittest.TestCase):
    def test_synthetic_series_does_not_look_ahead(self):
        data = fixture()
        for market in ("CN", "US"):
            with self.subTest(market=market):
                full = compute_risk_series(data, market)
                truncated = compute_risk_series(data.iloc[:-3], market)
                pd.testing.assert_frame_equal(full.iloc[:-3], truncated)
                last = compute_risk_latest(data, market)
                self.assertFalse(last.insufficient_history)
                self.assertGreaterEqual(last.risk_percentile, 0)
                self.assertLessEqual(last.risk_percentile, 100)

    def test_warmup_does_not_output_a_score(self):
        for market in ("CN", "US"):
            result = compute_risk_latest(fixture(35), market)
            self.assertTrue(result.insufficient_history)
            self.assertIsNone(result.risk_percentile)

    def test_rejects_invalid_bar(self):
        data = fixture()
        data.loc[4, "Volume"] = -1
        with self.assertRaises(ValueError):
            compute_risk_series(data, "CN")


if __name__ == "__main__":
    fixture().to_csv("synthetic.csv", index=False)
