import unittest

import numpy as np
import pandas as pd

from projet import maintenance as skab


class ProtocolTests(unittest.TestCase):
    def test_alignment_and_reset(self):
        frame = pd.DataFrame({
            "datetime": pd.to_datetime([0, 1, 2, 6, 7, 8], unit="s"),
            **{name: np.arange(6, dtype=float) for name in skab.SENSORS},
        })
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(frame[skab.SENSORS].iloc[:3])
        values, ends = skab.windows(frame, 3, scaler)
        np.testing.assert_array_equal(ends, [2, 5])
        expected = scaler.transform(frame[skab.SENSORS])
        np.testing.assert_allclose(values[:, -1], expected[ends], rtol=1e-6)
        np.testing.assert_allclose(values[:, 0], expected[[0, 3]], rtol=1e-6)

    def test_persistence(self):
        actual = skab.alarms([1, 1, 1, np.nan, 1, 1, 1], 0.5, 3)
        np.testing.assert_array_equal(actual, [0, 0, 1, 0, 0, 0, 1])

    def test_permanent_alarm_does_not_detect_new_event(self):
        frame = pd.DataFrame({
            "datetime": pd.to_datetime(np.arange(70), unit="s"),
            "anomaly": np.arange(70) >= 66,
        })
        ctx = skab.context(frame)
        result = skab.measure(ctx, ctx["valid"].copy())
        self.assertEqual(result["missed"], 1)
        self.assertTrue(np.isnan(result["delays"][0]))
        self.assertEqual(skab.aggregate([result])["cost"], skab.MISS + skab.FALSE)
        frame["anomaly"] = False
        self.assertEqual(skab.measure(skab.context(frame), np.zeros(70, bool))["events"], 0)
