import unittest

import numpy as np
import pandas as pd

from run_trend_seasonality import estimates, paired_intervals
from studies.trend_money.config import GROUPS
from studies.trend_money.seasonality import VERSIONS, calculate


class SeasonalityTest(unittest.TestCase):
    def test_v1_endpoints(self):
        vol = np.zeros((1, 241))
        vol[0, [0, 1, 10, 11, 230, 231, 240]] = [10, 50, 100, 11, 15, 80, 30]
        close = np.arange(1., 242.)[None, :]
        stats = pd.DataFrame(dict(threshold=[5.], trend_minutes=[7], trend_net=[-1.], close=[241.]))
        result = calculate(stats, vol, close)
        self.assertEqual(VERSIONS, ["V0", "V1"])
        self.assertEqual(list(result), ["close", "V0", "V0_n", "V1", "V1_n"])
        self.assertEqual(result.loc[0, "V0_n"], 7)
        self.assertEqual(result.loc[0, "V0"], -1)
        self.assertEqual(result.loc[0, "V1_n"], 2)
        self.assertEqual(result.loc[0, "V1"], -4)

    def test_threshold_tie_empty_and_missing_history(self):
        vol = np.full((2, 241), 5.)
        vol[:, 0] = 10.
        stats = pd.DataFrame(dict(threshold=[5., np.nan], trend_minutes=[1, 0],
                                  trend_net=[0., np.nan], close=[1., 1.]))
        result = calculate(stats, vol, np.ones_like(vol))
        self.assertEqual(result.loc[0, "V1_n"], 0)
        self.assertTrue(result.V1.isna().all())
        self.assertTrue(result.loc[1, ["V0", "V0_n", "V1_n"]].isna().all())

    def test_highest_group_comparison(self):
        dates = pd.date_range("2024-01-31", periods=6, freq="ME")
        base = pd.DataFrame(0., index=dates, columns=GROUPS)
        base["month"] = dates.strftime("%Y-%m")
        base["coverage"] = 1.
        base["n_factor"] = 100
        base["ic"] = base["rank_ic"] = base["spread"] = np.arange(6) * .001
        high, second = GROUPS[-1], GROUPS[-2]
        modified = base.copy()
        modified[high] = .01
        results = {"V0": base, "V1": modified}
        row = estimates(results).loc["full", "V1"]
        self.assertEqual(row[f"{high}_wins".lower()], 6)
        self.assertAlmostEqual(row[f"{high}_{second}".lower()], 1.01 ** 12 - 1)
        paired = paired_intervals(results)
        self.assertEqual(set(paired.version), {"V1"})
        self.assertEqual(list(paired.metric), ["rank_ic", "spread", high])


if __name__ == "__main__":
    unittest.main()

