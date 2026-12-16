"""本地小样本测试，不依赖网络共享盘。"""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pandas as pd

from analysis import analyze_factor
from analysis.group import assign_groups, group_returns
from analysis.ic import daily_ic, ic_summary
from analysis.returns import forward_return
from data import load_data
from factors import momentum, volatility


class ResearchTests(unittest.TestCase):
    def setUp(self):
        """六只股票、九个交易日，模拟含股票索引的日文件。"""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dates = pd.bdate_range("2026-01-05", periods=9)
        codes = ["000001.SZ", "000002.SZ", "600001.SH", "600002.SH", "920001.BJ", "920002.BJ"]
        self.paths = []
        for i, date in enumerate(self.dates):
            base = 10 + np.arange(1, 7) * (i + 1) * 0.5
            day = pd.DataFrame({
                "TRADE_DT": str(date.date()), "S_INFO_WINDCODE": codes,
                "S_DQ_ADJOPEN": base, "S_DQ_ADJCLOSE": base + 0.1,
                "S_DQ_ADJHIGH": base + 0.2, "S_DQ_ADJLOW": base - 0.2,
                "S_DQ_VOLUME": 100, "S_DQ_AMOUNT": 2000, "is_ST": False,
            }).set_index("S_INFO_WINDCODE")
            path = self.root / f"{date.date()}.parquet"
            day.to_parquet(path)
            self.paths.append(path)

    def load(self):
        return load_data(self.dates[0], self.dates[-1], self.root)

    def test_formulas_and_dates(self):
        data = self.load()
        data.close.iloc[:3, 0] = [80., 100., 120.]
        data.open.iloc[2:6, 0] = [110., 150., 165., 180.]
        self.assertAlmostEqual(momentum(data, 2).iloc[2, 0], 0.5)
        self.assertAlmostEqual(volatility(data, 2).iloc[2, 0], np.std([0.25, 0.2], ddof=1))
        self.assertAlmostEqual(forward_return(data.open, 1).iloc[2, 0], 0.1)
        self.assertAlmostEqual(forward_return(data.open, 2).iloc[2, 0], 0.2)
        self.assertTrue(forward_return(data.open, 2).iloc[-3:].isna().all().all())

    def test_pool_and_missing_price(self):
        # 当日 ST 不能入池，但不能因此取消前一天的收益标签。
        path = self.paths[4]
        day = pd.read_parquet(path)
        day.loc["000001.SZ", "is_ST"] = True
        day.loc["000002.SZ", "S_DQ_VOLUME"] = 0
        day.loc["600001.SH", "S_DQ_ADJOPEN"] = np.nan
        day = day.drop("600002.SH")
        day.to_parquet(path)
        data = self.load()
        self.assertFalse(data.eligible.iloc[4, 0])
        self.assertTrue(data.eligible.iloc[3, 0])
        self.assertTrue(pd.isna(momentum(data, 2).iloc[4, 0]))
        self.assertTrue(pd.isna(data.close.iloc[4, 1]))
        self.assertTrue(pd.isna(data.close.iloc[4, 3]))
        labels = forward_return(data.open, 1)
        self.assertTrue(pd.notna(labels.iloc[3, 0]))
        self.assertTrue(labels.iloc[3, 1:4].isna().all())
        self.assertTrue(pd.isna(volatility(data, 2).iloc[5, 1]))
        self.assertTrue(data.eligible.iloc[4, -1])

    def test_bad_daily_files(self):
        path = self.paths[0]
        day = pd.read_parquet(path)
        pd.concat([day, day.iloc[:1]]).to_parquet(path)
        with self.assertRaisesRegex(ValueError, "重复"):
            self.load()
        day.assign(TRADE_DT="2026-01-06").to_parquet(path)
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.load()
        day.drop(columns="is_ST").to_parquet(path)
        with self.assertRaisesRegex(ValueError, "缺字段"):
            self.load()

    def test_ic_and_constants(self):
        x = pd.DataFrame([[1., 2., 3., 4., 5.]] * 3)
        y = x.copy()
        y.iloc[1] *= -1
        y.iloc[2] = 0.1
        stats = daily_ic(x, y, x.notna())
        for key in ["ic", "rank_ic"]:
            np.testing.assert_allclose(stats[key], [1., -1., np.nan])
            s = ic_summary(stats[key])
            self.assertEqual(s["days"], 2)
            self.assertAlmostEqual(s["positive"], 0.5)
            self.assertAlmostEqual(s["ir"], 0)
        self.assertTrue(daily_ic(x * 0, y, x.notna()).ic.isna().all())
        self.assertTrue(pd.isna(ic_summary(pd.Series([1., 1.]))["ir"]))

    def test_ties_and_coverage(self):
        x = pd.DataFrame([[1., 2., 2., 4., 5., np.nan]])
        y = pd.DataFrame([[0., 0.1, 0.1, 0.2, 0.3, 0.4]])
        stats = daily_ic(x, y, y.notna())
        self.assertAlmostEqual(stats.rank_ic[0], 1)
        self.assertAlmostEqual(stats.coverage[0], 5 / 6)
        bucket = assign_groups(x, 5)
        self.assertEqual(bucket.iloc[0, 1], bucket.iloc[0, 2])
        g = group_returns(bucket, y, 5)
        self.assertAlmostEqual(g.spread[0], 0.3)
        self.assertTrue(pd.isna(g.Q2[0]))
        self.assertTrue(assign_groups(x, 6).isna().all().all())

    def test_no_future_leakage(self):
        data = self.load()
        for fn in [momentum, volatility]:
            before = analyze_factor(fn(data, 2), data, [1, 2], 3)
            data.close.iloc[5:] *= 2
            data.open.iloc[5:, 0] = np.nan
            after = analyze_factor(fn(data, 2), data, [1, 2], 3)
            pd.testing.assert_frame_equal(before.factor.iloc[:5], after.factor.iloc[:5])
            pd.testing.assert_frame_equal(before.bucket.iloc[:5], after.bucket.iloc[:5])
            self.assertEqual(after.ic.loc[(1, self.dates[4]), "n_pair"], 5)
            self.assertEqual(after.bucket.iloc[4].count(), 6)
            data = self.load()

    def test_periods_and_save(self):
        data = self.load()
        for fn in [momentum, volatility]:
            result = analyze_factor(fn(data, 2), data, [1, 2], 3)
            self.assertEqual(result.ic.groupby(level=0).n_pair.sum().tolist(), [30, 24])
            folder = result.save(self.root / "out")
            self.assertNotEqual(folder, result.save(self.root / "out"))
            for key in ["factor", "ic", "group_returns"]:
                saved = pd.read_parquet(folder / f"{key}.parquet")
                pd.testing.assert_frame_equal(saved, getattr(result, key))
            self.assertEqual(json.loads((folder / "config.json").read_text(encoding="utf-8")), result.config)
            self.assertEqual((folder / "summary.txt").read_text(encoding="utf-8").strip(), result.report())

    def test_invalid_settings(self):
        data = self.load()
        with self.assertRaises(ValueError):
            momentum(data, -1)
        with self.assertRaises(ValueError):
            volatility(data, 1)
        with self.assertRaises(ValueError):
            analyze_factor(momentum(data, 2), data, [1, 1])
        with self.assertRaises(ValueError):
            analyze_factor(data.close.iloc[::-1], data)


if __name__ == "__main__":
    unittest.main()
