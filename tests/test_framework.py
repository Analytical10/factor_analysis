"""通用能力的离线回归测试，使用与任何研报都无关的模拟因子。"""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis import EvaluationMarket, analyze_factor, evaluate_factor, monthly_schedule
from analysis.group import assign_groups
from analysis.performance import annual, performance
from analysis.returns import scheduled_return
from data.cache import build_minute_cache
from processing import combine_factors, neutralize, rolling_mean, zscore


class FrameworkTests(unittest.TestCase):
    def setUp(self):
        # 每月保留三个交易日，让月度持有期恰好等于三个交易日。
        dates = pd.DatetimeIndex([f"2024-{month:02}-{day:02}"
                                  for month in range(1, 6) for day in (1, 2, 3)], name="date")
        rng = np.random.default_rng(123)
        self.op = pd.DataFrame(rng.uniform(8, 12, (len(dates), 12)), index=dates)
        self.score = self.op.pct_change(fill_method=None)
        self.eligible = self.op.gt(0)
        self.eligible.iloc[2, 0] = False
        self.op.iloc[6, 1] = np.nan
        self.market = EvaluationMarket(self.op, self.eligible)
        self.cal = monthly_schedule(dates)

    def test_same_labels_same_results(self):
        with patch("analysis.research.assign_groups", wraps=assign_groups) as group:
            daily = analyze_factor(self.score, self.market, [1, 3], 3)
            group.assert_called_once()
        monthly = analyze_factor(self.score, self.market, groups=3, frequency="monthly")
        dates = self.cal.index
        future = scheduled_return(self.op, self.cal)
        custom = evaluate_factor(self.score.loc[dates], future, self.eligible.loc[dates], groups=3)
        for key in ("ic", "group_returns"):
            table = getattr(monthly, key)
            pd.testing.assert_frame_equal(getattr(custom, key), table)
            pd.testing.assert_frame_equal(getattr(daily, key).loc[3].loc[dates], table, check_names=False)
        self.assertEqual(len(monthly.settled()), len(dates) - 1)
        self.assertEqual(monthly.bucket.iloc[-1].count(), 12)
        self.assertEqual(monthly.ic.n_pair.iloc[0], 10)
        self.assertEqual(monthly.ic.n_pair.iloc[-1], 0)
        self.assertIn("月度调仓", monthly.report())
        with TemporaryDirectory() as root:
            folder = monthly.save(root)
            pd.testing.assert_frame_equal(pd.read_parquet(folder / "monthly.parquet"), monthly.settled())

    def test_direction_and_alignment(self):
        score = self.score.loc[self.cal.index].copy()
        score.attrs["name"] = "independent_example"
        market = EvaluationMarket(self.op, self.eligible.loc[score.index])
        def run(direction):
            return analyze_factor(score, market, groups=3, direction=direction,
                                  frequency="monthly", calendar=self.cal)
        pos, neg = run(1), run(-1)
        for key in ("factor", "bucket", "ic"):
            pd.testing.assert_frame_equal(getattr(pos, key), getattr(neg, key))
        expected = pos.group_returns.copy()
        expected["spread"] *= -1
        pd.testing.assert_frame_equal(expected, neg.group_returns)
        with self.assertRaises(ValueError):
            run(0)
        with self.assertRaises(ValueError):
            evaluate_factor(self.score, self.op.iloc[::-1], self.eligible)
        with self.assertRaises(ValueError):
            evaluate_factor(self.score, self.op, self.eligible.iloc[:, ::-1])
        with self.assertRaises(ValueError):
            scheduled_return(self.op, self.cal.assign(buy=self.cal.index))

    def test_preprocessing(self):
        x = pd.DataFrame([[1., 3., 20.], [1., 1., 1.], [2., np.nan, 0.]])
        y = pd.DataFrame([[8., 4., np.nan], [0., 1., 2.], [1., 3., 5.]])
        combined = combine_factors({"x": x, "y": y}, {"x": 2, "y": -1})
        np.testing.assert_allclose(combined.iloc[0], [-3., 3., np.nan])
        self.assertTrue(zscore(x).iloc[1].isna().all())
        self.assertTrue(rolling_mean(x, 2).iloc[0].isna().all())
        self.assertTrue(pd.isna(rolling_mean(x, 2).iloc[2, 1]))
        # 行业内残差和为零，且与对数市值正交，可直接验证回归结果。
        industry = pd.DataFrame([[1, 1, 1, 2, 2, 2, 2]])
        size = pd.DataFrame([[1., 2., 3., 4., 5., 6., 7.]])
        expected = pd.DataFrame([[1., -2., 1., -1., 2., -1., np.nan]])
        raw = 3 * industry + 2 * size + expected.fillna(100.)
        resid = neutralize(raw, market_cap=np.exp(size), industry=industry, eligible=expected.notna())
        np.testing.assert_allclose(resid, expected, atol=1e-12)

    def test_annualization(self):
        t = analyze_factor(self.score, self.market, frequency="monthly", groups=3).settled()
        self.assertAlmostEqual(annual(t.spread, 4), (1 + t.spread).prod() ** (4 / len(t)) - 1)
        self.assertAlmostEqual(performance(t, 4)["vol"], t.spread.std() * 2)

    def test_cache_dependency_window(self):
        days = pd.bdate_range("2024-01-01", periods=8)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            files = [root / f"{d:%Y%m%d}.parquet" for d in days]
            for i, path in enumerate(files):
                path.write_text(str(i))
            def compute(day, history):
                return pd.DataFrame({"value": [day + sum(history)]})
            def run():
                return build_minute_cache(root, days, compute=compute, lookback=2,
                                          cache=root / "cache", workers=2)
            with patch("data.cache.read_minutes", side_effect=lambda p: int(p.read_text())) as reader:
                initial = run()
                reader.reset_mock()
                self.assertEqual(initial, run())
                reader.assert_not_called()
                files[3].write_text("100")
                changed = run()
                self.assertEqual([i for i in range(8) if initial[i] != changed[i]], [3, 4, 5])
                self.assertEqual(pd.read_parquet(changed[5]).value.iloc[0], 109)
                self.assertEqual(pd.read_parquet(initial[5]).value.iloc[0], 12)

    def test_framework_import_boundaries(self):
        root = Path(__file__).resolve().parents[1]
        for package in ("analysis", "processing.py", "factors", "data"):
            forbidden = {"studies", "run_trend_money"}
            if package == "data":
                forbidden.add("factors")
            source = root / package
            paths = [source] if source.is_file() else source.rglob("*.py")
            for path in paths:
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.Import):
                        imports = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        imports = [node.module]
                    else:
                        continue
                    for name in imports:
                        self.assertNotIn(name.split(".")[0], forbidden, str(path))
