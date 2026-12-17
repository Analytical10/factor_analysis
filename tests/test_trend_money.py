import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from analysis import EvaluationMarket, monthly_schedule as schedule
from analysis.returns import scheduled_return as labels
from analysis.performance import performance, curves
from data.market import float_shares, listed_for
from data.minute import TIMES, MinuteData, merge_bars
from studies.trend_money.config import GROUPS, WARMUP
from studies.trend_money.reference import summaries
from studies.trend_money.checks import check_results
from studies.trend_money.prepare import build_cache
from studies.trend_money.run import evaluate
from studies.trend_money.factors import threshold, intraday, daily_factors, monthly_scores, composite


class TrendTests(unittest.TestCase):
    def test_threshold_and_intraday(self):
        history = [np.arange(4, dtype=float)[None, :] + 4*i for i in range(5)]
        self.assertAlmostEqual(threshold(history)[0], 17.1)
        history[0][0,0] = np.nan
        self.assertTrue(np.isnan(threshold(history)[0]))
        c = np.array([[1., 2., 3., 4.]] * 2)
        v = np.array([[1., 2., 3., 5.]] * 2)
        a = v*c + .1
        r = intraday(c,v,a,np.array([1., 5.]))
        self.assertEqual(r.trend_minutes[0], 3)
        self.assertEqual(r.trend_net[0], -3)
        self.assertEqual(r.all_net[0], -5)
        self.assertAlmostEqual(r.price[0], (33.3/10)/(34.4/11)-1)
        self.assertTrue(np.isnan(r.price[1]) and np.isnan(r.trend_net[1]))
        self.assertEqual(intraday(c*0+9.99,v,a,np.zeros(2)).trend_net[0], 0)
        self.assertEqual(float_shares(pd.Series([200]),pd.Series([10]))[0], 200000)

    def test_daily_factors(self):
        # 日度净量除以流通股本。即使当天无法计算股本，相对均价仍然有效。
        daily_features = {
            "price": pd.DataFrame([[.01, -.02]]),
            "all_net": pd.DataFrame([[200, 100]]),
            "trend_net": pd.DataFrame([[-50, 30]]),
        }
        daily = daily_factors(daily_features, pd.DataFrame([[10000, np.nan]]))
        pd.testing.assert_frame_equal(daily["price"], daily_features["price"])
        np.testing.assert_allclose(daily["all_support"], [[.02, np.nan]])
        np.testing.assert_allclose(daily["trend_support"], [[-.005, np.nan]])

    def test_minute_alignment(self):
        date = np.datetime64("2020-01-02")
        ts = date + TIMES.astype("timedelta64[m]")
        values = np.arange(1.,242)
        result = merge_bars(ts[::-1], (np.zeros(241,dtype=int),pd.Index(["A"])),
                            values[::-1],values[::-1],values[::-1]*3,date)
        self.assertIsInstance(result, MinuteData)
        self.assertEqual(result.codes.tolist(), ["A"])
        self.assertEqual(result.skipped, 0)
        self.assertEqual((result.close[0, 0], result.volume[0, 0], result.amount[0, 0]), (2, 3, 9))
        # 已有脚本仍可按原顺序解包。
        codes,c,v,a,excluded = result
        self.assertEqual((len(codes),c.shape[1],excluded), (1,240,0))
        self.assertEqual((c[0,0],v[0,0],a[0,0]),(2,3,9))
        self.assertEqual(v.sum(),values.sum())
        ts[0] = ts[1]
        self.assertEqual(merge_bars(ts,(np.zeros(241,dtype=int),pd.Index(["A"])),
                                   values,values,values,date)[-1],1)

    def test_cache_and_future_minutes(self):
        days = pd.bdate_range("2020-01-02",periods=8)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for i,d in enumerate(days):
                frame = pd.DataFrame(dict(ts=d+pd.to_timedelta(TIMES,unit="m"),symbol="000001.SZ",
                                          Close=10.,Volume=np.arange(241.)+i,Turnover=100.))
                path = root / f"{d:%Y%m%d}.parquet"
                frame.to_parquet(path)
            def run():
                return build_cache(root,days,root/"cache",workers=2)
            paths = run()
            ref = pd.read_parquet(paths[5])
            past = np.array([np.arange(241.)+i for i in range(5)])
            past[:,1] += past[:,0]
            self.assertAlmostEqual(ref.threshold.iloc[0],np.quantile(past[:,1:],.90))
            self.assertEqual(paths,run())
            frame.assign(Volume=100000.).to_parquet(path)
            updated = run()
            self.assertEqual(paths[:-1],updated[:-1])
            self.assertNotEqual(paths[-1],updated[-1])
            pd.testing.assert_frame_equal(ref,pd.read_parquet(updated[5]))

    def test_calendar_and_labels(self):
        days = pd.DatetimeIndex(["2024-03-29","2024-04-01","2024-04-30","2024-05-06","2024-05-07"])
        cal = schedule(days, warmup=1)
        self.assertEqual(cal.index.tolist(), [days[0],days[2]])
        self.assertTrue((cal.buy > cal.index).all())
        self.assertEqual(cal.sell.iloc[0],days[3])
        op = pd.DataFrame({"A":[2,10,1,11,3], "B":[2,8,1,np.nan,4]},index=days)
        f = labels(op,cal)
        self.assertAlmostEqual(f.A.iloc[0],.1)
        self.assertTrue(f.B.isna().all() and f.iloc[-1].isna().all())
        x = pd.DataFrame({"A":[1.]*60,"B":[np.nan]+[1.]*59})
        self.assertEqual(listed_for(x, x.index, 60).sum().to_dict(),{"A":1,"B":0})

    def test_orthogonality_and_no_lookahead(self):
        rng = np.random.default_rng(37)
        days = pd.bdate_range("2023-01-02",periods=130)
        cal = schedule(days, warmup=WARMUP)
        dates = cal.index
        def matrix(index):
            return pd.DataFrame(rng.normal(size=(len(index),40)),index=index)
        daily = {key:matrix(days) for key in ("price","trend_support","all_support")}
        mv = np.exp(matrix(dates))
        ind = matrix(dates).gt(0).astype(int)+1
        op = np.exp(matrix(days))
        pool = op.gt(0)
        scores = monthly_scores(daily,pool,mv,ind)
        buckets, results = evaluate(scores, EvaluationMarket(op, pool), cal)
        checks = check_results(scores,mv,ind,pool,cal,results)
        self.assertEqual(len(checks),3*len(cal))
        for key,frame in scores.items():
            self.assertLess((frame*np.log(mv)).sum(axis=1).abs().max(),1e-10)
            self.assertLess(frame.where(ind==1).sum(axis=1).abs().max(),1e-10)
        expected = (scores["trend_support"].div(scores["trend_support"].std(axis=1,ddof=0),axis=0)
                    - scores["price"].div(scores["price"].std(axis=1,ddof=0),axis=0))
        np.testing.assert_allclose(scores["composite"],expected,atol=1e-12)
        cutoff = dates[1]
        for x in daily.values():
            x.loc[days>cutoff] *= -10
        mv.loc[dates>cutoff] *= 5
        ind.loc[dates>cutoff] = 1
        op.loc[days>cutoff,0] = np.nan
        pool.loc[days>cutoff,0] = False
        later = monthly_scores(daily,pool,mv,ind)
        later_buckets, _ = evaluate(later, EvaluationMarket(op, pool), cal)
        for key in scores:
            pd.testing.assert_frame_equal(scores[key].loc[:cutoff],later[key].loc[:cutoff])
            pd.testing.assert_frame_equal(buckets[key].loc[:cutoff],later_buckets[key].loc[:cutoff])
        np.testing.assert_allclose(results["price"].spread, results["price"].Q1-results["price"].Q5)
        self.assertTrue((results["composite"].sell>results["composite"].buy).all())
        self.assertEqual(len(results["price"]),len(cal)-1)

    def test_metrics(self):
        frame = pd.DataFrame({q:[0.,0.] for q in GROUPS})
        frame = frame.assign(ic=[.01,.03],rank_ic=[-.02,-.01],coverage=1.,spread=[-.1,.2])
        m = performance(frame)
        self.assertAlmostEqual(m["annual"],1.08**6-1)
        self.assertAlmostEqual(m["mdd"],.1)
        self.assertAlmostEqual(m["icir"],np.sqrt(24))
        self.assertAlmostEqual(m["win"],.5)
        self.assertAlmostEqual(curves(frame).spread.iloc[-1],1.08)

    def test_shared_zscore_and_ties(self):
        p = pd.DataFrame([[1.,3.,80.],[1.,1.,1.]])
        v = pd.DataFrame([[9.,5.,np.nan],[1.,2.,3.]])
        z = composite(p,v)
        np.testing.assert_allclose(z.iloc[0],[2.,-2.,np.nan])
        self.assertTrue(z.iloc[1].isna().all())

    def test_sample_boundary(self):
        cal = schedule(pd.bdate_range("2024-02-01","2024-08-01"), warmup=1).iloc[:-1].copy()
        for key in GROUPS + ["ic","rank_ic","coverage","spread"]:
            cal[key] = np.arange(len(cal)) / 100
        summary, years = summaries({"composite":cal})
        self.assertEqual(summary.loc[("overlap","composite"),"months"],2)
        self.assertEqual(summary.loc[("extension","composite"),"months"],3)
        self.assertEqual(summary.loc[("post_release","composite"),"months"],2)
        self.assertEqual(years.loc[("composite",2024,"overlap"),"months"],2)
