"""生成可离线阅读的中文报告。图和样式嵌入 HTML。"""
from base64 import b64encode
from html import escape
from pathlib import Path
import os
import sys

# 直接调用 Miniforge 解释器时不会执行 conda activate，绘图依赖的 MKL 需要此路径。
_bin = Path(sys.prefix) / "Library" / "bin"
if os.name == "nt" and _bin.is_dir():
    os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from .monthly import NAMES, METRICS, GROUPS, PAPER, PAPER_YEAR, curves, summaries

SAMPLES = dict(overlap="研报重叠期", extension="样本结束后", post_release="正式发布后", full="全部持有月")
PCT = {"annual","vol","win","mdd","coverage",*GROUPS}
LABELS = {**METRICS,"months":"月数","coverage":"覆盖率",**{q:q for q in GROUPS}}


def fmt(value,key,sign=False):
    if pd.isna(value):
        return "—"
    spec = ".2%" if key in PCT else ".0f" if key=="months" else ".3f" if key in ("ic","rank_ic") else ".2f"
    return format(value, ("+" if sign else "") + spec)


def table(frame, fields, title="因子", signed=False):
    head = "".join(f"<th>{LABELS[k]}</th>" for k in fields)
    rows = []
    for name,row in frame.iterrows():
        cells = "".join(f"<td>{fmt(row[k],k,signed)}</td>" for k in fields)
        rows.append(f"<tr><th>{escape(str(NAMES.get(name,name)))}</th>{cells}</tr>")
    return f'<div class="scroll"><table><thead><tr><th>{title}</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def figure(folder, name, t):
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ["Microsoft YaHei","SimHei","Noto Sans CJK SC","SimSun"] if f in available), "DejaVu Sans")
    with plt.rc_context({"font.family":font,"axes.unicode_minus":False,"font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#d3dfe3",
                         "axes.titleweight":"bold","axes.titlecolor":"#14344b","ytick.color":"#526679",
                         "xtick.color":"#526679"}):
        fig, axes = plt.subplots(2,2,figsize=(12,5.9),layout="constrained")
        c = curves(t)
        x = np.arange(len(t)+1)
        series = [GROUPS,["spread"],["cum_ic","cum_rank_ic"],["drawdown"]]
        colors = [["#b25037","#dc9d59","#899aa9","#43929a","#153e6c"],
                  ["#006e69"],["#244878","#0c9881"],["#b25037"]]
        titles = ["五组净值  ·  Q1 低分，Q5 高分","多空净值  ·  "+("Q1 − Q5" if name=="price" else "Q5 − Q1"),
                  "累计 IC  ·  保留原始方向","多空回撤  ·  月频"]
        ticks = np.unique(np.linspace(1,len(t),min(6,len(t)),dtype=int))
        for j,ax in enumerate(axes.flat):
            ax.set_title(titles[j],loc="left",pad=11)
            ax.grid(axis="y",color="#e4eaee",lw=.7)
            ax.set_axisbelow(True)
            ax.set_xlim(0,len(t))
            ax.set_xticks(ticks,t.month.iloc[ticks-1],fontsize=8)
            for key,color in zip(series[j],colors[j]):
                y = np.r_[1 if j < 2 else 0, c[key].values]
                if j == 3:
                    ax.fill_between(x,y,0,color=color,alpha=.16)
                    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=1))
                ax.plot(x,y,color=color,lw=1.65,label={"cum_ic":"IC","cum_rank_ic":"RankIC"}.get(key,key))
            if j in (0,2):
                ax.legend(frameon=False,ncol=len(series[j]),fontsize=8,loc="upper left" if name!="price" or j==0 else "lower left")
            boundary = (t.month <= "2024-04").sum()
            if 0 < boundary < len(t):
                ax.axvline(boundary,color="#77899a",lw=1,ls="--")
        path = folder / f"{name}.png"
        fig.savefig(path,dpi=150,facecolor="white")
        plt.close(fig)
    return f'<img alt="{NAMES[name]}净值、累计 IC 与回撤" src="data:image/png;base64,{b64encode(path.read_bytes()).decode()}">'


def findings(frame):
    p, v, a, c = [frame.loc[k] for k in ("price","trend_support","all_support","composite")]
    def compare(left,right):
        return "高于" if left>right else "低于" if left<right else "等于"
    groups = c[GROUPS]
    direction = "与研报一致" if p.ic < 0 and min(v.ic,a.ic,c.ic)>0 else "存在与研报不同的方向"
    return (f"四个因子的 IC 方向{direction}。综合因子 RankIC 为 {c.rank_ic:.3f}，"
            f"{compare(c.rank_ic,max(abs(p.rank_ic),v.rank_ic))}两个子因子中较高的方向调整后 RankIC。"
            f"综合因子多空年化收益为 {c.annual:.2%}，{compare(c.annual,max(p.annual,v.annual))}两个子因子中较高的 {max(p.annual,v.annual):.2%}。"
            f"趋势净支撑量的多空年化收益为 {v.annual:.2%}，{compare(v.annual,a.annual)}全分钟对照的 {a.annual:.2%}。"
            f"综合因子的五组年化收益{'严格递增' if (np.diff(groups)>0).all() else '未严格递增'}，最高为 {groups.idxmax()} 组（{groups.max():.2%}）。")


STYLE = """
*{box-sizing:border-box}body{background:#f2f5f7;margin:0;color:#19354a;font:15px/1.8 "Microsoft YaHei",sans-serif}
main{max-width:1220px;margin:auto;padding:34px 25px}header,section{background:white;padding:28px 34px;margin:0 0 22px;border-radius:10px}
header{background:#102f47;color:white;border-top:6px solid #39aa97}h1{font-size:32px;margin:6px 0}header p{color:#def1ef}
h2{font-size:22px;margin:0 0 10px}h3{margin:20px 0 6px;color:#176b68}p{margin:8px 0 14px}
small,.note{color:#607487;font-size:13px}header small{color:#8cdccd;letter-spacing:1px}
.scroll{overflow-x:auto}table{font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse;width:100%;font-size:13px}
td,th{padding:9px 10px;text-align:right;border-bottom:1px solid #e4ebef}th:first-child{text-align:left}thead{background:#edf3f6}
tbody tr:hover{background:#e7f6f4}img{width:100%;height:auto}b{color:#0a746c}a{color:#146863;text-decoration:none;margin-right:15px}
nav{margin:0 0 18px}.focus{background:#ebf7f4;padding:14px 18px;border-left:4px solid #168879}
@media(max-width:700px){main{padding:10px}header,section{padding:16px}h1{font-size:24px}}
@media print{body{background:white}section,header{break-inside:avoid}main{padding:0}nav{display:none}table{font-size:9px}td,th{padding:4px}}
"""


def report(folder,results,summary,years,audit):
    t = results["composite"]
    core = summary.xs("composite",level="factor")
    dates = dict(overlap=t[t.month<="2024-04"],extension=t[t.month>="2024-05"],
                 post_release=t[t.index>"2024-05-28"],full=t)
    h = ['<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
         f'<title>趋势资金交易行为 · 复现报告</title><style>{STYLE}</style><main>',
         f'<header><small>国盛证券 · 量价淘金（五）　/　复现研究</small><h1>趋势资金交易行为与下月收益</h1>'
         f'<p>{t.month.iloc[0]} 至 {t.month.iloc[-1]}　·　{len(t)} 个持有月　·　沪深 A 股　·　月末打分，次日开盘执行</p></header>',
         '<nav><a href="#summary">核心结果</a><a href="#paper">研报对照</a><a href="#samples">分段表现</a>'
         '<a href="#years">年度表现</a><a href="#figures">净值与回撤</a><a href="#audit">口径与质量</a></nav>',
         '<section id="summary"><h2>综合因子表现</h2>']
    valid = [k for k,v in dates.items() if len(v)]
    labels = {k:f"{SAMPLES[k]}　{dates[k].month.iloc[0]} 至 {dates[k].month.iloc[-1]}" for k in valid}
    h.append(table(core.loc[valid].rename(index=labels),["months","ic","rank_ic","rank_icir","annual","vol","ir","win","mdd"],"持有月"))
    if "overlap" in valid and "extension" in valid:
        a,b = core.loc["overlap"],core.loc["extension"]
        h.append(f'<p class="focus">从重叠期到延伸期，综合因子的月均 RankIC 从 <b>{a.rank_ic:.3f}</b> 变为 <b>{b.rank_ic:.3f}</b>，'
                 f'多空年化收益从 <b>{a.annual:.2%}</b> 变为 <b>{b.annual:.2%}</b>。分段年化收益相差 {(b.annual-a.annual)*100:+.2f} 个百分点。</p>')
    h.append('<p class="note">延伸期包含研报发布当月。正式发布后仅纳入 2024-05-28 以后生成的信号。分段回撤从各段初始净值 1 开始。未计交易成本、冲击和融券约束。</p></section>')
    h.append('<section id="paper"><h2>原报告与本地重叠期</h2><p>原报告全 A 股区间为 2014 年 1 月至 2024 年 4 月。两组数据的时间和股票池不同，差值同时包含样本与实施口径影响。</p>')
    h.append('<h3>研报原值 · 图表 5、7</h3>'+table(PAPER,list(METRICS)))
    if "overlap" in valid:
        local = summary.loc["overlap"].reindex(list(NAMES))
        h.append('<h3>本地重叠期</h3>'+table(local,list(METRICS)))
        h.append('<h3>本地减研报</h3>'+table(local-PAPER,list(METRICS),signed=True))
        h.append('<p class="note">百分比列的差值按百分点理解。最大回撤按正数展示，差值越小表示回撤越浅。</p>')
    h.append('</section><section id="samples"><h2>四因子分段检验</h2>')
    for k in valid:
        frame = summary.loc[k].reindex(list(NAMES))
        h.append(f'<h3>{labels[k]}</h3>')
        if k != "overlap":
            h.append(table(frame,list(METRICS)))
        h.append(table(frame,["coverage",*GROUPS],"分组年化收益"))
        h.append(f"<p>{findings(frame)}</p>")
    h.append('</section><section id="years"><h2>综合因子年度表现</h2>')
    ann = years.loc["composite"].sort_index(level="year",sort_remaining=False)
    ann.index = [f"{year} · {SAMPLES[segment]}" for year,segment in ann.index]
    h.append(table(ann,["months","Q1","Q5","annual","vol","ir","win","mdd"],"本地持有年"))
    h.append('<h3>图表 8 同年份参考</h3>'+table(PAPER_YEAR,list(PAPER_YEAR.columns),"研报年份"))
    h.append('<p class="note">2020 年本地从 3 月起算，研报含 1 至 2 月。2024 年按研报截止日分段，研报年度数据截至 4 月。短区间也按复利年化。</p></section>')
    h.append('<section id="figures"><h2>分组、多空及 IC 路径</h2><p class="note">横轴按持有月份排列，虚线标记 2024 年 4 月末的样本分界。每期多空收益取两组收益之差后按月复利。累计 IC 为月度相关系数累加。</p></section>')
    for name in ["composite","price","trend_support","all_support"]:
        h.append(f"<section><h2>{NAMES[name]}</h2>{figure(folder,name,results[name])}</section>")
    n = int(audit.amount_checked.sum())
    bad = int(audit.amount_diff_gt_1pct.sum())
    missing = sum((t[q+"_size"]-t[q+"_n"]).sum() for q in GROUPS)
    total = sum(t[q+"_size"].sum() for q in GROUPS)
    h.append(f"""<section id="audit"><h2>复现口径与数据质量</h2>
    <p>本地分钟数据从 {audit.index[0]:%Y-%m-%d} 至 {audit.index[-1]:%Y-%m-%d}，共 {len(audit):,} 个交易日。
    只覆盖沪深市场。上市年龄以历史复权日线首次有效收盘日起算，至少 60 个交易日。{int(audit.st_known.sum())} 天有 ST 标记，其余天保留未知 ST 状态股票。</p>
    <p>09:25 的量额并入 09:30。前五个交易日共 1,200 个分钟成交量取线性 90% 分位数，当日严格超过阈值才算趋势资金。
    用成交额除以成交量计算 VWAP，净支撑量以各自分钟收盘价算术均值为界，低于均值的成交量减去高于均值的成交量，除以流通股本。流通市值按万元转元后除以当日未复权末价。</p>
    <p>月末取连续 20 个有效交易日的均值，分别对中信一级行业和总市值自然对数做等权回归。共同样本按截面标准化，综合分数为净支撑量 z 值减相对均价 z 值。无额外缩尾。
    原始日度综合值仅供诊断，正式回测只用中性化后的月度合成值。</p>
    <p>月末 T 日收盘后打分。T+1 开盘买入，下个月末之后首个交易日开盘卖出。研报没有披露实际成交时点。
    例如 2024-03-29 的信号于 04-01 开盘买入，05-06 开盘卖出，归属 4 月，退出日跨越研报截止日。
    各组等权，未来开盘价缺失只影响标签，不改分组。综合因子共 {int(total):,} 个股票月，其中缺标签 {int(missing):,} 个，占 {missing/max(total,1):.3%}。</p>
    <p>分钟异常或整日无有效成交共剔除 {int(audit.bad_bars.sum()):,} 个股票日，无法匹配日线代码 {int(audit.unmatched.sum()):,} 个。
    核对 {n:,} 个股票日的分钟与日线成交额，偏差超过 1% 的有 {bad:,} 个，保留并记录。
    有阈值但无趋势成交 {int(audit.no_trend.sum()):,} 个股票日。月末池内缺行业 {int(audit.industry_missing.sum()):,} 个股票月。</p>
    <p>IC 与 RankIC 分别为 Pearson 和 Spearman 相关系数，年化 ICIR 为月均值除以月样本标准差再乘 √12。多空年化收益使用几何复利，年化波动使用月样本标准差乘 √12，信息比率为两者之比。回撤只按月末调仓净值计算。历史表现不代表未来收益。</p>
    <p class="note">来源为国盛证券 2024-05-28《基于趋势资金日内交易行为的选股因子》及本地共享盘行情。详细时间表、覆盖率、缺失值、原始分数及参数见同目录数据文件。</p></section></main></html>""")
    (folder/"report.html").write_text("".join(h),encoding="utf-8")


def regenerate(folder):
    folder = Path(folder)
    frame = pd.read_parquet(folder/"monthly.parquet")
    results = {k:frame.loc[k] for k in NAMES}
    audit = pd.read_csv(folder/"quality.csv",index_col=0,parse_dates=True)
    report(folder,results,*summaries(results),audit)
