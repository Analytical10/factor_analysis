"""离线对照报告与统一坐标的分组收益曲线。"""
from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from analysis.plotting import plt, font_manager, plot_monthly
from .config import GROUPS, LAST_PAPER_MONTH, LOOKBACK
from .report import STYLE
from .seasonality import VERSIONS, TOP, SECOND, GAP, WINS

TITLES = {"V0":"原始成交量", "V1":"剔除开收盘"}
SCOPES = {"native":"各版有效股票", "common":"两版共同股票"}
COLORS = plt.cm.viridis(np.linspace(.1, .9, len(GROUPS)))
V_COLORS = ["#223E61", "#B4512E"]
INK, MUTE, GRID = "#162F47", "#52697D", "#E1E8EE"
SECTIONS = {"full":"全部持有月","overlap":"研报样本内","extension":"研报样本结束后","post_release":"研报发布后"}
FONT = next((name for name in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","SimSun")
             if name in {x.name for x in font_manager.fontManager.ttflist}), "DejaVu Sans")


def set_axis(ax,t):
    n = len(t)
    ticks = [0] + [i for i,d in enumerate(t.buy) if d.month==1 and i>=6 and n-i>=7] + [n]
    labels = [f"{t.buy.iloc[i]:%Y-%m}" if i==0 else f"{t.buy.iloc[i]:%Y}" for i in ticks[:-1]]
    ax.set_xticks(ticks, labels+[f"{t.sell.iloc[-1]:%Y-%m}"])
    ax.set_xlim(0,n)
    ax.grid(axis="y",color=GRID,lw=.8)
    ax.tick_params(length=0,pad=6,colors=MUTE,labelsize=9)
    ax.spines[:].set_visible(False)
    ax.axhline(1,c="#95A4B0",ls="--",lw=.85,zorder=1)
    ax.set_axisbelow(True)


def export(fig,path,preview=False):
    fig.savefig(path,dpi=175,facecolor="white")
    if preview:
        fig.savefig(path.with_name("preview.png"),dpi=90,facecolor="white")
    plt.close(fig)


def charts(dst,scope,monthly,summary):
    t = monthly.loc["V0"]
    nav = {k:(1+monthly.loc[k][GROUPS+["spread"]]).cumprod() for k in VERSIONS}
    caption = (f"{t.buy.iloc[0]:%Y.%m.%d} – {t.sell.iloc[-1]:%Y.%m.%d}   /   "
               f"{len(t)} 个已平仓月   /   {SCOPES[scope]}   /   月末分组，次日开盘等权调仓，未扣费")
    with plt.rc_context({"font.family":FONT, "font.size":10, "text.color":INK,"axes.unicode_minus":False}):
        fig,axes = plt.subplots(1,2,figsize=(14,6.1),sharey=True)
        fig.subplots_adjust(left=.064,right=.97,bottom=.16,top=.69,wspace=.145)
        fig.text(.057,.915,"趋势资金净支撑量  /  分组累计净值",fontsize=21,weight="bold")
        fig.text(.057,.847,caption,fontsize=11,color=MUTE)
        for k,ax in zip(VERSIONS,axes.flat):
            s = summary.loc[k]
            set_axis(ax,t)
            ax.tick_params(labelleft=True)
            ax.set_title(f"{k}   {TITLES[k]}",loc="left",pad=13,weight="bold",fontsize=14,color=INK)
            ax.set_title(f"{TOP} 年化 {s[TOP]:.2%}     {TOP} − {SECOND}  {100*s[GAP]:+.2f} 个百分点",
                         loc="right",fontsize=9.5,pad=14,color=MUTE)
            for i,q in enumerate(GROUPS):
                ax.plot(np.r_[1.,nav[k][q]],lw=2.05 if q in ('Q1', TOP) else 1.5,
                        color=COLORS[i],label=q,zorder=5 if q==TOP else 3)
            ax.margins(y=.07)
        fig.legend(axes.flat[0].lines[1:],["Q1  低分", *GROUPS[1:-1], TOP+"  高分"],
                   ncol=len(GROUPS),loc="upper center",bbox_to_anchor=(.5,.836),frameon=False,
                   handlelength=2,handletextpad=.6,columnspacing=1.55,fontsize=10.5)
        fig.text(.057,.035,f"净值从 1 开始。图中 {TOP} − {SECOND} 为两组几何年化收益之差。",color=MUTE,fontsize=9)
        export(fig,dst/"groups.png",preview=(scope=="native"))

        fig,axes = plt.subplots(1,2,figsize=(14,5.6))
        fig.subplots_adjust(left=.059,right=.97,top=.73,bottom=.13,wspace=.15)
        fig.text(.057,.91,"两版净值对照",fontsize=20,weight="bold")
        fig.text(.057,.84,caption,fontsize=10.5,color=MUTE)
        for ax,field,title in zip(axes,[TOP,"spread"],[f"最高分组  ·  {TOP}",f"多空组合  ·  每月 {TOP} 减 Q1"]):
            set_axis(ax,t)
            ax.set_title(title,loc="left",fontsize=13,weight="bold",color=INK,pad=11)
            for k,color in zip(VERSIONS,V_COLORS):
                ax.plot(np.r_[1.,nav[k][field]],label=k+" "+TITLES[k],color=color,lw=1.9)
        fig.legend(axes[0].lines[1:],[k+" "+TITLES[k] for k in VERSIONS],loc="upper right",
                   bbox_to_anchor=(.975,.992),frameon=False,ncol=2,fontsize=10.5,columnspacing=1.35)
        export(fig,dst/"comparison.png")
        for k in VERSIONS:
            plot_monthly(monthly.loc[k],dst/f"{k}.png",boundary=int((t.month<=LAST_PAPER_MONTH).sum()))


def image(path,title):
    data = b64encode(path.read_bytes()).decode("ascii")
    return f'<img loading="lazy" alt="{escape(title)}" src="data:image/png;base64,{data}">'


def table(head,rows):
    th = "".join(f"<th>{escape(k)}</th>" for k in head)
    body = "".join("<tr>"+"".join(f"<td>{escape(str(val))}</td>" for val in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def pct(x):
    return f"{x:.2%}"


def keyname(k):
    return k+" "+TITLES[k]


def summary_table(s):
    return table(["版本","覆盖率","RankIC","年化 RankICIR","多空年化","比 V0 (百分点)","多空 IR","最大回撤","月胜率",f"{TOP} 年化"],
        [[keyname(k),pct(r.coverage),f"{r.rank_ic:.4f}",f"{r.rank_icir:.2f}",pct(r.annual),
          f"{100*r.delta_annual:+.2f}" if k!="V0" else "—", f"{r.ir:.2f}",pct(r.mdd),pct(r.win),pct(r[TOP])]
         for k,r in s.iterrows()])


def group_table(s):
    return table(["版本",*GROUPS,f"{TOP} − {SECOND} (百分点)",f"{TOP} 胜 {SECOND} 月数","年化严格递增"],
        [[keyname(k),*[pct(r[q]) for q in GROUPS],f"{100*r[GAP]:+.2f}",f"{int(r[WINS])} / {int(r.months)}",
          "是" if r.increasing else "否"] for k,r in s.iterrows()])


def interval_table(frame):
    def value(k,field):
        row = frame.loc[(k,field)]
        fmt = (lambda x:f"{x:+.4f}") if field=="rank_ic" else (lambda x:f"{x*100:+.2f}")
        return f"{fmt(row.delta)}  [{fmt(row.lo95)}, {fmt(row.hi95)}]"
    return table(["相对 V0","RankIC 差","多空年化差 (百分点)",f"{TOP} 年化差 (百分点)"],
                 [[keyname(k),*[value(k,f) for f in ["rank_ic","spread",TOP]]] for k in VERSIONS[1:]])


def report(folder):
    folder = Path(folder)
    s = pd.read_parquet(folder/"native"/"summary.parquet").loc["full"]
    head = s.loc["V0"]
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>净支撑量 · V0 与 V1 趋势分钟对照</title><style>{STYLE}details{{margin:14px 0}}summary{{cursor:pointer;color:#176b68;font-weight:bold}}td:first-child{{font-weight:600}}</style><main>',
            '<header><small>沪深 A 股　 /　趋势资金研究</small><h1>筛选趋势分钟如何影响净支撑量</h1>',
            f'<p>持有月 {head.first_month} 至 {head.last_month}　·　{int(head.months)} 个月　·　{len(GROUPS)} 组等权，按月调仓，未扣交易费用</p></header>',
            '<nav><a href="#native">各版有效股票</a><a href="#common">共同股票</a><a href="#method">计算口径</a></nav>']
    for scope, label in SCOPES.items():
        dst = folder/scope
        monthly = pd.read_parquet(dst/"monthly.parquet")
        summary = pd.read_parquet(dst/"summary.parquet")
        s = summary.loc["full"]
        paired = pd.read_parquet(dst/"paired.parquet").set_index(["version","metric"])
        charts(dst,scope,monthly,s)
        note = ("每版使用原研究股票池中该版因子有效的股票。剔除开收盘后，部分股票当天没有入选分钟，可能降低覆盖率。"
                if scope=="native" else "每个信号日先取两版有效股票的交集，再分别做中性化、分组和回测。覆盖率仍以原研究股票池为分母。")
        html.extend([f'<section id="{scope}"><h2>{label}</h2><p>{note}</p>',summary_table(s),
                     f'<p class="note">多空收益按每月 {TOP} 减 Q1 后复利计算。IR 为多空年化收益除以年化波动，最大回撤按月末多空净值计算。</p>',
                     image(dst/"groups.png",label+"分组净值"),'<h3>各组几何年化收益</h3>',group_table(s),
                     image(dst/"comparison.png",label+"最高分组与多空净值"),
                     '<h3>相对原版的变化与 95% 区间</h3>',interval_table(paired),
                     '<p class="note">V1 与 V0 按月份配对，以连续 6 个月为一块，循环有放回重抽 5,000 次，展示第 2.5 和第 97.5 百分位。区间用于描述历史样本中的不确定性，未做多重检验调整。</p>'])
        for part in ["overlap","extension","post_release"]:
            if part not in summary.index.get_level_values(0):
                continue
            a = summary.loc[part]
            h = a.loc["V0"]
            html.extend([f"<details><summary>{SECTIONS[part]}　{h.first_month} 至 {h.last_month} · {int(h.months)} 个月</summary>",
                         summary_table(a),group_table(a),"</details>"])
        for k in VERSIONS:
            html.extend([f"<details><summary>{keyname(k)} · 分组净值、累计 IC 和回撤</summary>",
                         image(dst/f"{k}.png",keyname(k)),"</details>"])
        html.append("</section>")
    diag = pd.read_parquet(folder/"minutes.parquet")
    days = diag.date.drop_duplicates().sort_values()
    diag = diag.loc[diag.date>=days.iloc[LOOKBACK]].groupby("version")[["valid","minutes","empty"]].sum()
    html.extend(['<section id="method"><h2>分钟筛选与回测口径</h2>',
                 f'<p>统计从第 {LOOKBACK + 1} 个交易日起。下表按各版可计算阈值的股票日统计，包含零入选日，未施加月末选股条件。</p>',
                 table(["版本","有效股票日","日均入选分钟","零入选日占比"],
                       [[keyname(k),f"{r.valid:,.0f}",f"{r.minutes/r.valid:.2f}",pct(r["empty"]/r.valid)] for k,r in diag.iterrows()]),
                 '<p><b>V0</b>　逐股合并前 5 个交易日的 1,205 条成交量，严格超过线性 90% 分位数才入选。</p>',
                 '<p><b>V1</b>　沿用 V0 阈值，排除当日 09:25、09:30–09:39 和 14:50–14:59，按剩余入选分钟重算均价。</p>',
                 '<p>各版以入选分钟收盘价的算术均值为界，用低于均值的原始成交量减去高于均值的原始成交量，除以当日流通股本。没有入选分钟则留空。历史缺失不向前补，采用连续 20 个交易日完整均值。</p>',
                 f'<p>沿用沪深股票池、满 60 个交易日、正成交、有 ST 标记时剔除 ST 的规则。月末分行业和对数总市值做等权回归，按残差由低到高分为 Q1 至 {TOP}。下月首个交易日复权开盘价买入，下一调仓日开盘卖出。只统计已平仓月。</p>',
                 '<p class="note">研报样本内截至 2024 年 4 月，样本结束后从 2024 年 5 月起，研报发布后只使用晚于 2024 年 5 月 28 日的信号。分段之间有重叠。历史回测不代表未来表现。</p></section></main></html>'])
    (folder/"report.html").write_text("".join(html),encoding="utf8")

