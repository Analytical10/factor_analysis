# 股票日线因子分析

## 趋势资金月度研究

在 `quant_env` 下执行 `python run_trend_money.py` 即可复现国盛证券《基于趋势资金日内交易行为的选股因子》核心部分。原日频研究仍由 `main.py` 启动。新机器需安装 `requirements.txt` 中的依赖。

默认从 `Z:\` 读取 2020-01-02 至 2026-12-14 的数据，可用 `--root` 指向同结构共享目录，`--start` 和 `--end` 限定含预热期的交易日，`--workers 4` 控制读取和计算线程数，`--output` 更改结果父目录。上市年龄始终从日线宽表最早的有效收盘记录起算。逐日 ST 在 2026 年起必须存在，之前可在相同目录按原格式补齐。行情目录只读。

1. `data/trend_minutes.py` 合并 09:25 与 09:30，逐股取此前 5 个交易日 1,200 条量的 90% 分位数。分钟量严格超过该值才入选。每日原始统计在 `.trend_cache/v1` 保存，文件名含当日及前五日源路径、大小和修改时间的摘要。中断后重跑同一命令。调整分钟算法时需同步升级缓存版本。日线、股本和行业每次重读。
2. `factors/trend_money.py` 计算相对 VWAP、全分钟和趋势分钟净支撑量。净量均除以流通股本。取 20 日完整窗口均值后做行业和对数总市值等权中性化，再在共同样本上合成。全分钟对照不依赖趋势分钟。停牌或个股分钟缺失不向前寻找替代交易日。
3. `analysis/monthly.py` 在月末按当日信息分五组，持有期为次月首个交易日开盘到再下月首个交易日开盘，归入买入月份。收益以复权价计算，缺成交或缺价不补。多空按月复利，相对均价为低减高，其余高减低。样本结束后从 2024 年 5 月计，正式发布后从 2024 年 6 月计。两组有重叠，不能相加。
4. 每次运行在 `results/trend_money_时间戳` 下生成独立目录。先打开 `report.html`。分组净值、累计 IC 和回撤同时保存为 PNG 和 `curves.parquet`。该图的横轴为持有月，回撤按月度净值计算。

| 结果文件 | 内容 |
|---|---|
| `daily_*.parquet` | 日度原始数据。daily_composite 仅为当日两项标准分之差的诊断值，研报没有独立的日度综合公式 |
| `factor_*.parquet`、`bucket_*.parquet`、`eligible.parquet` | 月末正式分数、组别和当日基础股票池，行是信号日，列是股票代码 |
| `schedule.csv`、`monthly.parquet` | 买卖日、每月 IC、五组收益及成员数、缺失率。最后一个未平仓信号只保留分数和时间表 |
| `summary.csv`、`yearly.csv` | 分段和逐年绩效。2024 年按研报样本边界拆分 |
| `comparison.csv`、`comparison_year.csv` | 原报告、本地实测、两者差值。2020 年本地少两个月 |
| `quality.csv`、`source_checks.csv`、`neutrality.csv` | 每日数据质量、跨年真实样本量额及股本核验、中性化后的行业均值和规模相关性 |
| `config.json`、`cache_manifest.csv` | 参数、版本、时序口径和逐日缓存清单 |

使用 `python -m unittest discover -s tests -v` 在离线环境验证计算逻辑。运行真实回测时还会复核分组计数、开平仓顺序和行业、市值暴露。

用沪深北复权日线，研究当日收盘得到的分数能否解释后续开盘到开盘的收益。只做横截面统计，不模拟下单、资金或交易成本。

## 第一次运行

在 VS Code 打开 `D:\Users\vm200\factor_analysis`，选择 `quant_env` 的 Python 解释器，打开 `main.py` 并运行。也可在 PowerShell 执行以下命令。

```powershell
Set-Location -LiteralPath 'D:\Users\vm200\factor_analysis'
$py = 'D:\Users\vm200\miniforge3\envs\quant_env\python.exe'
& $py .\main.py
& $py -m unittest discover -s tests -v
```

本机环境已具备依赖。其他机器可用 Python 3.12 在独立环境中执行 `python -m pip install -r requirements.txt`。测试使用临时合成数据，不依赖共享盘。

默认从 `Z:\stock_adj_price\data_by_date` 读取 2026-01-05 至 2026-12-14 的每日文件。若当前账户看不到映射盘，检查网络连接并把 `config.py` 的 DATA_DIR 改为有权限读取的共享目录。项目不向行情目录写入数据。新增日期后需修改结束日期。

## 从一条计算读懂代码

1. `config.py` 存放默认日期、窗口、预测期限、组数和目录。也可以直接在 `main.py` 调用时传入参数。
2. `data/loader.py` 用 PyArrow 读取 YYYY-MM-DD.parquet，校验日期和股票代码。data.open、high、low、close 是复权价格，volume、amount 沿用源数据单位，is_st 是当日标记。每张表的行是日期，列是带市场后缀的股票代码。
3. `factors/momentum.py` 用今日收盘价除以 20 个交易日前的收盘价再减 1。例如 10 元涨到 12 元，因子是 20%。`factors/volatility.py` 取连续 20 个日简单收益的样本标准差，不年化。在 main.py 中把 momentum(data, window=WINDOW) 改成 volatility(data, window=WINDOW) 就能切换。
4. `analysis/returns.py` 独立计算标签。T 日收盘打分，N 日收益为 open[T+1+N] / open[T+1] - 1。若次日开盘 12.50 元，再下一日开盘 12.75 元，1 日标签是 2%。未来收益不能传给因子。
5. `analysis/ic.py` 逐日计算 Pearson IC、平均秩上的 Pearson 相关即 Spearman Rank IC。两者都只用因子和标签成对有效的股票。常数或样本不足时留空。ICIR 为日 IC 均值除以日 IC 样本标准差，不年化，标准差为零时留空。正值比例的分母只含有效日。
6. `analysis/group.py` 逐日按分数从小到大分组。组号为 floor((平均秩 - 0.5) / 有效分数数量 × 组数) + 1。同分同组，可能出现空组。分数少于组数时不分组。每组只对有标签的成员等权平均，spread 为最高组减最低组。
7. `analysis/research.py` 将同一组分数和分组用于所有期限。`result.summary()` 打印摘要，`result.save()` 在 results 下创建按因子、窗口、时间命名的新文件夹并返回路径。

## 新增自己的因子

复制 `factors/template.py` 为 `factors/bias.py`，把模板中的空白公式换成下面这样的代码。模板未替换时只返回缺失值。

```python
def bias(data, window=20):
    # 收盘价相对过去 window 个交易日均价的偏离度
    average = data.close.rolling(window, min_periods=window).mean()
    score = (data.close / average - 1).where(data.eligible)
    score.attrs.update(name="bias", window=window)
    return score
```

在 main.py 增加 `from factors.bias import bias`，将打分那一行改为 `factor = bias(data, window=20)`。其余分析和保存步骤不变。函数必须返回与 data.close 行列完全一致的数值表。不要用负数 shift、居中窗口、向前回填或全样本均值计算历史分数。新增因子应加入 tests 中的未来行情扰动测试。

## 查看结果

| 文件 | 用途 |
|---|---|
| config.json | 数据来源、实际首尾日期、因子名称、窗口、分组和收益口径 |
| factor.parquet | 日期 × 股票的最终分数，尾部无标签时仍保留分数 |
| ic.parquet | 索引为 period、date。n_pool 为当日股票池数量，n_factor 为有效分数数量，coverage 为两者之比，n_pair 为有效分数和标签配对数，ic、rank_ic 为当日相关系数 |
| group_returns.parquet | 同一索引。Q1_size 为分组时人数，Q1_n 为有标签人数，Q1 为组均收益，其他组同理 |
| summary.txt | 各期限统计。覆盖率只平均有分数的日期。分组摘要只比较所有组都有标签的日期 |

在 main.py 中可直接查看内存结果，也可对以上文件使用 `pd.read_parquet`。例如在保存之前插入以下语句。

```python
print(result.factor.iloc[-1].dropna().nlargest(10))
print(result.bucket.iloc[-1].value_counts())
print(result.ic.xs(5, level="period").tail(10))
print(result.group_returns.xs(5, level="period").tail(10))
```

## 如何解读缺失值

- 交易日以文件目录中实际存在的日期为准。若全市场某日文件缺失，需先补齐再研究。不会自动下载交易日历。预热与未来标签均在选定区间内计算。20 日回看、N 日预测最多有交易日数减 20 再减 N+1 个可评价日。
- 沪深北股票在 T 日非 ST、成交量为正、收盘价有效时进入当天股票池。缺失 ST 标记不入池。有成交的 XD、XR、DR 仍可入池。历史价格独立保留，后续变为 ST 不会让股票从此前分组消失。
- 无成交日的价格、非正或缺失价格一律置空。动量只要求首尾价格，波动率要求连续收益。标签仅要求起止两个开盘价可用，不寻找后续报价替代。停牌或退市可能使缺标签样本有选择性，注意比较各组人数与有标签人数。
- 不同期限的收益可能重叠，不能逐日复利或直接当作独立样本。复权开盘价仅是研究参考价，未计入买卖价差、手续费、冲击成本、涨跌停与成交约束。
