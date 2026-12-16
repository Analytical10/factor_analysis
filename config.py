"""默认配置。路径相对于项目定位，从其他目录启动也能保存到同一处。"""
from pathlib import Path

DATA_DIR = Path(r"Z:\stock_adj_price\data_by_date")
RESULTS_DIR = Path(__file__).resolve().parent / "results"
START_DATE = "2026-01-05"
END_DATE = "2026-12-14"
WINDOW = 20
PERIODS = (1, 5, 10, 20)
GROUPS = 10
