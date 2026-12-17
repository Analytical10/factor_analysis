"""运行趋势资金研报复现。"""
import argparse
from pathlib import Path

from config import RESULTS_DIR
from studies.trend_money.config import END, ROOT, START
from studies.trend_money.run import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--start",default=START)
    parser.add_argument("--end",default=END)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",type=Path,default=RESULTS_DIR)
    run(**vars(parser.parse_args()))
