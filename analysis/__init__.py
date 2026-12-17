"""独立于具体因子的研究接口。"""
from .research import EvaluationMarket, analyze_factor, evaluate_factor
from .result import AnalysisResult
from .returns import monthly_schedule

__all__ = ["analyze_factor", "evaluate_factor", "EvaluationMarket", "AnalysisResult", "monthly_schedule"]
