"""Walk-forward backtesting, metrics and inference.

All results go through `run_backtest` -- it is where no-look-ahead, execution
lag and costs are enforced once, for everyone.
"""
from .engine import BacktestConfig, BacktestResult, run_backtest
from .metrics import max_drawdown, sharpe, summarize, trade_durations
from .stats import block_bootstrap_sharpe_diff, ledoit_wolf_sharpe_test

__all__ = [
    "run_backtest", "BacktestConfig", "BacktestResult",
    "sharpe", "max_drawdown", "trade_durations", "summarize",
    "ledoit_wolf_sharpe_test", "block_bootstrap_sharpe_diff",
]
