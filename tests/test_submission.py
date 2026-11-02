"""Data-free regression tests for the delivered proposal workflow."""

from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from project import data, evaluation as E, features as F, models as M, paths


class Fits:
    def __init__(self, x):
        self.calendar = pd.bdate_range("2010-01-01", periods=len(x))
        self.month = pd.Period("2011-06", "M")
        self.series = {self.month: pd.DataFrame({"level": x, "left": 100}, index=self.calendar)}
        self.candidate = pd.Series(self.month, index=self.calendar)
        self.anchor = pd.Series(self.calendar, index=self.calendar)
        self.kind = "fixture"

    def mle(self, month, at):
        return 0.0, 1.0, 0.03, 1.0

    def mcmc(self, month, at):
        return {"mu": np.zeros(1000), "s": np.ones(1000), "converged": True, "ess": 1000}

    def vol_ratio(self, month, t, at):
        return 1.0


def execute(x, cfg=None, policy=F.mle_policy):
    f = Fits(x)
    return E.run(f, policy, cfg or E.Config(), f.calendar[0], f.calendar[-1])


def test_terminal_marks_reconcile_with_closed_and_open_ledger():
    x = [-2, -2, -1, -0.5, -0.2, -0.1, 0.1, 0.2]
    pnl, trades = execute(x)
    assert trades.empty
    assert pnl.iloc[-1] == pytest.approx(0.1)
    assert pnl.attrs["terminal_position"] is not None
    assert pnl.sum() == pytest.approx(2.2 - 0.025)
    assert pnl.sum() == pytest.approx(trades.net.sum() + pnl.attrs["open_net"])


def test_initial_loss_is_part_of_drawdown():
    _, empty = execute([0, 0, 0])
    result = E.summarise(pd.Series([-1.0, 0.0, 1.0]), empty)
    assert result["max_drawdown"] == 1000
    assert E.stats(np.array([-1.0, 0.0, 1.0]), np.array([]))["max_dd"] == 1


@pytest.mark.parametrize("lag", [1, 2])
def test_fills_use_observed_price_after_configured_delay(lag):
    x = [-2, -1.5, -1, 1, 1, 1, 1, 1]
    pnl, trades = execute(x, E.Config(lag=lag))
    trade = trades.iloc[0]
    assert trade.entry == x[lag]
    assert trade.fill == pnl.index[lag]
    assert trade.exit_fill > trade.exit_signal
    assert pnl.iloc[:lag].sum() == 0
    assert pnl.sum() == pytest.approx(trades.net.sum() + pnl.attrs["open_net"])


def test_timeout_order_is_scheduled_before_holding_limit():
    pnl, trades = execute([-2.0] * 12, E.Config(hold=4))
    assert (trades.held == 4).all()
    assert not trades.holding_limit_breach.any()
    assert (trades.exit_reason == "timeout").all()
    assert pnl.attrs["reconciliation_error"] == pytest.approx(0)


def test_filter_uses_mle_direction_and_identical_exits():
    x = [-2, -2, -1, 1, 1, 1, 1, 1]
    _, baseline = execute(x)
    _, filtered = execute(x, policy=F.filter_policy(0.9, 0.5))
    cols = ["M", "q", "signal", "fill", "mu_e", "m0_e", "stop_e", "exit_fill", "net"]
    pd.testing.assert_frame_equal(baseline[cols], filtered[cols])
    f = Fits(x)
    f.mcmc = lambda *a: {"mu": np.full(1000, -5.0), "s": np.ones(1000), "converged": True}
    entry, q, _ = F.filter_policy(0.9, 0.5)(
        f, f.month, f.calendar[0], -2, E.Config(), f.mle(None, None)
    )
    assert q == 1 and not entry  # posterior suggests the other side; never pool sides


def test_shared_cl_resampling_preserves_exact_cross_spread_cancellation():
    dates = pd.bdate_range("2010-01-01", periods=100)
    z = np.random.default_rng(0).normal(size=100)
    candidate = pd.DataFrame({"G": z, "D": -z}, index=dates)
    baseline = candidate * 0
    result = E.synchronized_bootstrap(candidate, baseline, block=20, n_boot=100)
    combined = result[result.spread == "combined"].iloc[0]
    assert combined.pnl_difference == combined.pnl_ci_low == combined.pnl_ci_high == 0
    assert combined.valid_sharpe_bootstraps == 0
    with pytest.raises(ValueError, match="identical dates"):
        E.synchronized_bootstrap(candidate, baseline.iloc[1:])


def validation_inputs(count=30):
    names = [E.gate_name(p, u) for p in (0.8, 0.9, 0.95) for u in (0.25, 0.5, 1)]
    summary = pd.DataFrame(
        [
            {"policy": name, "spread": kind, "n_trades": count // 2}
            for name in names
            for kind in ("G", "D")
        ]
    )
    dates = pd.bdate_range("2018-01-01", periods=80)
    x = np.random.default_rng(0).normal(0.05, 1, (80, 2))
    return summary, {name: pd.DataFrame(x, index=dates, columns=["G", "D"]) for name in names}


def test_selection_minimum_fallback_and_deterministic_ties():
    summary, daily = validation_inputs(28)
    selection, grid = E.select_gate(summary, daily)
    assert selection["insufficient_validation_evidence"]
    assert (selection["p0"], selection["u0"]) == (0.9, 0.5)
    summary, daily = validation_inputs(30)
    selection, grid = E.select_gate(summary.sample(frac=1, random_state=3), daily)
    assert not selection["insufficient_validation_evidence"]
    assert (selection["p0"], selection["u0"]) == (0.8, 0.25)


@pytest.mark.parametrize("scale,cost", [(0.001, 0.05), (1.0, 1e-7), (1.0, 0.0), (1.0, 30.0)])
def test_solver_never_clips_to_a_band_below_cost(scale, cost):
    result = float(M.m_star(scale, cost))
    assert result == pytest.approx(M.m_star_foc(scale, cost), rel=1e-8)
    if cost:
        assert result > cost / 2
    else:
        assert result == 0


def test_schema_deadline_and_negative_prices():
    c = pd.DataFrame(
        {
            "futcode": [1],
            "contrcode": [1986],
            "contract_year": [2020],
            "contract_month": [5],
            "lasttrddate": ["2020-04-21"],
            "firstnoticedate": ["2020-04-20"],
        }
    )
    assert data.normalize_contracts(c).deadline.iloc[0] == pd.Timestamp("2020-04-20")
    p = pd.DataFrame(
        {"futcode": [1], "date_": ["2020-04-20"], "settlement": [-37.63], "volume": [10.0]}
    )
    assert data.normalize_prices(p).settlement.iloc[0] == -37.63
    bad = pd.concat([p, p.assign(settlement=-30)])
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        data.normalize_prices(bad)


def test_missing_previous_session_cannot_borrow_older_volume(tmp_path, monkeypatch):
    cal = pd.bdate_range("2010-01-01", periods=6)
    contracts = []
    (tmp_path / "prices").mkdir()
    for i, (sym, code) in enumerate(data.CODES.items()):
        contracts.append(
            {
                "futcode": i,
                "contrcode": code,
                "contract_year": 2011,
                "contract_month": 6,
                "ltd": "2011-05-20",
            }
        )
        dates = cal.delete(2) if sym == "RB" else cal
        pd.DataFrame({"futcode": i, "date": dates, "settlement": 1.0, "volume": 10.0}).to_parquet(
            tmp_path / "prices" / f"{code}.parquet"
        )
    pd.DataFrame(contracts).to_parquet(tmp_path / "contracts.parquet")
    monkeypatch.setattr(data, "RAW", tmp_path)
    for fn in (
        data.calendar,
        data.load_contracts,
        data.pair_panel,
        data.eligible_table,
        data.prior_constants,
    ):
        fn.cache_clear()
    try:
        rb = data.load_contracts("RB").set_index("date")
        assert pd.isna(rb.loc[cal[3], "vol_prev"])
        assert rb.loc[cal[4], "vol_prev"] == 10
    finally:
        for fn in (
            data.calendar,
            data.load_contracts,
            data.pair_panel,
            data.eligible_table,
            data.prior_constants,
        ):
            fn.cache_clear()


def test_cache_rejects_changed_input_identity(tmp_path, monkeypatch):
    dates = pd.bdate_range("2010-01-01", periods=8)
    month = pd.Period("2011-06", "M")
    panel = pd.DataFrame({"date": dates, "M": month, "level": np.arange(8), "gap": 1, "left": 100})
    monkeypatch.setattr(E, "pair_panel", lambda kind: panel)
    monkeypatch.setattr(E, "calendar", lambda: dates)
    monkeypatch.setattr(E, "eligible_table", lambda *a: pd.Series(month, index=dates))
    monkeypatch.setattr(E, "prior_constants", lambda *a: (0, 1))
    monkeypatch.setattr(paths, "source_identity", lambda: "source")
    monkeypatch.setattr(data, "input_identity", lambda: {"raw": "one"})
    f = E.Fits("G", E.Config(window=3), cache=tmp_path / "cache.pkl")
    f._dirty = True
    f.save()
    monkeypatch.setattr(data, "input_identity", lambda: {"raw": "two"})
    with pytest.raises(ValueError, match="Cache identity mismatch"):
        E.Fits("G", E.Config(window=3), cache=tmp_path / "cache.pkl")


def test_validation_freeze_and_evaluation_write_complete_artifacts(tmp_path, monkeypatch):
    class MarketFits(Fits):
        def __init__(self, kind, cfg, seed):
            super().__init__(np.tile([-2.0, -2.0, -1.0, 1.0, 1.0, 1.0], 20))
            self.calendar = pd.bdate_range("2018-01-01", periods=120)
            self.series[self.month].index = self.calendar
            self.candidate.index = self.calendar
            self.anchor = pd.Series(self.calendar, index=self.calendar)
            self.kind = kind
            self._mcmc = {}

        def precompute(self, *a):
            pass

        def save(self):
            pass

    cfg = paths.config()
    cfg["data"]["val"] = ["2018-01-01", "2018-12-31"]
    cfg["extension"]["controls"] = {"participation_grid": [0, 1], "volatility_grid": [0, 2]}
    cfg["extension"]["costs"] = [0.05]
    cfg["extension"]["bootstrap"]["n_boot"] = 20
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(E, "Fits", MarketFits)
    monkeypatch.setattr(E, "require_market_data", lambda: None)
    monkeypatch.setattr(paths, "EXT_T", tmp_path / "tables")
    monkeypatch.setattr(paths, "EXT_F", tmp_path / "figures")
    monkeypatch.setattr(paths, "INTERIM", tmp_path / "interim")
    frozen = E.validate(cfg)
    protocol = E.load_protocol(cfg)
    assert protocol["holdout_status"] == "unresolved"
    assert (frozen / "selection_grid.csv").exists()
    with pytest.raises(ValueError, match="Holdout access is unresolved"):
        E.evaluate_market(cfg, "test")
    output = E.evaluate_market(cfg, "val")
    assert (output / "lag1_cost0.05_bootstrap.csv").exists()
    assert (output / "lag2_cost0.05_matched_replay.json").exists()
    assert (output / "lag1_cost0.05_terminal_states.json").exists()
    summary = pd.read_csv(output / "lag1_cost0.05_summary.csv")
    assert len(summary) == 12
    assert summary.accounting_error.abs().max() < 1e-8
    with pytest.raises(FileExistsError):
        E.validate(cfg)


def test_duration_sd_mcse_matches_skewed_sampling_uncertainty():
    rng = np.random.default_rng(42)
    samples = rng.exponential(size=(1500, 1000))
    observed = samples.std(axis=1).std(ddof=1)
    estimated = np.mean([E.standard_deviation_mcse(x) for x in samples[:100]])
    assert estimated == pytest.approx(observed, rel=0.15)
    assert observed > 1.7 / np.sqrt(2 * 1000)  # Gaussian-reference MCSE materially understates it
