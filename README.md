# When should we trust a mean-reversion signal?

Bertram (2010) replication and calibrated uncertainty-aware entry for fixed-contract commodity spreads.

**Team:** Jay Patel (jnp2168), Hjalmar Levander (hdl2117). IEOR 4576, Data-Driven Methods in Finance.

**Paper:** W. K. Bertram, *Analytic solutions for optimal statistical arbitrage trading*, Physica A 389(11), 2234–2243, [published article](https://www.sciencedirect.com/science/article/pii/S0378437110001019).

Bertram derives first-passage trading results under an OU model and illustrates them using an ANZ securities example. We reproduce analytical formulas and supplied-parameter numerical tables. We do not claim to reconstruct the original ANZ market series. Our proposed extension estimates the unknown centre, reversion speed and scale jointly, propagates their uncertainty into trading boundaries, and tests whether filtering adds value beyond trading less.

## Submission status

The primary implementation now lives in `src/project`. `src/ouspread` retains exploratory models and compatibility imports. The default extension uses actual four-chain Metropolis–Hastings, the submitted conditional likelihood, MLE entry candidates/direction, and common frozen MLE exits. The old grid/Gaussian approximation remains explicitly labelled as a legacy exploratory helper.

See [the report](report/submission_report.md), [replication detail](report/replication_walkthrough.md), [generated evidence index](report/evidence.md) and [protocol](report/protocol.md). A small synthetic run verifies execution; it does **not** establish calibration or profitability. Full H1 and empirical H2/H3 completion must be checked against saved run manifests.

Holdout access is **unresolved** as of 2 November 2026. Conflicting historical notes are preserved and disclosed. The primary workflow cannot present 2021–2025 as an untouched confirmatory test while that status remains unresolved.

## Install and run without market data

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make test
make replicate
make smoke
make report
```

Python 3.10 or newer is required. `make replicate` uses Wiener increments and fine Euler steps, writes seven CSV tables and the analytical figures, and can take several minutes. Figure IDs B1–B5 are local identifiers. `make smoke` exercises joint inference and common execution on one synthetic series; its reduced refit count is saved in its manifest.

## Full proposal workflow

```bash
make data
make calibrate                  # 500 paths per core/stress design; substantial computation
make validate                   # 2018–2020 grid + count-matched controls; freezes protocol
make evaluate PERIOD=val        # selected validation comparison, not out-of-sample confirmation
python scripts/04_extend.py --stage robustness --period val
make report
```

`make all` rebuilds data, replication, full H1, selection, validation comparison and the evidence index in order. It requires licensed inputs. It does not open the unresolved test period. An existing frozen protocol cannot be overwritten silently; preserve it before any deliberate reselection. Repeated validation outcomes are not independent evidence.

### Licensed data

Set `data.local_cache` in `configs/config.yaml`, or configure your own WRDS username for a fresh pull. Do not commit credentials or raw data. The cache needs:

- `contracts.parquet`, accepting `ltd` or `lasttrddate`;
- `prices/1986.parquet`, `prices/2091.parquet`, `prices/2029.parquet`;
- `contract_changes.parquet` for the dated vendor specification audit;
- normalized `specifications.csv`, with `symbol,effective_from,effective_to,quote_unit,contract_size,source`.

The specification file must be verified against dated vendor/exchange metadata. It must cover every used date without overlap. The currently supported normalized units/sizes are CL `USD/bbl`, 1,000 barrels; RB/HO `USD/gal`, 42,000 gallons. Other units or nonstandard contracts require explicit normalization before evaluation. These values are checked against the supplied metadata, not inferred from profitable backtests. Data construction can report incomplete specifications; market evaluation requires verification.

No missing prices are forward-filled. Previous-session volume means the actual previous common trading session, not the last available contract observation. Missing deadlines are excluded and logged. Negative settlements are retained. Fixed contract identities prevent roll jumps being booked as gains.

## Results map

| Evidence | Generated artifact |
|---|---|
| Mean cycle time and Euler convergence | `results/replication/tables/T1_cycle_time.csv`, `T1b_cycle_time_convergence.csv` |
| Optimal band: root/table/brute force | `T2_m_star_vs_cost.csv` |
| Trade-duration variance | `T3_trade_length_variance.csv` |
| Bertram numerical Tables 1 and 2 | `T4_bertram_table1.csv`, `T5_bertram_table2.csv` |
| Renewal-reward mean/variance rate | `T6_return_mean_variance.csv` |
| H1 coverage, widths, failures and errors | `results/extension/tables/<run>/h1_rows.csv`, `h1_summary.csv` |
| Selection and control matching | `<validation-run>/selection_grid.csv`, `control_selection.csv`, `frozen_protocol.json` |
| H2/H3, costs and delays | `<market-run>/lag*_cost*_summary.csv`, `trades.csv`, `daily_pnl.csv`, `bootstrap.csv`, `matched_replay.json` |
| Terminal exposure/accounting | `<run>/*terminal_states.json` |
| Source/config/input/output identities | `<run>/manifest.json` |
| Boundary, equity and interval plots | `results/extension/figures/<run>/` |

Historical `A_simulated.csv`, `B_crack_dev.csv` and research logs predate the unified pipeline. Their old method/output definitions differ; they are not current empirical results. The evidence index lists current runs separately.

## Structure

The requested seven modules under `src/project` contain paths/provenance, ingestion, signals, estimation, evaluation and plotting. Scripts 01–04 are thin entry points. `data/raw`, `data/interim` and `data/processed` are uncommitted. Generated results live under replication/extension tables and figures. Notebooks are exploratory and are not required to reconstruct final results. Report source and slides are in `report/`.
