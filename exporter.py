from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .scan_types import ScanResult


def results_to_dataframe(results: list[ScanResult]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in results])
    if df.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "symbol",
                "name",
                "industry",
                "close",
                "ma10",
                "signal_date",
                "confirmation_date",
                "signal_low",
                "prev_low",
                "high60",
                "close_to_high60",
                "avg_volume_20",
                "avg_turnover_20",
                "ma20",
                "ma60",
                "ma20_slope_5",
                "volume_vs_avg10",
                "atr14",
                "atr_ratio",
                "trend_score",
                "pullback_quality_score",
                "trigger_score",
                "risk_reward_score",
                "liquidity_score",
                "context_score",
                "market_regime",
                "market_return_5d",
                "sweep_pass",
                "absorption_pass",
                "trend_filter_pass",
                "failure_filter_pass",
                "low_position_pass",
                "volatility_pass",
                "trend_strength_pass",
                "entry",
                "stop",
                "hard_stop",
                "trailing_stop",
                "target_2r",
                "risk_pct_to_stop",
                "position_size",
                "position_scale",
                "stage",
                "notes",
            ]
        )
    df["theme_tags"] = df["theme_tags"].map(lambda tags: ",".join(tags))
    return df


def export_csv(results: list[ScanResult], output_path: str | Path) -> None:
    df = results_to_dataframe(results)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def export_stage_csvs(results: list[ScanResult], output_dir: str | Path, date_str: str) -> None:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    df = results_to_dataframe(results)
    if df.empty or "stage" not in df.columns:
        return
    for stage, stage_df in df.groupby("stage"):
        stage_df.to_csv(base / f"{stage}_{date_str}.csv", index=False, encoding="utf-8-sig")


def export_markdown(results: list[ScanResult], output_path: str | Path, title: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [f"# {title}", ""]
    grouped: dict[str, list[ScanResult]] = {}
    for result in results:
        grouped.setdefault(result.stage, []).append(result)

    for stage, stage_results in grouped.items():
        lines.extend([f"## {stage}", ""])
        for idx, r in enumerate(stage_results, start=1):
            lines.extend(
                [
                    f"### {idx}. {r.symbol} {r.name}",
                    f"- Industry: {r.industry}",
                    f"- Setup Type: {r.setup_type}",
                    f"- Close: {r.close:.2f}",
                    f"- MA10 / MA20 / MA60: {r.ma10 if r.ma10 is not None else 'N/A'} / {r.ma20 if r.ma20 is not None else 'N/A'} / {r.ma60 if r.ma60 is not None else 'N/A'}",
                    f"- Signal Date: {r.signal_date if r.signal_date is not None else 'N/A'}",
                    f"- Confirmation Date: {r.confirmation_date if r.confirmation_date is not None else 'N/A'}",
                    f"- Signal Low: {r.signal_low if r.signal_low is not None else 'N/A'}",
                    f"- Prev Low: {r.prev_low if r.prev_low is not None else 'N/A'}",
                    f"- High60: {r.high60 if r.high60 is not None else 'N/A'}",
                    f"- Close / High60: {r.close_to_high60 if r.close_to_high60 is not None else 'N/A'}",
                    f"- Avg Volume 20: {r.avg_volume_20:,.0f}",
                    f"- Avg Turnover 20: {r.avg_turnover_20:,.0f}",
                    f"- MA20 Slope 5: {r.ma20_slope_5 if r.ma20_slope_5 is not None else 'N/A'}",
                    f"- Volume vs Avg10: {r.volume_vs_avg10 if r.volume_vs_avg10 is not None else 'N/A'}",
                    f"- ATR14: {r.atr14 if r.atr14 is not None else 'N/A'}",
                    f"- ATR Ratio: {r.atr_ratio if r.atr_ratio is not None else 'N/A'}",
                    f"- Trend / Pullback / Trigger: {r.trend_score} / {r.pullback_quality_score} / {r.trigger_score}",
                    f"- Risk-Reward / Liquidity / Context: {r.risk_reward_score} / {r.liquidity_score} / {r.context_score}",
                    f"- Market Regime: {r.market_regime}",
                    f"- Market Return 5D: {r.market_return_5d if r.market_return_5d is not None else 'N/A'}",
                    f"- Sweep / Absorption / Trend / Failure: {r.sweep_pass} / {r.absorption_pass} / {r.trend_filter_pass} / {r.failure_filter_pass}",
                    f"- Low Position / Volatility / Trend Strength: {r.low_position_pass} / {r.volatility_pass} / {r.trend_strength_pass}",
                    f"- Score: {r.score}",
                    f"- Setup / Trigger: {r.setup_pass} / {r.trigger_pass}",
                    f"- Entry: {r.entry if r.entry is not None else 'N/A'}",
                    f"- Stop: {r.stop if r.stop is not None else 'N/A'}",
                    f"- Hard Stop: {r.hard_stop if r.hard_stop is not None else 'N/A'}",
                    f"- Trailing Stop: {r.trailing_stop if r.trailing_stop is not None else 'N/A'}",
                    f"- Target 2R: {r.target_2r if r.target_2r is not None else 'N/A'}",
                    f"- Risk % to Stop: {r.risk_pct_to_stop if r.risk_pct_to_stop is not None else 'N/A'}",
                    f"- Position Size: {r.position_size if r.position_size is not None else 'N/A'}",
                    f"- Position Scale: {r.position_scale}",
                    f"- Notes: {r.notes}",
                    "",
                ]
            )

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
