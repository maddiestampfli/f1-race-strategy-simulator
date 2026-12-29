"""Interactive Plotly chart builders styled with PitWall's dark motorsport theme."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import COMPOUND_COLORS, COMPOUND_SHORT, PLOTLY_THEME, STRATEGY_PALETTE
from src.monte_carlo import MonteCarloResult
from src.race_simulator import SafetyCarEvent, SimulationResult, StrategyPlan
from src.tire_model import DegradationModelResult
from src.validation import ComparisonResult


def _apply_theme(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PLOTLY_THEME["text"], family="Inter, Segoe UI, sans-serif"), x=0.01),
        paper_bgcolor=PLOTLY_THEME["card"],
        plot_bgcolor=PLOTLY_THEME["bg"],
        font=dict(color=PLOTLY_THEME["text"], size=12, family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=55, r=24, t=52, b=48),
        legend=dict(
            bgcolor="rgba(20, 24, 33, 0.85)",
            bordercolor=PLOTLY_THEME["border"],
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(
            title=x_title,
            gridcolor=PLOTLY_THEME["grid"],
            zerolinecolor=PLOTLY_THEME["border"],
            linecolor=PLOTLY_THEME["border"],
        ),
        yaxis=dict(
            title=y_title,
            gridcolor=PLOTLY_THEME["grid"],
            zerolinecolor=PLOTLY_THEME["border"],
            linecolor=PLOTLY_THEME["border"],
        ),
        hoverlabel=dict(bgcolor=PLOTLY_THEME["surface"], bordercolor=PLOTLY_THEME["border"], font=dict(color=PLOTLY_THEME["text"])),
    )
    return fig


def plot_stint_timeline(
    strategies: Mapping[str, StrategyPlan],
    total_laps: int,
    title: str = "Tire Stint Timeline",
) -> go.Figure:
    """Horizontal stacked stint chart using recognizable compound colors."""
    fig = go.Figure()
    names = list(strategies.keys())
    height = max(220, 95 + 48 * len(names))

    for name in reversed(names):
        plan = strategies[name]
        for stint in plan.stints:
            comp = stint.compound.upper()
            color = COMPOUND_COLORS.get(comp, COMPOUND_COLORS["UNKNOWN"])
            text_color = "#0B0D11" if comp in ("MEDIUM", "HARD") else "#FFFFFF"
            short = COMPOUND_SHORT.get(comp, "?")
            fig.add_trace(
                go.Bar(
                    y=[name],
                    x=[stint.length],
                    base=[stint.start_lap - 1],
                    orientation="h",
                    marker=dict(color=color, line=dict(color=PLOTLY_THEME["bg"], width=2)),
                    text=f"{short} ({stint.length}L)",
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(color=text_color, size=11, family="Inter, Segoe UI, sans-serif"),
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{name}</b><br>"
                        f"Compound: {comp}<br>"
                        f"Laps: {stint.start_lap}–{stint.end_lap} ({stint.length} laps)<extra></extra>"
                    ),
                )
            )

    # Legend swatches for compounds appearing in any strategy
    seen = sorted({s.compound.upper() for p in strategies.values() for s in p.stints})
    for comp in seen:
        fig.add_trace(
            go.Bar(
                y=[None],
                x=[None],
                orientation="h",
                name=comp.title(),
                marker=dict(color=COMPOUND_COLORS.get(comp, COMPOUND_COLORS["UNKNOWN"])),
                showlegend=True,
            )
        )

    _apply_theme(fig, title, x_title="Lap Number", y_title="", height=max(245, 115 + 48 * len(names)))
    fig.update_layout(
        barmode="stack",
        margin=dict(l=55, r=24, t=78, b=48),
        xaxis=dict(range=[0, total_laps], dtick=max(5, total_laps // 10)),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def plot_lap_times(
    sim_results: Mapping[str, SimulationResult],
    sc_events: Tuple[SafetyCarEvent, ...] = (),
    actual_laps_df: Optional[pd.DataFrame] = None,
    title: str = "Predicted Lap Times by Strategy",
) -> go.Figure:
    """Line chart of predicted lap times with SC/VSC bands and pit markers."""
    fig = go.Figure()

    for ev in sc_events:
        band_color = PLOTLY_THEME["sc_band"] if ev.kind == "SC" else PLOTLY_THEME["vsc_band"]
        fig.add_vrect(
            x0=ev.start_lap - 0.5,
            x1=ev.end_lap + 0.5,
            fillcolor=band_color,
            line_width=0,
            annotation_text=ev.kind,
            annotation_position="top left",
            annotation_font=dict(size=10, color=PLOTLY_THEME["muted"]),
        )

    for idx, (name, res) in enumerate(sim_results.items()):
        color = STRATEGY_PALETTE[idx % len(STRATEGY_PALETTE)]
        df = res.laps_df
        fig.add_trace(
            go.Scatter(
                x=df["Lap"],
                y=df["LapTime"],
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=2.2),
                marker=dict(size=np.where(df["IsPitLap"], 8, 3), symbol=np.where(df["IsPitLap"], "diamond", "circle")),
                customdata=np.stack([df["Compound"], df["TireAge"], df["PitLoss"]], axis=-1),
                hovertemplate=(
                    f"<b>{name}</b><br>Lap %{{x}}<br>Time: %{{y:.3f}} s<br>"
                    "Compound: %{customdata[0]} (age %{customdata[1]:.1f})<br>"
                    "Pit Loss: %{customdata[2]:.2f} s<extra></extra>"
                ),
            )
        )

    if actual_laps_df is not None and not actual_laps_df.empty and "LapTimeSeconds" in actual_laps_df.columns:
        fig.add_trace(
            go.Scatter(
                x=actual_laps_df["LapNumber"],
                y=actual_laps_df["LapTimeSeconds"],
                mode="markers",
                name="Actual Lap Times",
                marker=dict(color="#94A0B4", size=5, opacity=0.65, symbol="x"),
                hovertemplate="<b>Actual</b><br>Lap %{x}<br>Time: %{y:.3f} s<extra></extra>",
            )
        )

    _apply_theme(fig, title, x_title="Lap Number", y_title="Lap Time (s)", height=420)
    return fig


def plot_cumulative_delta(
    sim_results: Mapping[str, SimulationResult],
    baseline_name: str,
    show_raw: bool = False,
    title: Optional[str] = None,
) -> go.Figure:
    """Cumulative race-time gap relative to baseline strategy (or raw cumulative time)."""
    fig = go.Figure()
    if baseline_name not in sim_results:
        baseline_name = next(iter(sim_results.keys()))
    base_cum = sim_results[baseline_name].laps_df.set_index("Lap")["CumulativeTime"]

    for idx, (name, res) in enumerate(sim_results.items()):
        color = STRATEGY_PALETTE[idx % len(STRATEGY_PALETTE)]
        df = res.laps_df
        if show_raw:
            y = df["CumulativeTime"]
            y_label = "Cumulative Race Time (s)"
            hover_fmt = "%{y:.2f} s"
        else:
            y = df["CumulativeTime"].values - base_cum.reindex(df["Lap"]).values
            y_label = f"Gap vs {baseline_name} (s)"
            hover_fmt = "%{y:+.2f} s"
        fig.add_trace(
            go.Scatter(
                x=df["Lap"],
                y=y,
                mode="lines",
                name=name,
                line=dict(color=color, width=2.4 if name == baseline_name else 2.0),
                hovertemplate=f"<b>{name}</b><br>Lap %{{x}}<br>{hover_fmt}<extra></extra>",
            )
        )

    if not show_raw:
        fig.add_hline(y=0, line_dash="dot", line_color=PLOTLY_THEME["muted"], line_width=1)

    chart_title = title or ("Cumulative Race Time" if show_raw else f"Cumulative Delta vs. {baseline_name} (Lower = Faster)")
    _apply_theme(fig, chart_title, x_title="Lap Number", y_title=y_label, height=390)
    return fig


def plot_optimization_heatmap(
    heatmap_df: pd.DataFrame,
    best_pit_laps: Tuple[int, int],
    compounds: Tuple[str, str, str],
) -> go.Figure:
    """2D heatmap of 2-stop race-time delta across (PitLap1, PitLap2)."""
    title = f"2-Stop Pit Window Heatmap ({'-'.join(COMPOUND_SHORT.get(c, '?') for c in compounds)}) — Delta to Optimal (s)"
    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_df.values,
            x=[int(c) for c in heatmap_df.columns],
            y=[int(r) for r in heatmap_df.index],
            colorscale="Turbo",
            reversescale=False,
            colorbar=dict(title="Δ Time (s)", tickfont=dict(color=PLOTLY_THEME["text"])),
            hovertemplate="Pit 1: Lap %{y}<br>Pit 2: Lap %{x}<br>Delta to Best: +%{z:.2f} s<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[best_pit_laps[1]],
            y=[best_pit_laps[0]],
            mode="markers",
            name=f"Optimal (L{best_pit_laps[0]}, L{best_pit_laps[1]})",
            marker=dict(color="#FFFFFF", size=13, symbol="star", line=dict(color=PLOTLY_THEME["accent"], width=1.8)),
        )
    )
    _apply_theme(fig, title, x_title="Second Pit Stop (Lap)", y_title="First Pit Stop (Lap)", height=430)
    return fig


def plot_one_stop_sweep(sweep_df: pd.DataFrame, compounds: Tuple[str, str]) -> go.Figure:
    """Curve showing early vs. late 1-stop penalty relative to optimal pit lap."""
    fig = go.Figure()
    if not sweep_df.empty:
        fig.add_trace(
            go.Scatter(
                x=sweep_df["PitLap"],
                y=sweep_df["DeltaToBest"],
                mode="lines+markers",
                name="Δ to Optimal 1-Stop",
                line=dict(color=PLOTLY_THEME["accent"], width=2.5),
                marker=dict(size=5),
                hovertemplate="Pit Lap %{x}<br>Delta to Best: +%{y:.2f} s<extra></extra>",
            )
        )
        best_row = sweep_df.loc[sweep_df["DeltaToBest"].idxmin()]
        fig.add_trace(
            go.Scatter(
                x=[best_row["PitLap"]],
                y=[best_row["DeltaToBest"]],
                mode="markers",
                name=f"Optimal (Lap {int(best_row['PitLap'])})",
                marker=dict(color="#22C55E", size=12, symbol="star"),
            )
        )
    label = "-".join(COMPOUND_SHORT.get(c, "?") for c in compounds)
    _apply_theme(fig, f"1-Stop Early vs. Late Pit Lap Sweep ({label})", x_title="Pit Stop Lap", y_title="Delta to Optimal (s)", height=360)
    return fig


def plot_undercut_overcut(df: pd.DataFrame, baseline_pit: int) -> go.Figure:
    """Bar chart comparing undercut (earlier stop) vs. overcut (later stop) race-time delta."""
    fig = go.Figure()
    if not df.empty:
        colors = [
            PLOTLY_THEME["info"] if s < 0 else (PLOTLY_THEME["muted"] if s == 0 else PLOTLY_THEME["warning"])
            for s in df["Shift"]
        ]
        fig.add_trace(
            go.Bar(
                x=df["Label"],
                y=df["DeltaToBaseline"],
                marker=dict(color=colors, line=dict(color=PLOTLY_THEME["bg"], width=1)),
                text=[f"{v:+.2f}s" for v in df["DeltaToBaseline"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Pit Lap: %{customdata}<br>Delta vs Baseline: %{y:+.3f} s<extra></extra>",
                customdata=df["PitLap"],
            )
        )
    fig.add_hline(y=0, line_color=PLOTLY_THEME["border"], line_width=1)
    _apply_theme(
        fig,
        f"Simplified Two-Car Undercut / Overcut (Baseline Stop: Lap {baseline_pit})",
        x_title="Pit Lap Shift (Negative = Faster Finish vs. Baseline)",
        y_title="Finish Race-Time Delta (s)",
        height=370,
    )
    return fig


def plot_degradation_curves(model_results: Mapping[str, DegradationModelResult]) -> go.Figure:
    """Observed stint-relative fuel-corrected lap deltas overlaid with fitted curves."""
    fig = go.Figure()
    for comp, res in model_results.items():
        color = COMPOUND_COLORS.get(comp, COMPOUND_COLORS["UNKNOWN"])
        obs = res.observed_df
        if not obs.empty and "AgeFromBaseline" in obs.columns and "StintRelativeDelta" in obs.columns:
            fig.add_trace(
                go.Scatter(
                    x=obs["AgeFromBaseline"],
                    y=obs["StintRelativeDelta"],
                    mode="markers",
                    name=f"{comp.title()} Observed",
                    marker=dict(color=color, size=4.5, opacity=0.35),
                    hovertemplate=f"<b>{comp}</b><br>Stint Age Δ: %{{x:.0f}} L<br>Rel Delta: %{{y:+.3f}} s<extra></extra>",
                )
            )
        curve = res.curve_df
        rec = res.recommended_model
        if not curve.empty and rec in curve.columns:
            fig.add_trace(
                go.Scatter(
                    x=curve["AgeFromBaseline"],
                    y=curve[rec],
                    mode="lines",
                    name=f"{comp.title()} Fit ({rec})",
                    line=dict(color=color, width=3.0),
                    hovertemplate=f"<b>{comp} ({rec})</b><br>Stint Age Δ: %{{x:.1f}} L<br>Predicted Deg: %{{y:+.3f}} s<extra></extra>",
                )
            )

    _apply_theme(
        fig,
        "Historical Tire Degradation Curves (Fuel-Corrected, Stint-Relative)",
        x_title="Laps Since Stint Baseline",
        y_title="Lap Time Delta vs. Stint Start (s)",
        height=440,
    )
    return fig


def plot_monte_carlo_distributions(mc_result: MonteCarloResult) -> go.Figure:
    """Overlaid violin/box distributions and win-probability bar chart."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.64, 0.36],
        subplot_titles=("Simulated Total Race-Time Distributions", "Fastest-Strategy Share (%)"),
        horizontal_spacing=0.22,
    )
    # Shift x/y to delta vs global median for clean readability
    global_ref = float(np.median(mc_result.race_times_matrix))
    for idx, name in enumerate(mc_result.strategy_names):
        color = STRATEGY_PALETTE[idx % len(STRATEGY_PALETTE)]
        vals = mc_result.race_times_matrix[:, idx] - global_ref
        fig.add_trace(
            go.Histogram(
                x=vals,
                name=name,
                opacity=0.55,
                marker_color=color,
                nbinsx=45,
                hovertemplate=f"<b>{name}</b><br>Δ vs Median: %{{x:+.1f}} s<br>Count: %{{y}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    def _short_bar_label(label: str) -> str:
        if len(label) <= 18:
            return label
        head = label.split(" (")[0]
        return head if len(head) <= 18 else head[:16] + "…"

    sdf = mc_result.summary_df.sort_values("Fastest Prob (%)", ascending=True)
    bar_colors = [
        STRATEGY_PALETTE[mc_result.strategy_names.index(n) % len(STRATEGY_PALETTE)] for n in sdf["Strategy"]
    ]
    short_labels = [_short_bar_label(n) for n in sdf["Strategy"]]
    fig.add_trace(
        go.Bar(
            y=short_labels,
            x=sdf["Fastest Prob (%)"],
            orientation="h",
            marker=dict(color=bar_colors),
            text=[f"{v:.1f}%" for v in sdf["Fastest Prob (%)"]],
            textposition="auto",
            showlegend=False,
            customdata=sdf["Strategy"],
            hovertemplate="<b>%{customdata}</b><br>Fastest-Strategy Share: %{x:.1f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        barmode="overlay",
        paper_bgcolor=PLOTLY_THEME["card"],
        plot_bgcolor=PLOTLY_THEME["bg"],
        font=dict(color=PLOTLY_THEME["text"], size=12),
        height=460,
        margin=dict(l=55, r=24, t=58, b=90),
        legend=dict(orientation="h", yanchor="top", y=-0.24, x=0.0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(title_text="Race Time vs. Overall Median (s)", gridcolor=PLOTLY_THEME["grid"], row=1, col=1)
    fig.update_yaxes(title_text="Trials", gridcolor=PLOTLY_THEME["grid"], row=1, col=1)
    fig.update_xaxes(title_text="Fastest Share (%)", range=[0, 105], gridcolor=PLOTLY_THEME["grid"], row=1, col=2)
    fig.update_yaxes(gridcolor=PLOTLY_THEME["grid"], row=1, col=2)
    return fig


def plot_sensitivity_tornado(sensitivity_df: pd.DataFrame, strategy_name: str) -> go.Figure:
    """Tornado chart showing total race-time sensitivity to modeling assumptions."""
    sub = sensitivity_df.loc[sensitivity_df["Strategy"] == strategy_name].sort_values("TotalSwing_s", ascending=True)
    fig = go.Figure()
    if not sub.empty:
        labels = [f"{p} ({r})" for p, r in zip(sub["Parameter"], sub["Range"])]
        fig.add_trace(
            go.Bar(
                y=labels,
                x=sub["LowDelta_s"],
                orientation="h",
                name="Lower Assumption",
                marker_color=PLOTLY_THEME["info"],
                hovertemplate="<b>%{y}</b><br>Low Delta: %{x:+.2f} s<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                y=labels,
                x=sub["HighDelta_s"],
                orientation="h",
                name="Higher Assumption",
                marker_color=PLOTLY_THEME["accent"],
                hovertemplate="<b>%{y}</b><br>High Delta: %{x:+.2f} s<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_color=PLOTLY_THEME["muted"], line_width=1)
    _apply_theme(
        fig,
        f"Parameter Sensitivity Tornado — {strategy_name}",
        x_title="Impact on Total Race Time (s)",
        y_title="",
        height=370,
    )
    fig.update_layout(barmode="overlay")
    return fig


def plot_historical_validation(comparison: ComparisonResult) -> go.Figure:
    """Actual vs. simulated lap times and per-lap residual bar subplot."""
    df = comparison.comparison_df
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.66, 0.34],
        vertical_spacing=0.08,
        subplot_titles=(
            f"{comparison.actual.driver_code} Actual vs. Simulated Lap Times ({comparison.mode.replace('_', ' ').title()})",
            "Residual (Actual − Simulated, s)",
        ),
    )

    if not df.empty:
        fig.add_trace(
            go.Scatter(
                x=df["LapNumber"],
                y=df["LapTimeSeconds"],
                mode="lines+markers",
                name="Actual Lap Time",
                line=dict(color="#EAEAEA", width=1.8),
                marker=dict(size=4),
                hovertemplate="Lap %{x}<br>Actual: %{y:.3f} s<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["LapNumber"],
                y=df["LapTime"],
                mode="lines",
                name="Simulated (Actual Strategy)",
                line=dict(color=PLOTLY_THEME["accent"], width=2.2),
                hovertemplate="Lap %{x}<br>Simulated: %{y:.3f} s<extra></extra>",
            ),
            row=1,
            col=1,
        )
        if comparison.sim_alternative is not None:
            alt_df = comparison.sim_alternative.laps_df
            fig.add_trace(
                go.Scatter(
                    x=alt_df["Lap"],
                    y=alt_df["LapTime"],
                    mode="lines",
                    name=f"Simulated ({comparison.sim_alternative.strategy.short_label})",
                    line=dict(color=PLOTLY_THEME["info"], width=1.8, dash="dash"),
                    hovertemplate="Lap %{x}<br>Alt Sim: %{y:.3f} s<extra></extra>",
                ),
                row=1,
                col=1,
            )

        res_colors = [PLOTLY_THEME["positive"] if (pd.notna(v) and v < 0) else PLOTLY_THEME["warning"] for v in df["Residual_s"]]
        fig.add_trace(
            go.Bar(
                x=df["LapNumber"],
                y=df["Residual_s"],
                name="Residual",
                marker=dict(color=res_colors),
                showlegend=False,
                hovertemplate="Lap %{x}<br>Actual − Sim: %{y:+.3f} s<extra></extra>",
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        paper_bgcolor=PLOTLY_THEME["card"],
        plot_bgcolor=PLOTLY_THEME["bg"],
        font=dict(color=PLOTLY_THEME["text"], size=12),
        height=540,
        margin=dict(l=55, r=24, t=55, b=45),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_yaxes(title_text="Lap Time (s)", gridcolor=PLOTLY_THEME["grid"], row=1, col=1)
    fig.update_yaxes(title_text="Error (s)", gridcolor=PLOTLY_THEME["grid"], row=2, col=1)
    fig.update_xaxes(title_text="Lap Number", gridcolor=PLOTLY_THEME["grid"], row=2, col=1)
    return fig
