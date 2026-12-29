"""Mathematical lap-by-lap Formula 1 race strategy simulation engine.

Equations are documented explicitly in docs/METHODOLOGY.md and the Methodology page.
Independent educational/analytical model — not a proprietary F1 team simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    COMPOUND_SHORT,
    DEFAULT_COMPOUND_PARAMS,
    DRY_COMPOUNDS,
    WET_COMPOUNDS,
    CompoundParams,
)


@dataclass(frozen=True)
class SafetyCarEvent:
    """Safety Car ('SC') or Virtual Safety Car ('VSC') deployment window."""

    start_lap: int
    end_lap: int
    kind: str = "SC"  # "SC" or "VSC"

    def __post_init__(self) -> None:
        if self.kind not in ("SC", "VSC"):
            raise ValueError(f"Unsupported neutralize event kind: {self.kind}")
        if self.start_lap < 1 or self.end_lap < self.start_lap:
            raise ValueError(f"Invalid SC/VSC lap window: {self.start_lap}-{self.end_lap}")


@dataclass(frozen=True)
class WeatherEvent:
    """Track wetness condition window."""

    start_lap: int
    end_lap: int
    condition: str = "DAMP"  # "DRY" | "DAMP" | "WET"


@dataclass(frozen=True)
class StintPlan:
    """Single tire stint covering inclusive lap interval [start_lap, end_lap]."""

    compound: str
    start_lap: int
    end_lap: int
    starting_tire_age: int = 1  # 1 = brand-new tire set

    @property
    def length(self) -> int:
        return self.end_lap - self.start_lap + 1


@dataclass(frozen=True)
class StrategyPlan:
    """Complete race strategy represented as ordered contiguous stints."""

    name: str
    stints: Tuple[StintPlan, ...]

    @property
    def num_stops(self) -> int:
        return max(0, len(self.stints) - 1)

    @property
    def pit_laps(self) -> Tuple[int, ...]:
        return tuple(s.end_lap for s in self.stints[:-1])

    @property
    def compounds(self) -> Tuple[str, ...]:
        return tuple(s.compound.upper() for s in self.stints)

    @property
    def short_label(self) -> str:
        comps = "-".join(COMPOUND_SHORT.get(c, "?") for c in self.compounds)
        if not self.pit_laps:
            return comps
        pits = ",".join(str(p) for p in self.pit_laps)
        return f"{comps} (L{pits})"

    @staticmethod
    def from_compounds_and_pits(
        compounds: List[str] | Tuple[str, ...],
        pit_laps: List[int] | Tuple[int, ...],
        total_laps: int,
        name: str | None = None,
        starting_tire_ages: List[int] | None = None,
    ) -> "StrategyPlan":
        """Build a contiguous StrategyPlan from compounds and pit-stop laps."""
        if len(compounds) != len(pit_laps) + 1:
            raise ValueError(
                f"Expected len(compounds) == len(pit_laps) + 1, got {len(compounds)} and {len(pit_laps)}."
            )
        stints: List[StintPlan] = []
        start = 1
        for idx, comp in enumerate(compounds):
            end = int(pit_laps[idx]) if idx < len(pit_laps) else int(total_laps)
            age0 = int(starting_tire_ages[idx]) if starting_tire_ages and idx < len(starting_tire_ages) else 1
            stints.append(StintPlan(compound=comp.upper(), start_lap=start, end_lap=end, starting_tire_age=age0))
            start = end + 1
        plan = StrategyPlan(name=name or "", stints=tuple(stints))
        if not name:
            plan = StrategyPlan(name=plan.short_label, stints=tuple(stints))
        return plan


@dataclass(frozen=True)
class SimulationConfig:
    """Global physical and race-condition parameters for a simulation."""

    total_laps: int
    base_lap_time_s: float = 92.0
    pit_loss_green_s: float = 22.0
    pit_loss_vsc_s: float = 13.0
    pit_loss_sc_s: float = 10.0
    fuel_effect_s_per_lap: float = 0.055
    track_temp_c: float = 32.0
    reference_track_temp_c: float = 32.0
    temp_deg_sensitivity: float = 0.012  # +1.2% deg per °C above reference
    track_evolution_s_per_lap: float = -0.008  # Slight rubbering-in grip gain (negative = faster)
    deg_scale: float = 1.0  # Circuit abrasiveness / scaling factor
    traffic_loss_per_lap_s: float = 0.55  # Dirty-air loss after exiting pits
    traffic_window_laps: int = 2  # Laps affected by post-pit traffic
    sc_pace_penalty_s: float = 28.0  # Slowdown per lap under full SC
    vsc_pace_penalty_s: float = 16.0  # Slowdown per lap under VSC
    sc_wear_factor: float = 0.20  # Reduced tire wear rate under SC
    vsc_wear_factor: float = 0.35  # Reduced tire wear rate under VSC
    lap1_launch_penalty_s: float = 0.0  # Optional standing-start lap-1 penalty
    compound_params: Mapping[str, CompoundParams] = field(default_factory=lambda: dict(DEFAULT_COMPOUND_PARAMS))
    safety_car_events: Tuple[SafetyCarEvent, ...] = ()
    weather_events: Tuple[WeatherEvent, ...] = ()
    is_wet_declared: bool = False


@dataclass
class SimulationResult:
    """Detailed lap-by-lap output of a deterministic race simulation."""

    strategy: StrategyPlan
    total_race_time_s: float
    total_pit_loss_s: float
    total_deg_loss_s: float
    total_fuel_loss_s: float
    total_traffic_loss_s: float
    total_weather_loss_s: float
    laps_df: pd.DataFrame
    pit_stop_summary: pd.DataFrame
    warnings: List[str] = field(default_factory=list)


def get_track_status_map(total_laps: int, events: Tuple[SafetyCarEvent, ...]) -> Dict[int, str]:
    """Return mapping lap_number -> 'GREEN' | 'VSC' | 'SC' (SC takes priority over VSC)."""
    status = {lap: "GREEN" for lap in range(1, total_laps + 1)}
    for ev in events:
        for lap in range(max(1, ev.start_lap), min(total_laps, ev.end_lap) + 1):
            if ev.kind == "SC" or status[lap] == "GREEN":
                status[lap] = ev.kind
    return status


def get_weather_map(total_laps: int, events: Tuple[WeatherEvent, ...]) -> Dict[int, str]:
    """Return mapping lap_number -> 'DRY' | 'DAMP' | 'WET'."""
    cond = {lap: "DRY" for lap in range(1, total_laps + 1)}
    for ev in events:
        for lap in range(max(1, ev.start_lap), min(total_laps, ev.end_lap) + 1):
            cond[lap] = ev.condition.upper()
    return cond


def weather_mismatch_penalty(compound: str, track_condition: str) -> float:
    """Approximate lap-time penalty (seconds) for tire/surface condition mismatch."""
    comp = compound.upper()
    cond = track_condition.upper()
    penalties = {
        ("DRY", "SLICK"): 0.0,
        ("DRY", "INTERMEDIATE"): 4.5,
        ("DRY", "WET"): 9.5,
        ("DAMP", "SLICK"): 6.5,
        ("DAMP", "INTERMEDIATE"): 0.0,
        ("DAMP", "WET"): 2.4,
        ("WET", "SLICK"): 14.0,
        ("WET", "INTERMEDIATE"): 3.2,
        ("WET", "WET"): 0.0,
    }
    tire_group = "SLICK" if comp in DRY_COMPOUNDS else comp
    return penalties.get((cond, tire_group), 0.0)


def compute_tire_degradation(
    params: CompoundParams,
    tire_age: float,
    track_temp_c: float,
    reference_track_temp_c: float = 32.0,
    temp_sensitivity: float = 0.012,
    deg_scale: float = 1.0,
) -> float:
    """Compute tire degradation lap-time penalty D(a, T) in seconds.

    D(a, T) = s * phi(T) * [alpha * (a - 1) + beta * (a - 1)^2 + gamma * max(0, a - a_cliff)^1.5]
    where phi(T) = clip(1 + kappa_T * (T - T_ref), 0.70, 1.40).
    """
    effective_age = max(1.0, float(tire_age))
    delta_age = effective_age - 1.0
    temp_factor = float(np.clip(1.0 + temp_sensitivity * (track_temp_c - reference_track_temp_c), 0.70, 1.40))

    wear = params.linear_deg_s_per_lap * delta_age + params.quad_deg_s_per_lap2 * (delta_age ** 2)
    if effective_age > params.cliff_lap:
        wear += params.cliff_penalty_s * ((effective_age - params.cliff_lap) ** 1.5)
    return max(0.0, deg_scale * temp_factor * wear)


def validate_strategy(
    strategy: StrategyPlan,
    config: SimulationConfig,
    enforce_two_compound_rule: bool = True,
    min_stint_laps: int = 1,
    max_sets_per_compound: Optional[Mapping[str, int]] = None,
) -> List[str]:
    """Validate a StrategyPlan against physical, race-distance, and FIA-style rules.

    Returns a list of error strings (empty list means valid).
    """
    errors: List[str] = []
    if config.total_laps < 1:
        errors.append(f"Race distance must be at least 1 lap (got {config.total_laps}).")
        return errors

    if not strategy.stints:
        errors.append("Strategy must contain at least one stint.")
        return errors

    expected_start = 1
    compound_counts: Dict[str, int] = {}
    has_wet_tire = False
    has_wet_event = any(ev.condition.upper() in ("DAMP", "WET") for ev in config.weather_events)

    for idx, stint in enumerate(strategy.stints, start=1):
        comp = stint.compound.upper()
        if comp not in config.compound_params:
            errors.append(f"Stint {idx}: unknown tire compound '{comp}'.")
        else:
            compound_counts[comp] = compound_counts.get(comp, 0) + 1
            if comp in WET_COMPOUNDS:
                has_wet_tire = True

        if stint.start_lap != expected_start:
            errors.append(
                f"Stint {idx}: expected start lap {expected_start}, got {stint.start_lap} (gap or overlap detected)."
            )
        if stint.end_lap < stint.start_lap:
            errors.append(f"Stint {idx}: end lap ({stint.end_lap}) precedes start lap ({stint.start_lap}).")
        elif stint.length < min_stint_laps:
            errors.append(
                f"Stint {idx}: length ({stint.length} laps) is below minimum allowed ({min_stint_laps} laps)."
            )
        if stint.end_lap > config.total_laps:
            errors.append(
                f"Stint {idx}: end lap ({stint.end_lap}) exceeds race distance ({config.total_laps} laps)."
            )
        if stint.starting_tire_age < 1:
            errors.append(f"Stint {idx}: starting tire age must be >= 1 (got {stint.starting_tire_age}).")

        expected_start = stint.end_lap + 1

    if strategy.stints[-1].end_lap != config.total_laps:
        errors.append(
            f"Strategy ends at lap {strategy.stints[-1].end_lap}, but race distance is {config.total_laps} laps."
        )

    # Check pit laps strictly inside (1, total_laps - 1)
    prev_pit = 0
    for pit_lap in strategy.pit_laps:
        if pit_lap < 1 or pit_lap >= config.total_laps:
            errors.append(f"Invalid pit-stop lap {pit_lap}; must be in [1, {config.total_laps - 1}].")
        if pit_lap <= prev_pit:
            errors.append(f"Pit-stop laps must be strictly increasing (saw {pit_lap} after {prev_pit}).")
        prev_pit = pit_lap

    # FIA dry-race regulation: must use at least two different slick specifications
    if enforce_two_compound_rule and not config.is_wet_declared and not has_wet_tire and not has_wet_event:
        distinct_dry = {c for c in strategy.compounds if c in DRY_COMPOUNDS}
        if len(distinct_dry) < 2:
            errors.append(
                "Dry-race regulation violated: strategy must use at least two distinct dry compounds (e.g., SOFT and MEDIUM)."
            )

    # Tire set allocation limits
    if max_sets_per_compound is not None:
        for comp, used in compound_counts.items():
            limit = max_sets_per_compound.get(comp)
            if limit is not None and used > limit:
                errors.append(
                    f"Tire allocation exceeded for {comp}: strategy uses {used} sets, max allowed is {limit}."
                )

    return errors


def simulate_race(
    strategy: StrategyPlan,
    config: SimulationConfig,
    enforce_two_compound_rule: bool = True,
    max_sets_per_compound: Optional[Mapping[str, int]] = None,
) -> SimulationResult:
    """Run exact lap-by-lap deterministic race simulation for the given strategy."""
    errors = validate_strategy(
        strategy,
        config,
        enforce_two_compound_rule=enforce_two_compound_rule,
        max_sets_per_compound=max_sets_per_compound,
    )
    if errors:
        raise ValueError("Invalid race strategy:\n- " + "\n- ".join(errors))

    status_map = get_track_status_map(config.total_laps, config.safety_car_events)
    weather_map = get_weather_map(config.total_laps, config.weather_events)
    pit_lap_set = set(strategy.pit_laps)

    rows: List[Dict[str, object]] = []
    pit_rows: List[Dict[str, object]] = []
    sim_warnings: List[str] = []

    cum_time = 0.0
    total_pit_loss = 0.0
    total_deg_loss = 0.0
    total_fuel_loss = 0.0
    total_traffic_loss = 0.0
    total_weather_loss = 0.0

    # Track remaining post-pit traffic laps
    traffic_remaining = 0

    for stint_idx, stint in enumerate(strategy.stints, start=1):
        comp = stint.compound.upper()
        params = config.compound_params[comp]
        if stint.length > params.max_recommended_stint:
            sim_warnings.append(
                f"Stint {stint_idx} ({comp}, {stint.length} laps) exceeds advisory limit "
                f"({params.max_recommended_stint} laps); steep cliff degradation applied."
            )

        tire_age = float(stint.starting_tire_age)

        for lap in range(stint.start_lap, stint.end_lap + 1):
            track_status = status_map[lap]
            weather_cond = weather_map[lap]

            # Degradation at current tire age
            deg_s = compute_tire_degradation(
                params=params,
                tire_age=tire_age,
                track_temp_c=config.track_temp_c,
                reference_track_temp_c=config.reference_track_temp_c,
                temp_sensitivity=config.temp_deg_sensitivity,
                deg_scale=config.deg_scale,
            )

            # Linear fuel burn: heavy at start, zero remaining at final lap
            fuel_s = config.fuel_effect_s_per_lap * (config.total_laps - lap)

            # Track evolution (rubbering in)
            evo_s = config.track_evolution_s_per_lap * (lap - 1)

            # Post-pit dirty-air traffic delay (only under green flag)
            traffic_s = 0.0
            if traffic_remaining > 0:
                if track_status == "GREEN":
                    traffic_s = config.traffic_loss_per_lap_s
                traffic_remaining -= 1

            # Weather / compound mismatch penalty
            weather_s = weather_mismatch_penalty(comp, weather_cond)

            # Track neutralization pace penalty
            sc_s = 0.0
            if track_status == "SC":
                sc_s = config.sc_pace_penalty_s
            elif track_status == "VSC":
                sc_s = config.vsc_pace_penalty_s

            # Optional standing start penalty
            launch_s = config.lap1_launch_penalty_s if lap == 1 else 0.0

            # Pit-stop loss on the lap the driver pits
            pit_s = 0.0
            if lap in pit_lap_set:
                if track_status == "SC":
                    pit_s = config.pit_loss_sc_s
                elif track_status == "VSC":
                    pit_s = config.pit_loss_vsc_s
                else:
                    pit_s = config.pit_loss_green_s
                next_comp = strategy.stints[stint_idx].compound.upper()
                pit_rows.append(
                    {
                        "Stop": stint_idx,
                        "PitLap": lap,
                        "OldCompound": comp,
                        "NewCompound": next_comp,
                        "TrackStatus": track_status,
                        "PitLossSeconds": round(pit_s, 3),
                        "OldStintLength": stint.length,
                    }
                )

            lap_time = (
                config.base_lap_time_s
                + params.pace_offset_s
                + deg_s
                + fuel_s
                + evo_s
                + traffic_s
                + weather_s
                + sc_s
                + launch_s
                + pit_s
            )
            cum_time += lap_time
            total_pit_loss += pit_s
            total_deg_loss += deg_s
            total_fuel_loss += fuel_s
            total_traffic_loss += traffic_s
            total_weather_loss += weather_s

            rows.append(
                {
                    "Lap": lap,
                    "Stint": stint_idx,
                    "Compound": comp,
                    "TireAge": round(tire_age, 2),
                    "TrackStatus": track_status,
                    "Weather": weather_cond,
                    "BasePace": config.base_lap_time_s,
                    "CompoundOffset": params.pace_offset_s,
                    "TireDeg": deg_s,
                    "FuelDelta": fuel_s,
                    "TrackEvo": evo_s,
                    "TrafficDelta": traffic_s,
                    "WeatherDelta": weather_s,
                    "SCDelta": sc_s,
                    "PitLoss": pit_s,
                    "LapTime": lap_time,
                    "CumulativeTime": cum_time,
                    "IsPitLap": lap in pit_lap_set,
                }
            )

            # Tire wears less under SC / VSC
            if track_status == "SC":
                tire_age += config.sc_wear_factor
            elif track_status == "VSC":
                tire_age += config.vsc_wear_factor
            else:
                tire_age += 1.0

        # Schedule post-pit traffic penalty for the start of the NEXT stint
        if stint_idx < len(strategy.stints):
            traffic_remaining = config.traffic_window_laps

    return SimulationResult(
        strategy=strategy,
        total_race_time_s=cum_time,
        total_pit_loss_s=total_pit_loss,
        total_deg_loss_s=total_deg_loss,
        total_fuel_loss_s=total_fuel_loss,
        total_traffic_loss_s=total_traffic_loss,
        total_weather_loss_s=total_weather_loss,
        laps_df=pd.DataFrame(rows),
        pit_stop_summary=pd.DataFrame(pit_rows),
        warnings=sim_warnings,
    )
