"""Core configuration, physical defaults, circuit profiles, and styling constants for PitWall."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FASTF1_CACHE_DIR = DATA_DIR / "cache" / "fastf1"
OPENF1_CACHE_DIR = DATA_DIR / "cache" / "openf1"
ASSETS_DIR = PROJECT_ROOT / "assets"

# ---------------------------------------------------------------------------
# Disclaimer & Metadata
# ---------------------------------------------------------------------------
APP_NAME = "PitWall"
APP_SUBTITLE = "Formula 1 Race Strategy Simulator"
APP_DISCLAIMER = (
    "PitWall is an independent educational and analytical engineering tool. "
    "It does not reproduce proprietary Formula 1 team strategy models. "
    "Historical race data (when loaded from FastF1/OpenF1) is strictly separated "
    "from simulated predictions, estimated parameters, and synthetic demo data."
)

# ---------------------------------------------------------------------------
# Tire Compounds & Recognizable Colors (no protected branding)
# ---------------------------------------------------------------------------
DRY_COMPOUNDS: Tuple[str, ...] = ("SOFT", "MEDIUM", "HARD")
WET_COMPOUNDS: Tuple[str, ...] = ("INTERMEDIATE", "WET")
ALL_COMPOUNDS: Tuple[str, ...] = DRY_COMPOUNDS + WET_COMPOUNDS

COMPOUND_COLORS: Dict[str, str] = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFD12E",
    "HARD": "#EAEAEA",
    "INTERMEDIATE": "#39B54A",
    "WET": "#0090FF",
    "UNKNOWN": "#7A8291",
}

COMPOUND_SHORT: Dict[str, str] = {
    "SOFT": "S",
    "MEDIUM": "M",
    "HARD": "H",
    "INTERMEDIATE": "I",
    "WET": "W",
    "UNKNOWN": "?",
}

DEFAULT_MAX_SETS_PER_COMPOUND: Dict[str, int] = {
    "SOFT": 4,
    "MEDIUM": 3,
    "HARD": 2,
    "INTERMEDIATE": 4,
    "WET": 3,
}

# ---------------------------------------------------------------------------
# Plotly / Dashboard Engineering Theme
# ---------------------------------------------------------------------------
PLOTLY_THEME: Dict[str, str] = {
    "bg": "#0B0D11",
    "card": "#141821",
    "surface": "#1A1F2C",
    "grid": "#232938",
    "border": "#2A3244",
    "text": "#E6EAF0",
    "muted": "#94A0B4",
    "accent": "#E10600",
    "accent_soft": "rgba(225, 6, 0, 0.18)",
    "positive": "#22C55E",
    "warning": "#F59E0B",
    "info": "#3B82F6",
    "sc_band": "rgba(245, 158, 11, 0.16)",
    "vsc_band": "rgba(59, 130, 246, 0.15)",
    "wet_band": "rgba(0, 144, 255, 0.12)",
}

STRATEGY_PALETTE: Tuple[str, ...] = (
    "#E10600",
    "#3B82F6",
    "#22C55E",
    "#F59E0B",
    "#A855F7",
    "#14B8A6",
    "#EC4899",
)


# ---------------------------------------------------------------------------
# Physical Compound Parameter Dataclass & Defaults
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CompoundParams:
    """Physically interpretable tire compound performance & degradation model."""

    name: str
    pace_offset_s: float  # Seconds relative to Medium baseline (negative = faster)
    linear_deg_s_per_lap: float  # Linear wear rate (s/lap of tire age)
    quad_deg_s_per_lap2: float  # Quadratic wear acceleration (s/lap^2)
    cliff_lap: int  # Tire age after which thermal/wear cliff engages
    cliff_penalty_s: float  # Cliff coefficient multiplying (age - cliff_lap)^1.5
    max_recommended_stint: int  # Advisory max stint length (laps)


DEFAULT_COMPOUND_PARAMS: Dict[str, CompoundParams] = {
    "SOFT": CompoundParams(
        name="SOFT",
        pace_offset_s=-0.65,
        linear_deg_s_per_lap=0.095,
        quad_deg_s_per_lap2=0.0022,
        cliff_lap=18,
        cliff_penalty_s=0.14,
        max_recommended_stint=28,
    ),
    "MEDIUM": CompoundParams(
        name="MEDIUM",
        pace_offset_s=0.00,
        linear_deg_s_per_lap=0.055,
        quad_deg_s_per_lap2=0.0011,
        cliff_lap=28,
        cliff_penalty_s=0.10,
        max_recommended_stint=40,
    ),
    "HARD": CompoundParams(
        name="HARD",
        pace_offset_s=0.55,
        linear_deg_s_per_lap=0.032,
        quad_deg_s_per_lap2=0.0005,
        cliff_lap=40,
        cliff_penalty_s=0.08,
        max_recommended_stint=55,
    ),
    "INTERMEDIATE": CompoundParams(
        name="INTERMEDIATE",
        pace_offset_s=1.20,
        linear_deg_s_per_lap=0.045,
        quad_deg_s_per_lap2=0.0008,
        cliff_lap=30,
        cliff_penalty_s=0.09,
        max_recommended_stint=45,
    ),
    "WET": CompoundParams(
        name="WET",
        pace_offset_s=3.40,
        linear_deg_s_per_lap=0.038,
        quad_deg_s_per_lap2=0.0006,
        cliff_lap=35,
        cliff_penalty_s=0.07,
        max_recommended_stint=50,
    ),
}


# ---------------------------------------------------------------------------
# Circuit Profiles (typical reference values for pre-race / offline defaults)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CircuitProfile:
    """Reference circuit parameters (estimated defaults, not team telemetry)."""

    name: str
    country: str
    total_laps: int
    base_lap_time_s: float  # Zero-fuel, fresh-Medium reference lap time (s)
    pit_loss_green_s: float  # Green-flag pit lane delta vs staying out (s)
    pit_loss_vsc_s: float  # VSC pit lane delta (s)
    pit_loss_sc_s: float  # Full SC pit lane delta (s)
    fuel_effect_s_per_lap: float  # Lap time penalty per lap of fuel remaining (s)
    reference_track_temp_c: float  # Reference asphalt temp (°C)
    deg_severity: float = 1.0  # Circuit abrasiveness multiplier
    openf1_keywords: Tuple[str, ...] = ()  # Unique circuit/location keywords for multi-race countries


CIRCUIT_DEFAULTS: Dict[str, CircuitProfile] = {
    "Bahrain Grand Prix": CircuitProfile("Bahrain Grand Prix", "Bahrain", 57, 94.0, 22.8, 13.5, 10.5, 0.056, 31.0, 1.25, ("sakhir", "bahrain")),
    "Saudi Arabian Grand Prix": CircuitProfile("Saudi Arabian Grand Prix", "Saudi Arabia", 50, 91.2, 20.5, 12.0, 9.2, 0.054, 34.0, 0.85, ("jeddah", "saudi")),
    "Australian Grand Prix": CircuitProfile("Australian Grand Prix", "Australia", 58, 79.8, 20.2, 11.8, 9.0, 0.050, 30.0, 0.95, ("melbourne", "australia")),
    "Japanese Grand Prix": CircuitProfile("Japanese Grand Prix", "Japan", 53, 93.0, 22.5, 13.2, 10.2, 0.058, 32.0, 1.20, ("suzuka", "japan")),
    "Chinese Grand Prix": CircuitProfile("Chinese Grand Prix", "China", 56, 97.5, 22.0, 13.0, 10.0, 0.055, 29.0, 1.10, ("shanghai", "china")),
    "Miami Grand Prix": CircuitProfile("Miami Grand Prix", "USA", 57, 90.2, 20.8, 12.2, 9.4, 0.052, 42.0, 0.95, ("miami",)),
    "Emilia Romagna Grand Prix": CircuitProfile("Emilia Romagna Grand Prix", "Italy", 63, 78.2, 26.5, 15.8, 12.2, 0.048, 36.0, 0.90, ("imola", "emilia")),
    "Monaco Grand Prix": CircuitProfile("Monaco Grand Prix", "Monaco", 78, 74.5, 20.0, 11.8, 8.8, 0.040, 38.0, 0.65, ("monaco", "monte carlo")),
    "Canadian Grand Prix": CircuitProfile("Canadian Grand Prix", "Canada", 70, 74.8, 19.5, 11.4, 8.5, 0.044, 32.0, 0.90, ("montreal", "montréal", "canada")),
    "Spanish Grand Prix": CircuitProfile("Spanish Grand Prix", "Spain", 66, 77.2, 22.2, 13.0, 10.0, 0.050, 40.0, 1.18, ("barcelona", "catalunya", "spain")),
    "Austrian Grand Prix": CircuitProfile("Austrian Grand Prix", "Austria", 71, 67.2, 20.4, 12.0, 9.0, 0.042, 41.0, 1.05, ("spielberg", "red bull ring", "austria")),
    "British Grand Prix": CircuitProfile("British Grand Prix", "UK", 52, 89.2, 21.6, 12.8, 9.8, 0.058, 28.0, 1.15, ("silverstone", "british")),
    "Hungarian Grand Prix": CircuitProfile("Hungarian Grand Prix", "Hungary", 70, 80.2, 21.8, 12.8, 9.8, 0.046, 44.0, 1.05, ("budapest", "hungaroring", "hungary")),
    "Belgian Grand Prix": CircuitProfile("Belgian Grand Prix", "Belgium", 44, 106.5, 23.2, 13.6, 10.6, 0.068, 27.0, 1.10, ("spa", "francorchamps", "belgium")),
    "Dutch Grand Prix": CircuitProfile("Dutch Grand Prix", "Netherlands", 72, 73.5, 21.2, 12.5, 9.5, 0.043, 29.0, 1.05, ("zandvoort", "netherlands")),
    "Italian Grand Prix": CircuitProfile("Italian Grand Prix", "Italy", 53, 82.0, 24.0, 14.2, 11.0, 0.052, 40.0, 0.80, ("monza",)),
    "Azerbaijan Grand Prix": CircuitProfile("Azerbaijan Grand Prix", "Azerbaijan", 51, 105.0, 20.6, 12.2, 9.2, 0.055, 34.0, 0.85, ("baku", "azerbaijan")),
    "Singapore Grand Prix": CircuitProfile("Singapore Grand Prix", "Singapore", 62, 95.5, 28.2, 16.8, 13.0, 0.054, 35.0, 1.00, ("marina bay", "singapore")),
    "United States Grand Prix": CircuitProfile("United States Grand Prix", "USA", 56, 97.2, 21.4, 12.6, 9.6, 0.055, 38.0, 1.15, ("austin", "cota", "americas")),
    "Mexico City Grand Prix": CircuitProfile("Mexico City Grand Prix", "Mexico", 71, 79.5, 22.0, 13.0, 10.0, 0.045, 42.0, 0.88, ("mexico city", "rodriguez", "rodríguez")),
    "São Paulo Grand Prix": CircuitProfile("São Paulo Grand Prix", "Brazil", 71, 72.8, 21.0, 12.4, 9.4, 0.044, 36.0, 1.02, ("interlagos", "sao paulo", "são paulo", "brazil")),
    "Las Vegas Grand Prix": CircuitProfile("Las Vegas Grand Prix", "USA", 50, 96.5, 20.5, 12.0, 9.2, 0.056, 18.0, 0.80, ("las vegas", "vegas")),
    "Qatar Grand Prix": CircuitProfile("Qatar Grand Prix", "Qatar", 57, 84.5, 23.0, 13.5, 10.4, 0.055, 32.0, 1.28, ("lusail", "qatar")),
    "Abu Dhabi Grand Prix": CircuitProfile("Abu Dhabi Grand Prix", "UAE", 58, 87.2, 21.6, 12.7, 9.7, 0.052, 33.0, 0.95, ("yas marina", "abu dhabi")),
}

DEFAULT_CIRCUIT_LIST: Tuple[str, ...] = tuple(CIRCUIT_DEFAULTS.keys())
SUPPORTED_SEASONS: Tuple[int, ...] = (2025, 2024, 2023, 2022, 2021)


def get_circuit_profile(event_name: str, total_laps_override: int | None = None, base_lap_override: float | None = None) -> CircuitProfile:
    """Look up circuit defaults by event name with fuzzy fallback."""
    if event_name in CIRCUIT_DEFAULTS:
        profile = CIRCUIT_DEFAULTS[event_name]
    else:
        lower = event_name.lower()
        profile = None
        for key, candidate in CIRCUIT_DEFAULTS.items():
            if candidate.country.lower() in lower or key.split()[0].lower() in lower:
                profile = candidate
                break
        if profile is None:
            profile = CircuitProfile(
                name=event_name,
                country="Unknown",
                total_laps=57,
                base_lap_time_s=90.0,
                pit_loss_green_s=22.0,
                pit_loss_vsc_s=13.0,
                pit_loss_sc_s=10.0,
                fuel_effect_s_per_lap=0.052,
                reference_track_temp_c=32.0,
                deg_severity=1.0,
            )

    if total_laps_override is not None or base_lap_override is not None:
        return CircuitProfile(
            name=profile.name,
            country=profile.country,
            total_laps=total_laps_override if total_laps_override is not None else profile.total_laps,
            base_lap_time_s=base_lap_override if base_lap_override is not None else profile.base_lap_time_s,
            pit_loss_green_s=profile.pit_loss_green_s,
            pit_loss_vsc_s=profile.pit_loss_vsc_s,
            pit_loss_sc_s=profile.pit_loss_sc_s,
            fuel_effect_s_per_lap=profile.fuel_effect_s_per_lap,
            reference_track_temp_c=profile.reference_track_temp_c,
            deg_severity=profile.deg_severity,
        )
    return profile


def format_race_time(seconds: float) -> str:
    """Format total race seconds into H:MM:SS.mmm."""
    if seconds < 0:
        return f"-{format_race_time(-seconds)}"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:06.3f}"
    return f"{minutes}:{secs:06.3f}"


def format_lap_time(seconds: float) -> str:
    """Format single lap seconds into M:SS.mmm."""
    if seconds < 0:
        return f"-{format_lap_time(-seconds)}"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}:{secs:06.3f}"


def format_delta(seconds: float) -> str:
    """Format signed time delta in seconds."""
    if abs(seconds) < 0.0005:
        return "0.000s"
    return f"{seconds:+.3f}s"
