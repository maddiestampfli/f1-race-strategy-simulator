"""Unit tests for OpenF1 session matching, SC/VSC state-machine parsing, and error handling."""

from __future__ import annotations

import pandas as pd

from src.data_loader import (
    _estimate_green_pit_loss,
    _summarize_weather,
    match_openf1_session_from_list,
    parse_openf1_neutralizations,
)


def test_match_openf1_distinguishes_multi_race_countries():
    sessions_2024 = [
        {"country_name": "Italy", "location": "Imola", "circuit_short_name": "Imola", "meeting_name": "Emilia Romagna Grand Prix", "session_key": 9515},
        {"country_name": "Italy", "location": "Monza", "circuit_short_name": "Monza", "meeting_name": "Italian Grand Prix", "session_key": 9590},
        {"country_name": "United States", "location": "Miami", "circuit_short_name": "Miami", "meeting_name": "Miami Grand Prix", "session_key": 9507},
        {"country_name": "United States", "location": "Austin", "circuit_short_name": "Austin", "meeting_name": "United States Grand Prix", "session_key": 9617},
        {"country_name": "United States", "location": "Las Vegas", "circuit_short_name": "Las Vegas", "meeting_name": "Las Vegas Grand Prix", "session_key": 9644},
    ]
    assert match_openf1_session_from_list(sessions_2024, "Italian Grand Prix")["session_key"] == 9590
    assert match_openf1_session_from_list(sessions_2024, "Emilia Romagna Grand Prix")["session_key"] == 9515
    assert match_openf1_session_from_list(sessions_2024, "Miami Grand Prix")["session_key"] == 9507
    assert match_openf1_session_from_list(sessions_2024, "United States Grand Prix")["session_key"] == 9617
    assert match_openf1_session_from_list(sessions_2024, "Las Vegas Grand Prix")["session_key"] == 9644
    assert match_openf1_session_from_list([], "Bahrain Grand Prix") is None


def test_parse_openf1_neutralizations_multilap_sc_and_vsc():
    rc = [
        {"date": "2024-06-09T18:00:00", "lap_number": 1, "flag": "GREEN", "scope": "Track", "message": "GREEN LIGHT - PIT EXIT OPEN"},
        {"date": "2024-06-09T18:01:00", "lap_number": 1, "flag": "RED", "scope": "Track", "message": "SYSTEM TEST RED FLAG"},
        {"date": "2024-06-09T18:40:00", "lap_number": 25, "flag": None, "scope": None, "message": "SAFETY CAR DEPLOYED"},
        {"date": "2024-06-09T18:48:00", "lap_number": 29, "flag": None, "scope": None, "message": "SAFETY CAR IN THIS LAP"},
        {"date": "2024-06-09T18:49:00", "lap_number": 29, "flag": "CLEAR", "scope": None, "message": "TRACK CLEAR"},
        {"date": "2024-06-09T19:05:00", "lap_number": 40, "flag": None, "scope": None, "message": "VIRTUAL SAFETY CAR DEPLOYED"},
        {"date": "2024-06-09T19:08:00", "lap_number": 42, "flag": None, "scope": None, "message": "VIRTUAL SAFETY CAR ENDING"},
        {"date": "2024-06-09T19:20:00", "lap_number": 54, "flag": None, "scope": None, "message": "SAFETY CAR DEPLOYED"},
        {"date": "2024-06-09T19:28:00", "lap_number": 58, "flag": None, "scope": None, "message": "SAFETY CAR IN THIS LAP"},
    ]
    sc, vsc, red = parse_openf1_neutralizations(rc, total_laps=70)
    assert sc == [25, 26, 27, 28, 29, 54, 55, 56, 57, 58]
    assert vsc == [40, 41, 42]
    assert red == []


def test_parse_openf1_unclosed_sc_closes_at_total_laps_and_red_flag():
    rc = [
        {"date": "2024-01-01T12:00:00", "lap_number": 10, "flag": "RED", "scope": "Track", "message": "RED FLAG"},
        {"date": "2024-01-01T12:20:00", "lap_number": 11, "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"},
        {"date": "2024-01-01T13:00:00", "lap_number": 48, "flag": None, "scope": None, "message": "SAFETY CAR DEPLOYED"},
    ]
    sc, vsc, red = parse_openf1_neutralizations(rc, total_laps=50)
    assert sc == [48, 49, 50]
    assert vsc == []
    assert red == [10, 11]


def test_weather_and_pit_loss_edge_cases():
    summary, rain = _summarize_weather(pd.DataFrame())
    assert summary["track_temp_c"] is None
    assert rain is False

    loss, obs = _estimate_green_pit_loss(pd.DataFrame(), default_pit_loss_s=21.5)
    assert loss == 21.5
    assert obs is False
