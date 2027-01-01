"""
HTTP Integration Tests for the DataVoley Visual Studio FastAPI Endpoints via TestClient.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from data_voley.api.server import app


@pytest.fixture
def client() -> TestClient:
    """Return a TestClient bound to the FastAPI Studio application."""
    return TestClient(app)


def test_connect_stream_first_step_workflow(client: TestClient) -> None:
    """Verify POST /api/connect-stream configures Municipal format, set results, and start minute."""
    resp = client.post(
        "/api/connect-stream",
        json={
            "stream_url": "https://stream.fivb.org/live/match123.m3u8",
            "start_minute": "12:30",
            "home_name": "CV Madrid",
            "away_name": "Unicaja Almería",
            "match_format": "MUNICIPAL_3",
            "initial_rotation": 2,
            "initial_server": "HOME",
            "set_results": [
                {"set_num": 1, "home": 25, "away": 19},
                {"set_num": 2, "home": 21, "away": 25},
                {"set_num": 3, "home": 15, "away": 11},
            ],
            "auto_analyze": True,
        },
    )
    assert resp.status_code == 200
    state = resp.json()
    assert state["match"]["stream_url"] == "https://stream.fivb.org/live/match123.m3u8"
    assert state["match"]["start_offset_seconds"] == 750.0
    assert state["match"]["start_time_formatted"] == "12:30"
    assert state["match"]["match_format"] == "MUNICIPAL_3"
    assert state["match"]["max_sets"] == 3
    assert state["match"]["sets_won"] == {"HOME": 2, "AWAY": 1}
    assert state["set_scoreboards"]["3"]["HOME"] == 15
    assert state["set_scoreboards"]["3"]["AWAY"] == 11
    assert state["set_scoreboards"]["3"]["target_pts"] == 15


def test_oficial_best_of_five_format_workflow(client: TestClient) -> None:
    """Verify Best of 5 format ('OFICIAL_5': wins with 3 sets) over HTTP."""
    resp = client.post(
        "/api/connect-stream",
        json={
            "stream_url": "https://stream.fivb.org/live/vnl_bo5.m3u8",
            "match_format": "OFICIAL_5",
            "set_results": [
                {"set_num": 1, "home": 25, "away": 22},
                {"set_num": 2, "home": 20, "away": 25},
                {"set_num": 3, "home": 25, "away": 18},
                {"set_num": 4, "home": 25, "away": 23},
            ],
            "auto_analyze": True,
        },
    )
    assert resp.status_code == 200
    state = resp.json()
    assert state["match"]["match_format"] == "OFICIAL_5"
    assert state["match"]["max_sets"] == 5
    assert state["match"]["sets_needed_to_win"] == 3
    assert state["match"]["sets_won"] == {"HOME": 3, "AWAY": 1}


def test_studio_health_and_initial_seeded_charts(client: TestClient) -> None:
    """Verify GET /health, GET /, POST /api/reset, and GET /api/state over HTTP."""
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers["content-type"]

    reset_resp = client.post("/api/reset")
    assert reset_resp.status_code == 200
    state = reset_resp.json()

    assert state["active_scope"] == "ALL"
    assert state["available_sets"] == [1, 2, 3]
    assert "set_comparison" in state["analytics"]
    assert "ALL" in state["analytics"]["set_comparison"]
    assert "1" in state["analytics"]["set_comparison"]
    assert "2" in state["analytics"]["set_comparison"]
    assert "3" in state["analytics"]["set_comparison"]

    get_resp = client.get("/api/state", params={"scope": "1"})
    assert get_resp.status_code == 200
    assert get_resp.json()["active_scope"] == "1"


def test_per_set_vs_full_match_scope_filtering(client: TestClient) -> None:
    """Verify POST /api/scope filters charts by Set 1, Set 2, Set 3, and Full Match ('ALL')."""
    client.post("/api/reset")

    # Filter by Set 1 (where R3 had the highest serve errors)
    resp_s1 = client.post("/api/scope", json={"scope": "1"})
    assert resp_s1.status_code == 200
    state_s1 = resp_s1.json()
    assert state_s1["active_scope"] == "1"
    assert state_s1["analytics"]["most_vulnerable_rotation"]["rotation"] == "R3"
    assert all(t["set_number"] == 1 for t in state_s1["trajectories"])

    # Filter by Set 2 (where R5 had the highest serve errors)
    resp_s2 = client.post("/api/scope", json={"scope": "2"})
    assert resp_s2.status_code == 200
    state_s2 = resp_s2.json()
    assert state_s2["active_scope"] == "2"
    assert state_s2["analytics"]["most_vulnerable_rotation"]["rotation"] == "R5"
    assert all(t["set_number"] == 2 for t in state_s2["trajectories"])

    # Filter back to ALL (Entire Match)
    resp_all = client.post("/api/scope", json={"scope": "ALL"})
    assert resp_all.status_code == 200
    state_all = resp_all.json()
    assert state_all["active_scope"] == "ALL"
    s1_atks = state_all["analytics"]["set_comparison"]["1"]["total_attacks"]
    s2_atks = state_all["analytics"]["set_comparison"]["2"]["total_attacks"]
    s3_atks = state_all["analytics"]["set_comparison"]["3"]["total_attacks"]
    tot_atks = state_all["analytics"]["set_comparison"]["ALL"]["total_attacks"]
    assert tot_atks == s1_atks + s2_atks + s3_atks


def test_interactive_court_click_maps_homography_and_updates_charts(client: TestClient) -> None:
    """Verify POST /api/court-action maps 2D court click to FIVB Zone 4 and records the spike."""
    client.post("/api/reset")
    resp = client.post(
        "/api/court-action",
        json={
            "x": 1.5,
            "y": 7.5,
            "action_type": "ATTACK",
            "outcome": "KILL",
            "target_zone": 5,
        },
    )
    assert resp.status_code == 200
    mapped = resp.json()["last_mapped_point"]
    assert mapped["is_in_bounds"] is True
    assert mapped["team_side"] == "HOME"
    assert mapped["zone"] == "Z4"


def test_rotation_override_and_hybrid_hotkey_tagging(client: TestClient) -> None:
    """Verify POST /api/rotation, POST /api/hybrid-tag, and POST /api/rally over HTTP."""
    client.post("/api/reset")
    rot_resp = client.post("/api/rotation", json={"team": "HOME", "rotation": 5})
    assert rot_resp.status_code == 200
    state = rot_resp.json()
    assert state["tactical"]["HOME"]["rotation"] == "R5"
    assert state["tactical"]["HOME"]["setter_zone"] == 5

    tag_resp = client.post("/api/hybrid-tag", json={"hotkey": "v"})
    assert tag_resp.status_code == 200
    assert len(tag_resp.json()["recent_attacks"]) > 0

    rally_resp = client.post("/api/rally", json={"winner": "HOME", "is_referee_or_cut": False})
    assert rally_resp.status_code == 200


def test_point_by_point_score_progression_by_set(client: TestClient) -> None:
    """Verify each set records the point-by-point running score (1-0, 2-0, 2-1... up to final score)."""
    resp = client.post("/api/reset")
    assert resp.status_code == 200
    prog = resp.json()["score_progression"]

    assert "1" in prog and "2" in prog and "3" in prog
    s1_prog = prog["1"]

    # Set 1 is 25-21 -> 46 total rallies
    assert len(s1_prog) == 46
    assert s1_prog[0]["rally"] == 1
    assert s1_prog[0]["home"] + s1_prog[0]["away"] == 1
    assert s1_prog[-1]["home"] == 25
    assert s1_prog[-1]["away"] == 21
    assert s1_prog[-1]["score"] == "25-21"

    # Verify every consecutive step increments either home or away by exactly 1
    prev_h, prev_a = 0, 0
    for step in s1_prog:
        dh = step["home"] - prev_h
        da = step["away"] - prev_a
        assert (dh == 1 and da == 0) or (dh == 0 and da == 1)
        prev_h, prev_a = step["home"], step["away"]
