"""Offline parsers: Liquipedia wikitext, lineups, team-name keys, OddsPapi and Polymarket closing prices."""
import pandas as pd

import liquipedia as L
import lineup
import odds
import oos_eval as O
import polymarket as PM
import rosters

WIKI = """{{Infobox league|name=Test Cup|liquipediatier=1|sdate=2026-10-01|edate=2026-10-05}}
{{Matchlist|id=x
|M1={{Match
    |opponent1={{TeamOpponent|vitality}}
    |opponent2={{TeamOpponent|spirit}}
    |date=October 3, 2026 - 17:00 {{Abbr/CEST}}
    |hltv=2385000
    |map1={{Map|map=Mirage|finished=true|t1t=7|t1ct=6|t2t=3|t2ct=2}}
    |map2={{Map|map=de_dust2|finished=true|score1=10|score2=13}}
    |map3={{Map|map=Nuke|finished=skip}}
}}
}}"""


def test_blocks_are_balanced_and_whole_names_only():
    found = list(L.blocks(WIKI, "{{Match"))
    assert len(found) == 1  # {{Matchlist is not {{Match
    assert found[0].startswith("{{Match") and found[0].endswith("}}") and "map3" in found[0]


def test_matches_reads_scores_both_ways():
    rows = list(L.matches("Test Cup", WIKI, {"name": "Test Cup", "tier": "1"}))
    assert [(r["map_name"], r["score1_game"], r["score2_game"]) for r in rows] == [("Mirage", 13, 5),
                                                                                   ("Dust2", 10, 13)]
    assert rows[0]["team1_lp"] == "vitality" and rows[0]["bestOf"] == 3 and rows[0]["hltv_match"] == "2385000"
    assert rows[0]["datetime"] == pd.Timestamp("2026-10-03 17:00")


def test_param_and_date():
    assert L.param("{{X|sdate=2026-10-01|edate=}}", "sdate") == "2026-10-01"
    assert L.param("{{X|edate=}}", "edate") == "" and L.param("{{X}}", "edate") == ""
    assert L.parse_date("no date here") is None


def test_team_keys():
    assert O.key("Team Vitality") == O.key("vitality") == "vitality"
    assert O.key("Natus Vincere") != O.key("Vitality")
    assert O.key("FURIA Esports") == "furia" and O.key("MOUZ") == "mouz"
    assert O.key("Team") == "team"  # never empty


def test_lineup_people():
    block = """{{Opponent|Legacy|players={{Persons
    |p1={{Person|arT|flag=br}}
    |p2={{Person|bobz|flag=br|status=sub}}
    |p3={{Person|old|status=former}}
    |c1={{Person|coachy|role=Coach}}
    |p4={{Person|dumau}}
    }}|notes={{Notes|September 27th - {{player|bobz|flag=br}} stands in for arT}}}}"""
    active, subs, former, notes = lineup._people(block)
    assert active == ["arT", "dumau"] and subs == ["bobz"] and former == ["old"]
    assert notes and "bobz stands in for arT" in notes[0]


def test_transfer_pages_cover_every_month():
    pages = rosters.pages(pd.Timestamp("2025-03-15"))
    assert pages[0] == "Player Transfers/2024/January" and pages[-1] == "Player Transfers/2025/March"
    assert len(pages) == 15


def test_oddspapi_closing_is_no_vig_and_before_start():
    def snaps(*prices):
        return {"players": {"0": [{"createdAt": t, "price": p} for t, p in prices]}}
    hist = {"bookmakers": {"pinnacle": {"markets": {odds.WINNER: {"outcomes": {
        "171": snaps(("2026-10-01T10:00:00", 2.0), ("2026-10-01T12:00:00", 1.5), ("2026-10-01T15:00:00", 1.1)),
        "172": snaps(("2026-10-01T10:00:00", 2.0), ("2026-10-01T12:00:00", 3.0), ("2026-10-01T15:00:00", 8.0)),
    }}}}}}
    p = odds.closing(hist, odds.WINNER, "2026-10-01T14:00:00")
    assert abs(p - (1 / 1.5) / (1 / 1.5 + 1 / 3.0)) < 1e-12  # the 12:00 snapshot, margin removed
    assert odds.closing(hist, odds.WINNER, "2026-10-01T09:00:00") is None
    assert odds.closing(None, odds.WINNER, "2026-10-01T14:00:00") is None


def test_polymarket_closing_and_team_matching():
    hist = [{"t": 100, "p": .4}, {"t": 200, "p": .55}, {"t": 300, "p": .9}]
    assert PM.closing(hist, pd.Timestamp(250, unit="s")) == .55
    assert PM.closing(hist, pd.Timestamp(50, unit="s")) is None
    assert PM.same_team("Team Vitality", {"name": "Vitality", "abbreviation": "VIT"}) == 2
    assert PM.same_team("FaZe Clan", {"name": "FaZe"}) == 2
    assert PM.same_team("Team Spirit", {"name": "Vitality"}) == 0
