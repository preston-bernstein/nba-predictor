"""Exact-value tests for the domain core, so a changed constant or operator fails a test."""

import math
from typing import Any

import pandas as pd
import pytest

from nba_predictor.domain import elo as elo_mod
from nba_predictor.domain import transform as tf
from nba_predictor.domain.elo import EloConfig, add_elo
from nba_predictor.domain.normalizer import (
    TeamNormalizeError,
    _clean,
    canonical_name,
    normalize_team,
)


def _e_home(rh: float, ra: float, adv: float) -> float:
    return 1 / (1 + 10 ** ((ra - (rh + adv)) / 400))


def test_expect_home_known_values() -> None:
    assert elo_mod._expect_home(1500, 1500, 0) == 0.5
    assert elo_mod._expect_home(1500, 1500, 50) == pytest.approx(0.5714631, abs=1e-6)
    assert elo_mod._expect_home(1400, 1600, 0) == pytest.approx(1 / (1 + 10**0.5))
    assert elo_mod._expect_home(1600, 1400, 0) == pytest.approx(1 / (1 + 10**-0.5))
    assert elo_mod._expect_home(1500, 1500, 400) == pytest.approx(10 / 11)


def test_home_result_win_loss_tie() -> None:
    assert elo_mod._home_result(101.0, 100.0) == 1.0
    assert elo_mod._home_result(100.0, 101.0) == 0.0
    assert elo_mod._home_result(100.0, 100.0) == 0.5


def test_scores_returns_floats_and_names_the_date() -> None:
    row = pd.Series({"home_score": "101", "away_score": 99, "GAME_DATE": "2024-01-02"})
    assert elo_mod._scores(row) == (101.0, 99.0)
    bad = pd.Series({"home_score": "x", "away_score": 99, "GAME_DATE": "2024-01-02"})
    with pytest.raises(ValueError, match=r"^Non-numeric score at 2024-01-02: "):
        elo_mod._scores(bad)
    nan = pd.Series({"home_score": 1, "away_score": float("nan"), "GAME_DATE": "2024-01-02"})
    with pytest.raises(ValueError, match=r"^Non-numeric score at 2024-01-02: NaN$"):
        elo_mod._scores(nan)
    missing_away = pd.Series({"home_score": 1, "GAME_DATE": "2024-01-02"})
    with pytest.raises(ValueError, match="Non-numeric score"):
        elo_mod._scores(missing_away)


def test_elo_defaults() -> None:
    cfg = EloConfig()
    assert (cfg.base, cfg.k, cfg.home_adv) == (1500.0, 20.0, 50.0)


def test_add_elo_updates_ratings_by_the_formula() -> None:
    games = pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-10-02", "2024-10-01", "2024-10-03"]),
        "home_team": ["BOS", "NYK", "NYK"],
        "away_team": ["MIA", "BOS", "MIA"],
        "home_score": [90, 100, 80],
        "away_score": [100, 90, 100],
    })
    cfg = EloConfig(base=1500.0, k=20.0, home_adv=50.0)
    original = games.copy()
    out = add_elo(games, cfg)
    pd.testing.assert_frame_equal(games, original)  # the caller's frame is untouched
    assert list(out["GAME_DATE"]) == sorted(games["GAME_DATE"])

    e1 = _e_home(1500, 1500, 50)
    nyk, bos = 1500 + 20 * (1 - e1), 1500 - 20 * (1 - e1)
    assert out.loc[0, "home_elo_pre"] == 1500 and out.loc[0, "away_elo_pre"] == 1500
    assert out.loc[1, "home_elo_pre"] == pytest.approx(bos)
    assert out.loc[1, "away_elo_pre"] == 1500  # MIA unseen
    e2 = _e_home(bos, 1500, 50)
    mia = 1500 + 20 * ((1 - 0) - (1 - e2))
    bos2 = bos + 20 * (0 - e2)
    assert out.loc[2, "home_elo_pre"] == pytest.approx(nyk)
    assert out.loc[2, "away_elo_pre"] == pytest.approx(mia)
    assert bos2 < bos


def test_add_elo_tie_moves_ratings_toward_expectation() -> None:
    games = pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-10-01", "2024-10-02"]),
        "home_team": ["NYK", "NYK"],
        "away_team": ["BOS", "BOS"],
        "home_score": [100, 100],
        "away_score": [100, 100],
    })
    out = add_elo(games, EloConfig(k=10.0, home_adv=50.0))
    e = _e_home(1500, 1500, 50)
    assert out.loc[1, "home_elo_pre"] == pytest.approx(1500 + 10 * (0.5 - e))
    assert out.loc[1, "away_elo_pre"] == pytest.approx(1500 - 10 * (0.5 - e))


def test_add_elo_default_config_is_used() -> None:
    games = pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-10-01"]),
        "home_team": ["NYK"],
        "away_team": ["BOS"],
        "home_score": [1],
        "away_score": [2],
    })
    out = add_elo(games)
    assert out.loc[0, "home_elo_pre"] == 1500.0
    assert not math.isnan(out.loc[0, "away_elo_pre"])


def _tg() -> pd.DataFrame:
    return pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-01-01", "2024-01-04", "2024-01-05", "2024-01-02"]),
        "team": ["AAA", "AAA", "AAA", "BBB"],
        "pts_for": [100.0, 110.0, 120.0, 90.0],
        "pts_against": [80.0, 90.0, 70.0, 95.0],
    })


def test_team_game_rows_expands_and_sorts() -> None:
    g = pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-01-02", "2024-01-01"]),
        "home_team": ["BBB", "AAA"],
        "away_team": ["AAA", "BBB"],
        "home_score": [90, 100],
        "away_score": [95, 80],
    })
    out = tf.team_game_rows(g)
    assert list(out.columns) == ["GAME_DATE", "team", "pts_for", "pts_against"]
    rows = [(r.team, r.GAME_DATE.day, r.pts_for, r.pts_against) for r in out.itertuples()]
    assert rows == [
        ("AAA", 1, 100, 80),
        ("AAA", 2, 95, 90),
        ("BBB", 1, 80, 100),
        ("BBB", 2, 90, 95),
    ]


def test_add_rest_days_counts_days_since_the_prior_game() -> None:
    out = tf.add_rest_days(_tg().sort_values(["team", "GAME_DATE"]))
    aaa = out[out["team"] == "AAA"]
    assert aaa["rest_days"].isna().tolist() == [True, False, False]
    assert aaa["rest_days"].dropna().tolist() == [3.0, 1.0]
    assert out[out["team"] == "BBB"]["rest_days"].isna().all()
    assert "prev_date" in out.columns


def test_rolling_form_uses_only_prior_games() -> None:
    tg = _tg().sort_values(["team", "GAME_DATE"])
    out = tf.rolling_form(tg, roll=2, minp=2)
    aaa = out[out["team"] == "AAA"]
    assert aaa["off_r10"].isna().tolist() == [True, True, False]
    assert aaa["off_r10"].iloc[2] == pytest.approx(105.0)  # mean of 100, 110; not 120
    assert aaa["def_r10"].iloc[2] == pytest.approx(85.0)  # mean of 80, 90
    one = tf.rolling_form(tg, roll=2, minp=1)
    assert one[one["team"] == "AAA"]["off_r10"].tolist()[1:] == [100.0, 105.0]


def test_rolling_form_defaults() -> None:
    assert (tf.ROLL, tf.MINP) == (10, 3)
    rows = pd.DataFrame({
        "GAME_DATE": pd.date_range("2024-01-01", periods=5),
        "team": ["AAA"] * 5,
        "pts_for": [1.0, 2.0, 3.0, 4.0, 5.0],
        "pts_against": [1.0] * 5,
    })
    out = tf.rolling_form(rows)
    assert out["off_r10"].isna().tolist() == [True, True, True, False, False]
    assert out["off_r10"].iloc[3] == pytest.approx(2.0)


def test_join_matchups_attaches_home_and_away_columns() -> None:
    g = pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-01-02"]),
        "home_team": ["AAA"],
        "away_team": ["BBB"],
    })
    tg = pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-01-02"] * 2),
        "team": ["AAA", "BBB"],
        "off_r10": [101.0, 102.0],
        "def_r10": [91.0, 92.0],
        "rest_days": [2.0, 3.0],
    })
    out = tf.join_matchups(g, tg)
    row = out.iloc[0]
    assert (row.home_off_r10, row.home_def_r10, row.home_rest) == (101.0, 91.0, 2.0)
    assert (row.away_off_r10, row.away_def_r10, row.away_rest) == (102.0, 92.0, 3.0)
    assert len(out) == 1


def test_add_pregame_deltas_subtracts_and_drops_incomplete_rows() -> None:
    gm = pd.DataFrame({
        "home_off_r10": [110.0, None, 100.0],
        "away_off_r10": [100.0, 100.0, 100.0],
        "home_def_r10": [90.0, 90.0, 90.0],
        "away_def_r10": [95.0, 95.0, None],
        "home_rest": [3.0, 3.0, 3.0],
        "away_rest": [1.0, 1.0, 1.0],
    })
    out = tf.add_pregame_deltas(gm)
    assert len(out) == 1
    assert out.loc[0, "delta_off"] == 10.0
    assert out.loc[0, "delta_def"] == -5.0
    assert out.loc[0, "delta_rest"] == 2.0
    assert "delta_off" not in gm.columns


def test_merge_elo_features_sets_delta_elo() -> None:
    gm = pd.DataFrame({
        "GAME_DATE": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "home_team": ["AAA", "AAA"],
        "away_team": ["BBB", "BBB"],
        "home_score": [100, 100],
        "away_score": [90, 90],
        "home_win": [1, 1],
    })
    out = tf.merge_elo_features(gm)
    e = _e_home(1500, 1500, 50)
    assert out.loc[0, "delta_elo"] == 0.0
    assert out.loc[1, "delta_elo"] == pytest.approx(2 * 20 * (1 - e))
    assert "home_win" in out.columns


def test_canonize_team_cols_maps_both_columns_without_mutating() -> None:
    g = pd.DataFrame({"home_team": ["Knicks", "PHX"], "away_team": ["boston", "NYK"]})
    out = tf._canonize_team_cols(g)
    assert out["home_team"].tolist() == ["NYK", "PHO"]
    assert out["away_team"].tolist() == ["BOS", "NYK"]
    assert g["home_team"].tolist() == ["Knicks", "PHX"]
    with pytest.raises(ValueError, match=r"^Unknown team in input games: 'Nope'$"):
        tf._canonize_team_cols(pd.DataFrame({"home_team": ["Nope"], "away_team": ["NYK"]}))


def _season() -> pd.DataFrame:
    rows = []
    for i, day in enumerate(pd.date_range("2024-10-01", periods=10)):
        home, away = ("Knicks", "BOS") if i % 2 == 0 else ("BOS", "NYK")
        rows.append({
            "GAME_DATE": day,
            "home_team": home,
            "away_team": away,
            "home_score": 100 + 3 * i,
            "away_score": 95 + i,
            "home_win": int(100 + 3 * i > 95 + i),
        })
    return pd.DataFrame(rows)


def test_build_features_df_values_and_order() -> None:
    out = tf.build_features_df(_season())
    assert list(out.columns) == [
        "GAME_DATE", "home_team", "away_team",
        "delta_off", "delta_def", "delta_rest", "delta_elo", "home_win",
    ]  # fmt: skip
    # Rolling form needs 3 prior games per team, so the first rows drop out.
    assert out["GAME_DATE"].min() == pd.Timestamp("2024-10-04")
    assert set(out["home_team"]) | set(out["away_team"]) == {"NYK", "BOS"}
    assert out["GAME_DATE"].is_monotonic_increasing
    assert out.index.tolist() == list(range(len(out)))
    # The first kept game (10-04): both teams have 3 earlier games.
    first = out.iloc[0]
    assert first["delta_rest"] == 0.0
    assert first["home_win"] == 1
    assert out["delta_elo"].abs().max() > 0


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("  new-york_knicks ", "NEW YORK KNICKS"),
        ("L.A.  Lakers", "L A LAKERS"),
        ("a\t\nb", "A B"),
        ("   ", ""),
        ("76ers", "76ERS"),
        ("--x--", "X"),
    ],
)
def test_clean(raw: str, cleaned: str) -> None:
    assert _clean(raw) == cleaned


def test_canonical_name_messages_and_values() -> None:
    assert canonical_name(" nyk ") == "NEW YORK KNICKS"
    with pytest.raises(TeamNormalizeError, match=r"^Code must be a non-empty string\.$"):
        canonical_name("  ")
    not_a_string: Any = None
    with pytest.raises(TeamNormalizeError, match=r"^Code must be a non-empty string\.$"):
        canonical_name(not_a_string)
    with pytest.raises(TeamNormalizeError, match=r"^Unknown team code 'ZZZ'\.$"):
        canonical_name("ZZZ")


def test_normalize_team_messages() -> None:
    with pytest.raises(TeamNormalizeError, match=r"^Unknown team: empty or whitespace\.$"):
        normalize_team("  ")
    with pytest.raises(TeamNormalizeError, match=r"^Unknown team 'Nope'\. Try a code like NYK"):
        normalize_team("Nope")
    assert normalize_team("PHX") == "PHO"
    assert normalize_team("Philadelphia 76ers") == "PHI"
    assert normalize_team("nyk") == "NYK"
