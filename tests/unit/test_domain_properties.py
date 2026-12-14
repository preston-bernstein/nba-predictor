"""Property tests for the domain core: Elo and the rolling-form features."""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nba_predictor.domain.elo import EloConfig, _expect_home, add_elo
from nba_predictor.domain.transform import rolling_form

TEAMS = ["BOS", "NYK", "LAL", "MIA", "DEN"]


@st.composite
def schedules(draw, min_games=1, max_games=25):
    """One game per day, so the sort by date has no ties."""
    n = draw(st.integers(min_games, max_games))
    rows = []
    for day in range(n):
        home, away = draw(st.permutations(TEAMS).map(lambda p: p[:2]))
        rows.append({
            "GAME_DATE": pd.Timestamp("2025-01-01") + pd.Timedelta(days=day),
            "home_team": home,
            "away_team": away,
            "home_score": draw(st.integers(70, 140)),
            "away_score": draw(st.integers(70, 140)),
        })
    return pd.DataFrame(rows)


ratings = st.floats(min_value=1000, max_value=2200, allow_nan=False)
advantages = st.floats(min_value=0, max_value=200, allow_nan=False)


@given(r_home=ratings, r_away=ratings, adv=advantages)
def test_expected_scores_of_the_two_sides_sum_to_one(r_home, r_away, adv):
    # The away side sees the same match with the advantage taken off its own rating.
    e_home = _expect_home(r_home, r_away, adv)
    e_away = _expect_home(r_away, r_home, -adv)
    assert 0.0 < e_home < 1.0
    assert e_home + e_away == pytest.approx(1.0)


@given(r_home=ratings, r_away=ratings, adv=advantages, bump=st.floats(0.1, 300))
def test_expectation_rises_with_the_home_rating(r_home, r_away, adv, bump):
    assert _expect_home(r_home + bump, r_away, adv) >= _expect_home(r_home, r_away, adv)


def _with_sentinels(games: pd.DataFrame) -> pd.DataFrame:
    """Append games so each team shows its rating after the real games as a pre-game rating."""
    start = games["GAME_DATE"].max() + pd.Timedelta(days=1)
    pairs = [(TEAMS[0], TEAMS[1]), (TEAMS[2], TEAMS[3]), (TEAMS[4], TEAMS[0])]
    extra = pd.DataFrame([
        {
            "GAME_DATE": start + pd.Timedelta(days=i),
            "home_team": h,
            "away_team": a,
            "home_score": 100,
            "away_score": 99,
        }
        for i, (h, a) in enumerate(pairs)
    ])
    return pd.concat([games, extra], ignore_index=True)


@settings(max_examples=60, deadline=None)
@given(games=schedules())
def test_elo_conserves_the_total_rating_and_starts_every_team_at_base(games):
    cfg = EloConfig()
    out = add_elo(games, cfg)
    assert out.loc[0, "home_elo_pre"] == cfg.base and out.loc[0, "away_elo_pre"] == cfg.base
    probe = add_elo(_with_sentinels(games), cfg).iloc[len(games) :]
    first = {}
    for _, row in probe.iterrows():
        first.setdefault(row["home_team"], row["home_elo_pre"])
        first.setdefault(row["away_team"], row["away_elo_pre"])
    assert set(first) == set(TEAMS)
    # Each update moves the two teams by equal and opposite amounts: the sum stays at base * teams.
    assert sum(first.values()) == pytest.approx(cfg.base * len(TEAMS))


@settings(max_examples=60, deadline=None)
@given(games=schedules(min_games=2), data=st.data())
def test_elo_does_not_depend_on_row_order_or_on_the_game_it_precedes(games, data):
    shuffled = games.sample(frac=1.0, random_state=data.draw(st.integers(0, 10_000)))
    pd.testing.assert_frame_equal(add_elo(games), add_elo(shuffled))
    # No leakage: changing the last game's score leaves every pre-game rating untouched.
    changed = games.copy()
    changed.loc[changed.index[-1], "home_score"] += 30
    pd.testing.assert_series_equal(add_elo(games)["home_elo_pre"], add_elo(changed)["home_elo_pre"])
    pd.testing.assert_series_equal(add_elo(games)["away_elo_pre"], add_elo(changed)["away_elo_pre"])


@settings(max_examples=40, deadline=None)
@given(games=schedules())
def test_with_k_zero_no_rating_ever_moves(games):
    out = add_elo(games, EloConfig(k=0.0))
    assert (out["home_elo_pre"] == 1500.0).all() and (out["away_elo_pre"] == 1500.0).all()


@given(
    points=st.lists(st.integers(60, 150), min_size=5, max_size=30),
    tweak=st.integers(1, 40),
)
def test_rolling_form_uses_only_prior_games(points, tweak):
    tg = pd.DataFrame({"team": "BOS", "pts_for": points, "pts_against": points})
    before = rolling_form(tg)
    edited = tg.copy()
    edited.loc[edited.index[-1], "pts_for"] += tweak
    after = rolling_form(edited)
    # The last game's own points never enter its own form value.
    assert after["off_r10"].iloc[-1] == before["off_r10"].iloc[-1] or (
        pd.isna(after["off_r10"].iloc[-1]) and pd.isna(before["off_r10"].iloc[-1])
    )
