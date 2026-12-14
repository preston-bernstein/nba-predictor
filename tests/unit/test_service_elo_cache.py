"""The Elo table is built once per games frame, not once per team per request."""

import pandas as pd

from nba_predictor.service import core as core_mod


def make_games() -> pd.DataFrame:
    dates = pd.date_range("2024-10-01", periods=8, freq="D")
    rows = []
    for i, d in enumerate(dates):
        home, away = ("NYK", "BOS") if i % 2 == 0 else ("BOS", "NYK")
        rows.append(
            dict(
                GAME_DATE=d,
                home_team=home,
                home_score=100 + i,
                away_team=away,
                away_score=95 + i,
            )
        )
    return pd.DataFrame(rows)


def _count_add_elo(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = core_mod.add_elo

    def counting(games, *args, **kwargs):
        calls.append(len(games))
        return real(games, *args, **kwargs)

    monkeypatch.setattr(core_mod, "add_elo", counting)
    return calls


def test_elo_table_is_built_once_for_repeated_calls(monkeypatch):
    core_mod._elo_cache.clear()
    calls = _count_add_elo(monkeypatch)
    games = make_games()

    first = core_mod.compute_matchup_deltas(games, "NYK", "BOS")
    second = core_mod.compute_matchup_deltas(games.copy(), "BOS", "NYK")

    assert len(calls) == 1
    assert second["delta_elo"] == -first["delta_elo"]


def test_elo_table_is_rebuilt_when_the_games_change(monkeypatch):
    core_mod._elo_cache.clear()
    calls = _count_add_elo(monkeypatch)
    games = make_games()

    core_mod.compute_matchup_deltas(games, "NYK", "BOS")
    changed = games.copy()
    changed.loc[changed.index[-1], "home_score"] += 30
    core_mod.compute_matchup_deltas(changed, "NYK", "BOS")
    core_mod.compute_matchup_deltas(games.iloc[:-1], "NYK", "BOS")

    assert len(calls) == 3


def test_elo_cache_stays_small(monkeypatch):
    core_mod._elo_cache.clear()
    games = make_games()
    for n in range(core_mod.ELO_CACHE_SIZE + 5):
        extra = games.copy()
        extra.loc[extra.index[0], "home_score"] += n
        core_mod.compute_matchup_deltas(extra, "NYK", "BOS")
    assert len(core_mod._elo_cache) <= core_mod.ELO_CACHE_SIZE
