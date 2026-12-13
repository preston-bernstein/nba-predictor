"""Column and feature names shared by training and serving. Pure data, no I/O."""

# Canonical training/serving feature order -- single source of truth so
# train.py, trainer.py, and routes.py can't silently drift from each other.
FEATURE_ORDER: tuple[str, ...] = ("delta_off", "delta_def", "delta_rest", "delta_elo")

# Required columns for a raw games dataframe -- single source of truth so
# elo.py, transform.py, and deps.py can't silently drift from each other.
REQUIRED_GAME_COLS: frozenset[str] = frozenset({
    "GAME_DATE",
    "home_team",
    "home_score",
    "away_team",
    "away_score",
})
