"""Dead-code findings that existed when the vulture gate was adopted (2026-11-27).

Remove an entry when its code is deleted, or keep it with a comment saying which framework
or reflection uses the name.
"""

# ruff: noqa: B018, F821 -- a vulture whitelist is bare names, one per line, by design
_value_error_handler  # unused function (src/service/errors.py:31)
_key_error_handler  # unused function (src/service/errors.py:37)
health  # unused function (src/service/routes.py:37)
ok  # unused variable (src/service/schemas.py:17)
model_config  # unused variable (src/service/schemas.py:35)
delta_off  # unused variable (src/service/schemas.py:36)
delta_def  # unused variable (src/service/schemas.py:37)
delta_rest  # unused variable (src/service/schemas.py:38)
delta_elo  # unused variable (src/service/schemas.py:39)
as_of  # unused variable (src/service/schemas.py:45)
predict  # unused function (src/service/routes.py:63), a FastAPI route
prob_home_win  # unused variable (src/service/schemas.py:46), a response field
format  # unused method (src/observability/logging.py), a logging.Formatter hook the stdlib calls
