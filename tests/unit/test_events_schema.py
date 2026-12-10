import json
import urllib.request

import pytest
from events_fakes import SCHEMA_PATH, make_event
from jsonschema import Draft202012Validator

from src.events import handler

# The Go service (nba-data-service) owns this schema. Bump the ref when the producer changes it.
PRODUCER_REF = "c4afeb120b3beae79cdb090861679e5d22c576e3"
PRODUCER_URL = (
    "https://raw.githubusercontent.com/preston-bernstein/nba-data-service/"
    f"{PRODUCER_REF}/internal/events/testdata/game.updated.v1.json"
)


def test_schema_copy_matches_producer():
    try:
        with urllib.request.urlopen(PRODUCER_URL, timeout=10) as resp:  # noqa: S310
            producer = json.loads(resp.read())
    except OSError:
        pytest.skip("producer schema not reachable")
    assert handler.load_schema() == producer


@pytest.mark.parametrize("kind", ["SCHEDULED", "IN_PROGRESS", "FINAL", "POSTPONED", "CANCELED"])
def test_sample_events_match_contract(kind):
    schema = json.loads(SCHEMA_PATH.read_text())
    Draft202012Validator(schema).validate(make_event(status_kind=kind))


def test_bad_sample_fails_contract():
    schema = json.loads(SCHEMA_PATH.read_text())
    bad = make_event()
    del bad["game"]["homeTeam"]
    assert list(Draft202012Validator(schema).iter_errors(bad))
