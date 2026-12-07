"""Contract points shared with uqkit (PLAN §3 lock-in matrix): Status codes and canonical-JSON run identity."""

import pytest

from ufe.config import config_hash
from ufe.status import Status

uq = pytest.importorskip("uqkit.core")


def test_status_codes_match():
    from uqkit.core.results import Status as UQStatus
    assert {s.name: int(s) for s in Status} == {s.name: int(s) for s in UQStatus}


def test_config_hash_matches_uqkit_on_plain_data():
    from uqkit.core.hashing import config_hash as uq_hash
    obj = {"case": "cylinder_channel", "nu": 1e-3, "n": 3, "flags": [True, None], "name": "é", "x": float("inf")}
    assert config_hash(obj) == uq_hash(obj)
