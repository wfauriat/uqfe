import json

import pytest

from ufe.config import RunConfig, canonical_json, config_hash


def test_hash_is_identity(dfg2d2):
    same = RunConfig.from_json(dfg2d2.to_json())
    assert same == dfg2d2 and same.hash == dfg2d2.hash
    assert dfg2d2.replace(physics={"nu": 1.1e-3}).hash != dfg2d2.hash
    assert dfg2d2.replace(mesh={"level": "level1"}).hash != dfg2d2.hash
    assert dfg2d2.replace(numerics={"dt": 4e-4}).hash != dfg2d2.hash


def test_restart_key_ignores_end_time_and_outputs(dfg2d2):
    a = dfg2d2.replace(numerics={"T": 1.0}, outputs={"history_every": 5})
    assert a.hash != dfg2d2.hash
    assert a.restart_key() == dfg2d2.restart_key()
    assert dfg2d2.replace(physics={"Ubar": 0.9}).restart_key() != dfg2d2.restart_key()


def test_canonical_json_rules():
    assert canonical_json({"b": 1, "a": [1.0, 2]}) == '{"a":[1.0,2],"b":1}'
    assert config_hash({"x": 1}) != config_hash({"x": 1.0})          # ints and floats stay distinct
    assert json.loads(canonical_json({"v": float("nan")})) == {"v": "__nan__"}


def test_unknown_keys_rejected(dfg2d2):
    d = dfg2d2.to_dict()
    d["physics"]["Re"] = 100
    with pytest.raises(ValueError, match="unknown keys"):
        RunConfig.from_dict(d)
    d = dfg2d2.to_dict()
    d["schema_version"] = "ufe.run/0"
    with pytest.raises(ValueError, match="schema_version"):
        RunConfig.from_dict(d)
