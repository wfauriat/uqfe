"""Regime pair backend (chunk 1 of docs/specs/PAIR_SPEC.md): manifest, invariants, PoolDesign, guard, selection.

Qt-free and solver-free: a toy two-regime model with an analytic onset line ``Ubar = 0.55 + 0.2 * tilt``.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from uqkit.core import DatasetStore, Normal, Param, ParamSpace, Result, Uniform
from uqkit.design import Sobol
from uqkit.exec import ConfigMismatchError, SerialExecutor, Study

from ufe_gui import backend_pair as bp


def _space(lo: float = 0.2, hi: float = 1.1) -> ParamSpace:
    return ParamSpace((Param("Ubar", Uniform(lo, hi)), Param("tilt", Uniform(-0.3, 0.3))))


class OnsetModel:
    """Steady side: ``lambda1_re`` changes sign across the box."""

    scalar_names = ["lambda1_re", "cd"]
    field_specs: dict = {}
    fidelity = 0
    cost_estimate = 1.0

    def __init__(self, space: ParamSpace | None = None, offset: float = 0.0) -> None:
        self.space, self.offset = space or _space(), offset

    def config(self) -> dict:
        return {"kind": "toy_onset", "offset": self.offset}

    def evaluate(self, theta) -> Result:
        u, t = np.asarray(theta, float)
        return Result(scalars={"lambda1_re": 4.0 * (u - 0.55 - 0.2 * t) + self.offset, "cd": 1.0 + u})


class ShedModel(OnsetModel):
    scalar_names = ["cd_mean", "cl_amp"]

    def config(self) -> dict:
        return {"kind": "toy_shed"}

    def evaluate(self, theta) -> Result:
        u, t = np.asarray(theta, float)
        return Result(scalars={"cd_mean": 1.2 + u, "cl_amp": max(u - 0.55 - 0.2 * t, 0.0)})


class Onset3(OnsetModel):
    """3-D toy (Ubar, nu, tilt): the onset line only involves Ubar and tilt."""

    def evaluate(self, theta):
        u, _nu, t = np.asarray(theta, float)
        return Result(scalars={"lambda1_re": 4.0 * (u - 0.55 - 0.2 * t), "cd": 1.0 + u})


class Shed3(ShedModel):
    def evaluate(self, theta):
        u, _nu, t = np.asarray(theta, float)
        return Result(scalars={"cd_mean": 1.2 + u, "cl_amp": max(u - 0.55 - 0.2 * t, 0.0)})


def _run(model, path, n=32, design=None, seed=0):
    Study(model, design or Sobol(seed=0), str(path), seed=seed).run(SerialExecutor(), n=n)
    return DatasetStore(path)


def _record(store, mode, space, fixed=None, stability=0, level="level0"):
    store.update_extra(gui_study_config={"model": {"kind": "cylinder", "mode": mode, "level": level,
                                                   "stability": stability},
                                         "space": space.to_config(), "fixed": fixed or {}})


def _spec(tmp_path, **kw) -> bp.PairSpec:
    inv = bp.make_invariants(_space(), {"R": 0.05})
    members = [bp.Member("base", "base", "steady", "members/base", stability=1),
               bp.Member("shed", "regime", "unsteady", "members/shed")]
    d = dict(name="demo", invariants=inv, members=members,
             classifier={"member": "base", "scalar": "lambda1_re", "positive_means": "shed"},
             regimes={"stable": "base", "shed": "shed"})
    d.update(kw)
    return bp.PairSpec(**d)


# ------------------------------------------------------------------------------------------------ manifest
def test_manifest_round_trip_and_directory_move(tmp_path):
    spec = _spec(tmp_path)
    bp.write_pair(tmp_path / "p", spec)
    back = bp.load_pair(tmp_path / "p")
    assert back.to_dict() == spec.to_dict()
    assert back.state == {"base": "planned", "shed": "planned"}
    shutil.move(str(tmp_path / "p"), str(tmp_path / "moved"))
    moved = bp.load_pair(tmp_path / "moved")
    assert bp.store_path(tmp_path / "moved", moved.member("shed")) == tmp_path / "moved" / "members" / "shed"
    assert bp.list_pairs(str(tmp_path)) == [str(tmp_path / "moved")]


def test_set_state_persists_and_rejects_unknown(tmp_path):
    bp.write_pair(tmp_path / "p", _spec(tmp_path))
    assert bp.set_state(tmp_path / "p", "base", "done").state["base"] == "done"
    assert bp.load_pair(tmp_path / "p").state["base"] == "done"
    with pytest.raises(bp.PairError):
        bp.set_state(tmp_path / "p", "base", "finished")
    with pytest.raises(bp.PairError):
        bp.set_state(tmp_path / "p", "nope", "done")


def test_a_third_regime_is_just_another_member(tmp_path):
    members = [bp.Member("base", "base", "steady", "members/base", stability=1),
               bp.Member("shed", "regime", "unsteady", "members/shed"),
               bp.Member("shed_hi", "regime", "unsteady", "members/shed_hi", level="level1")]
    spec = _spec(tmp_path, members=members, regimes={"stable": "base", "shed": "shed", "shed_fine": "shed_hi"})
    assert [m.id for m in spec.members] == ["base", "shed", "shed_hi"]


@pytest.mark.parametrize("change, msg", [
    (dict(name="bad name"), "pair name"),
    (dict(name=""), "pair name"),
    (dict(classifier={"member": "shed", "scalar": "lambda1_re"}), "classifier member"),
    (dict(regimes={"stable": "base"}), "reference every member"),
    (dict(regimes={"stable": "base", "shed": "ghost"}), "reference every member"),
    (dict(state={"base": "finished"}), "bad state"),
])
def test_invalid_manifests_are_rejected(tmp_path, change, msg):
    with pytest.raises(bp.PairError, match=msg):
        _spec(tmp_path, **change)


def test_member_rules(tmp_path):
    base = bp.Member("base", "base", "steady", "members/base", stability=1)
    shed = bp.Member("shed", "regime", "unsteady", "members/shed")
    for members, msg in [
        ([base, bp.Member("base", "regime", "unsteady", "x")], "duplicate"),
        ([base, bp.Member("b2", "base", "steady", "y", stability=1)], "exactly one"),
        ([base, bp.Member("a/b", "regime", "unsteady", "x")], "member id"),
        ([base, bp.Member("shed", "weird", "unsteady", "x")], "role"),
        ([bp.Member("base", "base", "steady", "members/base", stability=0), shed], "stability"),
        ([base], "at least one regime"),
    ]:
        with pytest.raises(bp.PairError, match=msg):
            _spec(tmp_path, members=members, regimes={"stable": "base", "shed": "shed"})


def test_unknown_schema_and_missing_manifest(tmp_path):
    with pytest.raises(bp.PairError, match="no pair.json"):
        bp.load_pair(tmp_path)
    with pytest.raises(bp.PairError, match="schema"):
        bp.PairSpec.from_dict({**_spec(tmp_path).to_dict(), "schema": "other/9"})


# ------------------------------------------------------------------------------------------------ invariants
def test_adopt_two_stores_and_check(tmp_path):
    sp = _space()
    a = _run(OnsetModel(), tmp_path / "a")
    b = _run(ShedModel(), tmp_path / "b", n=16)
    _record(a, "steady", sp, {"R": 0.05}, stability=1)
    _record(b, "unsteady", sp, {"R": 0.05})
    spec = bp.adopt_pair(tmp_path / "pair", "adopted", {"base": str(tmp_path / "a"), "shed": str(tmp_path / "b")},
                         base="base")
    assert spec.regimes == {"stable": "base", "shed": "shed"}
    assert spec.base.stability == 1 and spec.member("shed").mode == "unsteady"
    assert spec.state == {"base": "done", "shed": "done"}
    assert bp.load_pair(tmp_path / "pair").to_dict() == spec.to_dict()
    chk = bp.check_members(tmp_path / "pair", spec)
    assert chk.ok and not chk.warnings


def test_adopt_rejects_mismatched_box_or_fixed_values(tmp_path):
    a = _run(OnsetModel(), tmp_path / "a")
    _record(a, "steady", _space(), {"R": 0.05}, stability=1)
    other_box = _run(ShedModel(space=_space(0.75, 1.25)), tmp_path / "b")      # the real-world default mismatch
    _record(other_box, "unsteady", _space(0.75, 1.25), {"R": 0.05})
    with pytest.raises(bp.PairError, match="space_hash"):
        bp.adopt_pair(tmp_path / "p1", "x", {"base": str(tmp_path / "a"), "shed": str(tmp_path / "b")}, "base")
    other_fixed = _run(ShedModel(), tmp_path / "c")
    _record(other_fixed, "unsteady", _space(), {"R": 0.06})
    with pytest.raises(bp.PairError, match="fixed"):
        bp.adopt_pair(tmp_path / "p2", "x", {"base": str(tmp_path / "a"), "shed": str(tmp_path / "c")}, "base")


def test_adopt_rejects_an_interrupted_store_without_a_record(tmp_path):
    _run(OnsetModel(), tmp_path / "a")
    _run(ShedModel(), tmp_path / "b")
    with pytest.raises(bp.PairError, match="gui_study_config"):
        bp.adopt_pair(tmp_path / "p", "x", {"base": str(tmp_path / "a"), "shed": str(tmp_path / "b")}, "base")


def test_check_members_flags_a_foreign_store(tmp_path):
    spec = _spec(tmp_path)
    bp.write_pair(tmp_path / "p", spec)
    _run(OnsetModel(space=ParamSpace((Param("Ubar", Normal(0.5, 0.1)), Param("tilt", Uniform(-0.3, 0.3))))),
         tmp_path / "p" / "members" / "base", n=8)
    chk = bp.check_members(tmp_path / "p", spec)
    assert not chk.ok and "base" in chk.errors[0]


# ------------------------------------------------------------------------------------------------ PoolDesign
def _pool(n=12, d=2, seed=3):
    return np.random.default_rng(seed).random((n, d))


def test_pool_design_resumes_with_identical_rows(tmp_path):
    pool = _pool()
    _run(ShedModel(), tmp_path / "s", n=5, design=bp.PoolDesign(pool))
    st = _run(ShedModel(), tmp_path / "s", n=9, design=bp.PoolDesign(pool))      # new Study object: a resume
    assert st.n_rows == 9
    np.testing.assert_allclose(st.load_plan(), pool[:9])
    np.testing.assert_allclose(st.load(mmap=False).U, pool[:9])


def test_a_changed_pool_is_a_config_mismatch(tmp_path):
    _run(ShedModel(), tmp_path / "s", n=4, design=bp.PoolDesign(_pool()))
    with pytest.raises(ConfigMismatchError):
        _run(ShedModel(), tmp_path / "s", n=6, design=bp.PoolDesign(_pool(seed=4)))


def test_pool_design_guards():
    d = bp.PoolDesign(_pool(6))
    sp = _space()
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="exhausted"):
        d.generate(sp, 7, rng)
    with pytest.raises(ValueError, match="head"):
        d.generate(sp, 2, rng, existing=_pool(6, seed=9)[:3])
    with pytest.raises(ValueError, match="unit cube"):
        bp.PoolDesign(np.array([[0.5, 1.5]]))
    with pytest.raises(ValueError, match="columns"):
        bp.PoolDesign(_pool(4, d=3)).generate(sp, 1, rng)


# ------------------------------------------------------------------------------------------------ guard and selection
def test_onset_guard(tmp_path):
    ds = _run(OnsetModel(), tmp_path / "a").load(mmap=False)
    ok = bp.check_onset(ds)
    assert ok.ok and ok.n_pos >= bp.K_MIN and ok.n_neg >= bp.K_MIN
    one_side = _run(OnsetModel(offset=-10.0), tmp_path / "b").load(mmap=False)     # always stable
    bad = bp.check_onset(one_side)
    assert not bad.ok and bad.n_pos == 0 and "straddle" in bad.message
    missing = bp.check_onset(_run(ShedModel(), tmp_path / "c").load(mmap=False))
    assert not missing.ok and "lambda1_re" in missing.message


class _Line:
    """Fake classifier surrogate: mean = onset line in the unit cube, constant std."""

    def __init__(self, sd=0.05):
        self.sd = sd

    def predict(self, U, return_std=False):
        U = np.atleast_2d(U)
        mu = U[:, 0] - 0.5
        return (mu, np.full(len(U), self.sd)) if return_std else mu


def test_selection_respects_p_min_and_returns_the_requested_count():
    plan = bp.select_adaptive_pool(_Line(), d=2, n=24, p_min=0.3, pool=1024, seed=2)
    assert plan.U.shape == (24, 2) and not plan.short and plan.n_eligible > 24
    assert np.all(plan.p >= 0.3)
    assert np.all(bp.shed_probability(_Line(), plan.U) >= 0.3)
    assert plan.U[:, 0].min() > 0.5 - 0.6 * 0.05          # nothing from the clearly stable side


def test_selection_spreads_better_than_a_random_subset_and_is_deterministic():
    def min_dist(X):
        D = np.linalg.norm(X[:, None] - X[None], axis=2) + 10 * np.eye(len(X))
        return D.min()

    plan = bp.select_adaptive_pool(_Line(), d=2, n=20, p_min=0.3, pool=2048, seed=5)
    again = bp.select_adaptive_pool(_Line(), d=2, n=20, p_min=0.3, pool=2048, seed=5)
    np.testing.assert_array_equal(plan.U, again.U)
    rng = np.random.default_rng(0)
    elig = bp.select_adaptive_pool(_Line(), d=2, n=10**6, p_min=0.3, pool=2048, seed=5).U
    rand = [min_dist(elig[rng.choice(len(elig), 20, replace=False)]) for _ in range(20)]
    assert min_dist(plan.U) > 2 * np.mean(rand)


def test_selection_prefix_is_itself_spread_and_short_and_empty_cases():
    plan = bp.select_adaptive_pool(_Line(), d=2, n=30, pool=512, seed=1)
    assert len({tuple(r) for r in plan.U}) == 30
    short = bp.select_adaptive_pool(_Line(sd=1e-3), d=2, n=10**6, pool=64, seed=1)
    assert short.short and len(short.U) == short.n_eligible
    class Never(_Line):
        def predict(self, U, return_std=False):
            mu = -np.ones(len(np.atleast_2d(U)))
            return (mu, np.full_like(mu, 0.01)) if return_std else mu
    with pytest.raises(bp.PairError, match="no candidate"):
        bp.select_adaptive_pool(Never(), d=2, n=4, pool=64)


def test_plan_adaptive_end_to_end_and_reuse(tmp_path):
    base = _run(OnsetModel(), tmp_path / "a", n=48).load(mmap=False)
    plan = bp.plan_adaptive(base, tmp_path / "pair", n=12, pool=1024)
    assert plan.U.shape == (12, 2) and not plan.reused and plan.check.ok
    saved = bp.load_pool(tmp_path / "pair")
    np.testing.assert_array_equal(saved, plan.U)
    truth = OnsetModel()
    lam = [truth.evaluate(th).scalars["lambda1_re"] for th in base.space.from_unit(plan.U)]
    assert min(lam) > -0.3 and max(lam) > 0.5            # selected points sit at / above onset, not in the stable bulk
    again = bp.plan_adaptive(base, tmp_path / "pair", n=12, pool=1024)
    assert again.reused
    np.testing.assert_array_equal(again.U, saved)
    # the saved pool drives a real study through the manifest-independent PoolDesign
    st = _run(ShedModel(), tmp_path / "shed", n=12, design=bp.PoolDesign.from_file(tmp_path / "pair" / bp.POOL_FILE))
    np.testing.assert_allclose(st.load_plan(), saved)


def test_plan_adaptive_refuses_a_box_that_misses_onset(tmp_path):
    base = _run(OnsetModel(offset=-10.0), tmp_path / "a").load(mmap=False)
    with pytest.raises(bp.OnsetError) as e:
        bp.plan_adaptive(base, tmp_path / "pair", n=8)
    assert e.value.check.n_pos == 0
    assert bp.load_pool(tmp_path / "pair") is None        # nothing written: the regime member cannot be launched
