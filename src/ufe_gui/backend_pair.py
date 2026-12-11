"""Qt-free backend for *regime pairs*: a steady campaign with linear stability and one or more regime campaigns
(e.g. unsteady) over the same parameter box, managed as one object (spec: ``docs/specs/PAIR_SPEC.md``).

A pair is a directory ``pair.json`` + ``members/<id>/`` (ordinary ``uqkit`` ``DatasetStore`` directories, unmodified
format) + ``pool_U.npy``.  The adaptive member is run on a pool of points chosen from the base campaign: a GP on
``lambda1_re`` gives ``P(shed)`` at candidate points, those with ``P >= p_min`` are kept and ``n`` of them are picked
by greedy maximin, so the expensive regime is only computed where the flow is predicted to shed.

This module holds the manifest, the invariants, ``PoolDesign`` (a ``uqkit`` design that replays the saved pool, so
``Study`` resumes by config hash as usual), the onset guard and the selection.  It never imports Qt.
"""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from uqkit.core import Dataset, DatasetStore, ParamSpace
from uqkit.core.hashing import array_digest

from ufe_gui import backend_study as bs
from ufe_gui.backend import ProcessJob

__all__ = ["DEFAULT_QUANTITY_MAP", "K_MIN", "MANIFEST", "P_MIN", "POOL_FILE", "POOL_SIZE", "SCHEMA", "STATES",
           "Member", "OnsetCheck", "OnsetError", "PairCheck", "PairError", "PairJob", "PairResult", "PairSpec",
           "PoolDesign", "PoolPlan", "adopt_pair", "build_pair_payload", "check_members", "check_name", "check_onset",
           "ensure_pair", "estimate_pair_cost", "list_pairs", "load_pair", "load_pool", "make_invariants",
           "pair_default_rows", "pair_model_configs", "pair_summary", "plan_adaptive", "select_adaptive_pool",
           "set_state", "shed_probability", "store_label", "store_path", "write_pair"]

SCHEMA = "ufe.pair/1"
MANIFEST = "pair.json"
POOL_FILE = "pool_U.npy"
STATES = ("planned", "running", "done")
P_MIN = 0.3          # keeps points on both sides of onset so the regime fit sees the transition
K_MIN = 8            # minimum base rows on each side of onset
POOL_SIZE = 4096
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

# steady name <-> time-mean name of the same physical quantity (same content as backend_workbench.COUNTERPARTS)
DEFAULT_QUANTITY_MAP = (("cd", "cd_mean"), ("cl", "cl_mean"), ("dp", "dp_mean"), ("|vel|", "|vel_mean|"),
                        ("p", "p_mean"), ("omega", "omega_mean"))


class PairError(ValueError):
    """A pair manifest or its members are inconsistent."""


class OnsetError(PairError):
    """The base campaign does not straddle onset: the adaptive member must not be launched."""

    def __init__(self, check: OnsetCheck) -> None:
        super().__init__(check.message)
        self.check = check


# ---------------------------------------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------------------------------------
def check_name(name: str) -> None:
    """Pair names are directory names: letters, digits, ``_`` and ``-``."""
    if not _ID.match(name or ""):
        raise PairError(f"pair name {name!r} must start with a letter or digit and use only letters, digits, _ and -")


@dataclass
class Member:
    id: str
    role: str                       # "base" | "regime"
    mode: str                       # "steady" | "unsteady"
    store: str                      # relative to the pair directory, or absolute (adopted store)
    level: str = "level0"
    stability: int = 0
    mesh_id: str | None = None
    design: dict[str, Any] = field(default_factory=dict)


@dataclass
class PairSpec:
    name: str
    invariants: dict[str, Any]
    members: list[Member]
    classifier: dict[str, Any]
    regimes: dict[str, str]
    quantity_map: list[list[str]] = field(default_factory=lambda: [list(p) for p in DEFAULT_QUANTITY_MAP])
    state: dict[str, str] = field(default_factory=dict)
    created: str = ""

    def __post_init__(self) -> None:
        self.created = self.created or datetime.now(UTC).isoformat(timespec="seconds")
        for m in self.members:
            self.state.setdefault(m.id, "planned")
        self.validate()

    @property
    def base(self) -> Member:
        return next(m for m in self.members if m.role == "base")

    def member(self, mid: str) -> Member:
        for m in self.members:
            if m.id == mid:
                return m
        raise PairError(f"no member {mid!r} (have {[m.id for m in self.members]})")

    def validate(self) -> None:
        ids = [m.id for m in self.members]
        check_name(self.name)
        for i in ids:
            if not _ID.match(i):
                raise PairError(f"member id {i!r} must match {_ID.pattern}")
        if len(set(ids)) != len(ids):
            raise PairError(f"duplicate member ids in {ids}")
        for m in self.members:
            if m.role not in ("base", "regime"):
                raise PairError(f"member {m.id!r}: role must be 'base' or 'regime', got {m.role!r}")
        if sum(m.role == "base" for m in self.members) != 1:
            raise PairError("a pair needs exactly one member with role 'base'")
        if len(self.members) < 2:
            raise PairError("a pair needs at least one regime member besides the base")
        base = self.base
        if self.classifier.get("member") != base.id:
            raise PairError(f"classifier member {self.classifier.get('member')!r} must be the base {base.id!r}")
        if self.classifier.get("scalar") == "lambda1_re" and base.mode == "steady" and base.stability < 1:
            raise PairError("the base member must compute linear stability (stability >= 1) to give lambda1_re")
        if set(self.regimes.values()) != set(ids):
            raise PairError(f"regimes {self.regimes} must reference every member exactly {ids}")
        for k, v in self.state.items():
            if k not in ids or v not in STATES:
                raise PairError(f"bad state entry {k!r}: {v!r} (members {ids}, states {STATES})")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "name": self.name, "created": self.created, "invariants": self.invariants,
                "members": [asdict(m) for m in self.members], "classifier": self.classifier,
                "regimes": self.regimes, "quantity_map": self.quantity_map, "state": self.state}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PairSpec:
        if d.get("schema") != SCHEMA:
            raise PairError(f"unsupported pair schema {d.get('schema')!r} (expected {SCHEMA!r})")
        return cls(name=d["name"], invariants=d["invariants"], members=[Member(**m) for m in d["members"]],
                   classifier=d["classifier"], regimes=d["regimes"], quantity_map=d["quantity_map"],
                   state=d["state"], created=d["created"])


def make_invariants(space: ParamSpace, fixed: dict[str, float] | None = None, mass: str = "consistent") -> dict:
    """What every member of a pair must share: the study space (hash and box), the fixed values, the mass matrix."""
    return {"space_hash": space.config_hash(),
            "box": {p["name"]: p["dist"] for p in space.to_config()["params"]},
            "fixed": {k: float(v) for k, v in sorted((fixed or {}).items())}, "mass": mass}


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_pair(pair_dir: str | Path, spec: PairSpec) -> None:
    spec.validate()
    d = Path(pair_dir)
    d.mkdir(parents=True, exist_ok=True)
    _atomic_json(d / MANIFEST, spec.to_dict())


def load_pair(pair_dir: str | Path) -> PairSpec:
    p = Path(pair_dir) / MANIFEST
    if not p.is_file():
        raise PairError(f"no {MANIFEST} in {pair_dir}")
    with open(p, encoding="utf-8") as f:
        return PairSpec.from_dict(json.load(f))


def list_pairs(root: str = "runs/gui_pairs") -> list[str]:
    """Pair directories under ``root``, newest first."""
    r = Path(root)
    if not r.is_dir():
        return []
    found = [p for p in r.iterdir() if (p / MANIFEST).is_file()]
    return [str(p) for p in sorted(found, key=lambda p: (p / MANIFEST).stat().st_mtime, reverse=True)]


def store_path(pair_dir: str | Path, member: Member) -> Path:
    """Directory of a member's store: relative paths resolve against the pair directory."""
    p = Path(member.store)
    return p if p.is_absolute() else Path(pair_dir) / p


def set_state(pair_dir: str | Path, member_id: str, state: str) -> PairSpec:
    if state not in STATES:
        raise PairError(f"unknown state {state!r} (have {STATES})")
    spec = load_pair(pair_dir)
    spec.member(member_id)
    spec.state[member_id] = state
    write_pair(pair_dir, spec)
    return spec


# ---------------------------------------------------------------------------------------------------------------------
# Invariants of existing stores
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class PairCheck:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _mesh_ids(ds_schema: Dataset) -> set[str]:
    return {s.mesh_id for s in ds_schema.field_specs.values()}


def check_members(pair_dir: str | Path, spec: PairSpec) -> PairCheck:
    """Compare every existing member store with the pair invariants (stores not created yet are skipped).

    Errors: parameter space or fixed values differ, recorded ``mesh_id`` differs from the store's.  Warnings: members
    differ in level or mesh, so node-wise differences between regimes are not available.
    """
    out = PairCheck()
    seen_mesh: dict[str, set[str]] = {}
    for m in spec.members:
        store = DatasetStore(store_path(pair_dir, m))
        if not store.exists():
            continue
        schema = store.schema()
        if schema.space.config_hash() != spec.invariants["space_hash"]:
            out.errors.append(f"{m.id}: parameter space differs from the pair's")
        fixed = (store.extra().get("gui_study_config") or {}).get("fixed")
        if fixed is not None and {k: float(v) for k, v in fixed.items()} != spec.invariants["fixed"]:
            out.errors.append(f"{m.id}: fixed values {fixed} differ from the pair's {spec.invariants['fixed']}")
        ids = _mesh_ids(schema)
        seen_mesh[m.id] = ids
        if len(ids) > 1:
            out.errors.append(f"{m.id}: fields live on several meshes {sorted(ids)}")
        elif m.mesh_id is not None and ids and ids != {m.mesh_id}:
            out.errors.append(f"{m.id}: mesh_id {sorted(ids)[0]} differs from the recorded {m.mesh_id}")
    levels = {m.level for m in spec.members}
    meshes = {next(iter(v)) for v in seen_mesh.values() if len(v) == 1}
    if len(levels) > 1 or len(meshes) > 1:
        out.warnings.append("members differ in mesh level: node-wise differences between regimes are unavailable")
    return out


def adopt_pair(pair_dir: str | Path, name: str, stores: dict[str, str], base: str,
               regimes: dict[str, str] | None = None) -> PairSpec:
    """Build ``pair.json`` from existing stores (``{member id: store path}``) and validate their invariants.

    Each store needs its ``gui_study_config`` record (written when a GUI campaign starts).  Without ``regimes`` the
    pair must be one base plus one other member, mapped to ``stable`` and ``shed``.
    """
    if (Path(pair_dir) / MANIFEST).is_file():
        raise PairError(f"a pair already exists in {pair_dir}: use another name")
    if base not in stores:
        raise PairError(f"base {base!r} is not among the stores {list(stores)}")
    others = [i for i in stores if i != base]
    if regimes is None:
        if len(others) != 1:
            raise PairError("give `regimes` explicitly when adopting more than one regime member")
        regimes = {"stable": base, "shed": others[0]}
    members: list[Member] = []
    inv: dict[str, Any] | None = None
    for mid, path in stores.items():
        store = DatasetStore(Path(path))
        if not store.exists():
            raise PairError(f"{mid}: no dataset store at {path}")
        cfg = store.extra().get("gui_study_config")
        if not cfg or "model" not in cfg:
            raise PairError(f"{mid}: store {path} has no gui_study_config record "
                            "(it predates the record: resume the campaign once to add it)")
        schema = store.schema()
        mine = make_invariants(schema.space, cfg.get("fixed"), str(cfg["model"].get("mass", "consistent")))
        if inv is None:
            inv = mine
        elif mine != inv:
            diff = [k for k in inv if inv[k] != mine[k]]
            raise PairError(f"{mid}: differs from the other members in {diff}")
        ids = _mesh_ids(schema)
        mdl = cfg["model"]
        members.append(Member(id=mid, role="base" if mid == base else "regime", mode=str(mdl.get("mode", "steady")),
                              store=str(Path(path).resolve()), level=str(mdl.get("level", "level0")),
                              stability=int(mdl.get("stability", 0)),
                              mesh_id=next(iter(ids)) if len(ids) == 1 else None))
    assert inv is not None
    spec = PairSpec(name=name, invariants=inv, members=members,
                    classifier={"member": base, "scalar": "lambda1_re", "positive_means": "shed"}, regimes=regimes,
                    state={m.id: "done" for m in members})
    write_pair(pair_dir, spec)
    return spec


# ---------------------------------------------------------------------------------------------------------------------
# Design that replays a saved pool
# ---------------------------------------------------------------------------------------------------------------------
class PoolDesign:
    """``uqkit`` design returning, in order, the rows of a saved pool in the unit cube.

    ``Study`` extends its plan through ``generate(..., existing=plan)``: this design checks that ``existing`` is the
    head of the pool and returns the next rows.  ``config()`` carries a digest of the pool, so a different pool is a
    ``ConfigMismatchError`` rather than a silent mix.
    """

    def __init__(self, pool: np.ndarray) -> None:
        pool = np.asarray(pool, dtype=float)
        if pool.ndim != 2 or len(pool) == 0:
            raise ValueError("pool must be a non-empty (n, d) array")
        if np.any(pool < 0.0) or np.any(pool > 1.0) or not np.all(np.isfinite(pool)):
            raise ValueError("pool must lie in the unit cube")
        self.pool = pool

    @classmethod
    def from_file(cls, path: str | Path) -> PoolDesign:
        return cls(np.load(path))

    def config(self) -> dict[str, Any]:
        return {"pool": array_digest(self.pool), "n": int(len(self.pool))}

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        m = 0 if existing is None else len(existing)
        if self.pool.shape[1] != space.d:
            raise ValueError(f"pool has {self.pool.shape[1]} columns, the space has {space.d}")
        if m and not np.allclose(self.pool[:m], existing, atol=1e-12):
            raise ValueError("existing plan is not the head of this pool")
        if m + n > len(self.pool):
            raise ValueError(f"pool exhausted: {m} used + {n} requested > {len(self.pool)} points")
        return self.pool[m:m + n].copy()


# ---------------------------------------------------------------------------------------------------------------------
# Onset guard and adaptive selection
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class OnsetCheck:
    n_valid: int
    n_pos: int
    n_neg: int
    k_min: int
    ok: bool
    message: str


def check_onset(ds: Dataset, scalar: str = "lambda1_re", k_min: int = K_MIN) -> OnsetCheck:
    """Does the base campaign have at least ``k_min`` rows on each side of onset?"""
    if scalar not in ds.scalar_names:
        return OnsetCheck(0, 0, 0, k_min, False, f"the base campaign has no scalar {scalar!r} (stability >= 1 needed)")
    v = np.asarray(ds.scalars[:, ds.scalar_names.index(scalar)], dtype=float)
    v = v[ds.valid() & np.isfinite(v)]
    n_pos, n_neg = int((v > 0).sum()), int((v < 0).sum())
    ok = n_pos >= k_min and n_neg >= k_min
    msg = (f"{n_pos} shedding and {n_neg} stable runs of {len(v)}" if ok else
           f"the box does not straddle onset: {n_pos} shedding and {n_neg} stable runs of {len(v)} "
           f"(need at least {k_min} of each); widen the Ubar range")
    return OnsetCheck(len(v), n_pos, n_neg, k_min, ok, msg)


def shed_probability(surrogate: Any, U: np.ndarray) -> np.ndarray:
    """``P(lambda1_re > 0)`` under the Gaussian predictive distribution of a fitted surrogate."""
    mu, sd = surrogate.predict(np.atleast_2d(U), return_std=True)
    return np.asarray(ndtr(np.ravel(mu) / np.maximum(np.ravel(sd), 1e-12)), dtype=float)


@dataclass
class PoolPlan:
    U: np.ndarray                    # (m, d) ordered unit-cube points
    p: np.ndarray | None             # P(shed) at those points (None when a saved pool was reused)
    n_candidates: int
    n_eligible: int
    short: bool                      # fewer eligible points than requested
    reused: bool = False
    check: OnsetCheck | None = None


def select_adaptive_pool(surrogate: Any, d: int, n: int, p_min: float = P_MIN, pool: int = POOL_SIZE,
                         seed: int = 1) -> PoolPlan:
    """``n`` points among a Sobol pool with ``P(shed) >= p_min``, chosen by greedy maximin and returned in
    selection order (a prefix of the plan is itself well spread, so a partial run stays usable).

    Deliberately not seeded with the base rows: the regime surrogate only sees its own rows, so its coverage of the
    eligible region is what matters.
    """
    if n < 1 or not 0.0 < p_min <= 1.0:
        raise ValueError("need n >= 1 and 0 < p_min <= 1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # balance-property warning for a non power-of-two pool
        cand = np.asarray(qmc.Sobol(d, scramble=True, seed=seed).random(pool))
    p = shed_probability(surrogate, cand)
    keep = np.flatnonzero(p >= p_min)
    if len(keep) == 0:
        raise PairError(f"no candidate reaches P(shed) >= {p_min}: the base surrogate predicts no shedding")
    E, pe = cand[keep], p[keep]
    m = min(n, len(keep))
    chosen = [int(np.argmax(pe))]
    dmin = np.linalg.norm(E - E[chosen[0]], axis=1)
    for _ in range(m - 1):
        k = int(np.argmax(dmin))
        chosen.append(k)
        dmin = np.minimum(dmin, np.linalg.norm(E - E[k], axis=1))
    return PoolPlan(U=E[chosen], p=pe[chosen], n_candidates=pool, n_eligible=int(len(keep)), short=m < n)


def load_pool(pair_dir: str | Path) -> np.ndarray | None:
    p = Path(pair_dir) / POOL_FILE
    return np.load(p) if p.is_file() else None


def plan_adaptive(base: Dataset, pair_dir: str | Path, n: int, p_min: float = P_MIN, pool: int = POOL_SIZE,
                  seed: int = 1, k_min: int = K_MIN, scalar: str = "lambda1_re", overwrite: bool = False) -> PoolPlan:
    """Guard, fit the classifier, select and save ``pool_U.npy`` (atomically, before any run starts).

    Idempotent: an existing pool is reused unchanged (``reused=True``) so a resumed campaign keeps its config hash;
    ``overwrite`` replaces it (and invalidates a half-run adaptive store).  Raises :class:`OnsetError` when the base
    campaign does not straddle onset.
    """
    existing = load_pool(pair_dir)
    if existing is not None and not overwrite:
        return PoolPlan(U=existing, p=None, n_candidates=0, n_eligible=0, short=len(existing) < n, reused=True)
    check = check_onset(base, scalar, k_min)
    if not check.ok:
        raise OnsetError(check)
    from ufe_gui import backend_analysis as ba  # heavy imports only when a fit is needed

    fit = ba.fit_scalar_surrogate(base, {"outputs": [scalar], "n_restarts": 3})
    plan = select_adaptive_pool(fit.surrogate, base.space.d, n, p_min, pool, seed)
    d = Path(pair_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (POOL_FILE + ".tmp.npy")
    np.save(tmp, plan.U)
    os.replace(tmp, d / POOL_FILE)
    plan.check = check
    return plan


# ---------------------------------------------------------------------------------------------------------------------
# Creating and running a pair (Tab 3 "regime pair")
# ---------------------------------------------------------------------------------------------------------------------
def pair_default_rows(include_geometry: bool = False) -> list[dict[str, Any]]:
    """Editable parameter rows of a pair: one box shared by both regimes (``CAMPAIGN_BOX`` where defined).

    The per-mode defaults of ``DEFAULT_BOUNDS`` cannot be used: their ``Ubar`` ranges are disjoint (steady
    0.1-0.3, unsteady 0.75-1.25), so no pair could be formed from them.
    """
    rows = bs.default_param_rows("cylinder", mode="steady", include_geometry=include_geometry)
    for r in rows:
        if r["name"] in bs.CAMPAIGN_BOX:
            lo, hi = bs.CAMPAIGN_BOX[r["name"]]
            r.update(p1=float(lo), p2=float(hi), low=float(lo), high=float(hi))
            r["nominal"] = float(np.clip(r["nominal"], lo, hi))
    return rows


def pair_model_configs(level: str = "level0", stability: int = 1, T: float = 8.0, t_avg: float = 5.0,
                       cycle_phases: int = 16, require_shedding: bool = True) -> tuple[dict, dict]:
    """``(base, regime)`` model configs of the standard steady + unsteady cylinder pair."""
    base = {"kind": "cylinder", "mode": "steady", "level": level, "stability": int(stability)}
    regime = {"kind": "cylinder", "mode": "unsteady", "level": level, "T": float(T), "t_avg": float(t_avg),
              "dt": None, "cycle_phases": int(cycle_phases), "require_shedding": bool(require_shedding)}
    return base, regime


def estimate_pair_cost(base_model: dict, regime_model: dict, n_base: int, n_regime: int, workers: int,
                       pilot_walls: tuple[float | None, float | None] = (None, None)) -> dict[str, float]:
    """Wall-time estimate (seconds) of both campaigns; the regime part scales with the points actually run."""
    b = bs.estimate_cost(base_model, n_base, workers, pilot_walls[0])
    r = bs.estimate_cost(regime_model, n_regime, workers, pilot_walls[1])
    total = b["total_s"] + r["total_s"]
    return {"base_s": b["total_s"], "regime_s": r["total_s"], "total_s": total, "total_min": total / 60.0,
            "base_share": b["total_s"] / total if total > 0 else 0.5}


def _member_from_cfg(mid: str, role: str, rel: str, cfg: dict, design: dict) -> Member:
    return Member(id=mid, role=role, mode=str(cfg.get("mode", "steady")), store=rel,
                  level=str(cfg.get("level", "level0")), stability=int(cfg.get("stability", 0)), design=design)


def ensure_pair(pair_dir: str | Path, name: str, space: ParamSpace, fixed: dict[str, float],
                base_model: dict, regime_model: dict, base_design: dict, adaptive: dict) -> PairSpec:
    """Create ``pair.json`` for this set-up, or return the existing one if it describes the same box.

    An existing pair with another box or fixed values is an error (choose another name): its stores must not be
    mixed with a different campaign.
    """
    inv = make_invariants(space, fixed, str(base_model.get("mass", "consistent")))
    d = Path(pair_dir)
    if (d / MANIFEST).is_file():
        spec = load_pair(d)
        if spec.invariants != inv:
            diff = [k for k in inv if spec.invariants.get(k) != inv[k]]
            raise PairError(f"pair {spec.name!r} already exists with a different {diff}: use another name")
        return spec
    spec = PairSpec(
        name=name, invariants=inv,
        members=[_member_from_cfg("base", "base", "members/base", base_model, dict(base_design)),
                 _member_from_cfg("shed", "regime", "members/shed", regime_model,
                                  {"name": "adaptive", "from": "base", **adaptive})],
        classifier={"member": "base", "scalar": "lambda1_re", "positive_means": "shed"},
        regimes={"stable": "base", "shed": "shed"})
    write_pair(d, spec)
    return spec


def build_pair_payload(pair_dir: str, name: str, space: ParamSpace, fixed: dict[str, float], base_model: dict,
                       regime_model: dict, n_base: int, n_regime: int, seed: int = 0, p_min: float = P_MIN,
                       pool: int = POOL_SIZE, workers: int = 1, chunk_size: int | None = None) -> dict[str, Any]:
    """Plain JSON-serialisable payload of :class:`PairJob`."""
    return {"pair_dir": str(pair_dir), "name": name, "space": space.to_config(),
            "fixed": {k: float(v) for k, v in fixed.items()}, "base_model": dict(base_model),
            "regime_model": dict(regime_model), "n_base": int(n_base), "n_regime": int(n_regime), "seed": int(seed),
            "p_min": float(p_min), "pool": int(pool), "workers": max(1, int(workers)),
            "chunk_size": None if chunk_size is None else int(chunk_size)}


@dataclass
class PairResult:
    pair_dir: str
    n_base: int
    n_base_ok: int
    n_regime: int
    n_regime_ok: int
    n_eligible: int
    pool_size: int
    onset: str
    wall: float
    notes: list[str] = field(default_factory=list)


def _refresh_mesh_ids(pair_dir: Path) -> None:
    spec = load_pair(pair_dir)
    for m in spec.members:
        st = DatasetStore(store_path(pair_dir, m))
        if st.exists():
            ids = _mesh_ids(st.schema())
            m.mesh_id = next(iter(ids)) if len(ids) == 1 else None
    write_pair(pair_dir, spec)


def _run_pair_job(payload: dict[str, Any], emit) -> PairResult:  # pragma: no cover - child process
    """Base campaign, adaptive plan, regime campaign.  Every phase is idempotent, so a cancelled job resumes."""
    t0 = time.perf_counter()
    pd = Path(payload["pair_dir"])
    space = ParamSpace.from_config(payload["space"])
    fixed = payload["fixed"]
    nb, nr, seed = payload["n_base"], payload["n_regime"], payload["seed"]
    base_design = {"name": "Sobol", "seed": seed}
    spec = ensure_pair(pd, payload["name"], space, fixed, payload["base_model"], payload["regime_model"],
                       {**base_design, "n": nb},
                       {"n": nr, "p_min": payload["p_min"], "pool": payload["pool"], "seed": seed + 1})
    cost = estimate_pair_cost(payload["base_model"], payload["regime_model"], nb, nr, payload["workers"])
    w = max(0.05, min(0.95, cost["base_share"]))
    spans = {"base": (0.0, w), "plan": (w, w), "shed": (w, 1.0)}

    def phase_emit(phase: str):
        lo, hi = spans[phase]

        def f(msg: dict) -> None:
            out = {**msg, "phase": phase}
            if msg.get("stage") == "progress":
                out["frac"] = lo + (hi - lo) * msg["done"] / max(msg["n"], 1)
            emit(out)
        return f

    def study(member: Member, model: dict, design: dict, n: int, phase: str):
        sp = bs.build_study_payload(model, space, fixed, design, n=n, seed=seed + (1 if member.role == "regime" else 0),
                                    store_path=str(store_path(pd, member)), workers=payload["workers"],
                                    chunk_size=payload["chunk_size"], pair={"name": spec.name, "member": member.id})
        set_state(pd, member.id, "running")
        res = bs._run_study_job(sp, phase_emit(phase))
        set_state(pd, member.id, "done")
        return res

    base_m, shed_m = spec.member("base"), spec.member("shed")
    emit({"stage": "phase", "phase": "base", "label": f"steady campaign ({nb} runs)"})
    base_res = study(base_m, payload["base_model"], base_design, nb, "base")

    emit({"stage": "phase", "phase": "plan", "label": "fit classifier, choose unsteady points", "frac": w})
    base_ds = DatasetStore(store_path(pd, base_m)).load(mmap=False)
    shed_store = DatasetStore(store_path(pd, shed_m))
    started = shed_store.exists() and shed_store.n_rows > 0       # a started regime campaign keeps its pool
    plan = plan_adaptive(base_ds, pd, nr, p_min=payload["p_min"], pool=payload["pool"], seed=seed + 1,
                         overwrite=not started)
    notes = [f"base: {plan.check.message}"] if plan.check else ["pool reused (regime campaign already started)"]
    if plan.short:
        notes.append(f"only {len(plan.U)} of {nr} requested points reach P(shed) >= {payload['p_min']}")
    emit({"stage": "plan", "n_points": int(len(plan.U)), "n_eligible": plan.n_eligible, "notes": notes})

    emit({"stage": "phase", "phase": "shed", "label": f"unsteady campaign ({len(plan.U)} adaptive runs)"})
    shed_res = study(shed_m, payload["regime_model"], {"name": "Pool", "path": str(pd / POOL_FILE)}, nr, "shed")
    _refresh_mesh_ids(pd)
    return PairResult(str(pd), base_res.n_rows, base_res.n_ok, shed_res.n_rows, shed_res.n_ok, plan.n_eligible,
                      int(len(plan.U)), notes[0], time.perf_counter() - t0, notes)


class PairJob(ProcessJob):
    """Steady campaign, adaptive plan and regime campaign of one pair, in a spawned child process."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.pair_dir = str(payload["pair_dir"])
        super().__init__("ufe_gui.backend_pair._run_pair_job", dict(payload))


def store_label(path: str) -> str:
    """``name  [mode]`` of a campaign store, for pickers (the mode comes from its ``gui_study_config``)."""
    try:
        cfg = DatasetStore(Path(path)).extra().get("gui_study_config") or {}
        mode = (cfg.get("model") or {}).get("mode", "?")
    except Exception:  # noqa: BLE001 - listed anyway, adoption reports the problem
        mode = "?"
    return f"{Path(path).name}  [{mode}]"


def pair_summary(pair_dir: str | Path) -> dict[str, Any]:
    """What the UI shows about a pair: members with rows and state, invariant checks, onset, pool size."""
    spec = load_pair(pair_dir)
    members = []
    for m in spec.members:
        st = DatasetStore(store_path(pair_dir, m))
        n = n_ok = 0
        if st.exists():
            n = st.n_rows
            n_ok = int(st.load(mmap=False).valid().sum()) if n else 0
        members.append({"id": m.id, "mode": m.mode, "role": m.role, "state": spec.state[m.id], "n_rows": n,
                        "n_ok": n_ok, "requested": int(m.design.get("n", 0)), "exists": st.exists()})
    onset = None
    base_store = DatasetStore(store_path(pair_dir, spec.base))
    if base_store.exists() and base_store.n_rows:
        onset = check_onset(base_store.load(mmap=False), spec.classifier["scalar"])
    pool = load_pool(pair_dir)
    return {"spec": spec, "members": members, "checks": check_members(pair_dir, spec), "onset": onset,
            "pool": None if pool is None else int(len(pool))}
