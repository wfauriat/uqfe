# SPEC: regime pair (steady + unsteady) as one object in the GUI

Version 0.1 (2026-12-11), draft for review. Decisions taken: **adaptive** unsteady design driven by the steady
campaign, and a **member list** (not a fixed pair of two).

## 0. Problem

Tab 7 can switch between a steady and an unsteady surrogate set, but the two campaigns are two unrelated stores
matched by a heuristic (`backend_workbench.compatible_partners`). Observed in the code (2026-12-11):

1. Default boxes cannot pair: `Ubar` is 0.1-0.3 (steady) vs 0.75-1.25 (unsteady) in `ufe.uq.DEFAULT_BOUNDS`.
2. Nothing names or persists the pairing.
3. `gui_study_config` is written only after `Study.run` returns (`backend_study.py:652`), so an interrupted store is
   invisible to pairing and to `study_context`.
4. The unsteady side (cost ~70 vs ~1.5 units) is spent on points that `regime_mask` later discards (stable flow, or
   shedding not saturated).

A single union-schema `Dataset` was rejected: `Study` hashes the model identity, `Dataset.append` demotes OK rows with
missing scalars to `OTHER`, and every consumer would subset by regime anyway. Both stores stay ordinary `DatasetStore`s;
`uqkit.core` is **not modified**.

## 1. Facts this relies on (verified)

* Steady and unsteady `CylinderModel` at level0 give identical `mesh_id` (`9306e9c65c08df00`) and 1568 nodes.
  They differ in field names, the time axis of `*_cycle` fields (nt=16) and cost.
* `Study.run` extends `plan_U.npy` through `design.generate(space, n, rng, existing=plan)`; resume is by config hash.
* `Workbench`, `fit_workbench`, `regime_mask`, `share_colour_limits`, `COUNTERPARTS` already exist and are reused.

## 2. Pair directory

```
runs/gui_pairs/<name>/
    pair.json            manifest (below)
    members/<id>/        a DatasetStore each (created by Study, unmodified format)
    pool_U.npy           ordered candidate pool for adaptive members (unit cube)
```

Paths in `pair.json` are relative, so the directory can be moved or shared whole. Stores outside the directory are
allowed (absolute path) for adopting existing campaigns.

```jsonc
{
  "schema": "ufe.pair/1", "name": "...", "created": "...",
  "invariants": {"space_hash": "...", "box": {...}, "fixed": {...}, "mass": "consistent"},
  "members": [
    {"id": "base", "role": "base", "mode": "steady", "level": "level0", "stability": 1,
     "store": "members/base", "mesh_id": "...", "design": {"name": "Sobol", "n": 120, "seed": 0}},
    {"id": "shed", "role": "regime", "mode": "unsteady", "level": "level0",
     "store": "members/shed", "mesh_id": "...",
     "design": {"name": "adaptive", "from": "base", "n": 40, "p_min": 0.3, "pool": 4096, "seed": 1}}
  ],
  "classifier": {"member": "base", "scalar": "lambda1_re", "positive_means": "shed"},
  "regimes": {"stable": "base", "shed": "shed"},
  "quantity_map": [["cd","cd_mean"],["cl","cl_mean"],["dp","dp_mean"],["|vel|","|vel_mean|"],["p","p_mean"],["omega","omega_mean"]],
  "state": {"base": "done", "shed": "planned"}
}
```

* **Member list.** One `role: "base"` (carries the classifier scalar) and one or more `role: "regime"`. `regimes`
  maps a classifier outcome to a member id, so a third regime (another level or mode) is a new entry, not a new format.
* `quantity_map` replaces the hard-coded `COUNTERPARTS` (kept as the default when creating a pair).
* **Invariants** checked at creation and on load: same `ParamSpace.config_hash()`, `fixed`, `mass`. `level` and
  `mesh_id` may differ between members (each member is its own `Workbench`); the UI warns when they do, because
  node-wise difference views then become unavailable.

## 3. Adaptive design (backend, Qt-free: new `src/ufe_gui/backend_pair.py`)

Phases are idempotent and resumable; `state` records progress.

1. **Base.** Run the steady campaign with `stability >= 1` on a Sobol design over the shared box (a normal `Study`).
2. **Plan the adaptive member.** Fit a GP on `lambda1_re` (`ba.fit_scalar_surrogate`, same call `fit_pair` uses). Draw a
   large Sobol pool (`pool` points, same box); compute `P(shed) = Phi(mu / sd)` as `RegimeClassifier.predict` does.
   Keep candidates with `P >= p_min` (default 0.3), then pick `n` by greedy farthest-point (maximin) in the unit cube,
   starting from the highest-P candidate. Not seeded with base rows: the regime surrogate only sees its own rows, so
   its own coverage is what counts. Order by selection (a prefix is itself well spread) and save `pool_U.npy`
   **before** launching.
3. **Run the adaptive member** with `PoolDesign(pool_U)`: a `Design` whose `generate(..., existing=plan)` returns the
   next rows of the saved pool, and whose config includes a digest of `pool_U`. `Study` resume therefore works
   unchanged: same pool, same hash.
4. **Guards.** After step 1, if fewer than `k_min` (default 8) base rows have `lambda1_re > 0` (or fewer than `k_min`
   have `< 0`), stop with "box does not straddle onset" and propose a wider `Ubar` range; never launch step 3.
5. *(v2, not in this spec's scope)* refit the classifier with the shed/no-shed outcome of the adaptive rows (runs
   rejected by `require_shedding` are label evidence near onset) and extend the pool.

Pre-flight cost shown before launch reuses `estimate_cost` for both members and sums them.

## 4. GUI changes

* **Tab 3 (chunk 3, done).** A "Regime pair" page (`ufe_gui/pair_panel.py`, Qt layer over `backend_pair`) with its own
  shared box (`pair_default_rows`: `CAMPAIGN_BOX`, since the per-mode defaults are disjoint), sizes, `p_min` (0.30),
  cost estimate and a Re / share-above-onset hint. `PairJob` runs three idempotent phases in one child process by
  calling `_run_study_job` for each study: steady + stability, `plan_adaptive`, then the regime study on
  `{"name": "Pool"}`. The pool is re-planned until the regime campaign has its first rows, then frozen. A cancelled
  job resumes from the stored runs. "Existing pairs" summarises members, onset check and invariant errors; "Adopt"
  builds `pair.json` from two stores and refuses to overwrite an existing pair. The page is deliberately separate
  from the single-campaign form on the left of Tab 3 (two boxes, two Run buttons: captioned in the page).
* **Tab 7 (chunk 4, done).** The "pair with" combo lists `pair.json` pairs that contain the loaded store (marked ⇄),
  then `compatible_partners` stores, then "(none)". Pairs also appear in the campaign selector; opening one loads its
  base store and preselects that pair. `backend_workbench.PairContext` maps regime keys to member ids (key = member mode
  when modes are unique, else member id), so the two-store legacy pairing and a `pair.json` pair share one code path;
  `load_pair_inputs` refuses a pair with a broken invariant or a member without runs and says which. Radio buttons are
  built from the keys. Auto switching is between the base regime and the classifier's positive ("shed") regime; further
  members are reachable by the buttons only. `fit_pair` and the `PairFits` call of `set_pair` still work.
* **Store metadata (chunk 2, done).** `_run_study_job` calls `Study.open()` (new public method on `uqkit.exec.Study`)
  and writes `gui_study_config` right after the store exists, inside the `ConfigMismatchError` handler. The pair tag is
  a sibling key `gui_pair` (`name`, `member`), not part of `gui_study_config`, so it never enters the resume
  comparison. A store made before this change gets its record on the next resume. A `{"name": "Pool", "path": ...}`
  design rebuilds `PoolDesign` in the child process and clamps `n` to the pool size. `fit_members` fits one surrogate
  set per member id; `fit_pair` is its two-member wrapper (ids `steady`, `unsteady`) so Tab 7 is unchanged until chunk 4.

## 5. Out of scope

Modifying `uqkit.core`; a union-schema store; re-running the base on adaptive points; more than one classifier;
automatic box widening (guard only reports).

## 6. Tests

Fast, solver-free: a toy two-mode model with an analytic `lambda1_re(theta)` crossing zero inside the box and cheap
fake unsteady outputs, so the whole pipeline runs in seconds.

* `pair.json` round-trip; invariant violations raise; relative paths survive a directory move.
* `PoolDesign`: resume after interruption yields identical rows; changed pool changes the hash (mismatch error).
* Selection: all chosen points satisfy `P >= p_min`; maximin spread beats a random subset; guard fires when the box
  lies entirely on one side of onset.
* Interrupted base store still lists as a pair member (friction 3 regression).
* Offscreen Qt: Tab 3 pair mode creates a pair; Tab 7 opens it and the regime switch works.
* One slow test (marked `slow`) on the real solver at the coarsest level for a 3-parameter box.

## 7. Implementation order (hand-over chunks)

1. `backend_pair.py`: manifest, invariants, `PoolDesign`, selection, guards, tests (no Qt).
2. `gui_study_config` early write plus `fit_pair` generalised to members, tests.
3. Tab 3 pair mode and "adopt", offscreen tests.
4. Tab 7 integration, docs (`docs/GUI.md`), screenshots. **Done**; the screenshots use solver-free toy models.

## 7b. Real-solver finding (chunk 3)

Default `CAMPAIGN_BOX` (Ubar 0.2-1.1, R = 0.05) spans Re about 18 to 122 against an onset near 49 (DFG circle), so
about two thirds of the box sheds. With 20 steady runs the real guard fired (13 shedding / 7 stable, 8 of each
needed); the panel default of 64 runs is expected to leave about 19 stable. The panel shows the share above onset
before launch. The slow test uses Ubar 0.2-0.8 and 24 steady runs.

## 8. Open points

* ~~Default `p_min`~~ decided: 0.3 (keeps points on both sides of onset so the unsteady fit sees the transition).
* ~~Adaptive rows in the steady store~~ decided: no (`regime_mask` would discard them).
