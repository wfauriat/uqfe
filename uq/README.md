# uqkit (stage A: core + exec)

Solver-independent UQ toolkit. Stage A contains the data contract and execution layer:
`uqkit.core` (ParamSpace, FieldSpec, Result/Status, Dataset + on-disk store, hashing),
`uqkit.exec` (serial / spawn-pool executors, resumable `Study`) and `uqkit.testing`
(Ishigami, synthetic field model, failure injection).

    pip install -e uq[test] && python -m pytest uq/tests
See `docs/DECISIONS.md` and `docs/specs/UQ_WRAPPER_SPEC.md`.
