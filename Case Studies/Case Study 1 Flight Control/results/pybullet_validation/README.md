# PyBullet Failure-Aware Validation Path

This folder documents the supplemental PyBullet validation path added after the
main lightweight simulation study.

## What It Uses

- `gym-pybullet-drones` / PyBullet through `src/env_factory.py`
- `CtrlAviary` with `Physics.PYB`
- The existing `PIDController`, which calls `DSLPIDControl`
- A new `failure_aware` controller mode in `src/run_one.py`
- The supervisor logic in `src/failure_aware.py`

The supervisor does not replace PID. It changes the command context before the
same PID path computes motor RPMs.

## What Was Added

The `failure_aware` controller mode performs:

1. Residual-based fault diagnosis
2. Persistence-based confidence accumulation
3. Bounded adaptation of reference, speed, sensing, and formation scale
4. Final stabilization through the existing DSLPID-based PID controller

## Important Calibration Note

The original thesis simulator used residual thresholds such as `0.04` for wind.
Those values are not directly portable to PyBullet because PyBullet residuals
are expressed on a different numerical scale. The PyBullet validation config uses
a larger wind residual threshold while keeping the same diagnosis structure.

## Smoke-Test Commands

```bash
python -m py_compile src/run_one.py src/failure_aware.py
python -m src.run_one --config configs/scenario_failure_aware_pybullet.yaml --controller failure_aware --seed 1
python -m src.run_one --config configs/scenario_failure_aware_pybullet.yaml --controller pid --seed 1
python -m src.run_one --config configs/scenario_failure_aware_comm_pybullet.yaml --controller failure_aware --seed 1
python -m src.run_one --config configs/scenario_failure_aware_comm_pybullet.yaml --controller pid --seed 1
python -m src.run_one --config configs/scenario_faults_comm.yaml --controller failure_aware --seed 1
python -m src.run_one --config configs/scenario_faults_comm.yaml --controller pid --seed 1
```

## Defense-Safe Framing

This is supplemental validation, not the source of the thesis figures unless the
full multi-seed PyBullet runs are regenerated and reported. The main value is to
show that the failure-aware supervisor can be placed on top of an actual
PyBullet + DSLPID control stack.
