# Case Study 3: Lightweight Fault Study Simulator

This case study contains a faster simulation path for paper style sweeps, ablations, and robustness summaries.

## What Is Inside

```text
code/      Lightweight simulator, fault models, diagnosis, metrics, runners
results/   Final summaries, ablation outputs, and comparison figures
```

## Engineering Focus

- Fast scenario execution.
- Fault diagnosis and recovery logic.
- Wind, sensor, communication, and nominal comparisons.
- Ablation studies and concise aggregate summaries.

## Example Commands

```bash
cd code
python run_study.py --config configs/base.yaml
python run_matrix.py --config configs/final_hybrid.yaml
```
