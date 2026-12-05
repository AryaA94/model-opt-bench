# Second full run (reproducibility check)

Every file in this folder was produced by one run of

```bash
OPTBENCH_RESULTS=results/rerun make bench
```

on the same machine as the tables in `results/`, after all milestones were
finished. `results/m7_reproducibility.md` compares the two runs
(`python -m optbench.compare_runs results results/rerun`). The tables in the
main README come from the earlier per-milestone runs in `results/`.
