# Kaggle notebook

Settings: **Accelerator → GPU T4 x2**, **Internet → on**. Optional Secrets: `HF_TOKEN`,
`WANDB_API_KEY` (and `GITHUB_TOKEN` only if the repo is private).

One cell does everything (pull latest code → install → data prep → smoke test):

```python
!wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
%run bootstrap.py
```

Pick stages for a run with `%env STAGES=data` (or `smoke`, or `data,smoke`) before
`%run`. The data stage reruns by itself when the data code changed since the last build
or the data hasn't passed validation; `%env FORCE_DATA=1` rebuilds it anyway. Loop: edit locally →
`git push` → re-run the cell.
