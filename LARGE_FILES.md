# Files stored gzipped

These text files exceed GitHub's 100 MB file limit, so they are stored gzipped (lossless). Read them with `gzip -dc` or pandas `read_csv(..., compression='gzip')`.

| file | original bytes | stored bytes |
|---|---|---|
| `data/earlier_campaigns/raw/cpu_study/results/analysis/continuation_ls6_validation_4/tasks.csv.gz` | 249966660 | 22030397 |
| `data/earlier_campaigns/raw/cpu_study/results/analysis/continuation_stampede3_validation_4/tasks.csv.gz` | 256936943 | 22178530 |
| `data/runs_2026-11/lonestar6/tompecs_full/cpu_full_job3595336/cpu/results/cpu_results_slim.json.gz` | 174232501 | 7040333 |
