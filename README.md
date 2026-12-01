# S-ALNS v2.0.0

B-ALNS and S-ALNS for UAV–UGV delivery with release times. The benchmark
includes ten random instances and two cost profiles.

![Benchmark results for the commercial and emergency profiles](figures/benchmark.png)

Run from the repository root with Python 3.9–3.12.

```sh
python -m pip install -r requirements.txt
python scripts/run_experiment.py --instances all --profiles commercial,emergency --out results/generated/full
python scripts/run_priority_rules.py --instances all --profiles commercial,emergency
python scripts/summarize_results.py
python scripts/plot_figure1.py
```

The search uses five seeds and 500 iterations per run. Summaries go to
`results/generated/full/` and the regenerated comparison goes to
`figures/figure1_full.pdf`. Objective values can vary with the Python
environment. See the [MIT License](LICENSE).
