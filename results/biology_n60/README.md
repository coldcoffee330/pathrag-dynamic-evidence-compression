# Benchmark Result Summary

The benchmark evaluates the first `60` Biology QA records in the current question file, in file order.

Primary metric: mean `Quality` from the reference-first LLM-as-Judge.

| Phase | Prompt Tokens | E2E TTFT (s) | E2E Latency (s) | Quality | Coverage | Valid / Total |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 24837.6 | 13.588 | 30.411 | 8.5043 | 8.3000 | 60 / 60 |
| Compression | 6874.5 | 9.143 | 18.074 | 8.5018 | 8.2500 | 60 / 60 |

Compression was applied to `56` samples; `4` low-evidence samples safely reused the original context.

Auxiliary Win Rate uses the Quality difference with tie threshold `0.15`; each tie contributes `0.5` win to both phases.

```json
{
  "protocol": "score_based_half_tie",
  "tie_threshold": 0.15,
  "left": "baseline",
  "right": "compression",
  "baseline_strict_wins": 20,
  "compression_strict_wins": 14,
  "ties": 26,
  "baseline_allocated_wins": 33.0,
  "compression_allocated_wins": 27.0,
  "baseline_win_rate": 0.55,
  "compression_win_rate": 0.45,
  "n_pairs": 60
}
```

Execution or judge errors: `0`.

## Figures

![Quality boxplot](figures/boxplot_quality.png)

![Prompt length boxplot](figures/boxplot_prompt_tokens.png)

![End-to-end TTFT boxplot](figures/boxplot_e2e_ttft.png)

![End-to-end TTFT breakdown](figures/e2e_ttft_breakdown_mean.png)
