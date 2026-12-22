# Whose Learning Context Matters?

Code and data for **"Whose Learning Context Matters? How LLMs Prioritize Learners When Designing
Shared Instruction"** (2026).

When an LLM plans one activity for two learners with different needs, whose needs does the plan
reflect? We ask three LLMs (Gemini 3.5 Flash-Lite, GPT-6 Luna and Claude Haiku 5.5) to choose five
of 22 instructional strategies for a calculus learning objective, many times over, for each of 64
synthetic learners alone and for 448 ordered pairs of them. How often a strategy is chosen gives an
*instructional policy*: one per learner (*individual*), one per pair (*shared*), and one with no
learner information (*generic*).

## Main findings

- **No standard fairness rule describes the shared policies.** The best of four bargaining rules
  (Utilitarian, Nash, Egalitarian, Kalai–Smorodinsky) explains 0.55, 0.47 and 0.25 of the deviance
  for Gemini, Luna and Haiku, against noise ceilings of 0.87, 0.82 and 0.74.
- **The shared policy is close to a blend of the two learners' policies, pulled toward the generic
  policy.** This two-parameter projection explains 0.73, 0.80 and 0.68 of the deviance.
- **Tailoring is lost.** The projection's tailoring strength, 1 when nothing is pulled toward the
  generic policy, averages 0.92, 0.81 and 0.73: the shared policies give up tailoring that both
  learners could have kept.
- **Listing order matters.** Gemini puts a mean weight of 0.61 on whichever learner is listed first,
  rather than 0.50. Rerunning with the learner labels swapped shows that position, not the label,
  drives this.
- **Some learners are favored beyond what their stakes explain.** Averaged over order, the blend
  weight still differs between the two learners of a pair by 0.40–0.56 on average.

## Setup

```sh
conda env create -f environment.yml
conda activate prioritization
```

The analysis uses [LCV](https://github.com/johaun-hatchett/learning-context-vault), installed by
`environment.yml`. Figures use the authors' plotting style when the `study_style` package is
installed and matplotlib's defaults otherwise; the numbers are the same either way.

Run every command from this folder.

## Reproduce the paper

No model calls are needed: everything is rebuilt from the released strategy selections.

```sh
python -m src.paper_analysis --render-only   # tables and figures from the saved results (a minute or two)
python -m src.paper_analysis                 # recompute every result from the released trials (slow)
```

`paper_analysis` checks the release checksum, rebuilds the policy counts from
`data/accepted-trials.jsonl.gz`, checks them against the counts in `runs/`, and writes
`results/paper-results.json` and the paper's tables and figures to `paper-assets/` (change the
folder with `--paper-dir`). `results/paper-numbers.md` lists the headline numbers in plain text.
Simulations and permutation tests use fixed seeds, so reruns give the same numbers.

The appendix analyses have their own scripts. They read individual trials, so restore the trial
caches from the release first:

```sh
python -m src.paper_analysis --extract-trials      # restores runs/**/tmp/ from the release
python -m src.label_swap_analysis                  # Appendix D: position vs label
python -m src.response_alternation_mmd --replicates 200   # Appendix B: whole-response alternation test
python -m src.reasoning_check analyze              # Appendix C: low vs high reasoning effort
python -m src.high_effort_check analyze
```

Tests: `python -m pytest tests -q`.

## Data

| Path | Contents |
| --- | --- |
| `outputs/learners.jsonl` | The 64 synthetic learners' MSLQ scores |
| `outputs/contexts.jsonl` | The learning context shown to the model for each learner |
| `data/accepted-trials.jsonl.gz` | 136,100 accepted strategy selections, one JSON record per model response |
| `data/manifest.json` | Checksum, record counts and the condition each record belongs to |
| `data/log-audit.json` | Coverage of the local interaction logs (counts only) |
| `runs/` | Policy counts per model and condition (`*.npz`), pair designs, and an example prompt |
| `results/` | Saved results the paper's tables and figures are built from |

Each record in `accepted-trials.jsonl.gz` holds the five strategies chosen in one response, the
trial index, the model, and token usage and latency where recorded. Its `path` field says which
condition it belongs to (for example `runs/<model>/reasoning-low/pair-policies/tmp/targeted-12-40-trials/`
for the pair of learners 12 and 40). The release covers:

- the main study: 76,800 individual and shared-policy trials and 1,500 generic-policy trials;
- the 15 December 2026 rerun with swapped learner labels (44,800 trials, Gemini and Haiku);
- the reasoning-effort checks and a high-effort subset, and 300 further Gemini trials outside the
  pair design.

The release holds the parsed selections only. It does not include the models' response text,
rejected responses, or the shuffled order in which strategies were shown.

## Collecting new responses

These scripts call the model APIs and cost money. They need API keys (`OPENAI_API_KEY`,
`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`) in a `.env` file in this folder or above it. Runs are cached
and resume where they stopped.

```sh
python -m src.run_policies --model <model> --dry-run
python -m src.run_label_swap --check
```

## Code

| File | Role |
| --- | --- |
| `src/paper_analysis.py` | All main-text results, tables and figures; release export and restore |
| `src/paper_figures.py` | The paper's figures, at their printed size |
| `src/benchmarks.py` | Pairwise rule comparisons (`results/benchmarks.json`) |
| `src/results_keys.py` | Writes every number cited in the text as a named key |
| `src/endpoint.py`, `src/composition.py`, `src/utils.py`, `src/cache.py` | Shared analysis code |
| `src/label_swap_analysis.py` | Position and label components of the order effect |
| `src/response_alternation_mmd.py` | Whole-response alternation test |
| `src/reasoning_check.py`, `src/high_effort_check.py` | Low against high reasoning effort |
| `src/log_audit.py` | Checks the analyzed trials against the local interaction logs |
| `src/run_policies.py`, `src/run_label_swap.py` | Collect model responses |
| `src/plotstyle.py` | Figure style, with a fallback to matplotlib's defaults |

## Citation

If you use this code or data, please cite the paper (arXiv link to follow).

## License

MIT. See `LICENSE`.
