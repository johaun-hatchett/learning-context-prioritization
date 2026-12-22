"""Rerun the pair policies with the two learner labels swapped.

In the main study the first-listed learner is always "LEARNER 1", so position and label
change together. Here the first-listed learner is "LEARNER 2" and the second "LEARNER 1".
Everything else matches ``run_policies.py``: profiles, ordered pairs, system prompt,
strategy shuffling and trial count. Runs are resumable.

    python -m src.run_label_swap --check
    python -m src.run_label_swap --model gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from lcv.context.core import GroupLearningContext, pluralize_objective
from lcv.data.loaders import load_instructional_strategies
from lcv.estimate.estimate import _policy_from_ranked, _save_counts
from lcv.estimate.trials import TrialConfig, _default_prompt, run_trials
from lcv.llm import LLMConfig
from .run_policies import N_TRIALS, REFERENCE_DESIGN, STUDY_DIR
from .utils import load_contexts, run_paths
from lcv.experimental.defaults import N_SELECTED_STRATEGIES

CONDITION = "pair-policies-swapped-labels"


class SwappedLabelContext(GroupLearningContext):
    """A learner pair whose labels are swapped and whose order is unchanged."""

    def to_prompt(self) -> str:
        if len(self.contexts) != 2:
            raise ValueError("label swap is defined for pairs")
        swap = {"1": "2", "2": "1"}
        text, n = re.subn(r"^LEARNER ([12]):", lambda m: f"LEARNER {swap[m[1]]}:",
                          super().to_prompt(), flags=re.MULTILINE)
        if n != 2:
            raise ValueError(f"expected 2 learner labels, found {n}")
        return text


def load_pairs():
    contexts = load_contexts(STUDY_DIR / "outputs" / "contexts.jsonl")
    pairs = [tuple(p) for p in json.loads(REFERENCE_DESIGN.read_text())["indices"]]
    return contexts, pairs, pluralize_objective(contexts[0].objective)


def prompts(contexts, pair, objective, strategies):
    members = [contexts[i] for i in pair]
    return tuple(_default_prompt(cls(*members, objective=objective), strategies)
                 for cls in (GroupLearningContext, SwappedLabelContext))


def check() -> None:
    """Compare every swapped prompt with the original one, and the originals with the logs."""
    contexts, pairs, objective = load_pairs()
    strategies = load_instructional_strategies()
    edits = set()
    for pair in pairs:
        a, b = prompts(contexts, pair, objective, strategies)
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        # With equal lengths and exactly two mismatches, the Levenshtein distance is 2.
        edits.add((len(a) == len(b), len(diff), "".join(a[i] for i in diff), "".join(b[i] for i in diff)))
    print(f"{len(pairs)} pairs; (same length, characters changed, from, to): {edits}")
    rebuilt = {prompts(contexts, p, objective, strategies)[0].split("STRATEGIES:")[0] for p in pairs}
    for model in ("gemini-3.5-flash-lite", "claude-haiku-5-5"):
        log = (STUDY_DIR / run_paths(model=model)["runs_root"] / "pair-policies/llm_interactions.log").read_text()
        sent = re.findall(r"----- PROMPT -----\n(.*?)\n----- RESPONSE -----", log, re.S)
        sent = {s.split("STRATEGIES:")[0] for s in sent if "LEARNER 2:" in s}
        print(f"{model}: {len(sent & rebuilt)} of {len(rebuilt)} rebuilt originals found verbatim in the log; "
              f"{len(sent - rebuilt)} logged prompts not rebuilt")


def run(model: str, reasoning_effort: str, n_workers: int, limit: int | None) -> None:
    contexts, pairs, objective = load_pairs()
    strategies = load_instructional_strategies()
    out = STUDY_DIR / run_paths(model=model, reasoning_effort=reasoning_effort)["runs_root"] / CONDITION
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(json.dumps(
        {"labels": "swapped", "n_trials": N_TRIALS, "indices": [list(p) for p in pairs]}, indent=2))
    (out / "example-prompt.txt").write_text(prompts(contexts, pairs[0], objective, strategies)[1])
    for k, (i, j) in enumerate(pairs[:limit], 1):
        stem = tmp / f"targeted-{i:02d}-{j:02d}"
        if stem.with_suffix(".npz").exists():
            continue
        ranked = run_trials(
            SwappedLabelContext(contexts[i], contexts[j], objective=objective),
            TrialConfig(llm=LLMConfig(model=model, reasoning_effort=reasoning_effort),
                        n_trials=N_TRIALS, n_selected=N_SELECTED_STRATEGIES, strategies=strategies,
                        cache_dir=Path(f"{stem}-trials"), n_workers=n_workers),
        )
        _save_counts(stem.with_suffix(".npz"), _policy_from_ranked(ranked, strategies, n_selected=N_SELECTED_STRATEGIES))
        print(f"{model} {k}/{len(pairs)} ({i}, {j})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare prompts; no API calls")
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--n-workers", type=int, default=50)
    parser.add_argument("--limit", type=int, help="only the first pairs, for a pilot")
    args = parser.parse_args()
    if args.check:
        return check()
    if not args.model:
        parser.error("--model is required")
    load_dotenv(find_dotenv(usecwd=True))  # nearest .env at or above the working folder
    os.chdir(STUDY_DIR)
    run(args.model, args.reasoning_effort, args.n_workers, args.limit)


if __name__ == "__main__":
    main()
