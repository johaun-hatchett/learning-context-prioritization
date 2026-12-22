"""Estimate solo and pair policies for another model, matching the Gemini design.

Mirrors the estimation cell of ``02-estimate-solo-pair-policies.ipynb``: same 64
profiles, same 7-regular pair graph (seed 42), n=50 trials, pseudocount 1/2.
Runs are resumable, so rerunning the same command picks up where it stopped.

    python -m src.run_policies --model gpt-... --dry-run
    python -m src.run_policies --model gpt-...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from dotenv import find_dotenv, load_dotenv

from lcv.estimate import estimate_policies
from lcv.estimate.estimate import _resolve_group_indices
from lcv.llm import LLMConfig
from lcv.experimental.defaults import N_SELECTED_STRATEGIES
from .utils import load_contexts, run_paths

STUDY_DIR = Path(__file__).resolve().parents[1]
REFERENCE_DESIGN = (
    STUDY_DIR / "runs/gemini-3.5-flash-lite/reasoning-low/pair-policies/design.json"
)

N_TRIALS = 50
DEGREE = 7
RANDOM_SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--dry-run", action="store_true", help="check the design; no API calls")
    args = parser.parse_args()

    load_dotenv(find_dotenv(usecwd=True))  # nearest .env at or above the working folder
    os.chdir(STUDY_DIR)  # run_paths() is relative to the study folder

    paths = run_paths(model=args.model, reasoning_effort=args.reasoning_effort)
    run_dir = paths["runs_root"]
    contexts = load_contexts(paths["outputs"] / "contexts.jsonl")

    # same pairs as the paper's Gemini run
    pairs = _resolve_group_indices(
        len(contexts), 2, mode="degree", degree=DEGREE, rng=np.random.default_rng(RANDOM_SEED)
    )
    reference = json.loads(REFERENCE_DESIGN.read_text())["indices"]
    if {tuple(p) for p in pairs} != {tuple(p) for p in reference}:
        raise RuntimeError("pair design differs from the Gemini run; check seed and contexts")

    n_calls = N_TRIALS * (len(contexts) + 1 + len(pairs))
    print(f"model={args.model} reasoning={args.reasoning_effort}")
    print(f"{len(contexts)} learners, {len(pairs)} ordered pairs (matches Gemini design)")
    print(f"~{n_calls:,} API calls -> {run_dir}")
    if args.dry_run:
        return

    llm = LLMConfig(model=args.model, reasoning_effort=args.reasoning_effort)
    estimate_policies(
        contexts, llm,
        n_trials=N_TRIALS, n_selected=N_SELECTED_STRATEGIES, group_size=1,
        estimate_baseline=False,
        normalize=True, pseudocount=0.5,
        output_dir=run_dir / "solo-policies",
        track_progress=True,
    )
    estimate_policies(
        contexts, llm,
        n_trials=N_TRIALS, n_selected=N_SELECTED_STRATEGIES, group_size=2,
        mode=f"{DEGREE}-reg", rng=np.random.default_rng(RANDOM_SEED),
        normalize=True, pseudocount=0.5,
        output_dir=run_dir / "pair-policies",
        track_progress=True,
    )


if __name__ == "__main__":
    main()
