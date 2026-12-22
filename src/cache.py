"""Content-keyed cache for the slow, deterministic blocks of the paper analysis.

A block's key is a hash of everything it depends on: its arguments (arrays by their bytes, random generators by their
state) and the source code of the block and of the functions it calls. On a hit, the saved output is returned and any
random generator passed in is moved to the state it had after the block ran, so later blocks draw exactly the same
numbers as in an uncached run. Change a listed function and the block recomputes; change only tables, figures or
text and it does not.

Files go to results/cache/ (git-ignored). Delete the folder, or set PRIORITIZATION_NO_CACHE=1, to recompute everything.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / "results/cache"


def _feed(h, x):
    if isinstance(x, np.random.Generator):
        h.update(json.dumps(x.bit_generator.state, sort_keys=True, default=str).encode())
    elif isinstance(x, np.ndarray):
        h.update(str((x.dtype, x.shape)).encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            h.update(str(k).encode())
            _feed(h, x[k])
    elif isinstance(x, (list, tuple)):
        h.update(b"[")
        for v in x:
            _feed(h, v)
        h.update(b"]")
    elif callable(x):
        h.update(inspect.getsource(x).encode())
    else:
        h.update(repr(x).encode())


def cached(label, fn, *args, depends=(), **kwargs):
    """Run fn(*args, **kwargs), or load its saved output; prints what it did and how long it took."""
    h = hashlib.sha256()
    for f in (fn, *depends):
        h.update(inspect.getsource(f).encode())
    _feed(h, args)
    _feed(h, kwargs)
    path = CACHE / f"{fn.__name__}-{h.hexdigest()[:20]}.pkl"
    rngs = [x for x in (*args, *kwargs.values()) if isinstance(x, np.random.Generator)]
    start = time.time()
    if path.exists() and not os.environ.get("PRIORITIZATION_NO_CACHE"):
        with path.open("rb") as f:
            saved = pickle.load(f)
        for rng, state in zip(rngs, saved["rng_states"]):
            rng.bit_generator.state = state
        print(f"  {label}: cached", flush=True)
        return saved["output"]
    print(f"  {label}: computing...", flush=True)
    output = fn(*args, **kwargs)
    _close_bars()
    CACHE.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump({"output": output, "rng_states": [r.bit_generator.state for r in rngs]}, f)
    print(f"  {label}: done in {time.time() - start:.0f} s", flush=True)
    return output


_bars = {}


def progress(label, k, total, start=None, every=None):
    """Advance a tqdm bar for this loop (one bar per label). The loops call this from their second step on, so the
    last step is counted when the enclosing cached block finishes. ``start`` and ``every`` are unused (kept so the
    callers' source, which the cache keys on, does not change)."""
    from tqdm.auto import tqdm
    bar = _bars.get(label)
    if bar is None or bar.total != total or bar.n > k:
        if bar is not None:
            bar.close()
        bar = _bars[label] = tqdm(total=total, desc=f"    {label}", leave=False, dynamic_ncols=True)
    bar.update(k + 1 - bar.n)


def _close_bars():
    for bar in _bars.values():
        bar.update(bar.total - bar.n)
        bar.close()
    _bars.clear()
