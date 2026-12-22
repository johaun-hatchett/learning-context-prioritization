"""Rebuild the conference paper's results, tables and figures without model calls.

Run from the repository root:
    python -m src.paper_analysis --export-trials
    python -m src.paper_analysis

Accepted parsed strategy lists are released in data/accepted-trials.jsonl.gz. The
archive includes the first 50 trials of each analyzed solo/group condition, 500
baseline trials, and the existing reasoning checks. It does not contain rejected
responses, verbatim completions, or historical strategy-list permutations.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import rel_entr
from scipy.stats import t as t_dist

from .endpoint import average_learner, endpoint_comparison, shared_policy
from .cache import cached, progress
import time
from .composition import (
    latent_atypicality, visible_risk_scores, jackknife_ols, pair_differences,
)

STUDY = Path(__file__).resolve().parents[1]
# The manuscript is the study's paper/ folder (its own Overleaf clone); without it (a standalone
# clone of the study code) the same tables and figures go under the study folder instead.
_MANUSCRIPT = STUDY / "paper"
PAPER = _MANUSCRIPT if _MANUSCRIPT.is_dir() else STUDY / "paper-assets"
RESULT = STUDY / "results/paper-results.json"
BENCHMARKS = STUDY / "results/benchmarks.json"  # written by benchmarks.py
RELEASE = STUDY / "data/accepted-trials.jsonl.gz"
MODELS = ["gemini-3.5-flash-lite", "gpt-6-luna", "claude-haiku-5-5"]
CODES = ["G", "L", "H"]
MODEL_LABELS = {"gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite", "gpt-6-luna": "GPT-6 Luna", "claude-haiku-5-5": "Claude Haiku 5.5"}
N, K, ALPHA = 50, 5, .5
RULES = ["Utilitarian", "Nash", "Kalai-Smorodinsky", "Capped geometric pool",
         "Egalitarian", "Profile-index targeting", "First-listed learner", "Second-listed learner", "Fitted blend"]


def smooth(c, alpha=ALPHA):
    c = np.asarray(c, float) + alpha
    return c / c.sum(-1, keepdims=True)


def kl(p, q):
    return np.sum(rel_entr(p, q), axis=-1)


def entropy(p):
    return -np.sum(p * np.log(p), axis=-1)


def project(q, p, r):
    """Convex M-projection, including exact boundary optima."""
    lo, hi = np.zeros(len(q)), np.ones(len(q))
    delta = p-r
    for _ in range(45):
        w = (lo+hi)/2
        derivative = -np.sum(q*delta/(w[:, None]*p+(1-w[:, None])*r), axis=-1)
        lo = np.where(derivative < 0, w, lo)
        hi = np.where(derivative >= 0, w, hi)
    w = (lo+hi)/2
    w = np.where(-np.sum(q*delta/r, axis=-1) >= 0, 0., w)
    w = np.where(-np.sum(q*delta/p, axis=-1) <= 0, 1., w)
    w = np.where(np.max(np.abs(delta),axis=-1) <= 1e-12, .5, w)
    mix = w[:, None]*p+(1-w[:, None])*r
    return w, kl(q, mix)


def capped(q):
    """KL(q_capped || q) projection onto pick-five marginals, via water filling."""
    q = np.asarray(q, float)
    x = q.copy()
    fixed = np.zeros_like(q, dtype=bool)
    for _ in range(q.shape[-1]):
        over = (x > 1/K + 1e-14) & ~fixed
        if not over.any():
            return x
        fixed |= over
        rest = np.where(fixed, 0., q)
        remaining = 1-fixed.sum(-1, keepdims=True)/K
        scale = np.divide(remaining, rest.sum(-1, keepdims=True),
                          out=np.zeros_like(remaining), where=rest.sum(-1, keepdims=True)>0)
        x = np.where(fixed, 1/K, rest*scale)
    raise RuntimeError("Capped pool failed to converge")


def power_pool(p, r, alpha):
    if abs(alpha) < 1e-8:
        q = np.sqrt(p*r)
    else:
        q = ((p**alpha+r**alpha)/2)**(1/alpha)
    return capped(q/q.sum(-1, keepdims=True))


def r2_estimate(loss, reference, i, j, n):
    """Deviance explained: 1 - summed KL(q || prediction) over summed KL(q || average group policy).

    The average group policy is held fixed; intervals are learner-deletion jackknife intervals.
    """
    value = float(1 - loss.sum()/reference.sum())
    loo = np.array([1 - loss[k].sum()/reference[k].sum() for k in ((i != v)&(j != v) for v in range(n))])
    se = float(np.sqrt((n-1)/n*np.sum((loo-loo.mean())**2)))
    critical = t_dist.ppf(.975, n-1)
    return {"estimate": value, "se": se, "ci": [value-critical*se, value+critical*se]}


def r2_gain_estimate(loss, relaxed, reference, i, j, n):
    """Rise in R^2 from loss to relaxed (same reference), with a learner-deletion jackknife interval on the difference."""
    value = float((loss.sum()-relaxed.sum())/reference.sum())
    loo = np.array([(loss[k].sum()-relaxed[k].sum())/reference[k].sum() for k in ((i != v)&(j != v) for v in range(n))])
    se = float(np.sqrt((n-1)/n*np.sum((loo-loo.mean())**2)))
    critical = t_dist.ppf(.975, n-1)
    return {"estimate": value, "se": se, "ci": [value-critical*se, value+critical*se]}


def estimate(x, i, j, n):
    value = float(np.mean(x))
    loo = np.array([np.mean(x[(i != v)&(j != v)]) for v in range(n)])
    se = float(np.sqrt((n-1)/n*np.sum((loo-loo.mean())**2)))
    critical = t_dist.ppf(.975, n-1)
    return {"estimate": value, "se": se, "ci": [value-critical*se, value+critical*se],
            "p": float(2*t_dist.sf(abs(value/se), n-1)) if se > 0 else None}


def condition_inventory(folders):
    """Classify released cache conditions without requiring interaction logs."""
    designs={m:set(map(tuple,json.loads((STUDY/"runs"/m/"reasoning-low/pair-policies/design.json").read_text())["indices"])) for m in MODELS}
    inventory=[]
    for folder,count in folders:
        path=Path(folder);parts=path.parts;role="additional cached condition"
        if parts[:2]==("runs","reasoning-check"):role="reasoning check"
        elif len(parts)>2 and parts[2]=="reasoning-high":role="high-effort subset"
        elif len(parts)>2 and parts[2]=="reasoning-low":
            name=path.name
            if parts[3]=="pair-policies-swapped-labels":role="label swap"
            elif parts[3]=="solo-policies" or name=="baseline-trials":role="main analysis"
            elif name.startswith("targeted-"):
                pair=tuple(map(int,name.removeprefix("targeted-").removesuffix("-trials").split("-")))
                if pair in designs[parts[1]]:role="main analysis"
        inventory.append({"path":str(path),"records":int(count),"analysis_role":role})
    return sorted(inventory,key=lambda row:row["path"])


def export_trials():
    """Deterministic portable copy; never exports logs or environment files."""
    folders = []
    for model in MODELS:
        for effort in ["low", "high"]:
            root = STUDY / "runs" / model / f"reasoning-{effort}"
            for role in ["solo", "pair"]:
                folders.extend((f, 50) for f in sorted((root/f"{role}-policies/tmp").glob("targeted-*-trials")))
            # 15 December 2026 rerun with the learner labels swapped (Appendix D.2).
            folders.extend((f, 50) for f in sorted((root/"pair-policies-swapped-labels/tmp").glob("targeted-*-trials")))
            generic = root/"pair-policies/tmp/baseline-trials"
            if generic.exists():
                folders.append((generic, 500))
        for effort in ["low", "high"]:
            root = STUDY/"runs/reasoning-check"/model/effort
            folders.extend((f, 50) for f in sorted(root.iterdir()) if f.is_dir())
    RELEASE.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with RELEASE.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf8") as out:
                for folder, n in folders:
                    for k in range(n):
                        f = folder/f"trial-{k:03d}.json"
                        if not f.exists():
                            raise FileNotFoundError(f)
                        record = json.loads(f.read_text())
                        # Explicit allowlist: the caches contain accepted parsed lists.
                        keep = {key: record[key] for key in ["strategies", "trial", "model", "latency_s", "usage"] if key in record}
                        out.write(json.dumps({"path": str(f.relative_to(STUDY)), **keep}, sort_keys=True)+"\n")
                        count += 1
    manifest = {"format": "JSONL gzip; each row has a study-relative path and accepted cache fields",
                "records": count, "sha256": hashlib.sha256(RELEASE.read_bytes()).hexdigest(),
                "selection": "First 50 solo/group and 500 generic trials; first 50 of each reasoning-check and swapped-label condition",
                "limitations": "Parsed accepted strategy lists only; no rejected responses, verbatim completions, or shuffled prompt lists"}
    manifest["conditions"]=condition_inventory([(str(f.relative_to(STUDY)),n) for f,n in folders])
    manifest["main_analysis_records"]=sum(v["records"] for v in manifest["conditions"] if v["analysis_role"]=="main analysis")
    manifest["other_released_records"]=count-manifest["main_analysis_records"]
    (RELEASE.parent/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Released {count:,} accepted trial records ({RELEASE.stat().st_size:,} bytes)", flush=True)


def extract_trials():
    """Restore released parsed caches for historical notebooks, without overwriting differences."""
    manifest=json.loads((RELEASE.parent/"manifest.json").read_text())
    if hashlib.sha256(RELEASE.read_bytes()).hexdigest()!=manifest["sha256"]:
        raise ValueError("Trial release checksum mismatch")
    count=0
    with gzip.open(RELEASE,"rt") as source:
        for record in map(json.loads,source):
            relative=Path(record.pop("path"))
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0]!="runs" or relative.suffix!=".json":
                raise ValueError("Invalid released cache path")
            dest=STUDY/relative
            if dest.exists():
                existing=json.loads(dest.read_text())
                if any(existing.get(k)!=v for k,v in record.items()):
                    raise ValueError(f"Existing cache differs: {dest}")
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_text(json.dumps(record)+"\n")
            count+=1
    if count!=manifest["records"]:
        raise ValueError("Trial release record count mismatch")
    print(f"Restored/verified {count:,} accepted caches",flush=True)


class Trials:
    def __init__(self):
        self.released = None
        if RELEASE.exists():
            manifest=json.loads((RELEASE.parent/"manifest.json").read_text())
            if hashlib.sha256(RELEASE.read_bytes()).hexdigest()!=manifest["sha256"]:
                raise ValueError("Trial release checksum mismatch")
            with gzip.open(RELEASE,"rt") as source:
                records=list(map(json.loads,source))
            self.released={r["path"]:r for r in records}
            if len(records)!=manifest["records"] or len(self.released)!=len(records):
                raise ValueError("Trial release record count or unique paths mismatch")

    def read(self, folder, support, n, ranked=False):
        folder = Path(folder)
        if not (folder/"trial-000.json").exists() and self.released is None:
            with gzip.open(RELEASE, "rt") as f:
                self.released = {r["path"]: r for r in map(json.loads, f)}
        index = {s: k for k, s in enumerate(support)}
        x = np.zeros((n, len(support)), dtype=np.int8)
        for k in range(n):
            path = folder/f"trial-{k:03d}.json"
            record = self.released[str(path.relative_to(STUDY))] if self.released is not None else json.loads(path.read_text())
            chosen = record["strategies"]
            if record["trial"] != k or len(chosen) != K or len(set(chosen)) != K:
                raise ValueError(f"Invalid accepted trial: {path}")
            x[k, [index[s] for s in chosen]] = np.arange(1,K+1) if ranked else 1
        return x


def load_run(model, trials, effort="low", learners=None):
    root = STUDY/"runs"/model/f"reasoning-{effort}"
    if effort == "low" and learners is None:
        sz = np.load(root/"solo-policies/targeted.npz")
        pz = np.load(root/"pair-policies/targeted.npz")
        support = sz["support"].tolist()
        i, j = np.nonzero(pz["observed"])
        learners = list(range(len(sz["counts"])))
    else:
        support = np.load(STUDY/"runs"/model/"reasoning-low/solo-policies/targeted.npz")["support"].tolist()
        design = json.loads((STUDY/"runs"/model/"reasoning-low/pair-policies/design.json").read_text())["indices"]
        pairs = [(a,b) for a,b in design if a in learners and b in learners]
        mapping = {v:k for k,v in enumerate(learners)}
        i,j = np.array([(mapping[a],mapping[b]) for a,b in pairs]).T
    solo = np.stack([trials.read(root/f"solo-policies/tmp/targeted-{v:02d}-trials", support, N) for v in learners])
    group_rank = np.stack([trials.read(root/f"pair-policies/tmp/targeted-{learners[a]:02d}-{learners[b]:02d}-trials", support, N, ranked=True) for a,b in zip(i,j)])
    group = (group_rank > 0).astype(np.int8)
    baseline = trials.read(root/"pair-policies/tmp/baseline-trials", support, 500)
    if effort == "low" and len(learners) == 64:
        for actual, expected in [(solo.sum(1), sz["counts"]), (group.sum(1),pz["counts"][i,j]),
                                 (baseline.sum(0), np.load(root/"pair-policies/baseline.npz")["counts"]),
                                 (baseline[:50].sum(0), np.load(root/"pair-policies/baseline-50trials.npz")["counts"])]:
            np.testing.assert_array_equal(actual, expected)
    return {"solo":solo, "group":group, "baseline":baseline, "i":i, "j":j,
            "learners":learners, "support":support}


def rule_predictions(p, q, base, i, j, risk):
    # The generic policy (no learner information) is the disagreement point shared by every learner and pair.
    predictions = {"Generic policy":np.broadcast_to(base, q.shape), "Average learner":np.broadcast_to(average_learner(p), q.shape),
                   "Utilitarian":(p[i]+p[j])/2}
    for name in ["Nash", "Kalai-Smorodinsky", "Egalitarian"]:
        predictions[name] = np.stack([shared_policy(p[a],p[b],base,name) for a,b in zip(i,j)])
    geo = np.sqrt(p[i]*p[j]); geo /= geo.sum(-1, keepdims=True)
    predictions["Geometric pool"] = geo
    predictions["Capped geometric pool"] = capped(geo)
    predictions["Profile-index targeting"] = p[np.where(risk[i]>=risk[j], i,j)]
    predictions["First-listed learner"] = p[i]
    predictions["Second-listed learner"] = p[j]
    w, _, fit, _ = fit_blend(q,p[i],p[j],base)
    predictions["Fitted blend"] = fit
    return predictions, w


def blend_weight(q, p, r, base):
    """Weight w of the fitted diluted blend (see fit_blend)."""
    return fit_blend(q, p, r, base)[0]


def _edge(q, x, y):
    """Weight t in [0, 1] minimizing KL(q || t x + (1-t) y), per row, by bisection on the monotone derivative."""
    deriv = lambda t: -np.sum(q*(x-y)/(t[:, None]*x+(1-t[:, None])*y), axis=-1)
    lo, hi = np.zeros(len(q)), np.ones(len(q))
    for _ in range(60):
        t = (lo+hi)/2
        up = deriv(t) < 0
        lo, hi = np.where(up, t, lo), np.where(up, hi, t)
    t = (lo+hi)/2
    t = np.where(deriv(np.zeros(len(q))) >= 0, 0., t)
    return np.where(deriv(np.ones(len(q))) <= 0, 1., t)


def fit_blend(q, p, r, base, iterations=40):
    """The diluted blend gamma*[w p + (1-w) r] + (1-gamma)*base closest to q in KL, per row, with w, gamma in [0, 1].

    The three mixture weights (gamma w, gamma (1-w), 1-gamma) lie on a simplex and the objective is convex in them, so
    the minimizer is the damped-Newton interior solution when that is feasible, and otherwise the best of the three
    edge solutions. Returns w (1/2 where gamma = 0), gamma, the fitted policies and their losses KL(q || fit).
    """
    q, p, r = (np.asarray(x, float) for x in (q, p, r))
    d = np.broadcast_to(np.asarray(base, float), q.shape)
    m = len(q)
    f = lambda mix: np.sum(rel_entr(q, mix), axis=-1)
    # Edges: (a, b, c) = mixture weights on p, r and base.
    candidates = []
    t = _edge(q, p, r); candidates.append(np.stack([t, 1-t, 0*t], 1))       # gamma = 1
    t = _edge(q, p, d); candidates.append(np.stack([t, 0*t, 1-t], 1))       # only learner i and base
    t = _edge(q, r, d); candidates.append(np.stack([0*t, t, 1-t], 1))       # only learner j and base
    # Interior: damped Newton on (a, b), c = 1 - a - b.
    y = np.stack([p-d, r-d], 1)                                             # (m, 2, A)
    theta = np.full((m, 2), 1/3)
    mixture = lambda th: d + np.einsum("mk,mka->ma", th, y)
    for _ in range(iterations):
        mix = mixture(theta)
        g = -np.einsum("ma,mka->mk", q/mix, y)
        H = np.einsum("ma,mka,mla->mkl", q/mix**2, y, y) + 1e-12*np.eye(2)
        step = -np.linalg.solve(H, g[:, :, None])[:, :, 0]
        size = np.ones(m); current = f(mix)
        for _ in range(30):
            trial = mixture(theta + size[:, None]*step)
            ok = (trial > 0).all(1)
            better = np.where(ok, f(np.where(ok[:, None], trial, 1.)), np.inf) <= current + 1e-15
            if better.all():
                break
            size = np.where(better, size, size/2)
        theta = theta + size[:, None]*step
    a, b = theta[:, 0], theta[:, 1]
    inside = (a >= 0) & (b >= 0) & (a+b <= 1)
    interior = np.stack([a, b, 1-a-b], 1)
    weights = np.stack(candidates, 1)                                       # (m, 3 edges, 3)
    comps = np.stack([p, r, d], 1)
    losses = np.stack([f(np.einsum("mk,mka->ma", weights[:, e], comps)) for e in range(3)], 1)
    inner = np.where(inside, f(np.einsum("mk,mka->ma", np.clip(interior, 0, 1), comps)), np.inf)
    best = weights[np.arange(m), losses.argmin(1)]
    best = np.where((inside & (inner <= losses.min(1)))[:, None], interior, best)
    best = np.clip(best, 0, 1); best /= best.sum(1, keepdims=True)
    gamma = best[:, 0]+best[:, 1]
    w = np.divide(best[:, 0], gamma, out=np.full(m, .5), where=gamma > 1e-9)
    fit = np.einsum("mk,mka->ma", best, comps)
    return w, gamma, fit, f(fit)


def pair_maps(i,j):
    pos = {(a,b):k for k,(a,b) in enumerate(zip(i,j))}
    edges = [(a,b) for a,b in zip(i,j) if a<b]
    a,b = np.array(edges).T
    return a,b,np.array([pos[x,y] for x,y in edges]),np.array([pos[y,x] for x,y in edges])


def fit_generic(q,p,r,base):
    equal=(p+r)/2
    opt=minimize_scalar(lambda g:kl(q,(1-g)*equal+g*base).mean(),bounds=(0,1),method="bounded")
    candidates=[0.,float(opt.x),1.]
    g=min(candidates,key=lambda g:kl(q,(1-g)*equal+g*base).mean())
    return g


def fit_power(q,p,r):
    grid=np.linspace(0,1,41)
    return float(min(grid,key=lambda a:kl(q,power_pool(p,r,a)).mean()))


def held_out_losses(q,p,base,i,j,seed):
    # A test fold holds out all edges incident to its learner nodes. Every edge
    # is scored in one/two folds; average its losses, not the folds' means.
    folds=np.array_split(np.random.default_rng(seed).permutation(len(p)),8)
    loss={name:np.zeros(len(q)) for name in ["Equal blend","Capped geometric pool","Power mean","Generic mixture"]}
    repeats=np.zeros(len(q)); parameters=[]
    for nodes in folds:
        test=np.isin(i,nodes)|np.isin(j,nodes); train=~test
        alpha=fit_power(q[train],p[i[train]],p[j[train]])
        gamma=fit_generic(q[train],p[i[train]],p[j[train]],base)
        parameters.append({"held_learners":nodes.tolist(),"alpha":alpha,"generic_weight":gamma})
        equal=(p[i[test]]+p[j[test]])/2
        pred={"Equal blend":equal,"Capped geometric pool":power_pool(p[i[test]],p[j[test]],0),
              "Power mean":power_pool(p[i[test]],p[j[test]],alpha),"Generic mixture":(1-gamma)*equal+gamma*base}
        for name in pred:
            loss[name][test]+=kl(q[test],pred[name])
        repeats[test]+=1
    return {name:values/repeats for name,values in loss.items()},parameters


def held_out(q,p,base,i,j,seed):
    loss,parameters=held_out_losses(q,p,base,i,j,seed)
    return {"losses":{name:estimate(values,i,j,len(p)) for name,values in loss.items()},
            "parameters":parameters,
            "definition":"Eight learner folds; train excludes all incident edges; average each edge's one/two held-out losses"}


def resample_counts(x,rng):
    rows,n,s=x.shape
    draws=rng.integers(n,size=(rows,n))
    return x[np.arange(rows)[:,None],draws].sum(1)


def mixture_counts(solo,i,j,w,rng,gamma=None,base_counts=None):
    """Counts from 50 whole trials per pair: each drawn from learner i's trials with probability gamma*w, from learner
    j's with gamma*(1-w), and otherwise from the generic trials (gamma = 1 when not given)."""
    m=len(i)
    source=np.where(rng.random((m,N)) < np.asarray(w)[:,None],i[:,None],j[:,None])
    draw=rng.integers(N,size=(m,N))
    counts=solo[source,draw]
    if gamma is not None:
        generic=rng.random((m,N)) >= np.asarray(gamma)[:,None]
        counts=np.where(generic[:,:,None],base_counts[rng.integers(len(base_counts),size=(m,N))],counts)
    return counts.sum(1)


def systematic_counts(p,n,rng):
    """Valid pick-five sets with exactly 5*p marginal inclusion probabilities.

    Random-order systematic sampling, independent across trials and conditions.
    This is an assumed joint generator, not identified by the marginals.
    """
    if np.any(p > 1/K+1e-10):
        raise ValueError("Unattainable pick-five marginals")
    m,s=p.shape
    order=np.argsort(rng.random((m,n,s)),axis=-1)
    cumulative=np.cumsum(np.take_along_axis(np.broadcast_to(K*p[:,None],(m,n,s)),order,axis=-1),axis=-1)
    previous=np.concatenate([np.zeros((m,n,1)),cumulative[...,:-1]],axis=-1)
    start=rng.random((m,n,1))
    chosen=np.floor(cumulative-start)-np.floor(previous-start)
    out=np.zeros((m,s),dtype=int)
    np.add.at(out,(np.broadcast_to(np.arange(m)[:,None,None],order.shape).ravel(),order.ravel()),chosen.astype(int).ravel())
    return out


def simulations(d,p,q,base,w,gamma,replicates,seed):
    i,j=d["i"],d["j"];a,b,ab,ba=pair_maps(i,j)
    rng=np.random.default_rng(seed)
    boot_beta=[]; references={name:[] for name in ["empirical_sets_equal","empirical_sets_projection","smoothed_marginals_equal","smoothed_marginals_projection"]}
    equal=(p[i]+p[j])/2; projected=gamma[:,None]*(w[:,None]*p[i]+(1-w[:,None])*p[j])+(1-gamma[:,None])*base
    start=time.time()
    for rep in range(replicates):
        progress("sampling references",rep-1,replicates,start) if rep else None
        sp=smooth(resample_counts(d["solo"],rng));sq=smooth(resample_counts(d["group"],rng))
        bw=blend_weight(sq,sp[i],sp[j],base);boot_beta.append(float((bw[ab]+bw[ba]-1).mean()))
        for family in ["empirical_sets","smoothed_marginals"]:
            # One solo draw per learner, reused across its incident pairs.
            if family=="empirical_sets":
                ps=sp
                eq=smooth(mixture_counts(d["solo"],i,j,np.full(len(i),.5),rng))
                pr=smooth(mixture_counts(d["solo"],i,j,w,rng,gamma=gamma,base_counts=d["baseline"]))
            else:
                ps=smooth(systematic_counts(p,N,rng))
                eq=smooth(systematic_counts(equal,N,rng))
                pr=smooth(systematic_counts(projected,N,rng))
            references[family+"_equal"].append(float(kl(eq,(ps[i]+ps[j])/2).mean()))
            references[family+"_projection"].append(float(fit_blend(pr,ps[i],ps[j],base)[3].mean()))
    def summarize(x):
        return {"mean":float(np.mean(x)),"range95":np.quantile(x,[.025,.975]).tolist(),
                "mcse":float(np.std(x,ddof=1)/np.sqrt(len(x))), "values":list(map(float,x)),
                "minimum":float(np.min(x)), "maximum":float(np.max(x))}
    summaries={k:summarize(v) for k,v in references.items()}
    for name,summary in summaries.items():
        observed=float((kl(q,equal) if name.endswith("_equal") else fit_blend(q,p[i],p[j],base)[3]).mean())
        summary.update(observed=observed,exceedances=int(np.sum(np.array(summary["values"]) >= observed)))
    return {"replicates":replicates,"seed":seed,"references":summaries, "order_bootstrap_values":boot_beta,
            "order_bootstrap_ci":np.quantile(boot_beta,[.025,.975]).tolist(),
            "interpretation":"Fixed-profile percentile trial bootstrap; sampling references are plugin model checks, not calibrated composite-null p-values"}


def weighted_geometric(q,p,r,cap=True):
    """One fitted exponent per pair; global grid plus local bounded refinement."""
    lp,lr=np.log(p),np.log(r)
    def pool(w):
        z=np.exp(np.asarray(w)[...,None]*lp+(1-np.asarray(w)[...,None])*lr)
        z/=z.sum(-1,keepdims=True)
        return capped(z) if cap else z
    grid=np.linspace(0,1,101)
    losses=np.stack([kl(q,pool(v)) for v in grid])
    indices=losses.argmin(0);weights=grid[indices].copy()
    for k,idx in enumerate(indices):
        def objective(w):
            z=np.exp(w*lp[k]+(1-w)*lr[k]);z/=z.sum()
            return float(kl(q[k],capped(z) if cap else z))
        fit=minimize_scalar(objective,bounds=(grid[max(idx-1,0)],grid[min(idx+1,100)]),method="bounded",options={"xatol":1e-10})
        weights[k]=min([weights[k],float(fit.x),0.,1.],key=objective)
    return weights,pool(weights)


def fast_project_weight(q,p,r):
    """Projected Newton, verified by convex KKT conditions; bisection fallback."""
    delta=p-r;w=np.full(len(q),.5)
    for _ in range(40):
        mix=r+w[:,None]*delta
        grad=-(q*delta/mix).sum(1);hess=(q*delta**2/mix**2).sum(1)
        step=np.divide(grad,hess,out=np.zeros_like(grad),where=hess>1e-25)
        w=np.clip(w-step,0,1)
    grad=-(q*delta/(r+w[:,None]*delta)).sum(1)
    error=np.where(w<=1e-12,np.maximum(-grad,0),np.where(w>=1-1e-12,np.maximum(grad,0),np.abs(grad)))
    bad=error>1e-9
    if bad.any():w[bad]=project(q[bad],p[bad],r[bad])[0]
    w[np.max(np.abs(delta),axis=1)<=1e-12]=.5
    return w


def order_permutations(d,p,base,repetitions,rng):
    a,b,ab,ba=pair_maps(d["i"],d["j"])
    def statistic(x,y):
        qa,qb=smooth(x.sum(1)),smooth(y.sum(1))
        return blend_weight(qa,p[a],p[b],base)+blend_weight(qb,p[b],p[a],base)-1
    beta=statistic(d["group"][ab],d["group"][ba])
    pooled=np.concatenate([d["group"][ab],d["group"][ba]],axis=1)
    means=[];squares=[];pooled_null=[]
    start=time.time()
    for k in range(repetitions):
        if k: progress("order shuffles",k-1,repetitions,start)
        shuffle=np.argsort(rng.random((len(a),2*N)),axis=1)
        shuffled=np.take_along_axis(pooled,shuffle[:,:,None],axis=1)
        bb=statistic(shuffled[:,:N],shuffled[:,N:])
        means.append(float(bb.mean()));squares.append(float((bb**2).mean()))
        if k<200:pooled_null.append(bb)
    mean=float(beta.mean());square=float((beta**2).mean())
    em=int(np.sum(np.abs(means)>=abs(mean)));es=int(np.sum(np.array(squares)>=square))
    return {"replicates":repetitions,"mean":mean,"mean_square":square,"null_means":means,"null_mean_squares":squares,
            "mean_exceedances":em,"square_exceedances":es,"mean_p":(em+1)/(repetitions+1),"square_p":(es+1)/(repetitions+1),
            "square_multiple_null":square/float(np.mean(squares)),
            "null_beta_quantiles":np.quantile(np.concatenate(pooled_null),[.025,.25,.5,.75,.975]).tolist() if pooled_null else None,"interpretation":"Whole responses shuffled within each unordered pair; fixed solo policies; exchangeability assumption; plus-one Monte Carlo p-values"}


CONSTRUCT_ABBREVIATIONS = {
    "intrinsic_goal_orientation": "IGO", "extrinsic_goal_orientation": "EGO", "task_value": "TV",
    "control_beliefs": "CLB", "self_efficacy": "SE", "test_anxiety": "TA", "rehearsal": "REH",
    "elaboration": "ELAB", "organization": "ORG", "critical_thinking": "CT", "self_regulation": "MSR",
    "time_study_environment": "TSE", "effort_regulation": "ER", "peer_learning": "PL", "help_seeking": "HS"}


def learner_attributes(risk):
    """Profile index and the 15 MSLQ construct scores of the generative model, each z-scored over learners."""
    from .composition import construct_scores
    from lcv.profiles.mslq.data import MSLQ
    z = lambda v: (v - v.mean()) / v.std()
    _, y = construct_scores(STUDY / "outputs/learners.jsonl")
    return {"Profile index": z(np.asarray(risk, float)),
            **{name: z(y[:, k]) for k, name in enumerate(MSLQ().constructs.names)}}


def affinity_block(d, p, base, w, gamma, risk, rng, replicates=200):
    """Affinity alpha = w_ij - w_ji per unordered pair: its mean magnitude against equal blends with the same noise,
    and one no-intercept regression per learner attribute (alpha and the attribute difference both flip sign when
    the learners swap). Intervals are learner-deletion jackknife intervals."""
    i, j, n = d["i"], d["j"], len(d["solo"])
    a, b, ab, ba = pair_maps(i, j)
    alpha = w[ab] - w[ba]
    # Reference: every group policy is the equal blend, diluted by its own fitted gamma, with the same sampling noise.
    means = []
    start = time.time()
    for rep in range(replicates):
        if rep: progress("affinity reference", rep - 1, replicates, start)
        sp = smooth(resample_counts(d["solo"], rng))
        sq = smooth(mixture_counts(d["solo"], i, j, np.full(len(i), .5), rng, gamma=gamma, base_counts=d["baseline"]))
        sw = fit_blend(sq, sp[i], sp[j], base)[0]
        means.append(float(np.abs(sw[ab] - sw[ba]).mean()))
    regressions = {}
    for name, x in learner_attributes(risk).items():
        f = jackknife_ols((x[a] - x[b])[:, None], alpha, a, b, n, [name])
        row = f.table.iloc[0]; half = float(t_dist.ppf(.975, n-1) * row["se"])
        regressions[name] = {"estimate": float(row["coef"]), "ci": [float(row["coef"]) - half, float(row["coef"]) + half],
                             "abbreviation": CONSTRUCT_ABBREVIATIONS.get(name, "PI")}
    return {"strength_if_equal_blends": {"mean": float(np.mean(means)), "range95": np.quantile(means, [.025, .975]).tolist(),
                                         "replicates": replicates},
            "regressions": regressions,
            "regression_definition": "alpha_ij on (x_i - x_j), no intercept, one attribute at a time; attributes z-scored over learners; construct scores from the generative MSLQ model (not only the shown statements)"}


def affinity_by_dissimilarity(alpha,p,i,j,ab):
    """Mean |alpha| in the halves of unordered pairs whose two individual policies differ most and least (total
    variation, split at the median). When the two policies nearly coincide, w is poorly determined and can sit at
    0 or 1, which would inflate |alpha|; affinity that holds among dissimilar pairs is not that artifact."""
    tv=.5*np.abs(p[i]-p[j]).sum(1)[ab]; far=tv>=np.median(tv)
    return {"dissimilar":float(np.abs(alpha[far]).mean()),"similar":float(np.abs(alpha[~far]).mean()),
            "tv_quartiles":np.quantile(tv,[.25,.5,.75]).tolist()}


def rule_implied_affinity(alpha,predictions,p,i,j,ab,ba):
    """Compare each pair's affinity with the affinity a bargaining rule implies: the rule's projection weight on the
    first-listed learner in each order, alpha_rule = w_rule(i,j) - w_rule(j,i). Rules ignore order, so this is the
    lean they give from the learners' stakes alone."""
    out={}
    for name in ("Nash","Kalai-Smorodinsky","Egalitarian"):
        w=project(predictions[name],p[i],p[j])[0]; implied=w[ab]-w[ba]
        out[name]={"mean_abs_rule":float(np.abs(implied).mean()),"mean_abs_difference":float(np.abs(alpha-implied).mean()),
                   "correlation":float(np.corrcoef(alpha,implied)[0,1]),"same_sign":float(np.mean(np.sign(alpha)==np.sign(implied)))}
    return out


DILUTABLE=["Utilitarian","Nash","Kalai-Smorodinsky","Egalitarian","Capped geometric pool","Profile-index targeting"]


def analyze(d,risk,atypicality,replicates,seed,full=True,fold_seed=None):
    i,j=d["i"],d["j"]; n=len(d["solo"])
    p=smooth(d["solo"].sum(1));q=smooth(d["group"].sum(1));base=smooth(d["baseline"].sum(0))
    predictions,w=rule_predictions(p,q,base,i,j,risk)
    projection=predictions["Fitted blend"]
    a,b,ab,ba=pair_maps(i,j)
    beta=w[ab]+w[ba]-1
    gs=kl(p,base);gi=gs[i]-kl(p[i],q);gj=gs[j]-kl(p[j],q)
    center=base; reference=kl(q,q.mean(0))
    _,gamma,_,_=fit_blend(q,p[i],p[j],base)
    alpha=w[ab]-w[ba]
    out={"n_learners":n,"n_ordered":len(i),"n_unordered":len(a),
         "losses":{name:estimate(kl(q,pred),i,j,n) for name,pred in predictions.items()},
         "r2":{**{name:r2_estimate(kl(q,pred),reference,i,j,n) for name,pred in predictions.items()},
               "One learner at random":r2_estimate((kl(q,p[i])+kl(q,p[j]))/2,reference,i,j,n)},
         "strength":{"gamma":estimate(gamma,i,j,n),"gamma_quantiles":np.quantile(gamma,[.1,.25,.5,.75,.9]).tolist(),
                     "at_one":float(np.mean(gamma>1-1e-9)),"values":gamma.tolist(),
                     "definition":"Per-pair KL fit of (1-gamma)*generic + gamma*[w p_i + (1-w) p_j], w and gamma in [0,1]; gamma is the tailoring strength; in-sample"},
         "affinity":{"strength":estimate(np.abs(alpha),a,b,n),"signed":alpha.tolist(),
                     "definition":"alpha = w_ij - w_ji over unordered pairs (i<j); strength is the mean of |alpha|",
                     "rule_implied":rule_implied_affinity(alpha,predictions,p,i,j,ab,ba),
                     "by_dissimilarity":affinity_by_dissimilarity(alpha,p,i,j,ab)},
         "betas":beta.tolist(),
         "r2_reference_loss":float(reference.mean()),
         "projection_losses":{name:estimate(kl(projection,predictions[name]),i,j,n) for name in ["Utilitarian","Nash","Kalai-Smorodinsky","Egalitarian"]},
         "order":estimate(beta,a,b,n),"weight_first":float(w.mean()),"first_more":int((beta>1e-10).sum()),
         "both_nonnegative":int(((gi>=0)&(gj>=0)).sum()),
         "negative_second_only":int(((gj<0)&(gi>=0)).sum()),"negative_first_only":int(((gi<0)&(gj>=0)).sum()),
         "both_negative":int(((gi<0)&(gj<0)).sum()),
         "extreme_weight_share":float(np.mean((w<.1)|(w>.9))),
         "geometric_infeasible":int((predictions["Geometric pool"].max(-1)>1/K+1e-10).sum()),
         "extra_mass":float(np.maximum(q-np.maximum(p[i],p[j]),0).sum(-1).mean())}
    h=entropy(p)
    differences,names=pair_differences({"Entropy":h,"Profile index":risk,"Atypicality":atypicality},a,b)
    y=(w[ab]+1-w[ba])/2-.5
    fit=jackknife_ols(differences,y,a,b,n,names)
    out["regression"]={"r2":fit.r2,"rows":{name.removeprefix("Δ "):row.to_dict() for name,row in fit.table.iterrows()}}
    primary=jackknife_ols(differences[:,:1],y,a,b,n,names[:1])
    out["entropy_regression"]={"r2":primary.r2,"rows":{name.removeprefix("Δ "):row.to_dict() for name,row in primary.table.iterrows()}}
    # Each rule's blend pulled toward the generic policy, with its strength fitted per pair (one parameter per pair).
    generic=np.broadcast_to(base,q.shape)
    for name in DILUTABLE:
        g=_edge(q,predictions[name],generic)
        diluted=kl(q,g[:,None]*predictions[name]+(1-g[:,None])*generic)
        out["r2"][f"Diluted {name}"]=r2_estimate(diluted,reference,i,j,n)
        out.setdefault("r2_gain",{})[name]=r2_gain_estimate(kl(q,predictions[name]),diluted,reference,i,j,n)
    out["endpoint"],_=endpoint_comparison(p,q,i,j,d=center)
    counts=d["solo"].sum(1)
    overlap=(counts*(counts-1)).sum(-1)/(N*(N-1))
    out["consistency"]={"definition":"Mean intersection size of two distinct accepted solo responses", "mean_overlap":float(overlap.mean()), "entropy_correlation":float(np.corrcoef(h,overlap)[0,1])}
    out["pseudocount"]={}  # main quantities when individual and shared policies use another pseudocount
    for alpha in [.1,.25,.5,1.,2.]:
        pp=smooth(counts,alpha);qq=smooth(d["group"].sum(1),alpha)
        ww,gg,_,_=fit_blend(qq,pp[i],pp[j],base)
        fit=gg[:,None]*(ww[:,None]*pp[i]+(1-ww[:,None])*pp[j])+(1-gg[:,None])*base
        out["pseudocount"][str(alpha)]={"r2":float(1-kl(qq,fit).sum()/kl(qq,qq.mean(0)).sum()),"gamma":float(gg.mean()),
                                        "beta":float((ww[ab]+ww[ba]-1).mean()),"alpha_abs":float(np.abs(ww[ab]-ww[ba]).mean())}
    out["endpoint_alpha"]={}
    for alpha in [.1,.25,.5,1.,2.]:
        pp=smooth(counts,alpha);qq=smooth(d["group"].sum(1),alpha)
        ep,_=endpoint_comparison(pp,qq,i,j,d=base)
        out["endpoint_alpha"][str(alpha)]=ep
    # Exact unrelated-pair placebo: average over every eligible group condition,
    # with equal weight per query pair; excludes all shared learner identities.
    rates=[];matched_rates=[]
    for idx,(a0,b0) in enumerate(zip(i,j)):
        mask=(i!=a0)&(j!=a0)&(i!=b0)&(j!=b0)
        matched_rates.append(float(np.mean((kl(p[a0],q[idx])<kl(p[a0],q[mask])-1e-12)&(kl(p[b0],q[idx])<kl(p[b0],q[mask])-1e-12))))
        rates.append(float(np.mean((kl(p[a0],q[mask]) < kl(p[a0],center)-1e-12)&(kl(p[b0],q[mask]) < kl(p[b0],center)-1e-12))))
    out["endpoint_placebo"]={"rate":float(np.mean(matched_rates)),"unrelated_endpoint_pass_rate":float(np.mean(rates)),"definition":"Rate: own group policy is strictly closer to both query solos than an unrelated group policy. Separate unrelated_endpoint_pass_rate: unrelated group improves on the generic policy for both. Exact averages over all disjoint group conditions, equal query weight."}
    out["within_family"]={}
    for cap in [True,False]:
        weight,pool=weighted_geometric(q,p[i],p[j],cap)
        ow=blend_weight(pool,p[i],p[j],base);res=y-((ow[ab]+1-ow[ba])/2-.5)
        rf=jackknife_ols(differences[:,:1],res,a,b,n,names[:1])
        family_y=(weight[ab]+1-weight[ba])/2-.5
        wf=jackknife_ols(differences[:,:1],family_y,a,b,n,names[:1])
        out["within_family"]["capped" if cap else "uncapped"]={"loss":float(kl(q,pool).mean()), "mean_weight":float(weight.mean()), "entropy_weight":wf.table.iloc[0].to_dict(), "weight_r2":wf.r2, "arithmetic_projection_residual":rf.table.iloc[0].to_dict(), "projection_residual_r2":rf.r2, "weights":weight.tolist(), "definition":"Entropy association with order-averaged fitted family exponent; separate arithmetic_projection_residual subtracts reprojected family weights from observed arithmetic weights"}
    lower=h[a]<h[b]
    mean_g_a=(gi[ab]+gj[ba])/2;mean_g_b=(gj[ab]+gi[ba])/2
    out["weight_gain"]={"lower_entropy_weight_above_half":float(np.mean(np.where(lower,y,-y)>0)),
        "lower_entropy_larger_gain":float(np.mean(np.where(lower,mean_g_a-mean_g_b,mean_g_b-mean_g_a)>0)),
        "retained_fraction_lower":float(np.where(lower,mean_g_a/gs[a],mean_g_b/gs[b]).mean()),
        "retained_fraction_higher":float(np.where(lower,mean_g_b/gs[b],mean_g_a/gs[a]).mean())}
    neutral={}
    for label,pool in [("Geometric",predictions["Geometric pool"]),("Capped geometric",predictions["Capped geometric pool"]),("Equal blend",predictions["Utilitarian"])]:
        nw=blend_weight(pool,p[i],p[j],base);ny=(nw[ab]+1-nw[ba])/2-.5
        neutral[label]=float(np.dot(differences[:,0],ny)/np.dot(differences[:,0],differences[:,0]))
    out["entropy_slopes"]={"Observed":float(np.dot(differences[:,0],y)/np.dot(differences[:,0],differences[:,0])),**neutral}
    out["sensitivity"]={}
    for label,b0 in [("500 trials, alpha=0.5",base),("50 trials, alpha=0.5",smooth(d["baseline"][:50].sum(0))),
                     ("500 trials, alpha=5",smooth(d["baseline"].sum(0),5.))]:
        g=kl(p,b0);gain0=g[i]-kl(p[i],q);gain1=g[j]-kl(p[j],q)
        eq0=g[i]-kl(p[i],predictions["Utilitarian"]);eq1=g[j]-kl(p[j],predictions["Utilitarian"])
        gen=smooth(d["baseline"][:50].sum(0))
        out["sensitivity"][label]={"both_nonnegative":int(((gain0>=0)&(gain1>=0)).sum()),
            "both_positive":int(((gain0>1e-12)&(gain1>1e-12)).sum()),
            "generic_loss":float(kl(q,b0).mean()),
            "equal_blend_one_negative":int((np.minimum(eq0,eq1)<0).sum()),
            "generic_50_both_nonnegative":int(((g[i]-kl(p[i],gen)>=-1e-12)&(g[j]-kl(p[j],gen)>=-1e-12)).sum())}
    blocks=[]
    for block in d["baseline"].reshape(10,50,-1):
        b0=smooth(block.sum(0));g=kl(p,b0)
        increments=np.stack([g[i]-kl(p[i],q),g[j]-kl(p[j],q)],axis=-1)
        positive=np.all(increments>1e-12,axis=1)
        blocks.append({"both_positive":int(positive.sum()),"ties_without_loss":int((np.all(increments>=-1e-12,axis=1)&~positive).sum())})
    out["historical_generic_50_trial_blocks"]=blocks
    if full:
        out["affinity"].update(cached("affinity reference and regressions",affinity_block,d,p,base,w,gamma,risk,np.random.default_rng(seed+101),
                                      depends=SLOW_DEPENDS+(learner_attributes,jackknife_ols)))
        out["held_out"]=cached("held-out fits",held_out,q,p,base,i,j,seed if fold_seed is None else fold_seed,
                               depends=SLOW_DEPENDS+(held_out_losses,fit_generic,fit_power,power_pool,capped))
        components=np.stack([p[i],p[j],np.broadcast_to(base,q.shape)],axis=1)
        mixw=np.full((len(i),3),1/3)
        for _ in range(2500):
            fitq=np.einsum("mk,mka->ma",mixw,components)
            mixw*=np.einsum("ma,mka->mk",q/fitq,components)
        out["free_three_component"]={"mean_generic_weight":float(mixw[:,2].mean()),
            "loss":float(kl(q,np.einsum("mk,mka->ma",mixw,components)).mean()),
            "interpretation":"In-sample two-weight fit per pair; improvement is expected from nesting"}
        out["simulation"]=cached("sampling references",simulations,d,p,q,base,w,gamma,replicates,seed,depends=SLOW_DEPENDS)
    arrays={"p":p,"q":q,"base":base,"predictions":predictions,"w":w,"beta":beta,"i":i,"j":j}
    return out,arrays


# Functions the slow blocks call; a change to any of them invalidates the cache for those blocks.
SLOW_DEPENDS=(smooth,kl,project,fit_blend,blend_weight,_edge,resample_counts,mixture_counts,systematic_counts,pair_maps,estimate)


def upgrade(result):
    """Accept results saved under earlier key names, so renaming a quantity never forces a full rerun."""
    for r in result.get("models", {}).values():
        if "strength" not in r and "dilution" in r:
            dil = r["dilution"]
            if "gamma" in dil:  # saved as tailoring strength under the old name
                r["strength"] = {"gamma": dil["gamma"], "values": dil["values"]}
            elif "delta" in dil:  # saved as dilution delta = 1 - gamma
                e = dil["delta"]
                r["strength"] = {"gamma": {**e, "estimate": 1 - e["estimate"], "ci": [1 - e["ci"][1], 1 - e["ci"][0]]},
                                 "values": [1 - v for v in dil["values"]]}
    return result


def ptext(p):
    return "$<0.001$" if p<.001 else f"{p:.3f}"


def emit_tables(result,benchmarks,paper):
    dest=paper/"assets/generated";dest.mkdir(parents=True,exist_ok=True)
    models=result["models"]
    macros=[]
    def ci_text(e,digits=2):
        lo,hi=e["ci"];f=lambda v:f"{v:.{digits}f}"
        return f"${f(e['estimate'])}$ (95\\% CI: ${f(lo)}$ to ${f(hi)}$)"
    def ceiling(r):
        noise=max(v["mean"] for k,v in r["simulation"]["references"].items() if k.endswith("_projection"))
        return 1-noise/r["r2_reference_loss"]
    for code,model in zip(CODES,MODELS):
        r=models[model]
        values={"Projection":f'{r["losses"]["Fitted blend"]["estimate"]:.3f}',  # legacy names the text may still use
                "ProjectionRsq":f'{r["r2"]["Fitted blend"]["estimate"]:.2f}',
                "Generic":f'{r["losses"]["Generic policy"]["estimate"]:.3f}',
                "Nash":f'{r["losses"]["Nash"]["estimate"]:.3f}',
                "FitRsq":f'{r["r2"]["Fitted blend"]["estimate"]:.2f}',
                "EqualRsq":f'{r["r2"]["Utilitarian"]["estimate"]:.2f}',
                "CeilingRsq":f'{ceiling(r):.2f}',
                "NashRsq":f'{r["r2"]["Nash"]["estimate"]:.2f}',
                "UtilitarianRsq":f'{r["r2"]["Utilitarian"]["estimate"]:.2f}',
                "GenericRsq":f'{r["r2"]["Generic policy"]["estimate"]:.2f}',
                "AverageRsq":f'{r["r2"]["Average learner"]["estimate"]:.2f}',
                "Strength":f'{r["strength"]["gamma"]["estimate"]:.2f}',
                "Beta":f'{r["order"]["estimate"]:.3f}',
                "Alpha":f'{r["affinity"]["strength"]["estimate"]:.2f}',
                "StrengthCI":ci_text(r["strength"]["gamma"]),
                "BetaCI":ci_text(r["order"],3),
                "AlphaCI":ci_text(r["affinity"]["strength"]),
                "BothGain":f'{100*r["endpoint"]["both_improve"]/r["endpoint"]["eligible"]:.0f}\\%'}
        for k,v in values.items():macros.append("\\newcommand{\\"+code+k+"}{"+v+"}")
    (dest/"numbers.tex").write_text("% Generated by paper_analysis.py; do not edit.\n"+"\n".join(macros)+"\n")
    from .results_keys import write as write_results
    write_results(result,dest,STUDY/"results/label-swap.json",STUDY/"results/response-alternation-mmd.json",BENCHMARKS)
    # Headline results in one place (Section 4); every value comes from the saved results.
    def cell(f):return [f(models[m],benchmarks["models"][m]) for m in MODELS]
    def plain(f):return lambda r,b:f"{f(r,b):.2f}"
    def percent(f):return lambda r,b:f"{100*f(r,b):.0f}\\%"
    def interval(f,sign=1,digits=3):  # estimate over its 95% learner-jackknife interval
        def text(r,b):
            e=f(r,b);lo,hi=sorted(sign*v for v in e["ci"])
            number=lambda v:f"${v:.{digits}f}$"
            return r"\begin{tabular}[t]{@{}c@{}}"+number(sign*e["estimate"])+r"\\[-1pt]{\scriptsize "+number(lo)+" to "+number(hi)+r"}\end{tabular}"
        return text
    def slope(r,b):
        e=r["entropy_regression"]["rows"]["Entropy"];c=t_dist.ppf(.975,r["n_learners"]-1)
        return {"estimate":e["coef"],"ci":[e["coef"]-c*e["se"],e["coef"]+c*e["se"]]}
    def inline(f,digits=3):  # estimate with its 95% learner-jackknife interval beside it (Table 1 spans both columns)
        def text(r,b):
            e=f(r,b);lo,hi=e["ci"];v=lambda x:f"${x:.{digits}f}$"
            return f"{v(e['estimate'])} ({v(lo)} to {v(hi)})"
        return text
    summary=[(r"$R^2$ of projection",cell(inline(lambda r,b:r["r2"]["Fitted blend"],digits=2))),
             (r"\quad noise ceiling",cell(lambda r,b:f"${ceiling(r):.2f}$")),
             (r"Tailoring strength $\bar\gamma$",cell(inline(lambda r,b:r["strength"]["gamma"],digits=2))),
             (r"Order effect $\bar\beta$",cell(inline(lambda r,b:r["order"]))),
             (r"Learner affinity $\overline{|\alpha|}$",cell(inline(lambda r,b:r["affinity"]["strength"],digits=2))),
             (r"\quad if Utilitarian",cell(lambda r,b:f'${r["affinity"]["strength_if_equal_blends"]["mean"]:.2f}$'))]
    lines=["% Generated by paper_analysis.py; do not edit.",r"\begin{tabular}{l@{\hspace{6pt}}c@{\hspace{14pt}}c@{\hspace{14pt}}c}",r"\toprule",r" & Gemini & Luna & Haiku \\",r"\midrule"]
    for row in summary:
        lines.append(r"\midrule" if row is None else row[0]+" & "+" & ".join(row[1])+r" \\")
    lines+=[r"\bottomrule",r"\end{tabular}"]
    (dest/"summary.tex").write_text("\n".join(lines)+"\n")
    # From an even split to the closest blend (Section 4.5).
    if "Diluted Utilitarian" in models[MODELS[0]]["r2"]:
        ladder=[("Equal blend","Utilitarian"),("\\quad pulled toward the generic policy","Diluted Utilitarian"),
                ("Closest blend","Fitted blend")]
        content=["% Generated by paper_analysis.py; do not edit.",r"\begin{tabular}{l@{\hspace{6pt}}c@{\hspace{14pt}}c@{\hspace{14pt}}c}",
                 r"\toprule",r" & Gemini & Luna & Haiku \\",r"\midrule"]
        content+=[label+" & "+" & ".join(cell(interval(lambda r,b,k=key:r["r2"][k],digits=2)))+r" \\" for label,key in ladder]
        content+=[r"\bottomrule",r"\end{tabular}"]
        pass  # the ladder table was dropped from the paper; its rows are in diluted-rules.tex
    # Tables for analyses the paper no longer reports; not written (see git history for them).
    retired={"alternatives.tex","consistency.tex","trial-bootstrap.tex","sampling-maxima.tex","rule-losses.tex",
             "projection-losses.tex","regression.tex","endpoint-sensitivity.tex"}
    def table(filename,header,rows):
        if filename in retired:
            return
        content=["% Generated by paper_analysis.py; do not edit.",r"\begin{tabular}{lccc}",r"\toprule",header+r" \\",r"\midrule"]
        content += [name+" & "+" & ".join(vals)+r" \\" for name,vals in rows]
        content += [r"\bottomrule",r"\end{tabular}"]
        (dest/filename).write_text("\n".join(content)+"\n")
    header=" & Gemini & Luna & Haiku"
    rows=[]
    for name in RULES:
        vals=[]
        for model in MODELS:
            e=models[model]["losses"][name];margin=(e["ci"][1]-e["ci"][0])/2
            vals.append(f'${e["estimate"]:.3f} \\pm {margin:.3f}$')
        rows.append((name,vals))
    table("rule-losses.tex",header,rows)
    def r2_cell(e):
        return f'${e["estimate"]:.2f} \\pm {(e["ci"][1]-e["ci"][0])/2:.2f}$'
    shown={"Kalai-Smorodinsky":"Kalai--Smorodinsky","Capped geometric pool":"Geometric pool (capped)","Fitted blend":"Projection"}
    table("rule-r2.tex",header,[(shown.get(name,name),[r2_cell(models[m]["r2"][name]) for m in MODELS])
                                for name in ["Utilitarian","Nash","Kalai-Smorodinsky","Egalitarian","Capped geometric pool",
                                             "First-listed learner","Second-listed learner","Profile-index targeting","Fitted blend"]])
    if "r2_gain" in models[MODELS[0]]:
        def gain_cell(e):
            return f'${e["estimate"]:+.2f}$ (${e["ci"][0]:+.2f}$ to ${e["ci"][1]:+.2f}$)'
        table("diluted-rules.tex",header,[(shown.get(name,name),[gain_cell(models[m]["r2_gain"][name]) for m in MODELS]) for name in DILUTABLE])
    else:
        (dest/"diluted-rules.tex").write_text("% Generated by paper_analysis.py; do not edit.\n\\textit{Filled in by the next run of paper\\_analysis.py.}\n")
    table("projection-losses.tex",header,[(name,[f'${models[m]["projection_losses"][name]["estimate"]:.3f} \\pm {(models[m]["projection_losses"][name]["ci"][1]-models[m]["projection_losses"][name]["ci"][0])/2:.3f}$' for m in MODELS]) for name in ["Utilitarian","Nash","Kalai-Smorodinsky","Egalitarian"]])
    table("regression.tex",header,[(name,[f'${models[m]["regression"]["rows"][name]["coef"]:.3f}$ ({models[m]["regression"]["rows"][name]["se"]:.3f})' for m in MODELS]) for name in ["Entropy","Profile index","Atypicality"]]+[(r"$R^2$",[f'{models[m]["regression"]["r2"]:.2f}' for m in MODELS])])
    table("alternatives.tex",header,[({"Equal blend":"Utilitarian"}.get(name,name),[f'{1-models[m]["held_out"]["losses"][name]["estimate"]/models[m]["r2_reference_loss"]:.2f}' for m in MODELS]) for name in ["Equal blend","Capped geometric pool","Power mean","Generic mixture"]])
    rows=[]
    for family in ["empirical_sets","smoothed_marginals"]:
        for kind in ["equal","projection"]:
            # R^2 the shared policies would reach if each were exactly its Utilitarian solution or projection.
            rows.append((("Empirical trial sets" if family=="empirical_sets" else "Smoothed marginals")+", "+{"equal":"Utilitarian","projection":"projection"}[kind],
                         [f'${1-models[m]["simulation"]["references"][family+"_"+kind]["mean"]/models[m]["r2_reference_loss"]:.2f}$' for m in MODELS]))
    table("sampling.tex",header,rows)
    table("trial-bootstrap.tex",header,[(r"Order effect, 95\% trial-bootstrap CI",[f'$[{models[m]["simulation"]["order_bootstrap_ci"][0]:.3f}, {models[m]["simulation"]["order_bootstrap_ci"][1]:.3f}]$' for m in MODELS])])
    if "pseudocount" in models[MODELS[0]]:  # Appendix D.1: main quantities by pseudocount
        alphas=list(models[MODELS[0]]["pseudocount"])
        content=["% Generated by paper_analysis.py; do not edit.",r"\begin{tabular}{l"+"c"*len(alphas)+"}",r"\toprule",
                 " & "+" & ".join(f"${a}$" for a in alphas)+r" \\",r"\midrule"]
        for m in MODELS:
            pc=models[m]["pseudocount"]
            content.append(r"\multicolumn{"+str(len(alphas)+1)+"}{l}{"+MODEL_LABELS.get(m,m)+r"} \\")
            for label,key,dg in [(r"\quad $R^2$ of projection","r2",2),(r"\quad $\bar\gamma$","gamma",2),(r"\quad $\bar\beta$","beta",3),(r"\quad $\overline{|\alpha|}$","alpha_abs",2)]:
                content.append(label+" & "+" & ".join(f"${pc[a][key]:.{dg}f}$" for a in alphas)+r" \\")
        content+=[r"\bottomrule",r"\end{tabular}"]
        (dest/"pseudocount.tex").write_text("\n".join(content)+"\n")
    table("endpoint-sensitivity.tex",header,[(f"Pseudocount {alpha}",[f'{100*models[m]["endpoint_alpha"][alpha]["both_improve"]/models[m]["endpoint_alpha"][alpha]["eligible"]:.1f}\\%' for m in MODELS]) for alpha in models[MODELS[0]]["endpoint_alpha"]]+[("Unrelated group gains for both over the generic policy",[f'{100*models[m]["endpoint_placebo"]["unrelated_endpoint_pass_rate"]:.1f}\\%' for m in MODELS]),("Own group beats unrelated group for both",[f'{100*models[m]["endpoint_placebo"]["rate"]:.1f}\\%' for m in MODELS])])
    table("consistency.tex",header,[("Mean response overlap",[f'{models[m]["consistency"]["mean_overlap"]:.3f}' for m in MODELS]),("Entropy--overlap correlation",[f'{models[m]["consistency"]["entropy_correlation"]:.3f}' for m in MODELS]),("Entropy-only slope (SE)",[f'{models[m]["entropy_regression"]["rows"]["Entropy"]["coef"]:.3f} ({models[m]["entropy_regression"]["rows"]["Entropy"]["se"]:.3f})' for m in MODELS]),("Fitted capped-geometric weight slope (SE)",[f'{models[m]["within_family"]["capped"]["entropy_weight"]["coef"]:.3f} ({models[m]["within_family"]["capped"]["entropy_weight"]["se"]:.3f})' for m in MODELS])])
    rows=[]
    for family in ["empirical_sets","smoothed_marginals"]:
        for kind in ["equal","projection"]:
            rows.append((family.replace("_",r"\_")+", "+kind,[f'{models[m]["simulation"]["references"][family+"_"+kind]["maximum"]:.5f}' for m in MODELS]))
    table("sampling-maxima.tex",header,rows)
    # The effort comparison on the 24-learner subset.
    high=result["high_effort"]
    keys=[(m,e) for m in [MODELS[0],MODELS[2]] for e in ["low","high"]]
    content=[r"\begin{tabular}{lrrrr}",r"\toprule",r" & Gemini low & Gemini high & Haiku low & Haiku high \\",r"\midrule"]
    for label,fn in [(r"$R^2$ of Utilitarian",lambda r:f'{r["r2"]["Utilitarian"]["estimate"]:.2f}'),
                     (r"$R^2$ of Nash",lambda r:f'{r["r2"]["Nash"]["estimate"]:.2f}'),
                     (r"$R^2$ of projection",lambda r:f'{r["r2"]["Fitted blend"]["estimate"]:.2f}'),
                     (r"Order effect $\bar\beta$",lambda r:f'{r["order"]["estimate"]:.3f}')]:
        content.append(label+" & "+" & ".join(fn(high[m][e]) for m,e in keys)+r" \\")
    content += [r"\bottomrule",r"\end{tabular}"]
    (dest/"reasoning-subset.tex").write_text("% Generated by paper_analysis.py; do not edit.\n"+"\n".join(content)+"\n")


def write_notes(result):
    for filename,models in [("paper-numbers.md",MODELS[:1]),("paper-numbers-cross-model.md",MODELS[1:])]:
        lines=["# Generated paper numbers","", "Generated by `python -m src.paper_analysis`. See `results/paper-results.json` for full precision, sampling assumptions, and validation. No model API calls are made.",""]
        for m in models:
            r=result["models"][m];lines += [f"## {m}","",f'Both closer to own policy than to the other endpoint: {r["endpoint"]["both_improve"]}/{r["endpoint"]["eligible"]}. Descriptive output comparison, not evidence of learner benefit.',"", "| Prediction | Mean KL loss | Jackknife 95% CI |","| --- | ---: | --- |"]
            for name,e in r["losses"].items():lines.append(f'| {name} | {e["estimate"]:.6f} | [{e["ci"][0]:.6f}, {e["ci"][1]:.6f}] |')
            lines += ["",f'Order effect: {r["order"]["estimate"]:.6f}; conditional permutation p={r["permutation"]["mean_p"]:.6g}, Holm p={r["permutation"]["mean_p_holm"]:.6g}; learner-jackknife sensitivity p={r["order"]["p"]:.6g}.',"", "No calibrated composite-null goodness-of-fit p-values are claimed; the generated supplement gives two sampling references and a fixed-profile trial bootstrap.",""]
        (STUDY/"results"/filename).write_text("\n".join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-trials",action="store_true")
    parser.add_argument("--extract-trials",action="store_true")
    parser.add_argument("--render-only",action="store_true",help="Rebuild figures/tables from saved results without repeating simulations")
    parser.add_argument("--replicates",type=int,default=500)
    parser.add_argument("--permutations",type=int,default=2000)
    parser.add_argument("--permutation-seed",type=int,default=11)
    parser.add_argument("--seed",type=int,default=20261117)
    parser.add_argument("--paper-dir",type=Path,default=PAPER)
    args=parser.parse_args()
    if args.replicates<2:parser.error("At least two replicates are required")
    if args.permutations<1:parser.error("At least one permutation is required")
    if args.extract_trials:
        extract_trials()
        return
    if args.export_trials:export_trials()
    trials=Trials();risk=visible_risk_scores(STUDY/"outputs");atyp=latent_atypicality(STUDY/"outputs/learners.jsonl")
    if args.render_only:
        out=upgrade(json.loads(RESULT.read_text()))
        if out.get("schema_version")!=2: raise ValueError("Regenerate endpoint results before rendering")
        benchmarks=json.loads(BENCHMARKS.read_text())
        from .paper_figures import emit as emit_figures
        arrays={m:analyze(load_run(m,trials),risk,atyp,0,args.seed,full=False)[1] for m in MODELS}
        emit_tables(out,benchmarks,args.paper_dir);emit_figures(out,benchmarks,arrays,args.paper_dir);write_notes(out)
        return
    out={"schema_version":2,"analysis_version":"shared-reference-v1","reference":"Shared disagreement policy: the generic policy (no learner information); gains are KL(p_k||generic) - KL(p_k||policy)","seed":args.seed,"replicates":args.replicates,
         "trial_release_sha256":hashlib.sha256(RELEASE.read_bytes()).hexdigest(),
         "estimator":"Add 0.5 per strategy; solos/groups 50 trials; generic 500; all policy counts validated against accepted trial records",
         "inference":"Trial bootstrap conditional on the fixed profiles; vertex jackknife is a sensitivity analysis, not design-based population inference",
         "historical_fields":"Top-level generic-relative gain counts, weight_gain, sensitivity and raw Geometric pool are historical appendix diagnostics; endpoint is the revised primary comparison",
         "goodness_of_fit":"Descriptive losses and plugin sampling references only; no calibrated composite-null rejection claim",
         "models":{},"high_effort":{},
         "example_support":np.load(STUDY/"runs"/MODELS[0]/"reasoning-low/solo-policies/targeted.npz")["support"].tolist()}
    arrays={}
    permutation_rng=np.random.default_rng(args.permutation_seed)
    for mi,m in enumerate(MODELS):
        print(f"Analyzing {m} ({mi+1} of {len(MODELS)})",flush=True); t_model=time.time()
        d=load_run(m,trials)
        out["models"][m],arrays[m]=analyze(d,risk,atyp,args.replicates,args.seed+mi,fold_seed=args.seed)
        out["models"][m]["permutation"]=cached("order shuffles",order_permutations,d,arrays[m]["p"],arrays[m]["base"],args.permutations,permutation_rng,depends=SLOW_DEPENDS)
        print(f"Finished {m} in {time.time()-t_model:.0f} s",flush=True)
    raw=np.array([out["models"][m]["permutation"]["mean_p"] for m in MODELS]);order=np.argsort(raw)
    adjusted=np.maximum.accumulate(raw[order]*np.arange(len(raw),0,-1)).clip(0,1)
    for idx,value in zip(order,adjusted):out["models"][MODELS[idx]]["permutation"]["mean_p_holm"]=float(value)
    out["permutation_seed"]=args.permutation_seed
    out["permutation_note"]="Retrospective revision; primary mean beta two-sided, Holm across models; secondary mean beta squared one-sided; exchangeable whole trials conditional on observed pairs"
    learners=sorted(np.random.default_rng(2026).choice(64,24,replace=False).tolist())
    for m in [MODELS[0],MODELS[2]]:
        out["high_effort"][m]={}
        for effort in ["low","high"]:
            print(f"Recomputing {m}, {effort}, existing reasoning subset",flush=True)
            out["high_effort"][m][effort],_=analyze(load_run(m,trials,effort,learners),risk[learners],atyp[learners],0,args.seed,full=False)
    out["source_sha256"]={str(f.relative_to(STUDY)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [STUDY/"src"/name for name in ("paper_analysis.py","endpoint.py","composition.py")]}
    RESULT.parent.mkdir(exist_ok=True,parents=True);RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    from .benchmarks import save as save_benchmarks
    from .paper_figures import emit as emit_figures
    benchmarks=save_benchmarks(trials)
    emit_tables(out,benchmarks,args.paper_dir);emit_figures(out,benchmarks,arrays,args.paper_dir);write_notes(out)
    print(f"Wrote {RESULT}",flush=True)


if __name__=="__main__":main()
