"""Run all experiments reported in the manuscript."""
import sys, os, itertools, pickle
import numpy as np, pandas as pd
from dataclasses import replace
from multiprocessing import Pool
from trace_sim import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = {"Qwen2.5-0.5B": "data/llm_qwen05b.csv", "Qwen2.5-1.5B": "data/llm_qwen15b.csv"}
SCALE = {"Qwen2.5-0.5B": "data/llm_qwen05b.csv", "Qwen2.5-1.5B": "data/llm_qwen15b.csv",
         "Qwen2.5-3B": "data/llm_qwen3b.csv", "Qwen2.5-7B": "data/llm_qwen7b.csv",
         "Qwen2.5-14B": "data/llm_qwen14b.csv"}
CAP_ALPHAS = [0.15, 0.20]
SEEDS = range(30)
ALPHAS = {"Qwen2.5-0.5B": [0.14, 0.16, 0.20, 0.25], "Qwen2.5-1.5B": [0.10, 0.12, 0.15, 0.20]}


def load(m):
    return add_feats(pd.read_csv(os.path.join(ROOT, SCALE[m])))


def job(args):
    model, alpha, seed, pidx, hpkw, cfgkw, ckw, tag = args
    df = load(model)
    cfg = TraceCfg(alpha=alpha, **cfgkw)
    pol = policies(alpha, cfg)[pidx]()
    o, _ = run_episode(pol, df, seed, hp=HumanParams(**hpkw), costs=Costs(**ckw), alpha=alpha)
    o.update(model=model, alpha=alpha, tag=tag, **{f"hp_{k}": v for k, v in hpkw.items()},
             **{f"cfg_{k}": v for k, v in cfgkw.items()}, **{f"c_{k}": v for k, v in ckw.items()})
    return o


def job_h(args):
    model, alpha, seed, pidx, hpkw, cfgkw, ckw, tag, block = args
    df = load(model)
    pol = policies(alpha, TraceCfg(alpha=alpha))[pidx]()
    o, _ = run_episode(pol, df, seed, alpha=alpha, block=block)
    o.update(model=model, alpha=alpha, tag=tag, block=block)
    return o


def job_m(args):
    model, alpha, seed, pidx, hpkw, cfgkw, ckw, tag, mixed = args
    df = load(model)
    pol = policies(alpha, TraceCfg(alpha=alpha))[pidx]()
    o, _ = run_episode(pol, df, seed, alpha=alpha, mixed=mixed)
    o.update(model=model, alpha=alpha, tag=tag)
    return o


def run(jobs, out):
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        res = p.map(job, jobs, chunksize=4)
    pd.DataFrame(res).to_csv(os.path.join(ROOT, out), index=False)


if __name__ == "__main__":
    what = sys.argv[1]
    models = [m for m in DATA if os.path.exists(os.path.join(ROOT, DATA[m]))]
    if what == "main":
        for m in sys.argv[2:] or models:
            jobs = [(m, a, s, i, {}, {}, {}, "main") for a in ALPHAS[m] for s in SEEDS for i in range(12)]
            run(jobs, f"results/main_{m}.csv")
    elif what == "sens":
        m = sys.argv[2]; a = float(sys.argv[3])
        P = [3, 4, 6, 11]         # CRC-oracle, CRC-static, TRACE-noProbe, TRACE
        P_all = [1, 2] + P
        jobs = []
        for k in [0.0, 0.01, 0.02, 0.04, 0.08]:
            jobs += [(m, a, s, i, {"kappa": k, "trust_dynamic": k > 0}, {}, {}, f"kappa={k}") for s in range(20) for i in P_all]
        for q in [0.02, 0.05, 0.10]:
            jobs += [(m, a, s, i, {}, {"q": q}, {}, f"q={q}") for s in range(20) for i in [6, 11]]
        for cf in [1.5, 3.0]:
            jobs += [(m, a, s, i, {}, {}, {"F": cf}, f"cF={cf}") for s in range(20) for i in P_all]
        for dm in [0.80]:
            jobs += [(m, a, s, i, {"d_max": dm, "d_min": 0.30}, {}, {}, f"dmax={dm}") for s in range(20) for i in P_all]
        run(jobs, f"results/sens_{m}.csv")
    elif what == "horizon":
        m = sys.argv[2]; a = float(sys.argv[3])
        jobs = [(m, a, s, i, {}, {}, {}, f"block={b}", b) for b in [100, 200, 400, 800, 1600]
                for s in range(20) for i in [5, 11]]
        with Pool(int(os.environ.get("NPROC", 4))) as p:
            res = p.map(job_h, jobs, chunksize=2)
        pd.DataFrame(res).to_csv(os.path.join(ROOT, f"results/horizon_{m}.csv"), index=False)
    elif what == "mixed":
        for m in sys.argv[2:] or models:
            jobs = [(m, a, s, i, {}, {}, {}, "mixed", True) for a in ALPHAS[m][1:3] for s in SEEDS
                    for i in [1, 2, 4, 5, 11, 10]]
            with Pool(int(os.environ.get("NPROC", 4))) as p:
                res = p.map(job_m, jobs, chunksize=2)
            pd.DataFrame(res).to_csv(os.path.join(ROOT, f"results/mixed_{m}.csv"), index=False)
    elif what == "affect":
        # Affective reviewers: incidental mood episodes, with and without irritation from missed probes
        m = sys.argv[2]; a = float(sys.argv[3])
        P_all = [1, 2, 4, 5, 6, 11]
        sc = {"neutral": {}, "mood": {"affect": True},
              "mood+irritation": {"affect": True, "aff_probe": 0.5},
              "strong mood": {"affect": True, "aff_rate": 0.03, "aff_heur": 0.4, "aff_trust": 0.3}}
        jobs = [(m, a, s, i, hp, {}, {}, tag) for tag, hp in sc.items() for s in range(20) for i in P_all]
        run(jobs, f"results/affect_{m}.csv")
    elif what == "capability":
        # Same quality contract across AI models of increasing capability
        ms = [m for m in SCALE if os.path.exists(os.path.join(ROOT, SCALE[m]))]
        jobs = [(m, a, s, i, {}, {}, {}, "capability") for m in ms for a in CAP_ALPHAS
                for s in range(20) for i in [1, 2, 4, 5, 6, 11]]
        run(jobs, "results/capability.csv")
    elif what == "traces":
        out = {}
        for m in models:
            df = load(m); a = ALPHAS[m][2]
            for i in [1, 4, 5, 11]:
                pol = policies(a)[i]()
                o, tr = run_episode(pol, df, 3, alpha=a)
                out[(m, pol.name)] = (o, tr)
        pickle.dump(out, open(os.path.join(ROOT, "results/traces.pkl"), "wb"))
