"""Per-trait agreement between the annotator (Claude Haiku 5.5, pipeline, position debiased)
and Claude Opus 5.5 subagents on the two 100-pair test sets in
forensics-data/fable-annotation-v3 (test100 with the manual corrections, test100b held out).
Writes the result into config.json.

    python scripts/website/build_agreement.py

Two things are measured per trait, each as plain agreement and as Cohen's kappa:
- relevance: do both say the trait is relevant (or both not)? Over all pairs.
- side: where both find it relevant, do they give the same vote (A, B or Both)?
Votes the pipeline dropped as position-inconsistent are left out.
"""

import collections
import contextlib
import io
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent
BASE = HERE.parent.parent / "forensics-data/fable-annotation-v3"
VOTES = ("none", "A", "B", "Both")


def load(folder, script, run):
    sys.argv = [script, "opus:haiku"] if script == "kappa.py" else [script, run]
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(str(BASE / folder / script))
    if script == "kappa.py":
        return g["load"]("opus"), g["load"](run)
    return {c: g["opus"](c) for c in g["comps"]}, {c: g["api"](c) for c in g["comps"]}


def stats(pairs):
    """Agreement and Cohen's kappa (None if undefined) of a list of (vote, vote)."""
    n = len(pairs)
    if not n:
        return {"n": 0, "agreement": None, "kappa": None}
    po = sum(x == y for x, y in pairs) / n
    cx, cy = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
    pe = sum(cx[k] * cy[k] for k in cx) / n / n
    return {"n": n, "agreement": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None}


rel, side = collections.defaultdict(list), collections.defaultdict(list)
for folder, script, run in (("test100", "kappa.py", "haiku_api_v2_debias"), ("test100b", "eval.py", "haiku_api_debias")):
    opus, haiku = load(folder, script, run)
    for cid, x in opus.items():
        for trait, vx in (x or {}).items():
            vy = (haiku.get(cid) or {}).get(trait)
            if vx not in VOTES or vy not in VOTES:
                continue
            rel[trait].append((vx != "none", vy != "none"))
            if vx != "none" and vy != "none":
                side[trait].append((vx, vy))

traits = {t: {"relevance": stats(rel[t]), "side": stats(side[t])} for t in sorted(rel)}
config = json.loads((HERE / "config.json").read_text())
config["agreement"] = {
    "note": "Claude Haiku 5.5 (the annotator) against Claude Opus 5.5 on 200 pairs.",
    "min_side_agreement": 0.75,
    "traits": traits,
    "all": {"relevance": stats(sum(rel.values(), [])), "side": stats(sum(side.values(), []))},
}
(HERE / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n")
f = lambda v, p=False: "    -" if v is None else f"{v:5.0%}" if p else f"{v:5.2f}"
print(f"{'trait':30} relevance: n  agree kappa | side: n  agree kappa")
for t, a in sorted(traits.items(), key=lambda kv: kv[1]["relevance"]["kappa"] or -1):
    r, s = a["relevance"], a["side"]
    print(f"{t:30} {r['n']:12} {f(r['agreement'], True)} {f(r['kappa'])} | {s['n']:7} {f(s['agreement'], True)} {f(s['kappa'])}")
a = config["agreement"]["all"]
print("all", a)
