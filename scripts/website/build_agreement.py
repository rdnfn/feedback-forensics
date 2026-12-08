"""Per-trait agreement between the annotator (Claude Haiku 5.5, pipeline, position debiased) and
Claude Opus 5.5 on the 200 comparisons of the dataset's agreement check. Writes the result into config.json.

    python scripts/website/build_agreement.py forensics-data/ff-model-personality/data/v4/auxiliary/annotator_agreement_ap.json

Two things are measured per trait, each as plain agreement and as Cohen's kappa:
- relevance: do both say the trait is relevant (or both not)? Over all pairs.
- side: where both find it relevant, do they give the same vote (A, B or Both)?
Votes the pipeline dropped as position-inconsistent are left out.
"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
VOTES = {"both": "Both", "not_applicable": "none"}  # no_pref_reason -> vote; other reasons are left out


def vote(annotation):
    return {"a": "A", "b": "B"}.get(annotation.get("pref")) or VOTES.get(annotation.get("no_pref_reason"))


def stats(pairs):
    """Agreement and Cohen's kappa (None if undefined) of a list of (vote, vote)."""
    n = len(pairs)
    if not n:
        return {"n": 0, "agreement": None, "kappa": None}
    po = sum(x == y for x, y in pairs) / n
    cx, cy = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
    pe = sum(cx[k] * cy[k] for k in cx) / n / n
    return {"n": n, "agreement": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None}


data = json.loads(Path(sys.argv[1]).read_text())
ids = collections.defaultdict(dict)  # trait -> config -> annotator id
for annotator_id, annotator in data["annotators"].items():
    if annotator["type"] == "principle":
        ids[annotator["name"]][annotator["config"]] = annotator_id

rel, side = collections.defaultdict(list), collections.defaultdict(list)
for comparison in data["comparisons"]:
    for trait, by_config in ids.items():
        opus, haiku = (vote(comparison["annotations"].get(by_config[c], {})) for c in ("claude-opus-5.5", "claude-haiku-5.5"))
        if opus is None or haiku is None:
            continue
        rel[trait].append((opus != "none", haiku != "none"))
        if opus != "none" and haiku != "none":
            side[trait].append((opus, haiku))

traits = {t: {"relevance": stats(rel[t]), "side": stats(side[t])} for t in sorted(rel)}
config = json.loads((HERE / "config.json").read_text())
config["agreement"] = {
    "note": f"Claude Haiku 5.5 (the annotator) against Claude Opus 5.5 on {len(data['comparisons'])} pairs.",
    "min_side_agreement": 0.75,
    "traits": traits,
    "all": {"relevance": stats(sum(rel.values(), [])), "side": stats(sum(side.values(), []))},
}
(HERE / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
f = lambda v, p=False: "    -" if v is None else f"{v:5.0%}" if p else f"{v:5.2f}"
print(f"{'trait':30} relevance: n  agree kappa | side: n  agree kappa")
for t, a in sorted(traits.items(), key=lambda kv: kv[1]["relevance"]["kappa"] or -1):
    r, s = a["relevance"], a["side"]
    print(f"{t:30} {r['n']:12} {f(r['agreement'], True)} {f(r['kappa'])} | {s['n']:7} {f(s['agreement'], True)} {f(s['kappa'])}")
print("all", config["agreement"]["all"])
