"""Build data_feedback.js for the human preference pages: which v1 traits each feedback dataset encourages.

    python scripts/website/build_feedback.py data/paper

Reads the annotated pairs files named under "feedback" in `config.json` (the files behind the paper's results). The
votes are counted and tested by the package itself (feedback_forensics.app.metrics): per trait and preference column
the number of pairs where the preferred response shows the trait more ("agree"), where the rejected one does
("disagree") and where the trait does not apply, plus the paper's p-value. From these counts the page computes
relevance = (agree + disagree) / pairs, Cohen's kappa = (agree - disagree) / (agree + disagree) (the paper's
kappa with chance agreement fixed at 0.5), and strength = kappa * relevance. 95% intervals of all three come from
the paper's bootstrap (get_strength_CI: multinomial resampling with one extra count per outcome). No LLM is used.
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

import feedback_forensics as ff
from feedback_forensics.app import metrics

HERE = Path(__file__).parent
metrics.DEFAULT_AVAIL_METRICS = ["strength_with_stats", "agreed", "disagreed", "not_applicable"]


def intervals(agree, disagree, other, rng, resamples=10000):
    """95% intervals of strength, relevance and Cohen's kappa, as in metrics.get_strength_CI."""
    counts = np.array([agree, disagree, other]) + 1
    a, d, _ = rng.multinomial(counts.sum(), counts / counts.sum(), size=resamples).T
    with np.errstate(invalid="ignore"):
        kappa = np.where(a + d > 0, (a - d) / (a + d), 0.0)
    rel = (a + d) / counts.sum()
    return {k: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] for k, v in (("s", kappa * rel), ("rel", rel), ("kappa", kappa))}


def column(name, result, order, rng):
    m = result["metrics"]
    assert set(m["agreed"]) == set(order), name
    counts = [[int(m[k][t]) for k in ("agreed", "disagreed", "not_applicable")] for t in order]
    assert len({sum(c) for c in counts}) == 1, name  # every trait is voted on for every pair
    ci = [intervals(*c, rng) for c in counts]
    return {
        "name": name,
        "n": sum(counts[0]),
        "counts": [c[:2] for c in counts],  # agree, disagree
        "p": [float(f"{m['strength_with_stats'][t]['p_value']:.3g}") for t in order],
        "ci": {k: [x[k] for x in ci] for k in ("s", "rel", "kappa")},
    }


def main(data_dir):
    config = json.loads((HERE / "config.json").read_text())
    order = [t for c in config["v1"]["categories"] for t in c["traits"]]  # the paper's order
    rng = np.random.default_rng(0)
    datasets = []
    for spec in config["feedback"]["datasets"]:
        handler = ff.DatasetHandler(cache={})
        handler.add_data_from_path(Path(data_dir) / spec["file"])
        # the dataset's own preference, then (where there are several) one column per kind of annotator
        main_col = column(spec.get("main", "Human preference"), next(iter(handler.get_annotator_metrics().values())), order, rng)
        cols = []
        if spec.get("columns"):
            keys = {m["annotator_visible_name"].split(": ", 1)[-1]: k for k, m in handler.get_available_annotators().items()}
            handler.set_annotator_cols(annotator_keys=[keys[c["column"]] for c in spec["columns"]])
            cols = [column(c["name"], r, order, rng) for c, r in zip(spec["columns"], handler.get_annotator_metrics().values())]
        datasets.append({**{k: spec[k] for k in ("id", "name", "about", "source", "url")}, "main": main_col, "cols": cols})
        print(f"{spec['name']}: " + ", ".join(f"{c['name']} {c['n']} pairs" for c in [main_col] + cols))
    out = {"built": date.today().isoformat(), "annotator": config["feedback"]["annotator"], "traits": order, "datasets": datasets}
    target = HERE / "data_feedback.js"
    target.write_text("window.FF_FEEDBACK = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"{target} ({target.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main(sys.argv[1])
