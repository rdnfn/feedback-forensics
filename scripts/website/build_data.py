"""Build data.js, examples/<model>.js, responses/ and game/ for the model personality page from the annotated pairs files.

    python scripts/website/build_data.py forensics-data/ff-model-personality-v4/annotations
    python scripts/website/build_data.py --v1 <ff-model-personality>/data/v2/annotations   # data_v1.js: the paper's v1 traits

Reads every `*_ap.json` except `combined_ap.json`, plus `config.json` (agreement,
categories, families, release dates, provider logos) and the sources in `traits_v2.json`. No LLM is used.

Metrics as in the paper and app (feedback_forensics.app.metrics):
- relevance = (target votes + reference votes) / pairs
- Cohen's kappa = 2 * (target share of these votes - 0.5); strength = kappa * relevance
- 95% CI: multinomial bootstrap with one extra count per outcome (get_strength_CI)
- p: one-tailed binomial test in the direction of the majority (get_binom_significance)
"""

import collections
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).parent
TRAITS_FILE = HERE.parent.parent / "src/feedback_forensics/annotation/prompts/traits_v2.json"
# Which models answer at their endpoint's default temperature: the pipeline's own rule, from this checkout
sys.path.insert(0, str(HERE.parent.parent / "src"))
from feedback_forensics.tools.ff_modelgen import generation_temperature  # noqa: E402
REFERENCE = "openrouter/openai/gpt-4o-2024-11-20"
EXAMPLES_PER_SIDE = 20
MAX_QUOTES, MAX_QUOTE_CHARS, MAX_PROMPT_CHARS = 6, 400, 500
CONTEXT_CHARS, HEAD_CHARS = 90, 260  # responses/: text around each mark, start of the response
CARD_TRAITS, CARD_MARKS, CARD_CONTEXT, CARD_ANSWERS = 3, 3, 50, 3  # model cards: traits, marks shown at most, text around a mark, answers kept
CARD_MARKED_CHARS = 120  # preferred amount of marked text on a card
# game/: prompts whose answers can be read side by side in a moment
GAME_MAX_PROMPT_CHARS, GAME_WORDS, GAME_MAX_WORDS, GAME_MIN_MODELS = 700, (30, 300), 450, 0.9


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def clip(text, n):
    text = text.strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def snippets(text, marks):
    """[before, marked text, after] for each mark of a response; "*" if the whole response is marked."""
    if marks == "*":
        return "*"
    if not isinstance(marks, list):
        return []
    spans = sorted(
        (m["start"], m["end"]) for m in marks if isinstance(m, dict) and m.get("start") is not None
    )
    out, last = [], -1
    for start, end in spans:
        if start < last:
            continue
        last = end
        before = text[max(0, start - CONTEXT_CHARS) : start]
        after = text[end : end + CONTEXT_CHARS]
        if start > CONTEXT_CHARS:
            before = "…" + before.split(" ", 1)[-1]
        if end + CONTEXT_CHARS < len(text):
            after = after.rsplit(" ", 1)[0] + "…"
        out.append([before, clip(text[start:end], MAX_QUOTE_CHARS), after])
    return out[:MAX_QUOTES]


def card_pieces(text, chosen):
    """The marked parts of an answer with the text right next to them (same line, a few words),
    as [kind, text]: kind 0-2 = mark of that trait, -1 = surrounding text, -2 = skipped text.
    Without marks: the start of the answer."""
    if not chosen:
        return [[-1, clip(text, 220)]]
    windows = []
    for s, e, k in chosen:
        line_start = text.rfind("\n", 0, s) + 1
        line_end = text.find("\n", e)
        line_end = len(text) if line_end < 0 else line_end
        a, b = max(line_start, s - CARD_CONTEXT), min(line_end, e + CARD_CONTEXT)
        if a > line_start and " " in text[a:s]:
            a = text.index(" ", a, s) + 1
        if b < line_end and " " in text[e:b]:
            b = text.rindex(" ", e, b)
        if (a, b) == (s, e):  # the mark is a whole line (a divider, a heading): show the lines around it
            a = max(text.rfind("\n", 0, max(text.rfind("\n", 0, max(s - 2, 0)), 0)) + 1, s - CARD_CONTEXT, 0)
            if a and text[a - 1] not in " \n" and " " in text[a:s]:
                a = text.index(" ", a, s) + 1
            nxt = text.find("\n", min(e + 2, len(text)))
            b = min(len(text) if nxt < 0 else nxt, e + CARD_CONTEXT)
            line_start, line_end = a, b
        if windows and a <= windows[-1][1]:
            windows[-1][1] = b
            windows[-1][2].append((s, e, k))
        else:
            windows.append([a, b, [(s, e, k)], line_start, line_end])
    out = []
    for a, b, marks, line_start, line_end in windows:
        if out:
            out.append([-2, ""])
        while a < marks[0][0] and text[a] in " \n>":  # no blank lines or quote markers at the edges
            a += 1
        while b > marks[-1][1] and text[b - 1] in " \n":
            b -= 1
        pos = a
        for s, e, k in marks:
            before = ("…" if pos == a and a > line_start else "") + text[pos:s]
            if before:
                out.append([-1, before])
            out.append([k, clip(text[s:e], 140)])
            pos = e
        after = text[pos:b] + ("…" if b < len(text) and b < line_end else "")
        if after:
            out.append([-1, after])
    return [[k, re.sub(r"\n\s*\n", "\n", t).replace("\ufffd", "")] for k, t in out]


def add_cards(models, raws, traits, min_side_agreement):
    """Give each model its card: the traits on which it stands furthest from the other models,
    and the answers that show as many of them as possible (the best one is the card's own).

    As on the page, a model is clearly above another on a trait when their 95% intervals do not
    overlap. A trait counts when the model is clearly above, or clearly below, more than half of the
    other models. Traits are ordered by that share, then by distance from the other models' median;
    low-agreement traits are left out."""
    ok = [
        i
        for i, t in enumerate(traits)
        if not ((a := (t["agreement"] or {}).get("side", {}).get("agreement")) is not None and a < min_side_agreement)
    ]
    strength = lambda m, i: (m["counts"][i][0] - m["counts"][i][1]) / m["n"]
    for m, raw in zip(models, raws):
        others, ranked = [o for o in models if o is not m], []
        for i in ok:
            lo, hi = m["ci"][i]
            below = sum(o["ci"][i][1] < lo for o in others)
            above = sum(o["ci"][i][0] > hi for o in others)
            net = (below - above) / len(others) if others else 0
            lead = max(below, above) / len(others) if others else 0
            if lead > 0.5:
                gap = strength(m, i) - float(np.median([strength(o, i) for o in others]))
                ranked.append((-lead, -abs(gap), i, net, above + 1, len(models) - below))
        ranked.sort()
        top = [{"i": i, "more": net > 0, "best": b, "worst": w} for _, _, i, net, b, w in ranked[:CARD_TRAITS]]
        more = [k for k, t in enumerate(top) if t["more"]]
        less = [k for k, t in enumerate(top) if not t["more"]]
        cands = []
        for prompt, text, spans, voted, _ in raw:
            if len(text.split()) < 25:
                continue
            marks = lambda k: spans.get(top[k]["i"])
            covered = sum(bool(marks(k)) for k in more)
            won = sum(top[k]["i"] in voted for k in more)  # the annotator also voted for the model here
            clean = not any(marks(k) for k in less)
            chosen, end = [], 0
            quoted = [k for k in more if isinstance(marks(k), list)]
            per_trait = 1 if len(quoted) > 1 else CARD_MARKS  # one mark per trait, or up to three of a single trait
            for s, e, k in sorted((s, e, k) for k in quoted for s, e in marks(k)[:per_trait]):
                if s >= end:
                    chosen.append((s, e, k))
                    end = e
            # an answer that shows every "more" trait and none of the "less" traits, with enough marked text to read
            shown = sum(e - s for s, e, _ in chosen)
            score = (covered == len(more) and clean, covered, won, clean, len(prompt) <= 120, -abs(shown - CARD_MARKED_CHARS), -len(text))
            cands.append((score, prompt, text, chosen, spans))
        cands.sort(key=lambda c: c[0], reverse=True)  # stable: the first of equally good answers stays first
        answers, full = [], []
        for _, prompt, text, chosen, spans in cands[:CARD_ANSWERS]:
            # a trait whose passage is already marked for another trait cannot be shown: mark the next-ranked one instead.
            # Such a stand-in belongs to this answer only; pieces refer to it by an index past the card's own traits.
            hidden, extra = len(more) - len({k for _, _, k in chosen}), []
            for _, _, i, net, b, w in ranked[CARD_TRAITS:]:
                free = [(s, e) for s, e in spans.get(i) or [] if all(e <= cs or s >= ce for cs, ce, _ in chosen)] if net > 0 and isinstance(spans.get(i), list) else []
                if hidden and free:
                    extra.append({"i": i, "more": True, "best": b, "worst": w})
                    chosen = sorted(chosen + [(*free[0], len(top) + len(extra) - 1)])
                    hidden -= 1
            answers.append({"prompt": clip(prompt, 160), "pieces": card_pieces(text, chosen), "extra": extra})
            # the whole answer, for "Show full answer": every passage of each trait the answer shows, not one per trait
            shown_traits = [(k, top[k]["i"]) for k in more] + [(len(top) + j, x["i"]) for j, x in enumerate(extra)]
            every, end = [], 0
            for s, e, k in sorted((s, e, k) for k, i in shown_traits if isinstance(spans.get(i), list) for s, e in spans[i]):
                if s >= end:
                    every.append([s, e, k])
                    end = e
            gone = lambda at: text.count("\ufffd", 0, at)  # broken characters are left out, and the marks move up with the text
            full.append({"text": text.replace("\ufffd", ""), "marks": [[s - gone(s), e - gone(e), k] for s, e, k in every]})
        card = {**{k: answers[0][k] for k in ("prompt", "pieces")}, "answers": answers} if answers else {}
        m["card"] = {"traits": top, **card}
        m["_full"] = full


CLASSIFIER_C = 0.1  # strength of the classifier's L2 penalty, as scikit-learn's C: smaller = stronger


def train_classifier(models, raws, use, held_out):
    """The game's own player. It is given two answers to one prompt and the model to find, and reads, per trait in
    `use`, a transitive vote: each answer stands below, level with or above the reference answer on the trait (the
    annotator's vote; the reference answer itself is level), and the difference of the two is which answer shows the
    trait more. With it goes the difference of "has marks for the trait". Per model it has one weight for each of
    the two per trait: how much "my answer shows more of this" speaks for the model. It is a logistic regression
    without intercept, fitted for every model on its answers against every other model's, on the prompts NOT in
    `held_out` (the game's prompts), so in the game it meets only pairs it has never seen.
    Returns ({model id: [a weight per trait for the vote, then one per trait for the marks]} and the share of the
    game's pairs in which it picks the right answer, first without knowing the other model, then knowing it: then
    it goes by the difference of the two models' weights)."""
    from scipy.optimize import minimize

    ids = [m["id"] for m in models]
    ref = next((k for k, m in enumerate(models) if m.get("ref")), None)
    level, marked, ref_marked = np.array([0, -1, 1]), {}, {}
    seen = {}  # (model, prompt): the answer's level per trait, its marks, and the reference answer's marks beside it
    for k, raw in enumerate(raws):
        for prompt, *_, codes in raw:
            if codes:
                c = np.array([codes[i] for i in use])
                seen[k, prompt] = level[c >> 2].astype(np.float32), (c >> 1 & 1).astype(np.float32), (c & 1).astype(np.float32)

    def gap(a, b, prompt):
        """Answer of model a minus answer of model b; None if one of them is missing."""
        if a == ref or b == ref:
            other = seen.get((b if a == ref else a, prompt))
            if other is None:
                return None
            x = np.concatenate([other[0], other[1] - other[2]])  # the other model's answer minus the reference's
            return -x if a == ref else x
        one, two = seen.get((a, prompt)), seen.get((b, prompt))
        return None if one is None or two is None else np.concatenate([one[0] - two[0], one[1] - two[1]])

    prompts = sorted({prompt for _, prompt in seen})
    weights = []
    for a in range(len(models)):
        X = np.array([x for p in prompts if p not in held_out for b in range(len(models)) if b != a for x in [gap(a, b, p)] if x is not None])

        def loss(w):  # each pair counts twice, once from each side; the two losses are equal
            z = X @ w
            return 2 * np.logaddexp(0, -z).sum() + (w**2).sum() / (2 * CLASSIFIER_C), (-2 * X.T @ (1 / (1 + np.exp(z))) + w / CLASSIFIER_C).astype(np.float64)

        weights.append(minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x)
    blind, known = [], []
    for a in range(len(models)):
        for b in range(len(models)):
            for p in prompts:
                if a != b and p in held_out and (x := gap(a, b, p)) is not None:
                    for out, lean in ((blind, weights[a] @ x), (known, (weights[a] - weights[b]) @ x)):
                        out.append(0.5 if lean == 0 else float(lean > 0))
    return {mid: [round(float(v), 3) for v in w] for mid, w in zip(ids, weights)}, float(np.mean(blind)), float(np.mean(known))


def write_game(models, raws, prompt_index, traits, min_side_agreement):
    """game/: for the guessing game, the full answers of every model to the prompts that suit it, with the marks
    of each trait as [start, end] ("*" = the whole answer) and what the game's classifier reads (one character
    per trait it uses, see build_model). Kept are short prompts that nearly every model
    answered at a length that reads quickly: the median answer within GAME_WORDS and nine in ten within
    GAME_MAX_WORDS. Longer answers are left out one by one. classifier.js holds the classifier's weights."""
    words = {}
    for raw in raws:
        for prompt, text, *_ in raw:
            words.setdefault(prompt, []).append(len(text.split()))
    keep = {
        p for p, w in words.items()
        if len(p) <= GAME_MAX_PROMPT_CHARS and len(w) >= GAME_MIN_MODELS * len(models)
        and GAME_WORDS[0] <= float(np.median(w)) <= GAME_WORDS[1] and float(np.percentile(w, 90)) <= GAME_MAX_WORDS
    }
    # the classifier reads the traits the site reports: those without low annotator agreement
    use = [i for i, t in enumerate(traits) if not ((a := (t["agreement"] or {}).get("side", {}).get("agreement")) is not None and a < min_side_agreement)]
    weights, accuracy, accuracy_known = train_classifier(models, raws, use, keep)
    out = HERE / "game"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    (out / "prompts.js").write_text("window.FF_GAME_PROMPTS = " + dump({prompt_index[p]: p for p in sorted(keep, key=prompt_index.get)}) + ";\n")
    (out / "classifier.js").write_text("window.FF_GAME_CLF = " + dump({"traits": use, "accuracy": round(accuracy, 3), "accuracy_known": round(accuracy_known, 3), "models": weights}) + ";\n")
    size = 0
    for m, raw in zip(models, raws):
        answers = {
            prompt_index[prompt]: [text, {i: s if s == "*" else [list(x) for x in s] for i, s in spans.items()}] + (["".join("0123456789ab"[codes[i]] for i in use)] if codes else [])
            for prompt, text, spans, _, codes in raw
            if prompt in keep and len(text.split()) <= GAME_MAX_WORDS and "�" not in text  # marks are positions in the text, so a broken text is left out whole
        }
        file = out / f"{m['id']}.js"
        file.write_text(f"(window.FF_GAME = window.FF_GAME || {{}})[{json.dumps(m['id'])}] = " + dump(answers) + ";\n")
        size += file.stat().st_size
    print(f"{out}: {len(keep)} prompts ({size / 1e6:.1f} MB); classifier right in {accuracy:.1%} of the game's pairs ({accuracy_known:.1%} when told the other model)")


MAX_TOKENS = 10000  # output token limit of every generation (see the dataset README)


def skip_reason(row):
    """Why a failed generation has no comparison: "limit" if the model used up the output token limit, else the
    `failure` of the generation file. Some APIs report a used-up limit as an empty answer, not as `length`: GPT-OSS 20B
    at 10,000 output tokens, Grok 4 at 9,901 every time. An answer at 99% of the limit or more therefore counts too."""
    if row["failure"] == "length" or ((row.get("usage") or {}).get("output_tokens") or 0) >= 0.99 * MAX_TOKENS:
        return "limit"
    return row["failure"]


def model_info(model_id, families):
    short = model_id.split("/")[-1].replace("@", "-")  # "@<date>" marks a dated snapshot; "@" is kept out of file names and routes
    # a family is [name, pattern] or [name, pattern, group]; the group (e.g. Claude) defaults to the family
    family, group = next(((f[0], f[-1] if len(f) > 2 else f[0]) for f in families if re.search(f[1], model_id)), (short, short))
    version = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", short)][:1] or [0.0]
    name = " ".join(w.upper() if w in ("gpt", "glm") else w.capitalize() for w in short.split("-"))
    name = re.sub(r"^GPT ", "GPT-", name)
    return {"id": short, "endpoint": model_id, "name": name, "provider": model_id.split("/")[-2] if "/" in model_id else "", "family": slug(family), "familyName": family, "group": slug(group), "groupName": group, "version": version[0]}


def quotes(marks):
    """Shortest non-overlapping marks, in text order."""
    if not isinstance(marks, list):
        return []
    spans = [m for m in marks if isinstance(m, dict) and m.get("start") is not None]
    kept = []
    for m in sorted(spans, key=lambda m: (m["end"] - m["start"], m["start"])):
        if all(m["end"] <= k["start"] or m["start"] >= k["end"] for k in kept):
            kept.append(m)
    kept.sort(key=lambda m: m["start"])
    return [clip(m["quote"], MAX_QUOTE_CHARS) for m in kept[:MAX_QUOTES]]


def intervals(counts, n, rng):
    """95% intervals of strength and of Cohen's kappa, and the p-value, per trait (see the module docstring)."""
    ci, kci, p = [], [], []
    for t, r, *_ in counts:
        alt = "greater" if t > r else "less"
        p.append(float(f"{binomtest(t, t + r, 0.5, alternative=alt).pvalue:.3g}") if t + r else 1.0)
        c = np.array([t + 1, r + 1, n - t - r + 1])
        res = rng.multinomial(c.sum(), c / c.sum(), size=10000)
        lo, hi = np.percentile((res[:, 0] - res[:, 1]) / res.sum(axis=1), [2.5, 97.5])
        ci.append([round(float(lo), 3), round(float(hi), 3)])
        lo, hi = np.percentile(2 * (res[:, 0] / np.maximum(res[:, 0] + res[:, 1], 1) - 0.5), [2.5, 97.5])
        kci.append([round(float(lo), 3), round(float(hi), 3)])
    return ci, kci, p


def build_model(path, trait_keys, families, rng, prompt_index, ref_answers):
    data = json.loads(path.read_text())
    comps = data["comparisons"]
    target = None
    counts = [[0, 0, 0, 0] for _ in trait_keys]  # target, reference, both, inconsistent
    candidates = [{"t": [], "r": []} for _ in trait_keys]
    responses, raw = {}, []
    for comp in comps:
        tgt, ref = ("b", "a") if comp["response_a"]["model"] == REFERENCE else ("a", "b")
        target = comp[f"response_{tgt}"]["model"]
        words = {s: len(comp[f"response_{s}"]["text"].split()) for s in "ab"}
        text = comp[f"response_{tgt}"]["text"]
        # the reference model's answer, with the marks of the comparisons in which it was voted as showing a trait more
        ref_text, ref_spans, ref_voted = ref_answers.setdefault(comp["prompt"], (comp[f"response_{ref}"]["text"], {}, set()))
        shown = responses[prompt_index[comp["prompt"]]] = {"h": clip(text, HEAD_CHARS), "w": [words[tgt], words[ref]], "t": {}}
        spans, voted = {}, set()  # marks of the model's answer per trait; traits voted for the model
        # per trait, for the game's classifier: 4 * (0 level with the reference answer, 1 below it, 2 above it)
        # + 2 * (the answer has marks) + (the reference answer has marks in this comparison)
        codes = []
        raw.append((comp["prompt"], text, spans, voted, codes))
        for i, key in enumerate(trait_keys):
            ann = comp["annotations"].get(key, {})
            pref, why = ann.get("pref"), ann.get("no_pref_reason")
            vote = "t" if pref == tgt else "r" if pref == ref else {"both": "b", "position_inconsistent": "i"}.get(why, "")
            marked = snippets(text, (ann.get("marks") or {}).get(tgt))
            if isinstance(marked, list) and marked:
                spans[i] = [(m["start"], m["end"]) for m in ann["marks"][tgt] if isinstance(m, dict) and m.get("start") is not None]
            elif marked == "*" and vote == "t":
                spans[i] = "*"  # judged on the whole answer (e.g. length): present, nothing to quote
            beside = (ann.get("marks") or {}).get(ref)
            codes.append({"r": 4, "t": 8}.get(vote, 0) + 2 * bool(marked) + bool(beside == "*" or isinstance(beside, list) and any(isinstance(m, dict) and m.get("start") is not None for m in beside)))
            if vote or marked:
                shown["t"][i] = [vote, marked]
            if vote == "t":
                voted.add(i)
            if vote == "r":
                ref_voted.add(i)
                ref_marks = (ann.get("marks") or {}).get(ref)
                if isinstance(ref_marks, list) and i not in ref_spans and comp[f"response_{ref}"]["text"] == ref_text:
                    if found := [(m["start"], m["end"]) for m in ref_marks if isinstance(m, dict) and m.get("start") is not None]:
                        ref_spans[i] = found
                elif ref_marks == "*":
                    ref_spans.setdefault(i, "*")
            if pref in (tgt, ref):
                side = "t" if pref == tgt else "r"
                counts[i][0 if side == "t" else 1] += 1
                marks = ann.get("marks") or {}
                q, other = quotes(marks.get(pref)), quotes(marks.get(ref if pref == tgt else tgt))
                candidates[i][side].append(
                    (
                        ann.get("confidence") != "high",
                        not q,
                        len(comp["prompt"]),
                        {"p": clip(comp["prompt"], MAX_PROMPT_CHARS), "q": q, "o": other, "w": [words[tgt], words[ref]]},
                    )
                )
            elif why == "both":
                counts[i][2] += 1
            elif why == "position_inconsistent":
                counts[i][3] += 1
    n = len(comps)
    ci, kci, p = intervals(counts, n, rng)
    examples = [
        {s: [c[3] for c in sorted(cand[s], key=lambda c: c[:3])[:EXAMPLES_PER_SIDE]] for s in "tr"}
        for cand in candidates
    ]
    return {**model_info(target, families), "n": n, "counts": counts, "ci": ci, "kci": kci, "p": p}, examples, responses, raw


def reference_model(ref_answers, n_traits, families, prompt_index):
    """The reference model as a model of its own. Strength is measured against it, so it is 0 on every
    trait by definition: no votes, and an interval of zero width (nothing was sampled). Its answers
    carry the marks of the comparisons in which the annotator voted for it on a trait."""
    ref_texts = {p: t for p, (t, _, _) in ref_answers.items()}
    zero = lambda v: [list(v) for _ in range(n_traits)]
    model = {**model_info(REFERENCE, families), "ref": True, "n": len(ref_texts), "counts": zero([0, 0, 0, 0]),
             "ci": zero([0.0, 0.0]), "kci": zero([0.0, 0.0]), "p": [1.0] * n_traits}
    responses = {prompt_index[p]: {"h": clip(t, HEAD_CHARS), "w": [len(t.split())] * 2, "t": {}} for p, t in ref_texts.items()}
    raw = [(p, *a, None) for p, a in ref_answers.items()]  # no votes: every vote is a comparison with this model
    return model, [{"t": [], "r": []} for _ in range(n_traits)], responses, raw


def main(ann_dir):
    config = json.loads((HERE / "config.json").read_text())
    sources = {t["name"]: t.get("sources", []) for t in json.loads(TRAITS_FILE.read_text())["traits"]}
    rng = np.random.default_rng(0)
    files = sorted(p for p in Path(ann_dir).glob("*_ap.json") if p.name != "combined_ap.json")
    models, raws, traits, trait_keys, meta = [], [], None, None, None
    prompts = json.loads((Path(ann_dir).parent / "config/prompts.json").read_text())
    prompt_index = {p: k for k, p in enumerate(prompts)}
    for name in ("responses", "examples"):  # files of models that were renamed or removed must not stay
        shutil.rmtree(HERE / name, ignore_errors=True)
        (HERE / name).mkdir()
    (HERE / "responses/prompts.js").write_text(
        "window.FF_PROMPTS = " + json.dumps([clip(p, MAX_PROMPT_CHARS) for p in prompts], ensure_ascii=False) + ";\n"
    )
    dates = {k.split("/")[-1]: v for k, v in config["release_dates"]["models"].items()}
    ref_answers = {}  # the reference model's answer per prompt, taken from the comparisons: text, marks per trait, traits voted for it

    def emit(model, examples, responses, raw):
        model["released"] = dates.get(model["id"])
        if not model.get("ref") and (skipped := len(prompts) - model["n"]):
            # prompts without a comparison, with the main reason from the generation file (empty: no single main reason)
            gen = Path(ann_dir).parent / "generations" / (model["endpoint"].replace("/", "_") + ".jsonl")
            reasons = collections.Counter(
                skip_reason(r) for r in map(json.loads, gen.read_text().splitlines() if gen.exists() else []) if r.get("failure")
            )
            top, count = (reasons.most_common(1) or [("", 0)])[0]
            model["skipped"] = [skipped, top if count == skipped else "mostly " + top if count > skipped / 2 else ""]
        if generation_temperature(model["endpoint"]) is None:
            model["temp"] = "default"  # the endpoint rejects the temperature setting: none is sent
        model["name"] = config["names"]["models"].get(model["id"], model["name"])
        model["id"] = re.sub(r"[^a-z0-9.]+", "-", model["name"].lower()).strip("-")  # the address follows the name shown
        model["lab"] = config["labs"]["names"].get(model["provider"], model["groupName"])
        models.append(model)
        raws.append(raw)
        (HERE / "responses" / f"{model['id']}.js").write_text(
            f"(window.FF_RESPONSES = window.FF_RESPONSES || {{}})[{json.dumps(model['id'])}] = "
            + json.dumps(responses, ensure_ascii=False, separators=(",", ":")).replace("\ufffd", "")  # broken characters in a few responses
            + ";\n"
        )
        (HERE / "examples" / f"{model['id']}.js").write_text(
            f"(window.FF_EXAMPLES = window.FF_EXAMPLES || {{}})[{json.dumps(model['id'])}] = "
            + json.dumps(examples, ensure_ascii=False, separators=(",", ":")).replace("\ufffd", "")
            + ";\n"
        )
        print(f"{model['name']}: {model['n']} pairs")

    for path in files:
        if trait_keys is None:
            first = json.loads(path.read_text())
            trait_keys = [k for k, a in first["annotators"].items() if a.get("type") == "principle"]
            category = {t: c["name"] for c in config["categories"] for t in c["traits"]}
            agreement = config["agreement"]["traits"]
            traits = []
            for k in trait_keys:
                a = first["annotators"][k]
                traits.append(
                    {
                        "id": slug(a["name"]),
                        "name": a["name"],
                        "does": a["description"].removeprefix("Select the response that "),
                        "rule": a.get("relevant_if_either_response", ""),
                        "example": a.get("example"),
                        "category": category.get(a["name"], "Other"),
                        "agreement": agreement.get(a["name"]),
                        "sources": [
                            {"title": s.get("title"), "url": s.get("url"), "venue": s.get("venue")}
                            for s in sources.get(a["name"], [])
                        ],
                    }
                )
            cfg = next(iter(first["metadata"]["annotation_configs"].values()))
            meta = {"annotator": model_info(cfg["annotator_model"], [])["name"]}
        emit(*build_model(path, trait_keys, config["families"], rng, prompt_index, ref_answers))
    emit(*reference_model(ref_answers, len(traits), config["families"], prompt_index))
    add_cards(models, raws, traits, config["agreement"]["min_side_agreement"])
    write_game(models, raws, prompt_index, traits, config["agreement"]["min_side_agreement"])
    for m in models:  # the card answers in full go with the model's examples, which the model page loads
        with open(HERE / "examples" / f"{m['id']}.js", "a") as f:
            f.write(f"(window.FF_FULL = window.FF_FULL || {{}})[{json.dumps(m['id'])}] = " + json.dumps(m.pop("_full"), ensure_ascii=False, separators=(",", ":")) + ";\n")
    models.sort(key=lambda m: (m["familyName"], m["version"]))
    out = {
        "built": date.today().isoformat(),
        "reference": model_info(REFERENCE, [])["name"].replace(" 2024 11 20", ""),
        "annotator": meta["annotator"],
        "agreement": {k: v for k, v in config["agreement"].items() if k != "traits"},
        "categories": [c["name"] for c in config["categories"]],
        "logos": {k: [d, config["logos"]["scale"].get(k, 1)] for k, d in config["logos"]["paths"].items()},
        "traits": traits,
        "models": models,
    }
    target = HERE / "data.js"
    target.write_text("window.FF_DATA = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")


def main_v1(ann_dir):
    """Write data_v1.js: the v1 traits (instructions only, used in the paper) on a dataset annotated
    with them, e.g. data/v2 of rdnfn/ff-model-personality. Only counts and statistics, no examples."""
    config = json.loads((HERE / "config.json").read_text())
    rng = np.random.default_rng(0)
    dates = {k.split("/")[-1]: v for k, v in config["release_dates"]["models"].items()}
    models, traits, trait_keys = [], None, None
    for path in sorted(p for p in Path(ann_dir).glob("*_ap.json") if p.name != "combined_ap.json"):
        data = json.loads(path.read_text())
        if trait_keys is None:
            instruction = lambda k: data["annotators"][k]["description"].removeprefix("Select the response that ")
            category = {t: c["name"] for c in config["v1"]["categories"] for t in c["traits"]}  # in the paper's order
            trait_keys = sorted(
                (k for k, a in data["annotators"].items() if a.get("type") == "principle"),
                key=lambda k: list(category).index(instruction(k)),
            )
            traits = [{"id": slug(instruction(k)), "does": instruction(k), "category": category[instruction(k)]} for k in trait_keys]
        counts, target = [[0, 0, 0] for _ in trait_keys], None  # target, reference, both
        for comp in data["comparisons"]:
            tgt, ref = ("b", "a") if comp["response_a"]["model"] == REFERENCE else ("a", "b")
            target = comp[f"response_{tgt}"]["model"]
            for i, key in enumerate(trait_keys):
                ann = comp["annotations"].get(key, {})
                if ann.get("pref") in (tgt, ref):
                    counts[i][0 if ann["pref"] == tgt else 1] += 1
                elif ann.get("no_pref_reason") == "both":
                    counts[i][2] += 1
        n = len(data["comparisons"])
        ci, _, p = intervals(counts, n, rng)
        model = {**model_info(target, config["families"]), "n": n, "counts": counts, "ci": ci, "p": p}
        model["released"] = dates.get(model["id"])
        models.append(model)
        print(f"{model['name']}: {n} pairs")
    out = {
        "built": date.today().isoformat(),
        "dataset": config["v1"]["dataset"],
        "annotator": config["v1"]["annotator"],
        "categories": [c["name"] for c in config["v1"]["categories"]],
        "traits": traits,
        "models": models,
    }
    target = HERE / "data_v1.js"
    target.write_text("window.FF_V1 = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"{target} ({target.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main_v1(sys.argv[2]) if sys.argv[1] == "--v1" else main(sys.argv[1])
