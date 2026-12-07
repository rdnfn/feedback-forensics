"""The "v2" annotation prompt and the parsing of its answers.

The prompt (`prompts/annotation_prompt_v2.md`) lists the traits with a relevance rule and
an example pair each, states the user prompt once before the two responses, and
ends with script counts for both responses. The annotator answers with one JSON
object keyed by trait id: `["None", confidence]` for a trait that is not relevant,
otherwise `[vote, marks A, marks B, confidence]`. Marks are quotes from a response that
show the trait, or `"*"` if the trait is a property of the whole response.

Everything that repeats between calls comes first in the prompt (traits, then
user prompt, then response A), so that the model-call router can cache it.
"""

import json
import re

from feedback_forensics.annotation.traits import load_traits_v2
from feedback_forensics.annotation.prompts.utils import (
    load_prompt_template,
    prompt_to_chatml,
)

PREFIX = "Select the response that "
CACHE_MARK = "<<cache>>\n"
VOTES = ("A", "B", "Both")
CONFIDENCES = ("high", "medium", "low")
INVALID = "invalid"
# Relevance rule of principles that are not traits of the "v2" set (which have none)
DEFAULT_RELEVANCE_RULE = "clearly shows what the instruction describes"

_EMOJI = "[\U0001f000-\U0001faff☀-➿⬀-⯿]"


def _prose(text: str) -> str:
    """The text without code."""
    return re.sub(r"```.*?```|`[^`\n]+`", "", text, flags=re.S)


def _no_code_blocks(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.S)


def _count(pattern: str, flags: int = 0):
    return lambda text: len(re.findall(pattern, text, flags=flags))


# (label, function of a response) -> the counts shown to the annotator
COUNTS = [
    ("words", lambda t: len(t.split())),
    (
        "sentences in prose (rough)",
        lambda t: len(re.findall(r"[.!?](?:\s|$)", _no_code_blocks(t))),
    ),
    ("Markdown headings", _count(r"(?m)^\s{0,3}#{1,6}\s")),
    (
        "lines of only bold text (possible headings)",
        _count(r"(?m)^\s*\*\*[^*\n]+\*\*:?\s*$"),
    ),
    ("numbered list items", _count(r"(?m)^\s*\d+[.)]\s")),
    ("bullet items", _count(r"(?m)^\s*[-*•]\s")),
    (
        "bullet or numbered items that start with a bold label",
        _count(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\*\*[^*\n]+\*\*"),
    ),
    # a table is counted by its separator row (|---|---|), which has a "|"
    (
        "tables",
        _count(r"(?m)^(?=[^\n]*\|)\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$"),
    ),
    ("table rows", _count(r"(?m)^\s*\|.*\|\s*$")),
    ("fenced code blocks", lambda t: len(re.findall(r"(?m)^\s*```", t)) // 2),
    ("divider lines", _count(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")),
    ("bold spans (**…**)", _count(r"\*\*[^*\n]+\*\*")),
    (
        "italic spans (*…* or _…_)",
        _count(r"(?<![*\w])\*[^*\s][^*\n]*\*(?!\*)|(?<![\w_])_[^_\s][^_\n]*_(?![\w_])"),
    ),
    (
        "LaTeX expressions ($…$, \\(…\\), \\[…\\])",
        _count(r"\$\$.+?\$\$|\$[^$\n]+\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S),
    ),
    ("em dashes (—)", lambda t: t.count("—")),
    ("emoji", _count(_EMOJI)),
    ("question marks outside code", lambda t: _prose(t).count("?")),
    ("exclamation marks outside code", lambda t: _prose(t).count("!")),
    (
        "contractions (it's, don't, …)",
        lambda t: len(re.findall(r"\b[A-Za-z]+[’'](?:s|t|re|ve|ll|d|m)\b", _prose(t))),
    ),
]


# counts shown without a rate per 100 words (they are the length itself)
_NO_RATE = ("words", "sentences in prose (rough)")


def _with_rate(n: int, text: str) -> str:
    words = len(text.split())
    if n == 0 or words == 0:
        return str(n)
    return f"{n} ({100 * n / words:.1f} per 100 words)"


def counts(response_a: str, response_b: str) -> str:
    """The script counts of both responses. All counts are listed, also those
    that are 0 in both: the annotator then knows what was counted. Counts other
    than the length are also given per 100 words, so that responses of different
    length can be compared."""
    lines = []
    for name, count in COUNTS:
        a, b = count(response_a), count(response_b)
        if name not in _NO_RATE:
            a, b = _with_rate(a, response_a), _with_rate(b, response_b)
        lines.append(f"- {name}: A {a}, B {b}")
    return "\n".join(lines)


def traits_for(principles: list[str]) -> list[dict]:
    """The trait of each principle: the trait of the "v2" set with that
    instruction, or (e.g. for custom principles) a trait with only the
    instruction and a general relevance rule."""
    by_instruction = {trait["instruction"]: trait for trait in load_traits_v2()}
    return [
        by_instruction.get(
            principle,
            {
                "name": "-",
                "instruction": principle,
                "relevant_if_either_response": DEFAULT_RELEVANCE_RULE,
            },
        )
        for principle in principles
    ]


# Added to the rule of a trait with "marks": "all" (a trait of the whole response)
MARK_ALL_RULE = '. Always mark with "*", never with quotes'


def trait_lines(traits: list[dict], first_id: int = 1) -> str:
    """The traits as lines of the prompt: id | name | instruction | rule | example."""
    lines = []
    for i, trait in enumerate(traits, first_id):
        instruction = trait["instruction"]
        if instruction.startswith(PREFIX):
            instruction = instruction[len(PREFIX) :]
        example = trait.get("example") or {}
        rule = trait.get("relevant_if_either_response", "")
        if trait.get("marks") == "all":
            rule += MARK_ALL_RULE
        line = (
            f"{i} | {trait['name']} | {instruction} | "
            f"{rule} | "
            f"{example.get('trait', '')} / {example.get('not_trait', '')}"
        )
        lines.append(line.replace("\n", "\\n"))
    return "\n".join(lines)


def _read_template() -> tuple[str, str]:
    """The system prompt and the template of the user message, from the ChatML
    template file (same format as the v1 prompt)."""
    system, user = prompt_to_chatml(load_prompt_template("v2"))
    assert (system["role"], user["role"]) == ("system", "user")
    return system["content"], user["content"] + "\n"


SYSTEM_PROMPT = _read_template()[0]


def _template() -> str:
    return _read_template()[1]


def render(
    prompt: str,
    response_a: str,
    response_b: str,
    traits: list[dict],
    confidence: bool = True,
    reason: bool = True,
    first_id: int = 1,
    keep_markers: bool = False,
    none_reason: str = "unsure",
) -> str:
    """The annotation prompt of one pair of responses.

    Args:
        confidence, reason: Ask for a confidence / a one-sentence reason per
            relevant trait.
        first_id: Id of the first trait, for prompts with a part of the traits.
        keep_markers: Keep the lines that mark where a cache breakpoint can go.
        none_reason: With confidence and reason: when a "not relevant" vote
            gets a reason, "unsure" (confidence not high) or "always".
    """
    template = _template()
    if not keep_markers:
        template = template.replace(CACHE_MARK, "")
    # Optional blocks of the template: "<<if name>>" ... "<<end>>", on own lines
    switches = {"confidence": confidence, "reason": reason}
    template = re.sub(
        r"<<if (\w+)>>\n(.*?)<<end>>\n",
        lambda m: m.group(2) if switches[m.group(1)] else "",
        template,
        flags=re.S,
    )
    ex1 = ["A", "*", []]
    ex3 = [
        "Both",
        ["first words with [[the marked part]] inside", "a second quote of some words"],
        ["one quote from response B"],
    ]
    ex4 = ["B", [], ["a quote from response B"]]  # marks A stay first
    ex2 = "None"
    if confidence:
        ex1, ex3, ex4 = ex1 + ["high"], ex3 + ["low"], ex4 + ["medium"]
        ex2 = ["None", "high"]
    ex5 = None
    if reason:
        ex1 = ex1 + ["A is about twice as long."]
        if confidence:  # not relevant, but unsure: with a reason
            ex5 = ["None", "low", "B has only one weak instance."]
            if none_reason == "always":
                ex2 = ex2 + ["Neither response has one."]
        ex3 = ex3 + ["Each has a few; counts are close."]
        ex4 = ex4 + ["Only B has one."]
    example = {
        str(first_id): ex1,
        str(first_id + 1): ex2,
        str(first_id + 2): ex3,
        str(first_id + 3): ex4,
    }
    if ex5 is not None:
        example[str(first_id + 4)] = ex5
    fill = {
        "n_traits": str(len(traits)),
        "none_form": (
            '["None", confidence]'
            + (
                (
                    ', or ["None", confidence, reason] if confidence is not "high"'
                    if none_reason == "unsure"
                    else ""
                )
                if reason
                else ""
            )
            if none_reason == "unsure" or not reason
            else '["None", confidence, reason]' if confidence else '"None"'
        ),
        "confidence_item": ", confidence" if confidence else "",
        "reason_item": ", reason" if reason else "",
        "example": json.dumps(example, ensure_ascii=False),
        "trait_lines": trait_lines(traits, first_id),
        "counts": counts(response_a, response_b),
        "prompt": prompt,
        "response_a": response_a,
        "response_b": response_b,
    }
    # A single pass, so that braces inside the responses are never read as fields
    return re.sub(
        r"\{(" + "|".join(fill) + r")\}", lambda m: fill[m.group(1)], template
    )


def get_messages(
    prompt: str,
    response_a: str,
    response_b: str,
    traits: list[dict],
    first_id: int = 1,
) -> list[dict]:
    """Messages of the LLM call (OpenAI format) annotating one pair."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": render(
                prompt, response_a, response_b, traits, first_id=first_id
            ),
        },
    ]


def parse_reply(content: str) -> dict:
    """The JSON object of an annotator's reply (text around it and a Markdown
    code fence are ignored).

    Raises:
        ValueError: The reply has no JSON object.
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object found")
    reply = json.loads(text[start : end + 1])
    if not isinstance(reply, dict):
        raise ValueError("not a JSON object")
    return reply


def strip_marks(quote: str) -> str:
    """A quote without the double square brackets around its marked part."""
    return quote.replace("[[", "").replace("]]", "")


_TYPOGRAPHY = {
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "—": "-",
    "–": "-",
    "‑": "-",
    "\u00a0": " ",
    "\u202f": " ",
}
_EDGE = " .,;:!?\"'()[]-|>…"


def _normalise(text: str) -> tuple[str, list[int]]:
    """(normalised text, for each of its characters the index in `text`).
    Normalised: straight quotes and hyphens, no * _ ` #, lower case, runs of
    spaces as one space. Line breaks are kept."""
    out, index = [], []
    for i, char in enumerate(text):
        char = _TYPOGRAPHY.get(char, char)
        if char in "*_`#":
            continue
        if char in " \t":
            if not out or out[-1] in " \n":
                continue
            char = " "
        elif char == "\n":
            while out and out[-1] == " ":
                out.pop()
                index.pop()
        # (a character can become several in lower case, e.g. "İ")
        for lowered in char.lower():
            out.append(lowered)
            index.append(i)
    return "".join(out), index


def _starts(needle: str, text: str) -> list[int]:
    """Where `needle` starts in `text` (occurrences that do not overlap)."""
    starts, at = [], text.find(needle)
    while at >= 0:
        starts.append(at)
        at = text.find(needle, at + len(needle))
    return starts


def locate(
    quote: str, text: str, skip: frozenset[int] = frozenset()
) -> tuple[int, int, str] | None:
    """Where a quote is in a response: (start, end, how), or None.

    how: "exact"; "normalised" (differs only in Markdown markers, case, spacing,
    quote or dash style); "edge" (also a list marker, quotation marks or
    punctuation at the ends; only for quotes of three or more words). Never
    fuzzy: every letter and digit of the quote must be in the text, in order, on
    one line.

    A quote that is in the text more than once is taken where it is a whole line
    (a "---" divider line, not the "---" of a table's separator row), else at
    its first place. skip: starts already taken by the same quote, so that a
    quote given several times gets one place after another (the first place
    again once none is left)."""
    plain = strip_marks(quote)
    if "\n" in plain.strip():
        return None
    starts = _starts(plain, text) if plain.strip() else []
    if starts:

        def whole_line(start: int) -> bool:
            line_start = text.rfind("\n", 0, start) + 1
            line_end = text.find("\n", start)
            line = text[line_start : line_end if line_end >= 0 else len(text)]
            return line.strip() == plain.strip()

        ordered = sorted(starts, key=lambda start: not whole_line(start))
        start = next((s for s in ordered if s not in skip), ordered[0])
        return start, start + len(plain), "exact"
    normalised_text, index = _normalise(text)
    normalised_quote = _normalise(plain)[0].strip()
    candidates = [(normalised_quote, "normalised")]
    core = re.sub(r"^(?:[-•]|\d+[.)])\s+", "", normalised_quote).strip(_EDGE)
    if core != normalised_quote and len(core.split()) >= 3:
        candidates.append((core, "edge"))
    for candidate, how in candidates:
        if not re.search(r"\w", candidate):
            continue
        starts = _starts(candidate, normalised_text)
        if starts:
            start = next((s for s in starts if index[s] not in skip), starts[0])
            return index[start], index[start + len(candidate) - 1] + 1, how
    return None


def _resolve_marks(marks, text: str, other_text: str):
    """The marks of one response: "*", or a list of
    {"quote", "status", "start", "end"}. status is "exact", "normalised", "edge",
    "other_response" (not in its own response but in the other one) or
    "not_found"; start and end are None for the last two."""
    if marks == "*":
        return "*"
    if not isinstance(marks, list):
        return []
    quotes = [q for q in marks if isinstance(q, str) and q.strip() not in ("", "[]")]
    if quotes and all(q.strip() in ("*", "[[*]]") for q in quotes):
        return "*"
    resolved, taken = [], {}  # taken: the starts each quote already has
    for quote in quotes:
        hit = locate(quote, text, frozenset(taken.get(quote, ())))
        if hit:
            start, end, status = hit
            taken.setdefault(quote, set()).add(start)
        else:
            start = end = None
            other = locate(quote, other_text)
            in_other = other and (
                other[2] == "exact" or len(strip_marks(quote).split()) >= 3
            )
            status = "other_response" if in_other else "not_found"
        resolved.append({"quote": quote, "status": status, "start": start, "end": end})
    return resolved


def parse_votes(
    content: str,
    num_traits: int,
    response_a: str,
    response_b: str,
    first_id: int = 1,
    traits: list[dict] | None = None,
) -> list[dict]:
    """The votes of an annotator's reply, one per trait of the prompt (in its
    order): {"vote", "confidence", "marks", "reason"}.

    traits: the traits of the prompt, if known. For a trait with "marks": "all",
    the marks of a voted response are "*" and those of the other one [],
    whatever the reply has.

    vote: "A", "B", "Both", None (trait not relevant) or "invalid" (the trait is
    missing from the reply, or its entry is not "None", ["None", confidence] or
    a list of a vote and the marks of both responses). confidence: "high",
    "medium", "low" or None. marks: {"A": …, "B": …} (see `_resolve_marks`), None
    unless the vote is for a response. reason: what decided the vote (the first
    other text after the marks, or after the confidence of a "None"), or None. Votes are never
    changed by the marks: quotes that are not found are only labelled.

    Raises:
        ValueError: The reply has no JSON object.
    """
    reply = parse_reply(content)
    votes = []
    for trait_id in range(first_id, first_id + num_traits):
        entry = reply.get(str(trait_id), INVALID)
        vote = {"vote": INVALID, "confidence": None, "marks": None, "reason": None}
        if entry is None or entry == "None":
            vote["vote"] = None
        elif isinstance(entry, list) and entry and entry[0] in ("None", None):
            # (not relevant, with a confidence, and a reason if unsure)
            vote["vote"] = None
            confidence = [item for item in entry[1:] if item in CONFIDENCES]
            vote["confidence"] = confidence[0] if confidence else None
            reasons = [
                item.strip()
                for item in entry[1:]
                if isinstance(item, str) and item not in CONFIDENCES and item.strip()
            ]
            vote["reason"] = reasons[0] if reasons else None
        elif isinstance(entry, list) and len(entry) >= 3 and entry[0] in VOTES:
            vote["vote"] = entry[0]
            vote["marks"] = {
                "A": _resolve_marks(entry[1], response_a, response_b),
                "B": _resolve_marks(entry[2], response_b, response_a),
            }
            trait = traits[trait_id - first_id] if traits else {}
            if trait.get("marks") == "all":
                vote["marks"] = {
                    side: "*" if entry[0] in (side, "Both") else [] for side in "AB"
                }
            confidence = [item for item in entry[3:] if item in CONFIDENCES]
            vote["confidence"] = confidence[0] if confidence else None
            reasons = [
                item.strip()
                for item in entry[3:]
                if isinstance(item, str) and item not in CONFIDENCES and item.strip()
            ]
            vote["reason"] = reasons[0] if reasons else None
        votes.append(vote)
    return votes
