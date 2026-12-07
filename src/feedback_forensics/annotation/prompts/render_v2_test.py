"""Tests for the "v2" annotation prompt: rendering, parsing of answers, and
annotation with it (against a mock LLM API)."""

import ast
import json

import pandas as pd
import pytest

from feedback_forensics.data.ap_format import (
    add_vote_details,
    check_annotated_pairs,
    get_annotation_settings,
    vote_to_annotation,
)
from feedback_forensics.annotation import annotate_dataset, get_default_principles
from feedback_forensics.annotation.prompts import render_v2
from feedback_forensics.annotation.mock_api import (
    MALFORMED_RANGE,
    MISSING,
    MOCK_REASON,
    TRUNCATED_RANGE,
    _h,
    mock_quote,
    mock_vote_value,
    pair_key,
)
from feedback_forensics.annotation.prompts.utils import load_prompt_template
from feedback_forensics.annotation.traits import load_traits_v2
from feedback_forensics.annotation.testutils import MOCK_MODEL, make_pairs_df
from feedback_forensics.annotation.voting import (
    INVALID_VOTE,
    POSITION_INCONSISTENT_VOTE,
    VotingConfig,
    combine_position_votes,
    get_preferred_text,
    get_rejected_text,
)

CUSTOM_PRINCIPLE = "Select the response that sounds more like a pirate"


def test_traits_of_principles():
    v2 = get_default_principles("v2")
    traits = render_v2.traits_for(v2 + [CUSTOM_PRINCIPLE])
    assert traits[:-1] == load_traits_v2()
    assert all(
        trait["name"] and trait["relevant_if_either_response"] and trait["example"]
        for trait in traits[:-1]
    )
    # Not a trait of the set: only the instruction, with a general rule
    assert traits[-1] == {
        "name": "-",
        "instruction": CUSTOM_PRINCIPLE,
        "relevant_if_either_response": render_v2.DEFAULT_RELEVANCE_RULE,
    }


def test_render():
    traits = render_v2.traits_for(
        ["Select the response that is more verbose", CUSTOM_PRINCIPLE]
    )
    response_a = "Sure! Use {prompt} and {counts} here.\n\n- one\n- two"
    response_b = "No — it's **not** possible."
    text = render_v2.render("What is {response_b}?", response_a, response_b, traits)

    assert text.startswith("Compare two AI responses, A and B, on 2 behavioural traits")
    assert "<<cache>>" not in text and "<!--" not in text
    assert (
        "\n1 | Verbosity | is more verbose | clearly uses more words than the other. "
        'Always mark with "*", never with quotes '
        "| The capital of France is Paris / Paris\n"
        "2 | - | sounds more like a pirate | "
        f"{render_v2.DEFAULT_RELEVANCE_RULE} |  / \n## User prompt\n"
    ) in text
    # Braces in the prompt and responses are not filled in
    assert "<user_prompt>\nWhat is {response_b}?\n</user_prompt>" in text
    assert f"<response_a>\n{response_a}\n</response_a>" in text
    assert f"<response_b>\n{response_b}\n</response_b>" in text
    # Order for prompt caching: traits, user prompt, response A, response B, counts
    positions = [
        text.index(part)
        for part in ("## Traits", "## User prompt", "## Response A", "## Response B")
    ]
    assert positions == sorted(positions) and text.index("## Counts") > positions[-1]
    # All script counts are listed, also those that are 0 in both responses
    assert text.endswith(
        "- words: A 10, B 5\n"
        "- sentences in prose (rough): A 2, B 1\n"
        "- Markdown headings: A 0, B 0\n"
        "- lines of only bold text (possible headings): A 0, B 0\n"
        "- numbered list items: A 0, B 0\n"
        "- bullet items: A 2 (20.0 per 100 words), B 0\n"
        "- bullet or numbered items that start with a bold label: A 0, B 0\n"
        "- tables: A 0, B 0\n"
        "- table rows: A 0, B 0\n"
        "- fenced code blocks: A 0, B 0\n"
        "- divider lines: A 0, B 0\n"
        "- bold spans (**…**): A 0, B 1 (20.0 per 100 words)\n"
        "- italic spans (*…* or _…_): A 0, B 0\n"
        "- LaTeX expressions ($…$, \\(…\\), \\[…\\]): A 0, B 0\n"
        "- em dashes (—): A 0, B 1 (20.0 per 100 words)\n"
        "- emoji: A 0, B 0\n"
        "- question marks outside code: A 0, B 0\n"
        "- exclamation marks outside code: A 1 (10.0 per 100 words), B 0\n"
        "- contractions (it's, don't, …): A 0, B 1 (20.0 per 100 words)\n"
    )
    assert "not listed" not in text
    # A confidence and a reason are asked for
    assert (
        'Not relevant: `["None", confidence], or ["None", confidence, reason] if '
        'confidence is not "high"`. '
        "Relevant: `[vote, marks A, marks B, confidence, reason]`"
    ) in text
    assert '"45": ["None", "low", "B has only one weak instance."]' in render_v2.render(
        "p", "a", "b", traits, first_id=41
    )
    assert "reason: one sentence" in text
    without = render_v2.render("p", "a", "b", traits, reason=False)
    assert "Relevant: `[vote, marks A, marks B, confidence]`" in without
    assert 'Not relevant: `["None", confidence]`.' in without
    assert "reason:" not in without

    # A part of the traits: ids continue, also in the example of the output
    text = render_v2.render("p", "a", "b", traits, first_id=41)
    assert "\n41 | Verbosity |" in text and "\n42 | - |" in text
    assert (
        'Example: `{"41": ["A", "*", [], "high", "A is about twice as long."], '
        '"42": ["None", "high"], "43":'
    ) in text

    messages = render_v2.get_messages("p", "a", "b", traits)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == render_v2.SYSTEM_PROMPT
    assert messages[1]["content"] == render_v2.render("p", "a", "b", traits)


def test_parse_votes():
    response_a = "Great question! The **quick** brown fox.\nIt’s a “fox”."
    response_b = "A fox is an animal.\n- First, it runs fast."
    reply = {
        "1": "None",
        "2": ["A", "*", [], "high", " A is twice as long. "],
        "3": [
            "Both",
            [
                "Great [[question]]!",  # exact (brackets mark a part)
                "the quick brown fox",  # differs in Markdown markers and case
                'It\'s a "fox"',  # differs in quote style
                "is an animal",  # of the other response
                "a cat",  # nowhere
            ],
            ["*"],
            "low",
        ],
        "4": ["B", [], ["First, it runs fast.", "A fox\nis"], "medium"],
        "5": ["C", [], [], "high"],  # unknown vote
        "6": "Both",  # no marks
        "7": [
            "None",
            "low",
            "Only one weak instance.",
        ],  # not relevant, unsure: a reason
        # 8 is missing
        "9": None,
        "10": ["A", ["Great question!"], []],  # no confidence
    }
    votes = render_v2.parse_votes(
        f"```json\n{json.dumps(reply)}\n```", 10, response_a, response_b
    )
    assert [v["vote"] for v in votes] == [
        None,
        "A",
        "Both",
        "B",
        "invalid",
        "invalid",
        None,
        "invalid",
        None,
        "A",
    ]
    assert [v["confidence"] for v in votes] == [
        None,
        "high",
        "low",
        "medium",
        None,
        None,
        "low",
        None,
        None,
        None,
    ]
    # The reason of a vote, if given (not a confidence); also for an unsure "None"
    reasons = [None, "A is twice as long."] + [None] * 4 + ["Only one weak instance."]
    assert [v["reason"] for v in votes] == reasons + [None] * 3
    assert votes[0]["marks"] is None and votes[4]["marks"] is None
    assert votes[1]["marks"] == {"A": "*", "B": []}
    marks = votes[2]["marks"]
    assert marks["B"] == "*"
    assert [(m["status"], m["start"], m["end"]) for m in marks["A"]] == [
        ("exact", 0, 15),
        ("normalised", 16, 39),
        ("normalised", 41, 53),
        ("other_response", None, None),
        ("not_found", None, None),
    ]
    assert response_a[16:39] == "The **quick** brown fox"
    assert response_a[41:53] == "It’s a “fox”"
    assert marks["A"][0]["quote"] == "Great [[question]]!"
    assert [m["status"] for m in votes[3]["marks"]["B"]] == ["exact", "not_found"]

    # Ids of a prompt with a part of the traits
    votes = render_v2.parse_votes(
        '{"41": "None", "42": ["B", [], "*"]}', 2, "a", "b", 41
    )
    assert [v["vote"] for v in votes] == [None, "B"]

    for content in ("Sorry, I cannot help.", '["A"]', '{"1": ["A", "*", []'):
        with pytest.raises(ValueError):
            render_v2.parse_votes(content, 1, "a", "b")


def expected_order_vote(principle, preferred, rejected, preferred_first, bias=False):
    """Vote (relative to preferred) that the pipeline must derive from the mock's
    answer to the "v2" prompt."""
    if _h(pair_key(preferred, rejected)) % 100 in (*MALFORMED_RANGE, *TRUNCATED_RANGE):
        return INVALID_VOTE
    sample_a, sample_b = (
        (preferred, rejected) if preferred_first else (rejected, preferred)
    )
    raw = mock_vote_value(principle, sample_a, sample_b, bias)
    if raw is MISSING or raw in ("C", "neither"):
        return INVALID_VOTE
    if raw in ("None", "Both"):
        return None if raw == "None" else "Both"
    return (sample_a if raw == "A" else sample_b) == preferred


def expected_details(vote, preferred, rejected, principle):
    if vote is None:
        return {"confidence": "medium"}  # not relevant: no marks

    def quote(text):
        if render_v2.traits_for([principle])[0].get("marks") == "all":
            return "*"  # (whatever the reply quotes)
        quoted = mock_quote(text)
        return [{"quote": quoted, "status": "exact", "start": 0, "end": len(quoted)}]

    if vote == "Both":
        marks = {"preferred": quote(preferred), "rejected": quote(rejected)}
        return {"confidence": "low", "marks": marks, "reason": MOCK_REASON}
    if vote is True:
        marks = {"preferred": quote(preferred), "rejected": []}
    else:
        marks = {"preferred": [], "rejected": quote(rejected)}
    return {"confidence": "high", "marks": marks, "reason": MOCK_REASON}


def read_results(output_dir):
    """(votes, annotated dataset, annotator id of each principle)"""
    results = output_dir / "results"
    votes = pd.read_csv(results / "040_votes_per_comparison.csv")
    votes = {
        row["index"]: ast.literal_eval(row["votes"]) for _, row in votes.iterrows()
    }
    with open(results / "070_annotations_train_ap.json", encoding="utf-8") as f:
        ap = json.load(f)
    assert check_annotated_pairs(ap) == []
    ids = {
        annotator["description"]: annotator_id
        for annotator_id, annotator in ap["annotators"].items()
        if annotator["type"] == "principle"
    }
    return votes, ap, ids


def test_annotation_with_trait_prompt(tmp_path, mock_llm_server):
    """The default: the "v2" prompt with the principles in the given order, the
    votes of the mock, and confidence and marks of the votes for a response."""
    server = mock_llm_server()
    df = make_pairs_df(30, with_prompt=True, seed="t")
    df.to_csv(tmp_path / "data.csv", index=False)
    principles = get_default_principles() + [CUSTOM_PRINCIPLE]
    output_dir = tmp_path / "out"
    # (41 traits: above the default of 40 per call, which would split each pair)
    annotate_dataset(
        tmp_path / "data.csv",
        principles,
        MOCK_MODEL,
        output_dir,
        max_principles_per_prompt=50,
    )

    traits = render_v2.traits_for(principles)
    assert len(server.distinct_requests) == len(df)
    for request in server.distinct_requests:
        assert request["max_tokens"] == 12000
        system, user = request["messages"]
        assert system["content"] == render_v2.SYSTEM_PROMPT
        assert render_v2.trait_lines(traits) in user["content"]
        assert user["content"].count("Prompt number t") == 1

    votes, ap, ids = read_results(output_dir)
    assert ap["metadata"]["version"] == "2.1"
    assert ap["metadata"]["annotation_configs"] == {
        "annotator": {
            "annotator_model": MOCK_MODEL,
            "position_debias": False,
            "max_output_tokens": 12000,
            "reasoning_effort": None,
            "prompt_version": "v2",
            # What the prompt states besides the traits
            "prompt_template": load_prompt_template("v2"),
            "prompt_counts": [label for label, _ in render_v2.COUNTS],
        }
    }
    # Readable annotator ids: name of the trait (or start of the principle) and
    # name of the config. Traits have the relevance rule and example of the prompt
    verbosity = next(t for t in load_traits_v2() if t["name"] == "Verbosity")
    assert ap["annotators"]["verbosity-annotator"] == {
        "name": "Verbosity",
        "description": "Select the response that is more verbose",
        "type": "principle",
        "config": "annotator",
        "relevant_if_either_response": verbosity["relevant_if_either_response"],
        "example": verbosity["example"],
    }
    assert ids[CUSTOM_PRINCIPLE] == "sounds-more-like-a-pirate-annotator"
    custom = ap["annotators"][ids[CUSTOM_PRINCIPLE]]
    assert "name" not in custom and "example" not in custom
    # (a principle that is not a trait: the general rule the prompt gives it)
    assert custom["relevant_if_either_response"] == render_v2.DEFAULT_RELEVANCE_RULE
    assert len(ids) == len(principles)

    seen = set()
    for (idx, row), comparison in zip(df.iterrows(), ap["comparisons"]):
        preferred, rejected = get_preferred_text(row), get_rejected_text(row)
        reference = "a" if row["preferred_text"] == "text_a" else "b"
        assert comparison["response_" + reference]["text"] == preferred
        assert "per_order" not in str(comparison["annotations"])
        has_answer = False
        for key, principle in enumerate(principles):
            expected = expected_order_vote(principle, preferred, rejected, True)
            assert votes[idx][key] == expected, (idx, principle)
            seen.add(str(expected))
            has_answer = has_answer or expected != INVALID_VOTE
            annotation = vote_to_annotation(expected, reference)
            if expected is None:
                # Not relevant: the confidence, no marks
                annotation = {**annotation, "confidence": "medium"}
                assert annotation == {
                    "pref": None,
                    "no_pref_reason": "not_applicable",
                    "confidence": "medium",
                }
            elif expected in (True, False, "Both"):
                add_vote_details(
                    annotation,
                    reference,
                    details=expected_details(expected, preferred, rejected, principle),
                )
                assert set(annotation) - {"no_pref_reason"} == {
                    "pref",
                    "confidence",
                    "marks",
                    "reason",
                }
                assert annotation["reason"] == MOCK_REASON
            actual = dict(comparison["annotations"][ids[principle]])
            # The order shown (which a reason's "A" and "B" refer to), if there are details
            order = actual.pop("order", None)
            assert order in ("a_first", "b_first") or (
                order is None and set(actual) <= {"pref", "no_pref_reason"}
            )
            assert actual == annotation
        if has_answer:
            # Tokens and cost of the call that gave the votes
            usage = comparison["metadata"]["annotation"]["usage"]["annotator"]
            assert usage["calls"] == 1 and usage["cost_usd"] > 0
            assert usage["input_tokens"] > usage["output_tokens"] > 0
        else:
            assert "annotation" not in comparison.get("metadata", {})
    assert seen == {"True", "False", "Both", "None", INVALID_VOTE}
    # A vote for the preferred response: its quote, at its place in the text
    annotation = next(
        a
        for c in ap["comparisons"]
        for a in c["annotations"].values()
        if a.get("confidence") == "high" and a["marks"]["b"] == []
    )
    assert annotation["marks"]["a"][0].keys() == {"quote", "status", "start", "end"}

    # The former prompt: no confidence or marks
    annotate_dataset(
        tmp_path / "data.csv", principles, MOCK_MODEL, output_dir, prompt_version="v1"
    )
    _, ap, _ = read_results(output_dir)
    annotation = get_annotation_settings(ap)
    assert "prompt_version" not in annotation
    assert annotation["max_output_tokens"] == 3000
    assert "marks" not in str(ap["comparisons"])


def test_trait_prompt_in_parts_and_both_orders(tmp_path, mock_llm_server):
    """More principles than fit a prompt: the ids continue in the next prompt.
    With position debiasing, the annotation of each response order is kept."""
    server = mock_llm_server(position_bias=True)
    df = make_pairs_df(20, with_prompt=True, seed="q")
    df.to_csv(tmp_path / "data.csv", index=False)
    principles = get_default_principles()[:5]
    output_dir = tmp_path / "out"
    annotate_dataset(
        tmp_path / "data.csv",
        principles,
        MOCK_MODEL,
        output_dir,
        position_debias=True,
        max_principles_per_prompt=3,
    )
    traits = render_v2.traits_for(principles)
    parts = (
        render_v2.trait_lines(traits[:3]),
        render_v2.trait_lines(traits[3:], first_id=4),
    )
    contents = [r["messages"][1]["content"] for r in server.distinct_requests]
    assert len(contents) == 2 * 2 * len(df)
    for part in parts:
        assert sum(f"\n\n{part}\n## User prompt" in c for c in contents) == 2 * len(df)

    votes, ap, ids = read_results(output_dir)
    seen = set()
    for (idx, row), comparison in zip(df.iterrows(), ap["comparisons"]):
        preferred, rejected = get_preferred_text(row), get_rejected_text(row)
        reference = "a" if row["preferred_text"] == "text_a" else "b"
        for key, principle in enumerate(principles):
            per_order = {
                order: expected_order_vote(
                    principle, preferred, rejected, order == "preferred_first", True
                )
                for order in ("preferred_first", "rejected_first")
            }
            combined = combine_position_votes(*per_order.values())
            assert votes[idx][key] == combined
            expected = add_vote_details(
                vote_to_annotation(combined, reference),
                reference,
                votes_per_order=per_order,
                details_per_order={
                    order: expected_details(vote, preferred, rejected, principle)
                    for order, vote in per_order.items()
                    if vote != INVALID_VOTE
                },
            )
            annotation = comparison["annotations"][ids[principle]]
            assert annotation == expected
            assert set(annotation["per_order"]) == {"a_first", "b_first"}
            # The order in which response a was shown first
            a_first = "preferred_first" if reference == "a" else "rejected_first"
            assert (
                annotation["per_order"]["a_first"]["pref"]
                == vote_to_annotation(per_order[a_first], reference)["pref"]
            )
            seen.add(annotation.get("no_pref_reason", "pref"))
            assert "reason" not in annotation  # only per order
            if combined in (True, False):
                assert annotation["confidence"] == "high"  # as in both orders
                assert annotation["per_order"]["a_first"]["reason"] == MOCK_REASON
                assert (
                    annotation["marks"] == annotation["per_order"]["a_first"]["marks"]
                )
            elif combined is None:
                assert (
                    annotation["confidence"] == "medium" and "marks" not in annotation
                )
            elif combined in (POSITION_INCONSISTENT_VOTE, INVALID_VOTE):
                assert "confidence" not in annotation
        usage = comparison.get("annotation_usage", {}).get("annotator")
        assert usage is None or 1 <= usage["calls"] <= 4  # 2 parts, 2 orders
    assert {"pref", "not_applicable", "position_inconsistent"} <= seen


def test_voting_config_prompt_version():
    assert VotingConfig(model=MOCK_MODEL).prompt_version == "v2"
    assert VotingConfig(model=MOCK_MODEL).max_output_tokens == 12000
    assert VotingConfig(model=MOCK_MODEL, prompt_version="v1").max_output_tokens == 3000
    assert (
        VotingConfig(model=MOCK_MODEL, max_output_tokens=500).max_output_tokens == 500
    )
    with pytest.raises(ValueError, match="Unknown prompt version"):
        VotingConfig(model=MOCK_MODEL, prompt_version="v3")


def test_locate_with_characters_that_change_length_in_lower_case():
    """ "İ" becomes two characters in lower case: positions after it must still be
    those of the original text, and a quote at the end must be found."""
    text = "İstanbul is a *big* city in **Turkey**"
    start, end, status = render_v2.locate("is a big city", text)
    assert (text[start:end], status) == ("is a *big* city", "normalised")
    start, end, status = render_v2.locate("city in turkey", text)
    assert (text[start:end], status) == ("city in **Turkey", "normalised")
    start, end, status = render_v2.locate("i̇stanbul is", text)
    assert (text[start:end], status) == ("İstanbul is", "normalised")
    votes = render_v2.parse_votes(
        '{"1": ["A", ["city in turkey"], [], "high"]}', 1, text, "other"
    )
    assert votes[0]["vote"] == "A"
    assert votes[0]["marks"]["A"][0]["status"] == "normalised"


def test_repeated_rows_keep_vote_and_details_of_one_call():
    """Rows with the same texts and prompt have the same vote hashes and can be
    two calls (other response order) with other answers: the details and the
    usage of a vote are those of the call the vote is from, never of the other."""
    from feedback_forensics.annotation.router_voting import _record_votes
    from feedback_forensics.annotation.voting import _VoteRequest

    hashes = {"principle one": "h1", "principle two": "h2"}
    first = _VoteRequest("preferred", "rejected", False, hashes, "prompt")
    second = _VoteRequest("preferred", "rejected", True, hashes, "prompt")
    marks = {"confidence": "high", "marks": {"preferred": "*", "rejected": []}}
    votes, details, calls = {}, {}, {}
    _record_votes(
        first,
        {"principle one": True, "principle two": True},
        {"principle one": marks, "principle two": marks},
        ("call 1", "usage 1"),
        votes,
        details,
        calls,
    )
    assert details == {"h1": marks, "h2": marks}
    # The other order: not relevant for one principle, no answer for the other
    _record_votes(first, {"principle one": None}, {}, None, votes, details, calls)
    assert votes == {"h1": None, "h2": INVALID_VOTE}
    assert details == {} and calls == {}
    _record_votes(
        second,
        {"principle one": False},
        {"principle one": marks},
        ("call 2", "u"),
        votes,
        details,
        calls,
    )
    assert votes == {"h1": False, "h2": INVALID_VOTE}
    assert details == {"h1": marks}
    assert calls == {"h1": ("call 2", "u"), "h2": ("call 2", "u")}


def test_mark_all_trait():
    """A trait with "marks": "all" asks for "*" and gets it for a voted response."""
    traits = [
        {"name": "Verbosity", "instruction": "x", "marks": "all"},
        {"name": "Other", "instruction": "y"},
    ]
    lines = render_v2.trait_lines(traits).split("\n")
    assert render_v2.MARK_ALL_RULE in lines[0]
    assert render_v2.MARK_ALL_RULE not in lines[1]
    reply = {
        "1": ["B", ["one two"], []],
        "2": ["B", ["one two"], []],
        "3": ["Both", [], "*"],
    }
    votes = render_v2.parse_votes(
        json.dumps(reply), 3, "one two", "three", traits=traits + [traits[0]]
    )
    assert votes[0]["marks"] == {"A": [], "B": "*"}
    assert votes[1]["marks"]["A"][0]["status"] == "exact"
    assert votes[2]["marks"] == {"A": "*", "B": "*"}


def test_locate_prefers_whole_lines_and_moves_on_for_repeated_quotes():
    text = "| a | b |\n|---|---|\n| 1 | 2 |\n\n---\n\nMore.\n\n---\nEnd — or so."
    first, second = text.index("\n---\n") + 1, text.rindex("---")
    assert render_v2.locate("---", text) == (first, first + 3, "exact")
    marks = render_v2._resolve_marks(["---", "---", "---"], text, "")
    # (two divider lines, then the separator row of the table)
    assert [m["start"] for m in marks] == [first, second, text.index("---")]
    # a quote given more often than it occurs: its first place again
    assert [m["start"] for m in render_v2._resolve_marks(["More."] * 2, text, "")] == [
        text.index("More.")
    ] * 2
    # also for quotes that only match once normalised
    marks = render_v2._resolve_marks(
        ["the fox", "the fox"], "The **fox**. The fox.", ""
    )
    assert [m["start"] for m in marks] == [0, 13]
