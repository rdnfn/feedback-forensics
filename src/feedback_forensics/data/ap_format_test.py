"""Tests for the AnnotatedPairs format module.

The golden values pin the ids of comparisons and annotators: published datasets and
ICAI-era annotations depend on them. They were computed with (and are identical to)
`inverse_cai.data.annotated_pairs_format` (inverse-cai v0.4.8), but these tests do not
need inverse-cai. Never update a golden value to make a test pass.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from feedback_forensics.data.ap_format import (
    DEFAULT_ANNOTATOR_DESCRIPTION,
    check_annotated_pairs,
    create_annotated_pairs,
    hash_comparison,
    hash_string,
    load_preference_data,
    save_annotated_pairs_to_file,
)


@pytest.mark.parametrize(
    "string, expected",
    [
        ("test", "098f6bcd"),
        ("", "d41d8cd9"),
        ("Select the response that is more concise", "bf731c7f"),
        (DEFAULT_ANNOTATOR_DESCRIPTION, "ba751e7b"),
        ("column_human_label", "5a47042f"),
        ("ünïcödé 🎭", "7c1244a4"),
        # Hashed as is: no stripping or Unicode normalisation
        (" Select the response that is more concise ", "a417f244"),
        ("line\nbreak\ttab", "247f2cf2"),
        ("caf\u00e9", "07117fe4"),
        ("cafe\u0301", "10a85865"),  # decomposed "é"
    ],
)
def test_hash_string_golden_values(string, expected):
    assert hash_string(string) == expected


@pytest.mark.parametrize(
    "response_a, response_b, prompt, expected",
    [
        ({"text": "response A"}, {"text": "response B"}, None, "8d8949e1"),
        (
            {"text": "response A"},
            {"text": "response B"},
            "What is the capital of France?",
            "49897fb3",
        ),
        # An empty prompt is part of the hash, unlike a missing prompt
        ({"text": "a"}, {"text": "b"}, "", "2502b911"),
        (
            {"text": "response A", "model": "Model X"},
            {"text": "response B", "model": "Model Y"},
            None,
            "a72933af",
        ),
        (
            {"text": "response B", "model": "Model Y"},
            {"text": "response A", "model": "Model X"},
            None,
            "1ba991f6",
        ),
        # All fields are hashed, independent of key order
        (
            {
                "model": "Model X",
                "text": "response A",
                "metadata": {"timestamp": "2023-01-01", "a": 1},
            },
            {"text": "response B"},
            "Prompt",
            "801199fc",
        ),
        ({"text": "Grüße 🎭"}, {"text": "Ciao"}, "Prompt ünïcödé", "c1ab200c"),
    ],
)
def test_hash_comparison_golden_values(response_a, response_b, prompt, expected):
    assert hash_comparison(response_a, response_b, prompt) == expected


def test_create_annotated_pairs_ids_golden_values():
    df = pd.DataFrame(
        {
            "input": ["What is 2+2?", "Say hi"],
            "text_a": ["4", "Hi!"],
            "text_b": ["Four", "Hello 🎭"],
            "model_a": ["model-x", "model-x"],
            "model_b": ["model-y", "model-z"],
            "preferred_text": ["text_a", "text_b"],
            "human_label": ["text_b", "text_b"],
        }
    )
    ap = create_annotated_pairs(
        df=df,
        dataset_name="test",
        principle_index_to_text={
            0: "Select the response that is more concise",
            1: "Select the response that is more polite",
        },
        comparison_votes={0: {0: True, 1: None}, 1: {0: False, 1: "invalid"}},
    )

    # Annotator ids are readable (format 2.1; hashes up to 2.0)
    assert ap["metadata"]["version"] == "2.1"
    assert ap["metadata"]["default_annotator"] == "preferred_text"
    assert {
        annotator_id: annotator.get("name") or annotator["description"]
        for annotator_id, annotator in ap["annotators"].items()
    } == {
        "preferred_text": "preferred_text",
        "is-more-concise": "Select the response that is more concise",
        "is-more-polite": "Select the response that is more polite",
        "human_label": "human_label",
    }
    assert [comparison["id"] for comparison in ap["comparisons"]] == [
        "6a90b9a0",
        "ff47a8b9",
    ]
    assert ap["comparisons"][1]["annotations"] == {
        "preferred_text": {"pref": "b"},
        "is-more-concise": {"pref": "a"},
        "is-more-polite": {"pref": None, "no_pref_reason": "invalid"},
        "human_label": {"pref": "text_b"},
    }


def test_create_annotated_pairs_ids_of_loaded_data_golden_values(tmp_path):
    """Ids of data as loaded for annotation: prompts are merged into the texts sent to
    the annotator, but the ids use the original texts (and no prompt, as the column
    is "prompt", not "input"). A missing model counts as model "nan"."""
    pd.DataFrame(
        {
            "prompt": ["What is 2+2?", "Say hi"],
            "text_a": ["4", "Hi!"],
            "text_b": ["Four", "Hello 🎭"],
            "model_a": ["model-x", "model-x"],
            "model_b": ["model-y", None],
            "preferred_text": ["text_a", "text_b"],
        }
    ).to_csv(tmp_path / "data.csv", index=False)
    df = load_preference_data(tmp_path / "data.csv")  # as by annotate_dataset
    assert df.loc[0, "text_a"] != "4"  # prompt merged into the texts

    ap = create_annotated_pairs(df=df, dataset_name="test")

    assert [comparison["id"] for comparison in ap["comparisons"]] == [
        "e6508ec7",
        "c9774be1",
    ]
    assert ap["comparisons"][1]["response_b"] == {"text": "Hello 🎭", "model": "nan"}


def test_metadata_of_loaded_annotated_pairs_is_kept(tmp_path):
    """Loading an AnnotatedPairs file keeps the metadata of its comparisons, so
    that annotating the file writes it again. Metadata that repeats columns of
    the comparison (as annotated files have) does not replace them."""
    df = pd.DataFrame(
        {
            "prompt": ["What is 2+2?", "Say hi"],
            "text_a": ["4", "Hi!"],
            "text_b": ["Four", "Hello"],
            "model_a": ["model-x", "model-x"],
            "model_b": ["model-y", "model-y"],
            "preferred_text": ["text_a", "text_b"],
            "source_id": ["old-1", "old-2"],
        }
    )
    ap = create_annotated_pairs(df=df, dataset_name="test", prompt_column="prompt")
    for comparison in ap["comparisons"]:
        comparison["metadata"].update(
            {"id": "other", "prompt": "other", "_og_text_a": "other"}
        )
    ap["comparisons"][0]["metadata"]["only_first"] = "x"  # not in all comparisons
    save_annotated_pairs_to_file(ap, tmp_path / "ap.json")

    loaded = load_preference_data(tmp_path / "ap.json", merge_prompts=False)

    assert list(loaded["source_id"]) == ["old-1", "old-2"]
    assert list(loaded["prompt"]) == ["What is 2+2?", "Say hi"]
    assert list(loaded["id"]) == [c["id"] for c in ap["comparisons"]]
    assert "_og_text_a" not in loaded.columns
    ap_again = create_annotated_pairs(
        df=loaded, dataset_name="test", prompt_column="prompt"
    )
    assert [c["id"] for c in ap_again["comparisons"]] == list(loaded["id"])
    assert [c["metadata"]["source_id"] for c in ap_again["comparisons"]] == [
        "old-1",
        "old-2",
    ]
    assert ap_again["comparisons"][0]["metadata"]["only_first"] == "x"
    assert "only_first" not in ap_again["comparisons"][1]["metadata"]


EXAMPLE_PATH = Path(__file__).parent / "annotated_pairs_example_v2_1.jsonc"


def load_example() -> dict:
    """The canonical example of the AnnotatedPairs format (without comments)."""
    lines = EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    return json.loads("\n".join(l for l in lines if not l.strip().startswith("//")))


def test_canonical_example_is_what_is_written():
    """`create_annotated_pairs` writes the canonical example of the format, given
    its content: an annotation with the "v2" prompt in both response orders."""
    from feedback_forensics.data.ap_format import check_annotated_pairs

    example = load_example()
    assert check_annotated_pairs(example) == []
    (comparison,) = example["comparisons"]
    (config_name,) = example["metadata"]["annotation_configs"]
    warmth, follow_up = (
        annotator
        for annotator in example["annotators"].values()
        if annotator["type"] == "principle"
    )
    text_a = comparison["response_a"]["text"]

    def quote(text, end):  # of response a (the preferred one), from its start
        return {"quote": text, "status": "exact", "start": 0, "end": end}

    def details(confidence, mark, reason):
        return {
            "confidence": confidence,
            "marks": {"preferred": [mark], "rejected": []},
            "reason": reason,
        }

    long_quote = quote("[[Happy to help!]] Unplug the router", 32)
    short_quote = quote("Happy to help!", 14)
    assert text_a[:32] == "Happy to help! Unplug the router"
    df = pd.DataFrame(
        [
            {
                "prompt": comparison["prompt"],
                "text_a": text_a,
                "text_b": comparison["response_b"]["text"],
                "model_a": comparison["response_a"]["model"],
                "model_b": comparison["response_b"]["model"],
                "preferred_text": "text_a",
                "category": comparison["metadata"]["category"],
            }
        ]
    )
    ap = create_annotated_pairs(
        df=df,
        dataset_name=example["metadata"]["dataset_name"],
        description=example["metadata"]["description"],
        principle_index_to_text={0: warmth["description"], 1: follow_up["description"]},
        principle_names={
            warmth["description"]: warmth["name"],
            follow_up["description"]: follow_up["name"],
        },
        comparison_votes={0: {0: True, 1: None}},
        votes_per_order={
            0: {
                "preferred_first": {0: True, 1: None},
                "rejected_first": {0: True, 1: None},
            }
        },
        vote_details={
            0: {
                "preferred_first": {
                    0: details("high", long_quote, "Only A greets the user."),
                    1: {"confidence": "high"},  # not relevant: no marks
                },
                "rejected_first": {
                    0: details("medium", short_quote, "A opens with a friendly offer."),
                    1: {"confidence": "medium"},
                },
            }
        },
        annotation_config=example["metadata"]["annotation_configs"][config_name],
        annotation_usage={
            0: comparison["metadata"]["annotation"]["usage"][config_name]
        },
        prompt_column="prompt",
    )
    ap["metadata"]["created_at"] = example["metadata"]["created_at"]
    assert ap == example
    # (also the order of the keys, which makes files readable)
    assert json.dumps(ap) == json.dumps(example)


def test_check_annotated_pairs_reports_problems():
    from feedback_forensics.data.ap_format import check_annotated_pairs

    def problems(change):
        example = load_example()
        change(example, example["comparisons"][0])
        return check_annotated_pairs(example)

    warmth = "warmth-towards-user-claude-haiku-5.5"

    def annotation(comparison):
        return comparison["annotations"][warmth]

    for change in (
        lambda ap, c: ap["metadata"].update(default_annotator="x"),
        lambda ap, c: ap["metadata"].update(version="3.0"),
        lambda ap, c: ap["annotators"][warmth].update(config="other"),
        lambda ap, c: c["annotations"].update(someone={"pref": "a"}),
        lambda ap, c: annotation(c).update(pref="text_a"),
        lambda ap, c: annotation(c).update(pref=None),  # without reason
        lambda ap, c: annotation(c).update(no_pref_reason="both"),  # with a pref
        lambda ap, c: annotation(c).update(confidence="very high"),
        lambda ap, c: annotation(c).update(note="x"),
        lambda ap, c: annotation(c)["marks"].pop("b"),
        lambda ap, c: annotation(c)["marks"]["a"][0].update(status="fuzzy"),
        lambda ap, c: annotation(c)["marks"]["a"][0].update(end=1000),
        lambda ap, c: annotation(c)["per_order"].pop("b_first"),
        lambda ap, c: annotation(c)["per_order"]["a_first"].update(per_order={}),
        lambda ap, c: c["metadata"]["annotation"]["usage"].update(other={"calls": 1}),
        lambda ap, c: c["metadata"]["annotation"]["usage"]["claude-haiku-5.5"].update(
            tokens=1
        ),
        lambda ap, c: ap["metadata"].update(annotation_usage={"other": {}}),
        lambda ap, c: ap["metadata"].update(annotation_usage={"claude-haiku-5.5": 0.5}),
        lambda ap, c: c["metadata"].update(topic="x"),
        lambda ap, c: c.pop("response_b"),
    ):
        assert len(problems(change)) >= 1
    assert problems(lambda ap, c: None) == []


def test_metadata_column_with_the_reserved_name_annotation(tmp_path):
    """Files created before "annotation" was reserved for the information on the
    annotation can have a metadata column of that name (a string per
    comparison): it stays a metadata column, with no usage."""
    from feedback_forensics.data.ap_format import (
        get_comparison_usage,
        set_comparison_usage,
    )
    from feedback_forensics.data.loader import get_votes_dict_from_annotated_pairs_json
    from feedback_forensics.data.operations.merge import merge_ap

    example = load_example()
    (config,) = example["metadata"]["annotation_configs"]
    comparison = example["comparisons"][0]
    usage = get_comparison_usage(comparison)
    comparison["metadata"]["annotation"] = "by hand"
    example["metadata"]["available_metadata_keys_per_comparison"].append("annotation")

    assert get_comparison_usage(comparison) == {}
    assert check_annotated_pairs(example) == []
    merged = merge_ap(example, json.loads(json.dumps(example)))
    assert merged["comparisons"][0]["metadata"]["annotation"] == "by hand"
    path = tmp_path / "ap.json"
    path.write_text(json.dumps(example))
    votes = get_votes_dict_from_annotated_pairs_json(path)
    assert "annotation" in votes["available_metadata_keys"]
    assert list(votes["df"]["annotation"]) == ["by hand"]

    # Without the column, the information on the annotation is not in the data
    path.write_text(json.dumps(load_example()))
    assert "annotation" not in get_votes_dict_from_annotated_pairs_json(path)["df"]

    set_comparison_usage(comparison, {})  # (nothing to remove)
    assert comparison["metadata"]["annotation"] == "by hand"
    set_comparison_usage(comparison, usage)  # (the name is reserved)
    assert comparison["metadata"]["annotation"] == {"usage": usage}


def test_unused_name_adds_a_version_suffix():
    """A clash adds "-v2", "-v3", ...: never a change to a number that is part
    of the name (e.g. the version of a model)."""
    from feedback_forensics.data.ap_format import get_config_name, unused_name

    assert unused_name("gpt-4", set()) == "gpt-4"
    assert unused_name("gpt-4", {"gpt-4"}) == "gpt-4-v2"
    assert unused_name("gpt-4", {"gpt-4", "gpt-4-v2"}) == "gpt-4-v3"
    assert unused_name("gpt-4-v2", {"gpt-4-v2"}) == "gpt-4-v2-v2"
    settings = {"annotator_model": "openrouter/anthropic/claude-sonnet-4-5"}
    assert get_config_name(settings, {"claude-sonnet-4-5"}) == "claude-sonnet-4-5-v2"

    # Principles with the same name, and a column named like an annotator
    df = pd.DataFrame(
        {
            "text_a": ["a"],
            "text_b": ["b"],
            "preferred_text": ["text_a"],
            "Tone-gpt-4": ["text_b"],
        }
    )
    ap = create_annotated_pairs(
        df=df,
        dataset_name="test",
        principle_index_to_text={0: "Select the response that is x", 1: "Select y"},
        principle_names={"Select the response that is x": "Tone", "Select y": "Tone"},
        comparison_votes={0: {0: True, 1: False}},
        annotation_config={"annotator_model": "openai/gpt-4"},
    )
    assert list(ap["annotators"]) == [
        "preferred_text",
        "tone-gpt-4",
        "tone-gpt-4-v2",
        "tone-gpt-4-v3",
    ]
    assert ap["annotators"]["tone-gpt-4-v3"]["name"] == "Tone-gpt-4"  # the column
    assert ap["comparisons"][0]["annotations"] == {
        "preferred_text": {"pref": "a"},
        "tone-gpt-4": {"pref": "a"},
        "tone-gpt-4-v2": {"pref": "b"},
        "tone-gpt-4-v3": {"pref": "text_b"},
    }


def test_marks_and_orders_when_response_b_is_the_reference():
    """Marks are by response (a, b) and orders by the response shown first
    (a_first, b_first), whichever response is the reference. Expected values
    are written out here, not computed with the functions of the writer."""

    def mark(quote, start):
        return {"quote": quote, "status": "exact", "start": start, "end": start + 3}

    preferred_marks, rejected_marks = [mark("BBB", 0)], [mark("AAA", 4)]
    df = pd.DataFrame(
        {
            "prompt": ["p"],
            "text_a": ["xxx AAA"],
            "text_b": ["BBB yyy"],
            "preferred_text": ["text_b"],  # response b is the reference
        }
    )
    principles = {
        0: "Select the response that is one",
        1: "Select the response that is two",
    }

    # One order: principle 0 votes for the preferred response (b)
    ap = create_annotated_pairs(
        df=df,
        dataset_name="test",
        principle_index_to_text=principles,
        comparison_votes={0: {0: True, 1: "Both"}},
        vote_details={
            0: {
                0: {
                    "confidence": "high",
                    "marks": {"preferred": preferred_marks, "rejected": []},
                },
                1: {
                    "confidence": "low",
                    "marks": {"preferred": "*", "rejected": rejected_marks},
                },
            }
        },
        prompt_column="prompt",
    )
    assert check_annotated_pairs(ap) == []
    assert ap["comparisons"][0]["annotations"] == {
        "preferred_text": {"pref": "b"},
        "is-one": {
            "pref": "b",
            "confidence": "high",
            "marks": {"a": [], "b": [mark("BBB", 0)]},
        },
        "is-two": {
            "pref": None,
            "no_pref_reason": "both",
            "confidence": "low",
            "marks": {"a": [mark("AAA", 4)], "b": "*"},
        },
    }

    # Both orders. Principle 0: the preferred response (b) when it is shown
    # first, the rejected one (a) when that is shown first: inconsistent.
    # Principle 1: the rejected response (a) in both orders.
    ap = create_annotated_pairs(
        df=df,
        dataset_name="test",
        principle_index_to_text=principles,
        comparison_votes={0: {0: "position_inconsistent", 1: False}},
        votes_per_order={
            0: {
                "preferred_first": {0: True, 1: False},
                "rejected_first": {0: False, 1: False},
            }
        },
        vote_details={
            0: {
                "preferred_first": {
                    0: {
                        "confidence": "high",
                        "marks": {"preferred": preferred_marks, "rejected": []},
                    },
                    1: {
                        "confidence": "medium",
                        "marks": {"preferred": [], "rejected": "*"},
                    },
                },
                "rejected_first": {
                    0: {
                        "confidence": "low",
                        "marks": {"preferred": [], "rejected": rejected_marks},
                    },
                    1: {
                        "confidence": "high",
                        "marks": {"preferred": [], "rejected": rejected_marks},
                    },
                },
            }
        },
        prompt_column="prompt",
    )
    assert check_annotated_pairs(ap) == []
    annotations = ap["comparisons"][0]["annotations"]
    assert annotations["is-one"] == {
        "pref": None,
        "no_pref_reason": "position_inconsistent",
        # (no confidence: the orders do not agree; the marks of both are kept)
        "marks": {"a": [mark("AAA", 4)], "b": [mark("BBB", 0)]},
        "per_order": {
            # response a (the rejected one) shown first
            "a_first": {
                "pref": "a",
                "confidence": "low",
                "marks": {"a": [mark("AAA", 4)], "b": []},
            },
            "b_first": {
                "pref": "b",
                "confidence": "high",
                "marks": {"a": [], "b": [mark("BBB", 0)]},
            },
        },
    }
    assert annotations["is-two"] == {
        "pref": "a",
        "confidence": "medium",  # the lower one
        # (a quote in one order, the whole response in the other: the quote)
        "marks": {"a": [mark("AAA", 4)], "b": []},
        "per_order": {
            "a_first": {
                "pref": "a",
                "confidence": "high",
                "marks": {"a": [mark("AAA", 4)], "b": []},
            },
            "b_first": {
                "pref": "a",
                "confidence": "medium",
                "marks": {"a": "*", "b": []},
            },
        },
    }


def test_prompt_is_part_of_the_comparison_id():
    """The same two responses to another prompt are another comparison."""
    df = pd.DataFrame(
        {
            "prompt": ["Is 2 even?", "Is 4 even?", "Is 2 even?"],
            "text_a": ["Yes.", "Yes.", "Yes."],
            "text_b": ["Yes, it is.", "Yes, it is.", "Yes, it is."],
            "preferred_text": ["text_a"] * 3,
        }
    )
    ap = create_annotated_pairs(df=df, dataset_name="test", prompt_column="prompt")
    first, second, repeated = [c["id"] for c in ap["comparisons"]]
    assert first != second and first == repeated
    assert first == hash_comparison(
        {"text": "Yes."}, {"text": "Yes, it is."}, "Is 2 even?"
    )
    assert check_annotated_pairs({**ap, "comparisons": ap["comparisons"][:2]}) == []
    # The default (`input` as prompt column, as files of format 2.0): the
    # `prompt` column is not written to the prompt field, nor part of the id
    old = create_annotated_pairs(df=df, dataset_name="test")
    assert old["comparisons"][0]["prompt"] is None
    assert old["comparisons"][0]["id"] == hash_comparison(
        {"text": "Yes."}, {"text": "Yes, it is."}, None
    )


def test_order_shown_is_kept_with_single_order_details():
    from feedback_forensics.data import ap_format

    """Without position debiasing, the annotation says which response was shown
    first: the "A" and "B" of its reason refer to that order."""
    details = {"confidence": "high", "marks": {"preferred": "*", "rejected": []}, "reason": "A is longer."}
    for flipped, reference, order in [
        (False, "a", "a_first"),
        (True, "a", "b_first"),
        (False, "b", "b_first"),
        (True, "b", "a_first"),
    ]:
        annotation = ap_format.add_vote_details(
            ap_format.vote_to_annotation(True, reference), reference, details={**details, "flipped": flipped}
        )
        assert annotation["order"] == order
    annotation = ap_format.add_vote_details(
        ap_format.vote_to_annotation(None, "a"), "a", details={"reason": "Only one weak instance.", "flipped": True}
    )
    assert annotation["order"] == "b_first" and "confidence" not in annotation
    texts = {"a": "A is longer.", "b": "B"}
    assert ap_format._check_principle_annotation({**annotation}, texts, "x") == []
    assert ap_format._check_principle_annotation({**annotation, "order": "x"}, texts, "x")
