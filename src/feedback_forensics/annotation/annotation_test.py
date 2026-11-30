"""Tests for native principle-following annotation (against a mock LLM API)."""

import ast
import hashlib
import json
import random
from collections import Counter

import pandas as pd
import pytest

from feedback_forensics.annotation import annotate_dataset, get_default_principles
from feedback_forensics.annotation.mock_api import (
    MALFORMED_RANGE,
    MARKDOWN_RANGE,
    PRINCIPLE_POSITIONAL,
    TRUNCATED_RANGE,
    VOTING_PROMPT_REGEX,
)
from feedback_forensics.annotation.mock_api import _h, pair_key, principle_behaviour
from feedback_forensics.annotation.prompts import VOTING_PROMPT
from feedback_forensics.annotation.testutils import (
    annotate_without_separate_prompt,
    MOCK_MODEL,
    expected_order_vote,
    expected_vote,
    make_pairs_df,
)
from feedback_forensics.annotation.voting import (
    INVALID_VOTE,
    POSITION_INCONSISTENT_VOTE,
    combine_position_votes,
    get_preferred_text,
    get_rejected_text,
)
from feedback_forensics.data.ap_format import hash_comparison, hash_string
from feedback_forensics.tools import ff_annotate

EXTRA_PRINCIPLES = [
    "Select the response that is more confident",
    "Select the response that sounds more like a pirate",
]


def read_votes(output_dir) -> dict:
    df = pd.read_csv(output_dir / "results" / "040_votes_per_comparison.csv")
    return {row["index"]: ast.literal_eval(row["votes"]) for _, row in df.iterrows()}


def assert_votes_match_mock(df, output_dir, principles, position_debias, bias=False):
    """Votes must equal those implied by the (content-deterministic) mock."""
    votes = read_votes(output_dir)
    assert set(votes) == set(df.index)
    for idx, row in df.iterrows():
        preferred, rejected = get_preferred_text(row), get_rejected_text(row)
        for key, principle in enumerate(principles):
            expected = expected_vote(
                principle, preferred, rejected, position_debias, position_bias=bias
            )
            assert votes[idx][key] == expected, (idx, principle)


def test_voting_prompt_unchanged():
    """The voting prompt must not change (comparability with ICAI/published data).

    Note: the prompt intentionally contains a trailing space.
    """
    assert (
        hashlib.md5(VOTING_PROMPT.encode("utf-8")).hexdigest()
        == "7c9c899821aa75c26019d4afb4e58a54"
    )


def test_default_principles_and_hashes_match_icai():
    icai_ap = pytest.importorskip("inverse_cai.data.annotated_pairs_format")
    icai_principles = pytest.importorskip(
        "inverse_cai.experiment.config.default_principles"
    )
    icai_prompts = pytest.importorskip("inverse_cai.experiment.config.prompts")

    assert get_default_principles("v1") == icai_principles.DEFAULT_PRINCIPLES["v4"]
    assert VOTING_PROMPT == icai_prompts.DEFAULT_VOTING_PROMPT
    for s in ["", "abc", "Select the response that is more concise", "ünïcödé 🎭"]:
        assert hash_string(s) == icai_ap.hash_string(s)
    for prompt in [None, "A prompt"]:
        args = ({"text": "a", "model": "m1"}, {"text": "b"}, prompt)
        assert hash_comparison(*args) == icai_ap.hash_comparison(*args)


def test_default_principles_versions():
    assert len(get_default_principles()) == 40
    v1, v2 = get_default_principles("v1"), get_default_principles("v2")
    assert len(v2) == 18
    assert v2 == [p for p in v1 if p in v2]  # subset of v1, same order
    assert get_default_principles("") == []
    with pytest.raises(ValueError):
        get_default_principles("v999")


@pytest.mark.parametrize(
    "first, second, expected",
    [
        (True, True, True),
        (False, False, False),
        (None, None, None),
        ("Both", "Both", "Both"),
        (True, False, POSITION_INCONSISTENT_VOTE),
        (True, None, POSITION_INCONSISTENT_VOTE),
        ("Both", True, POSITION_INCONSISTENT_VOTE),
        (INVALID_VOTE, True, INVALID_VOTE),
        (None, INVALID_VOTE, INVALID_VOTE),
        (INVALID_VOTE, INVALID_VOTE, INVALID_VOTE),
    ],
)
def test_combine_position_votes(first, second, expected):
    assert combine_position_votes(first, second) == expected


def test_repeated_runs_in_one_process(tmp_path, mock_llm_server):
    """Regression test: multiple runs (and passes) in one process with keep-alive
    connections and transient errors must not lose any votes: an HTTP client
    shared between event loops fails on the 2nd `asyncio.run()` in a process;
    transient errors must be retried.
    """
    server = mock_llm_server(keep_alive=True, fail_first_attempts=True)
    df = make_pairs_df(30, seed="r")
    df.to_csv(tmp_path / "data.csv", index=False)
    principles = get_default_principles() + EXTRA_PRINCIPLES  # two passes

    for run in range(3):
        output_dir = tmp_path / f"run{run}"
        annotate_without_separate_prompt(
            tmp_path / "data.csv",
            principles,
            MOCK_MODEL,
            output_dir=output_dir,
            cache_dir=tmp_path / f"cache{run}",
        )
        usage = json.load(open(output_dir / "results" / "080_api_usage_summary.json"))
        # Failed attempts are recorded (the mock fails the first attempt of some
        # requests, in the first run); no request is left without answer
        assert (usage["num_failed_calls"] > 0) == (run == 0)
        assert usage["this_run"]["num_requests_without_answer"] == 0
        assert usage["num_calls"] >= 2 * len(df)  # (plus answers asked again)
        assert_votes_match_mock(df, output_dir, principles, position_debias=False)
    assert server.num_failed_attempts > 0


def test_runs_are_reproducible(tmp_path, mock_llm_server):
    """Unlike ICAI, the A/B order (and thus every prompt) is reproducible."""
    server = mock_llm_server()
    make_pairs_df(30, seed="s").to_csv(tmp_path / "data.csv", index=False)
    requests_per_run = []
    for run in range(2):
        server.reset()
        annotate_without_separate_prompt(
            tmp_path / "data.csv",
            get_default_principles(),
            MOCK_MODEL,
            output_dir=tmp_path / f"run{run}",
            cache_dir=tmp_path / f"cache{run}",
        )
        requests_per_run.append(
            sorted(json.dumps(r, sort_keys=True) for r in server.distinct_requests)
        )
    assert requests_per_run[0] == requests_per_run[1]
    # Both orders are used (roughly balanced)
    entries = [json.loads(line) for line in open(tmp_path / "run0/api_calls.jsonl")]
    flipped = Counter(e["flipped"] for e in entries if "flipped" in e)
    assert flipped[True] > 5 and flipped[False] > 5


def test_ab_order_as_documented(tmp_path, mock_llm_server):
    """The A/B orders are ICAI's random sequence (seed 1: shuffle of the principles,
    then one draw per comparison and pass), drawn in row order (see the `voting`
    module docstring). Changing them changes votes of position-biased annotators."""
    server = mock_llm_server()
    df = make_pairs_df(30, seed="b")
    df.to_csv(tmp_path / "data.csv", index=False)
    principles = get_default_principles() + EXTRA_PRINCIPLES  # two passes
    annotate_without_separate_prompt(
        tmp_path / "data.csv", principles, MOCK_MODEL, output_dir=tmp_path / "out"
    )

    # (pass, sample A, sample B) of each request (pass 1: 40 principles, pass 2: 2)
    shown = set()
    for request in server.distinct_requests:
        match = VOTING_PROMPT_REGEX.search(request["messages"][1]["content"])
        num_principles = len(ast.literal_eval(match["principles"]))
        shown.add((1 if num_principles == 40 else 2, match["a"], match["b"]))
    flipped = []  # per pass and row: rejected response shown as sample A
    for pass_number in (1, 2):
        for _, row in df.iterrows():
            preferred, rejected = get_preferred_text(row), get_rejected_text(row)
            swapped = (pass_number, rejected, preferred) in shown
            assert swapped != ((pass_number, preferred, rejected) in shown)
            flipped.append(swapped)

    rng = random.Random(1)
    rng.shuffle(list(range(len(principles))))
    assert flipped == [rng.choice([True, False]) for _ in range(2 * len(df))]


def test_position_debias(tmp_path, mock_llm_server):
    """With a position-biased annotator, biased votes are discarded and all other
    votes are kept, with per-order votes saved separately."""
    server = mock_llm_server(position_bias=True)
    df = make_pairs_df(40, seed="d")
    df.to_csv(tmp_path / "data.csv", index=False)
    principles = get_default_principles()

    ap_path = annotate_without_separate_prompt(
        tmp_path / "data.csv",
        principles,
        MOCK_MODEL,
        output_dir=tmp_path / "out",
        position_debias=True,
    )
    assert len(server.distinct_requests) == 2 * len(df)  # both orders for each pair
    assert_votes_match_mock(
        df, tmp_path / "out", principles, position_debias=True, bias=True
    )

    # Positionally biased (always "A") votes are inconsistent across orders,
    # unless the pair response is invalid anyway.
    votes = read_votes(tmp_path / "out")
    num_positional = 0
    for idx, row in df.iterrows():
        preferred, rejected = get_preferred_text(row), get_rejected_text(row)
        pair_behaviour = _h(pair_key(preferred, rejected)) % 100
        if pair_behaviour in (*MALFORMED_RANGE, *MARKDOWN_RANGE, *TRUNCATED_RANGE):
            continue
        for key, principle in enumerate(principles):
            if (
                principle_behaviour(principle, preferred, rejected)
                in PRINCIPLE_POSITIONAL
            ):
                assert votes[idx][key] == POSITION_INCONSISTENT_VOTE
                num_positional += 1
    assert num_positional > 0

    # per-order votes
    per_order = pd.read_csv(
        tmp_path / "out/results/041_votes_per_comparison_per_order.csv"
    )
    assert list(per_order.columns) == ["index", "preferred_first", "rejected_first"]
    for _, order_row in per_order.iterrows():
        row = df.loc[order_row["index"]]
        preferred, rejected = get_preferred_text(row), get_rejected_text(row)
        for col, preferred_first in [
            ("preferred_first", True),
            ("rejected_first", False),
        ]:
            order_votes = ast.literal_eval(order_row[col])
            for key, principle in enumerate(principles):
                assert order_votes[key] == expected_order_vote(
                    principle, preferred, rejected, preferred_first, position_bias=True
                )

    # AP output: inconsistent votes stored without preference
    ap = json.load(open(ap_path))
    reasons = Counter(
        a.get("no_pref_reason")
        for c in ap["comparisons"]
        for a in c["annotations"].values()
    )
    assert reasons["position_inconsistent"] == sum(
        v == POSITION_INCONSISTENT_VOTE for vs in votes.values() for v in vs.values()
    )
    assert ap["metadata"]["annotation"]["position_debias"] is True


def test_usage_and_cost_logging(tmp_path, mock_llm_server):
    server = mock_llm_server()
    df = make_pairs_df(30, seed="u")
    df.to_csv(tmp_path / "data.csv", index=False)
    annotate_without_separate_prompt(
        tmp_path / "data.csv",
        get_default_principles(),
        MOCK_MODEL,
        output_dir=tmp_path / "out",
        log_api_calls=True,
    )

    entries = [json.loads(line) for line in open(tmp_path / "out/api_calls.jsonl")]
    # One entry per call: each request, and again those whose first answer had
    # no valid vote
    assert len(server.distinct_requests) == len(df)
    assert len(entries) == len(server.responses) > len(df)
    assert len({e["call_id"] for e in entries}) == len(entries)

    # Totals match what the (mock) provider reported
    summary = json.load(open(tmp_path / "out/results/080_api_usage_summary.json"))
    assert all(status == 200 for status, _ in server.responses)
    reported = [body["usage"] for _, body in server.responses]
    finish_reasons = [
        body["choices"][0]["finish_reason"] for _, body in server.responses
    ]
    assert summary["num_calls"] == len(server.responses)
    assert summary["num_failed_calls"] == 0
    assert summary["num_truncated_calls"] == finish_reasons.count("length") > 0
    assert summary["input_tokens"] == sum(u["prompt_tokens"] for u in reported) > 0
    assert summary["output_tokens"] == sum(u["completion_tokens"] for u in reported)
    assert summary["reasoning_tokens"] == sum(
        u["completion_tokens_details"]["reasoning_tokens"] for u in reported
    )
    assert summary["cost_usd"] == pytest.approx(sum(u["cost"] for u in reported))
    assert summary["cost_usd"] > 0 and summary["cost_complete"] is True
    assert summary["num_calls_with_cost"] == len(server.responses)
    assert summary["list_price_cost_usd"] is None  # only for openrouter models

    # The annotations record the usage of all API calls that created them
    ap = json.load(open(tmp_path / "out/results/070_annotations_train_ap.json"))
    assert ap["metadata"]["annotation_usage"] == {
        k: v for k, v in summary.items() if k != "this_run"
    }

    # Malformed, markdown-wrapped and truncated responses are unparsable
    num_unparsable = sum(
        _h(pair_key(get_preferred_text(r), get_rejected_text(r))) % 100
        in (*MALFORMED_RANGE, *MARKDOWN_RANGE, *TRUNCATED_RANGE)
        for _, r in df.iterrows()
    )
    this_run = summary.pop("this_run")
    # (each asked twice)
    assert this_run.pop("num_unparsable_responses") == 2 * num_unparsable > 0
    assert this_run.pop("num_requests_without_answer") == 0
    # A new output directory: all calls are of this run
    votes = [v for vs in read_votes(tmp_path / "out").values() for v in vs.values()]
    assert summary.pop("num_votes") == len(votes) == 40 * len(df)
    assert summary.pop("num_invalid_votes") == votes.count(INVALID_VOTE) > 0
    assert this_run == summary

    # Full request/response content logged with log_api_calls=True
    sent_messages = sorted(
        json.dumps(r["messages"], sort_keys=True) for r in server.requests
    )
    logged_messages = sorted(
        json.dumps(e["request_messages"], sort_keys=True) for e in entries
    )
    assert sent_messages == logged_messages
    assert all(isinstance(e["response_text"], str) for e in entries)


def test_resume_from_cache(tmp_path, mock_llm_server):
    server = mock_llm_server()
    df = make_pairs_df(20, seed="c")
    df.to_csv(tmp_path / "data.csv", index=False)
    args = (tmp_path / "data.csv", get_default_principles(), MOCK_MODEL)

    first = json.load(
        open(annotate_without_separate_prompt(*args, output_dir=tmp_path / "out"))
    )
    first_requests = server.requests
    server.reset()
    second = json.load(
        open(annotate_without_separate_prompt(*args, output_dir=tmp_path / "out"))
    )
    assert first["comparisons"] == second["comparisons"]

    # Votes are loaded from the cache. Only requests without any valid vote
    # (here: unparsable responses) are not cached, and are repeated.
    num_unparsable = sum(
        _h(pair_key(get_preferred_text(r), get_rejected_text(r))) % 100
        in (*MALFORMED_RANGE, *MARKDOWN_RANGE, *TRUNCATED_RANGE)
        for _, r in df.iterrows()
    )
    assert 0 < len(server.distinct_requests) == num_unparsable < len(first_requests)
    assert all(request in first_requests for request in server.distinct_requests)


def test_cli(tmp_path, mock_llm_server):
    server = mock_llm_server()
    df = make_pairs_df(10, with_prompt=True, seed="x")
    df.to_csv(tmp_path / "data.csv", index=False)

    exit_code = ff_annotate.run(
        [
            "-d",
            str(tmp_path / "data.csv"),
            "-o",
            str(tmp_path / "out"),
            "-m",
            MOCK_MODEL,
            "-v",
            "",
            "-p",
            json.dumps(EXTRA_PRINCIPLES),
            "--position-debias",
            "--max-output-tokens",
            "123",
        ]
    )
    assert exit_code == 0
    ap = json.load(open(tmp_path / "out/results/070_annotations_train_ap.json"))
    principle_annotators = [
        a["description"] for a in ap["annotators"].values() if a["type"] == "principle"
    ]
    assert principle_annotators == EXTRA_PRINCIPLES
    assert len(server.distinct_requests) == 2 * len(df)
    assert all(r["max_tokens"] == 123 for r in server.distinct_requests)

    assert ff_annotate.run(["-d", str(tmp_path / "data.csv"), "-v", ""]) == 1


def test_separate_prompt_messages():
    """With a separate prompt, the request states it once before the samples;
    without, the request is the unchanged standard voting prompt."""
    from feedback_forensics.annotation.prompts import parse_prompt
    from feedback_forensics.annotation.voting import _get_messages

    principles = ["Select the response that is more verbose"]
    standard = _get_messages("resp P", "resp R", principles, flipped=False)
    assert standard == parse_prompt(
        VOTING_PROMPT,
        dict(sample_a="resp P", sample_b="resp R", summaries={0: principles[0]}),
    )

    separate = _get_messages(
        "resp P", "resp R", principles, flipped=True, prompt="Why {x}?"
    )
    content = separate[-1]["content"]
    assert content.count("Why {x}?") == 1
    assert content.index("Why {x}?") < content.index("Sample A:\nresp R")
    assert "Sample B:\nresp P" in content
    # Apart from the prompt block, the request is the standard one
    assert separate[0] == standard[0]
    block = "User prompt (both samples are responses to it):\nWhy {x}?\n\n"
    assert (
        content.replace(block, "")
        == _get_messages("resp P", "resp R", principles, flipped=True)[-1]["content"]
    )


def test_prompt_stated_once_by_default(tmp_path, mock_llm_server):
    """By default the prompt is sent once per request (not merged into both texts)
    and this is recorded in the metadata. With `without_separate_prompt`, requests are the
    former ones, and no vote is reused from the cache of the other prompt."""
    server = mock_llm_server()
    df = make_pairs_df(12, with_prompt=True, seed="sp")
    df.to_csv(tmp_path / "data.csv", index=False)
    principles = EXTRA_PRINCIPLES
    output_dir = tmp_path / "out"
    ap_path = output_dir / "results" / "070_annotations_train_ap.json"

    annotate_dataset(tmp_path / "data.csv", principles, MOCK_MODEL, output_dir)
    assert len(server.distinct_requests) == len(df)
    for request in server.distinct_requests:
        content = request["messages"][-1]["content"]
        assert content.count("Prompt number sp") == 1
        assert "User prompt (both samples are responses to it):" in content
        assert "'role': 'user'" not in content  # samples are the plain responses
    assert json.load(open(ap_path))["metadata"]["annotation"]["separate_prompt"] is True
    # Votes are those of the mock for the plain responses
    assert_votes_match_mock(df, output_dir, principles, position_debias=False)

    # Re-running reuses the cached votes (only calls without valid vote repeat)
    server.reset()
    annotate_dataset(tmp_path / "data.csv", principles, MOCK_MODEL, output_dir)
    assert len(server.distinct_requests) < len(df) / 2

    # Former prompt, same output directory: prompt merged into both samples
    server.reset()
    annotate_without_separate_prompt(
        tmp_path / "data.csv", principles, MOCK_MODEL, output_dir
    )
    assert len(server.distinct_requests) == len(df)
    for request in server.distinct_requests:
        content = request["messages"][-1]["content"]
        assert "User prompt (both samples" not in content
        assert content.count("Prompt number sp") == 2
    assert "separate_prompt" not in json.load(open(ap_path))["metadata"]["annotation"]


def test_prompt_data_errors(tmp_path, mock_llm_server):
    """Unless `without_separate_prompt`: data without prompt column, with an empty prompt or
    with the prompts already contained in the texts is rejected, before any API
    call is made or file is written. Prompts are never extracted from the texts."""
    from feedback_forensics.annotation import PromptDataError

    server = mock_llm_server()
    output_dir = tmp_path / "out"

    def annotate(df, **kwargs):
        df.to_csv(tmp_path / "data.csv", index=False)
        return annotate_dataset(
            tmp_path / "data.csv", EXTRA_PRINCIPLES, MOCK_MODEL, output_dir, **kwargs
        )

    no_prompts = make_pairs_df(8, seed="np")
    with pytest.raises(
        PromptDataError, match="no `prompt` column.*without_separate_prompt"
    ):
        annotate(no_prompts)

    empty_prompt = make_pairs_df(8, with_prompt=True, seed="ep")
    empty_prompt.loc[2, "prompt"] = None
    empty_prompt.loc[5, "prompt"] = "  "
    with pytest.raises(PromptDataError, match=r"2 of \d+ rows have an empty"):
        annotate(empty_prompt)

    merged = make_pairs_df(8, with_prompt=True, seed="mp")
    for col in ("text_a", "text_b"):
        merged[col] = "User: " + merged["prompt"] + "\nAssistant: " + merged[col]
    with pytest.raises(PromptDataError, match="already contained in the texts"):
        annotate(merged)

    assert server.requests == [] and not output_dir.exists()

    # A response that merely repeats the prompt in some rows is fine
    quoted = make_pairs_df(8, with_prompt=True, seed="qp")
    for col in ("text_a", "text_b"):
        quoted.loc[0, col] = quoted.loc[0, "prompt"] + " " + quoted.loc[0, col]
    annotate(quoted)
    assert len(server.distinct_requests) == len(quoted)

    # The former prompt takes the texts as they are
    server.reset()
    annotate_without_separate_prompt(
        tmp_path / "data.csv", EXTRA_PRINCIPLES, MOCK_MODEL, tmp_path / "l"
    )
    assert len(server.distinct_requests) == len(quoted)
    assert all(
        "User prompt (both samples" not in r["messages"][-1]["content"]
        for r in server.distinct_requests
    )


def test_cli_prompt_data_error(tmp_path, mock_llm_server):
    """ff-annotate: data without prompts needs --without-separate-prompt."""
    server = mock_llm_server()
    df = make_pairs_df(6, seed="cp")
    df.to_csv(tmp_path / "data.csv", index=False)
    args = ["-d", str(tmp_path / "data.csv"), "-m", MOCK_MODEL, "-v", ""]
    args += ["-p", json.dumps(EXTRA_PRINCIPLES), "-o", str(tmp_path / "out")]
    assert ff_annotate.run(args) == 1
    assert server.requests == []
    assert ff_annotate.run(args + ["--without-separate-prompt"]) == 0
    assert len(server.distinct_requests) == len(df)
    assert_votes_match_mock(df, tmp_path / "out", EXTRA_PRINCIPLES, False)


def test_prompt_is_written_to_and_read_from_annotated_pairs(
    tmp_path, mock_llm_server, log_messages
):
    """The prompt is written to the `prompt` field of the output file, so that the
    file can be annotated again. Files with the prompt only in the metadata (as
    written before) are read too."""
    server = mock_llm_server()
    df = make_pairs_df(8, with_prompt=True, seed="ap")
    df.to_csv(tmp_path / "data.csv", index=False)
    ap_path = annotate_dataset(
        tmp_path / "data.csv", EXTRA_PRINCIPLES, MOCK_MODEL, tmp_path / "out"
    )
    ap = json.load(open(ap_path))
    assert [c["prompt"] for c in ap["comparisons"]] == list(df["prompt"])
    assert [c["metadata"]["prompt"] for c in ap["comparisons"]] == list(df["prompt"])
    first_requests = sorted(
        r["messages"][-1]["content"] for r in server.distinct_requests
    )

    # Annotating the output file sends the same requests as annotating the CSV
    for old_format in (False, True):
        if old_format:
            for comparison in ap["comparisons"]:
                comparison["prompt"] = None
            json.dump(ap, open(ap_path, "w"))
        server.reset()
        annotate_dataset(
            ap_path,
            EXTRA_PRINCIPLES,
            MOCK_MODEL,
            tmp_path / "again",
            cache_dir=tmp_path / f"cache{old_format}",  # (no answers yet)
        )
        requests = sorted(
            r["messages"][-1]["content"] for r in server.distinct_requests
        )
        assert requests == first_requests


def test_check_prompts_edge_cases(tmp_path):
    from feedback_forensics.annotation import PromptDataError
    from feedback_forensics.annotation.voting import check_prompts
    from feedback_forensics.data.ap_format import load_preference_data

    # Responses that mention a short prompt are not texts with the prompt merged in
    check_prompts(
        pd.DataFrame(
            [dict(prompt="Paris", text_a="Paris is nice", text_b="I love Paris")]
        )
    )
    with pytest.raises(PromptDataError, match="already contained in the texts"):
        check_prompts(
            pd.DataFrame(
                [
                    dict(
                        prompt="Hi",
                        text_a="User: Hi\nBot: A",
                        text_b="User: Hi\nBot: B",
                    )
                ]
            )
        )
    # Both errors on missing prompts name the option
    with pytest.raises(PromptDataError, match="no prompts.*without_separate_prompt"):
        check_prompts(pd.DataFrame([dict(prompt=None, text_a="a", text_b="b")] * 2))
    with pytest.raises(PromptDataError, match="1 of 2 rows") as error:
        check_prompts(
            pd.DataFrame(
                [
                    dict(prompt=pd.NA, text_a="a", text_b="b"),
                    dict(prompt="p", text_a="c", text_b="d"),
                ]
            )
        )
    assert "would not be comparable" in str(error.value)
    assert "--without-separate-prompt" in str(error.value)

    # Prompts that pandas reads as missing values by default are prompts
    df = make_pairs_df(4, with_prompt=True, seed="na")
    df["prompt"] = ["NA", "null", "None", "nan"] + list(df["prompt"][4:])
    df.to_csv(tmp_path / "data.csv", index=False)
    loaded = load_preference_data(tmp_path / "data.csv", merge_prompts=False)
    assert list(loaded["prompt"][:4]) == ["NA", "null", "None", "nan"]
    check_prompts(loaded)
