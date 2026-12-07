"""Regression tests for defects found in review of generation and annotation
through the model-call router (fake provider or mock server, no network)."""

import ast
import json
import sys

import pandas as pd
import pytest

import feedback_forensics.tools.ff_modelgen as modelgen
from feedback_forensics.annotation import annotate_dataset
from feedback_forensics.annotation.pipeline import OldOutputDirError
from feedback_forensics.annotation.voting import AnnotationBatchError
from feedback_forensics.models import main as models_main
from feedback_forensics.router import AccountError, TransportError
from feedback_forensics.router import profiles as profiles_module
from feedback_forensics.tools import ff_annotate, ff_model_comparison
from feedback_forensics.tools.ff_router_pipeline_test import (  # noqa: F401
    ANNOTATOR,
    DONE,
    MODEL_X,
    MODEL_Y,
    PRINCIPLES,
    PROMPTS,
    REFERENCE,
    compare,
    profile,
    provider,
    read_votes,
    text,
)


def summary(output_dir) -> dict:
    path = output_dir / "results" / "080_api_usage_summary.json"
    return json.loads(path.read_text())


def annotate(tmp_path, name="out", **kwargs):
    kwargs = {"prompt_version": "v1", **kwargs}
    kwargs.setdefault("cache_dir", tmp_path / "cache")
    annotate_dataset(
        tmp_path / "data.csv", PRINCIPLES, ANNOTATOR, tmp_path / name, **kwargs
    )
    return read_votes(tmp_path / name)


# --- Annotation -----------------------------------------------------------------


@pytest.mark.parametrize("position_debias", [False, True])
def test_requests_with_the_same_messages(tmp_path, provider, position_debias):
    """Rows with two equal texts, and the same pair of texts with either one
    preferred (e.g. two raters who disagree), give requests with the same
    messages: one call, whose answer gives the votes of each of them."""
    rows = [
        {
            "text_a": "I cannot help.",
            "text_b": "I cannot help.",
            "preferred_text": "text_a",
        }
    ]
    for i in range(6):
        pair = {
            "text_a": f"Answer {i} is short.",
            "text_b": f"Answer {i} is long. " * 3,
        }
        rows += [
            {**pair, "preferred_text": "text_a"},
            {**pair, "preferred_text": "text_b"},
        ]
    pd.DataFrame(rows).to_csv(tmp_path / "data.csv", index=False)
    votes = annotate(tmp_path, position_debias=position_debias)
    parsed = {index: ast.literal_eval(row) for index, row in votes.items()}
    assert len(votes) == 13 and all(len(v) == len(PRINCIPLES) for v in parsed.values())
    # Fewer calls than requests: requests with the same messages share one
    num_requests = 13 * (2 if position_debias else 1)
    assert len(set(provider.sent)) < num_requests
    # The two raters' votes are opposite where a response was selected
    opposite = 0
    for i in range(6):
        first, second = parsed[1 + 2 * i], parsed[2 + 2 * i]
        for key, vote in first.items():
            if isinstance(vote, bool):
                assert second[key] == (not vote)
                opposite += 1
    assert opposite > 0
    assert annotate(tmp_path, "again", position_debias=position_debias) == votes


@pytest.mark.parametrize("problem", ["expired", "rejected"])
def test_failed_batch_is_not_reported_as_a_complete_annotation(
    tmp_path, provider, problem
):
    """A batch that expired, or could not be submitted: no result files with
    only invalid votes, and an error exit code."""
    from feedback_forensics.annotation.testutils import make_pairs_df

    make_pairs_df(6, seed="b").to_csv(tmp_path / "data.csv", index=False)
    if problem == "expired":
        provider.batch_status, provider.partial_results = "expired", 0
    else:
        provider.reject_submit = True
    with pytest.raises(AnnotationBatchError, match="got no"):
        annotate(tmp_path, deadline=25 * 60, strategy="batch")
    assert not (tmp_path / "out" / "results" / "070_annotations_train_ap.json").exists()
    assert provider.sent == []  # not sent at the price of live calls instead
    args = [
        "-d",
        str(tmp_path / "data.csv"),
        "-m",
        ANNOTATOR,
        "-o",
        str(tmp_path / "cli"),
    ]
    args += ["--cache-dir", str(tmp_path / "cache2"), "--deadline", "1500"]
    args += ["--prompt-version", "v1", "-v", "", "-p", json.dumps(PRINCIPLES)]
    # (with the default strategy: batches where there is time for them)
    assert ff_annotate.run(args) == 1

    # Once batches work again, the run completes
    provider.batch_status, provider.partial_results = "completed", None
    provider.reject_submit = False
    assert len(annotate(tmp_path, deadline=25 * 60, strategy="batch")) >= 6


def test_cli_options_and_exit_code_for_pending_batches(tmp_path, provider, monkeypatch):
    from feedback_forensics.annotation.testutils import make_pairs_df

    monkeypatch.chdir(tmp_path)
    make_pairs_df(6, seed="c").to_csv(tmp_path / "data.csv", index=False)
    provider.batch_delay = 3600.0
    args = [
        "-d",
        str(tmp_path / "data.csv"),
        "-m",
        ANNOTATOR,
        "-o",
        str(tmp_path / "out"),
    ]
    args += ["--prompt-version", "v1", "-v", "", "-p", json.dumps(PRINCIPLES)]
    batch = ["--cache-dir", "my_cache", "--cache-seed", "7", "--deadline", "1500"]
    # Submitted, not waited for: exit code 3
    assert (
        ff_annotate.run(args + batch + ["--max-wait", "0"])
        == ff_annotate.EXIT_CODE_PENDING
    )
    assert len(provider.submissions) == 1 and provider.sent == []
    stored = list((tmp_path / "my_cache" / ".router").glob("batches.json"))
    assert len(stored) == 1 and not (tmp_path / "ff_cache").exists()
    for batch_state in provider.batches.values():
        batch_state["ready"] = 0.0
    assert ff_annotate.run(args + batch + ["--max-wait", "0"]) == 0
    assert len(provider.submissions) == 1
    lines = [
        json.loads(line)
        for file in (tmp_path / "my_cache" / "annotation").rglob("*.jsonl")
        for line in file.read_text().splitlines()
    ]
    assert lines and {line["seed"] for line in lines} == {7}
    # --max-wait only makes sense with a deadline (default: about a day)
    with pytest.raises(SystemExit):
        ff_annotate.run(args + ["--deadline", "0", "--max-wait", "0"])
    with pytest.raises(ValueError, match="needs a deadline"):
        annotate(tmp_path, max_wait=0)


def test_requests_that_were_not_sent_are_not_logged_as_calls(tmp_path, provider):
    from feedback_forensics.annotation.testutils import make_pairs_df

    make_pairs_df(6, seed="d").to_csv(tmp_path / "data.csv", index=False)
    for _ in range(2):
        votes = annotate(tmp_path, send=False)
        usage = summary(tmp_path / "out")
        assert usage["num_calls"] == usage["num_failed_calls"] == 0
        assert usage["this_run"]["num_requests_without_answer"] == len(votes)
    assert provider.sent == []


def test_usage_is_logged_when_a_run_stops(tmp_path, provider):
    """What was paid for before an account error is in the usage log, and
    calls in flight at an interruption count as unfinished."""
    from feedback_forensics.annotation.testutils import make_pairs_df
    from feedback_forensics.annotation.voting import AnnotatorAccountError
    from feedback_forensics.router.fakes import SimulatedCrash

    make_pairs_df(8, seed="e").to_csv(tmp_path / "data.csv", index=False)
    send, count = provider.send, 0

    async def out_of_credits(request):
        nonlocal count
        count += 1
        if count > 4:
            provider.sent.append(request.key)
            raise AccountError("no credits left", 402)
        return await send(request)

    provider.send = out_of_credits
    with pytest.raises(AnnotatorAccountError):
        annotate(tmp_path, max_concurrent_tasks=1)
    log = (tmp_path / "out" / "api_calls.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in log]
    assert sum(e.get("success", False) for e in entries) == 4
    assert sum("AccountError" in e.get("error", "") for e in entries) == 1

    # Interrupted with a call in flight, then resumed
    provider.send, provider.crash_after = send, len(provider.sent) + 2
    with pytest.raises(SimulatedCrash):
        annotate(tmp_path, max_concurrent_tasks=1)
    provider.crash_after = None
    annotate(tmp_path, max_concurrent_tasks=1)
    usage = summary(tmp_path / "out")
    assert usage["num_unfinished_calls"] == 1 and usage["cost_complete"] is False


def test_output_directory_of_an_earlier_version(tmp_path, provider):
    from loguru import logger

    from feedback_forensics.annotation.testutils import make_pairs_df

    make_pairs_df(6, seed="f").to_csv(tmp_path / "data.csv", index=False)
    cache = tmp_path / "out" / "results" / "cache"
    cache.mkdir(parents=True)
    (cache / "01_principle_votes_0.jsonl").write_text('{"hash": true}\n')
    warnings = []
    handler = logger.add(
        lambda m: warnings.append(m.record["message"]), level="WARNING"
    )
    try:
        annotate(tmp_path)
    finally:
        logger.remove(handler)
    assert any("vote cache of an earlier version" in w for w in warnings)
    # Batches of the earlier version still pending: refused before any call
    (cache / "01_principle_votes_batches.json").write_text("{}")
    sent = len(provider.sent)
    with pytest.raises(OldOutputDirError, match="pending annotation batches"):
        annotate(tmp_path, cache_dir=tmp_path / "other")
    assert len(provider.sent) == sent


# --- Generation -----------------------------------------------------------------


def generate(tmp_path, models, prompts=PROMPTS, **kwargs):
    return modelgen.generate(
        prompts, models, str(tmp_path), cache_dir=str(tmp_path / "ff_cache"), **kwargs
    )


def finish_batches(provider):
    for batch in provider.batches.values():
        batch["ready"] = 0.0


def test_batch_of_a_model_removed_from_the_list_is_left_alone(tmp_path, provider):
    """A run only collects (and sends) calls of the models it was asked for."""
    provider.batch_delay = 3600.0
    batch = dict(deadline=25 * 60, max_wait=0)
    assert generate(tmp_path, [MODEL_X, MODEL_Y], **batch) == [MODEL_X, MODEL_Y]
    finish_batches(provider)
    assert generate(tmp_path, [MODEL_X], **batch) == []
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == len(PROMPTS)
    assert not modelgen.get_generations_file(str(tmp_path), MODEL_Y).exists()
    assert (tmp_path / "ff_cache" / ".router" / "batches.json").exists()
    # A run with the model collects its batch
    assert generate(tmp_path, [MODEL_Y], **batch) == []
    assert len(modelgen.load_generations(str(tmp_path), MODEL_Y)) == len(PROMPTS)
    assert not (tmp_path / "ff_cache" / ".router" / "batches.json").exists()
    assert len(provider.submissions) == 2 and provider.sent == []


def test_model_no_longer_listed(tmp_path, provider, monkeypatch):
    """A model that OpenRouter no longer lists does not stop the others, and
    is no problem at all if its generations are complete."""
    generate(tmp_path, [MODEL_X, MODEL_Y])
    listed = {MODEL_Y.removeprefix("openrouter/"), "mock/model-z"}
    monkeypatch.setattr(
        profiles_module,
        "fetch_profiles",
        lambda models: {m: profile(m) for m in models if m in listed},
    )
    sent = len(provider.sent)
    more = PROMPTS + ["One more prompt."]
    assert generate(tmp_path, [MODEL_X, MODEL_Y, "openrouter/mock/model-z"], more) == []
    assert len(provider.sent) - sent == 1 + len(more)
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == len(PROMPTS)
    assert len(modelgen.load_generations(str(tmp_path), MODEL_Y)) == len(more)
    # Complete generations: no lookup needed
    assert generate(tmp_path, [MODEL_X]) == []


def test_model_with_an_expired_batch_is_not_compared_on_partial_generations(
    tmp_path, provider
):
    batch = dict(deadline=25 * 60)
    provider.batch_status, provider.partial_results = "expired", 2
    result = compare(tmp_path, [MODEL_X], **batch)
    # Its batch did not complete: held back like a pending one
    assert result["pending_models"] == [REFERENCE, MODEL_X]
    assert not (tmp_path / "annotations").exists() or not list(
        (tmp_path / "annotations").glob("*.json")
    )
    provider.batch_status, provider.partial_results = "completed", None
    assert compare(tmp_path, [MODEL_X], **batch) == DONE
    ap = ff_model_comparison.load_ap(
        tmp_path / "annotations" / "openrouter_mock_model-x_ap.json"
    )
    assert len(ap["comparisons"]) == len(PROMPTS)


def test_pairwise_dataset_is_rebuilt_when_generations_are_completed(tmp_path, provider):
    send = provider.send

    async def fail_one(request):
        if request.model == MODEL_X and PROMPTS[3] in text(
            request.body["messages"][0]["content"]
        ):
            provider.sent.append(request.key)
            raise TransportError("bad request", 400)
        return await send(request)

    provider.send = fail_one
    provider.batch_delay = 3600.0
    # Three generations of the model; its annotation batch stays pending
    result = compare(tmp_path, [MODEL_X])
    assert result == DONE  # (live: annotated on three generations)
    (tmp_path / "annotations" / "openrouter_mock_model-x_ap.json").unlink()
    (tmp_path / "annotations" / "combined_ap.json").unlink()
    provider.send = send
    assert compare(tmp_path, [MODEL_X]) == DONE
    csv = pd.read_csv(
        tmp_path / "tmp" / "pairwise_datasets" / "openrouter_mock_model-x.csv"
    )
    assert len(csv) == len(PROMPTS)


def test_pending_model_is_skipped_and_reported(tmp_path, provider, monkeypatch):
    """A model whose generation batch is pending is skipped; the command exits
    with the code for pending work (not with success)."""
    generate(tmp_path, [REFERENCE])
    provider.batch_delay = 3600.0
    args = ["ff-model-comparison", "-p", *PROMPTS, "-o", str(tmp_path)]
    args += ["-m", REFERENCE, MODEL_X, "-r", REFERENCE, "--annotator-model", ANNOTATOR]
    monkeypatch.setattr(sys, "argv", args + ["--deadline", "1500", "--max-wait", "0"])
    assert ff_model_comparison.run() == ff_model_comparison.EXIT_CODE_PENDING
    assert [len(s) for s in provider.submissions] == [len(PROMPTS)]
    assert not list((tmp_path / "annotations").glob("*.json"))
    monkeypatch.setattr(sys, "argv", args + ["--deadline", "0", "--max-wait", "0"])
    with pytest.raises(SystemExit):
        ff_model_comparison.run()


def test_account_error_during_generation(tmp_path, provider, monkeypatch):
    send, count = provider.send, 0

    async def out_of_credits(request):
        nonlocal count
        count += 1
        if count > 3:
            provider.sent.append(request.key)
            raise AccountError("no credits left", 402)
        return await send(request)

    provider.send = out_of_credits
    with pytest.raises(modelgen.GenerationAccountError, match="no credits"):
        generate(tmp_path, [REFERENCE, MODEL_X], max_concurrent=1)
    # Generations received before are saved
    saved = sum(
        len(f.read_text().splitlines())
        for f in (tmp_path / "generations").glob("*.jsonl")
    )
    assert saved == 3
    # The CLI shows the error without traceback, and annotates nothing (live
    # calls: --deadline 0)
    args = [
        "ff-model-comparison",
        "-p",
        *PROMPTS,
        "-o",
        str(tmp_path),
        "--deadline",
        "0",
    ]
    args += ["-m", REFERENCE, MODEL_X, "-r", REFERENCE, "--annotator-model", ANNOTATOR]
    monkeypatch.setattr(sys, "argv", args)
    assert ff_model_comparison.run() == 1
    assert not (tmp_path / "annotations").exists()


def test_cut_off_generation_is_saved_and_not_retried(tmp_path, provider):
    serve = provider._serve

    def cut_off(request, lane, now):
        completion, writes = serve(request, lane, now)
        if PROMPTS[0] in text(request.body["messages"][0]["content"]):
            completion["choices"][0]["finish_reason"] = "length"
            completion["choices"][0]["message"]["content"] = None
        return completion, writes

    provider._serve = cut_off
    generate(tmp_path, [MODEL_X])
    generations = modelgen.load_generations(str(tmp_path), MODEL_X)
    assert list(generations["failure"].fillna("")) == ["length", "", "", ""]
    assert set(generations["provider"]) == {"Fake"}
    sent = len(provider.sent)
    generate(tmp_path, [MODEL_X])
    assert len(provider.sent) == sent

    # A line cut off by an interrupted write does not corrupt later ones
    file = modelgen.get_generations_file(str(tmp_path), MODEL_X)
    with open(file, "a") as f:
        f.write('{"prompt_id": "torn')
    generate(tmp_path, [MODEL_X], PROMPTS + ["Another prompt."])
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == len(PROMPTS) + 1


# --- HTTP client ----------------------------------------------------------------


def test_http_client_settings(monkeypatch):
    """Timeouts are set; proxy settings of the environment are used, and TCP
    keepalive is enabled where there is no proxy."""
    import asyncio

    import httpx

    async def make():
        client = models_main.create_async_http_client(max_connections=7)
        try:
            return client.timeout, client._transport, dict(client._mounts)
        finally:
            await client.aclose()

    for var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(var, raising=False)
    timeout, transport, mounts = asyncio.run(make())
    assert timeout == httpx.Timeout(
        models_main.REQUEST_TIMEOUT_S, connect=models_main.CONNECT_TIMEOUT_S
    )
    assert isinstance(transport, httpx.AsyncHTTPTransport) and not mounts
    assert models_main._get_tcp_keepalive_socket_options()

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("NO_PROXY", "localhost")
    _, _, mounts = asyncio.run(make())
    patterns = {pattern.pattern for pattern in mounts}
    assert "https://" in patterns  # sent via the proxy
    assert any("localhost" in pattern for pattern in patterns)  # ... but not these
