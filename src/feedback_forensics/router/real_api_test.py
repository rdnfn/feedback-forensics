"""Tests of the router against the real OpenRouter API. They cost money (about
half a cent in total), so they only run on request:

    OPENROUTER_API_KEY=... pytest --real-api src/feedback_forensics/router/real_api_test.py

Prompts are as short as the cache allows (prefixes just above the minimum
cacheable length of the model), and every run uses new prompts, so that earlier
runs have left nothing in the provider's cache.

The batch test waits for its batch for a few minutes only (`BATCH_WAIT`). If
the batch is still pending then, the test is skipped with the path of its
store: set FF_REAL_API_STORE to that path to collect the batch with a later
run, which also tests resuming.
"""

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from feedback_forensics.router import Call, Message, Params, Policy, Router

pytestmark = [
    pytest.mark.real_api,
    pytest.mark.skipif(
        not os.environ.get("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set"
    ),
]

MODEL = "openrouter/anthropic/claude-haiku-5.5"
BATCH_WAIT = timedelta(minutes=10)


def lines(label: str, n: int) -> str:
    return "".join(f"{label} rule {i}: prefer the clearer sample.\n" for i in range(n))


def make_calls(nonce: str, groups: int = 2, per_group: int = 3) -> list[Call]:
    """Calls with a fixed start (about 900 tokens), a part shared by a group
    (about as long) and a unique end. `nonce` makes the prompts new."""
    fixed = f"Run {nonce}.\n" + lines("fixed", 45)
    return [
        Call(
            MODEL,
            (
                Message("system", "Follow instructions exactly."),
                Message(
                    "user",
                    fixed
                    + lines(f"prompt {g}", 45)
                    + f"Sample {g}-{i}: reply with the single word OK.\n",
                ),
            ),
            Params(max_tokens=100),
            tag=[g, i],
        )
        for g in range(groups)
        for i in range(per_group)
    ]


@pytest.fixture
def nonce() -> str:
    return uuid.uuid4().hex


def stored(store: Path) -> list[dict]:
    files = [
        f
        for f in store.rglob("*.jsonl")
        if f.relative_to(store).parts[0] not in ("pieces", "failures", ".router")
    ]
    return [json.loads(line) for f in files for line in f.read_text().splitlines()]


def test_live_ordered(tmp_path, nonce):
    """Requests are accepted as built, every prefix is written once and read
    by the other calls, the cost is reported, and a second run sends nothing."""
    calls = make_calls(nonce)
    router = Router(tmp_path, strategy="live_ordered")
    keys = router.add(calls + calls[:2], task="check")  # (two of them twice)
    report = router.run(Policy(max_concurrency=3))
    assert report.complete and report.sent_live == 6 and len(stored(tmp_path)) == 6
    results = router.collect(keys)
    # (the model may spend its output tokens on reasoning: what it answers is
    # not what is tested)
    answers = [(result.text, result.finish_reason) for result in results.values()]
    assert all(reason in ("stop", "length") for _, reason in answers), answers
    assert any("OK" in text for text, _ in answers), answers

    usage = [result.usage for result in results.values()]
    # The first call writes the fixed start and its group's part, the first of
    # the other group that group's part; all others only read
    assert sum(bool(u.cache_write_tokens) for u in usage) == 2
    assert sum(bool(u.cached_tokens) for u in usage) == 5
    assert report.cached_share > 0.6
    assert 0 < report.cost_usd < 0.01
    # The estimate is of the same size (output tokens are assumed)
    assert report.estimated_usd / 2 < report.cost_usd < report.estimated_usd * 2

    again = Router(tmp_path, strategy="live_ordered")
    again.add(calls, task="check")
    report = again.run(Policy())
    assert (report.sent, report.reused, report.cost_usd) == (0, 6, 0)


def test_rejected_answer_and_budget(tmp_path, nonce):
    calls = make_calls(nonce, groups=1, per_group=3)

    def accept(result) -> bool:
        """Rejects the first answer of the first call (accepts its second)."""
        files = (tmp_path / "failures").rglob("*.jsonl")
        return result.key != calls[0].key or any(files)

    router = Router(tmp_path, strategy="live_ordered")
    router.add(calls, task="check")
    plan, _ = router.dry_run(Policy())
    # Enough for the first call (which writes the prefix), not for all
    budget = plan.steps[0].estimated_usd * 2
    report = router.run(Policy(budget_usd=budget, max_concurrency=1, accept=accept))
    assert 1 <= report.sent_live < 4 and report.cost_usd <= budget
    assert report.gave_up and not report.complete

    router = Router(tmp_path, strategy="live_ordered")
    router.add(calls, task="check")
    report = router.run(Policy(accept=accept))
    assert report.complete
    # The answer rejected once was asked again, and recorded as a failed attempt
    assert len(stored(tmp_path)) == 3
    rejected = list((tmp_path / "failures").rglob("*.jsonl"))
    assert len(rejected) == 1 and len(rejected[0].read_text().splitlines()) == 1


def test_killed_run_is_resumed(tmp_path, nonce):
    """A run killed after its first answers: running again does not send the
    answered calls a second time."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from real_api_test import *;"
        "router = Router(sys.argv[2], strategy='live_ordered');"
        "router.add(make_calls(sys.argv[3]), task='check');"
        "router.run(Policy(max_concurrency=1))"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(Path(__file__).parent), str(tmp_path), nonce]
    )
    start = time.time()
    while len(stored(tmp_path)) < 2 and process.poll() is None:
        assert time.time() - start < 180
        time.sleep(0.2)
    process.send_signal(signal.SIGKILL)
    process.wait()
    answered = {record["key"] for record in stored(tmp_path)}
    assert 2 <= len(answered) < 6

    router = Router(tmp_path, strategy="live_ordered")
    keys = router.add(make_calls(nonce), task="check")
    report = router.run(Policy(max_concurrency=3))
    assert report.complete and report.reused == len(answered)
    assert report.sent_live == 6 - len(answered)
    states = (tmp_path / ".router" / "state.jsonl").read_text().splitlines()
    sent = [json.loads(line)["key"] for line in states if '"sent"' in line]
    assert all(sent.count(key) == 1 for key in answered)
    assert all(result.ok for result in router.collect(keys).values())


def test_warm_then_batch(tmp_path, nonce):
    """One live call writes the prefix with a 1-hour lifetime, the others go
    in a batch with a breakpoint on it. Shows whether the batch API accepts the
    requests, and records how many of them read the prefix."""
    store = Path(os.environ.get("FF_REAL_API_STORE") or tmp_path)
    nonce_file = store / "nonce.txt"
    if nonce_file.exists():
        nonce = nonce_file.read_text()  # continue the earlier run
    else:
        store.mkdir(parents=True, exist_ok=True)
        nonce_file.write_text(nonce)
    calls = make_calls(nonce, groups=1, per_group=4)
    router = Router(store, strategy="warm_then_batch")
    keys = router.add(calls, task="check")
    report = router.run(Policy(deadline=BATCH_WAIT))
    assert report.gave_up == () and report.problems == ()
    if report.pending:
        assert len(report.pending) == 3
        pytest.skip(
            f"The batch is still pending after {BATCH_WAIT}. To collect it, run "
            f"this test again later with FF_REAL_API_STORE={store}"
        )
    results = router.collect(keys)
    assert all(result.ok for result in results.values())
    assert sorted(r["route"] for r in stored(store)) == ["batch"] * 3 + ["live"]
    hit_rate = router.profiles["anthropic/claude-haiku-5.5"].observed_hit_rate
    cached = [result.usage.cached_tokens for result in results.values()]
    print(f"\nBatch requests that read the live-written prefix: {hit_rate} {cached}")
    # (not asserted to be high: whether batches read it is what is measured)
    assert hit_rate is not None or not report.sent_batch


def test_generation_and_annotation_pipeline(tmp_path):
    """The model comparison pipeline with every call going through the router:
    two prompts, two models, generation then annotation."""
    from feedback_forensics.data.operations import load_ap
    from feedback_forensics.tools import ff_model_comparison, ff_modelgen

    other = "openrouter/google/gemini-3.5-flash-lite"
    prompts = [
        "In one short sentence: what is a prompt cache?",
        "In one short sentence: why sort before deduplicating?",
    ]
    kwargs = dict(
        prompts=prompts,
        model_names=[MODEL, other],
        reference_models=[MODEL],
        output_path=str(tmp_path),
        annotator_model=MODEL,
    )
    done = {"pending": [], "failed": [], "pending_models": []}
    assert ff_model_comparison.compare_models(**kwargs) == done
    for model in (MODEL, other):
        generations = ff_modelgen.load_generations(str(tmp_path), model)
        assert list(generations["prompt"]) == prompts
        assert generations["failure"].isna().all()
        assert all(len(response) > 10 for response in generations["response"])
    path = tmp_path / "annotations" / ff_model_comparison.COMBINED_AP_FILENAME
    ap = load_ap(path)
    assert len(ap["comparisons"]) == 2
    votes = [
        vote
        for comparison in ap["comparisons"]
        for annotation in comparison["annotations"].values()
        for vote in annotation.values()
    ]
    assert len(votes) > 50 and sum(str(v) == "invalid" for v in votes) < len(votes) / 2
    usage = ap["metadata"]["annotation_usage"]
    assert usage["num_calls"] == 2 and usage["num_failed_calls"] == 0
    assert 0 < usage["cost_usd"] < 0.02
    lines = sum(
        len(f.read_text().splitlines())
        for f in (tmp_path / "ff_cache").rglob("*.jsonl")
        if f.relative_to(tmp_path / "ff_cache").parts[0] in ("generation", "annotation")
    )
    assert lines == 6  # four generations, two annotation calls

    # Running again makes no call
    state = (tmp_path / "ff_cache" / ".router" / "state.jsonl").read_text()
    ff_model_comparison.compare_models(**kwargs)
    assert (tmp_path / "ff_cache" / ".router" / "state.jsonl").read_text() == state
