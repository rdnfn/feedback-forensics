"""Tests of the router on a fake provider (no network): queue, run, collect,
ordering on the live lane, budget, retries, and resuming on both lanes."""

import json
import random
from dataclasses import replace
from datetime import timedelta

import pytest

from feedback_forensics.router import router as router_module
from feedback_forensics.router.datatypes import (
    ANY_SETTINGS,
    BATCH,
    LIVE,
    Params,
    Policy,
    Result,
    Stage,
    Usage,
)
from feedback_forensics.router.fakes import SimulatedCrash, run_virtual
from feedback_forensics.router.router import Router, RouterBusyError
from feedback_forensics.router.store import Store
from feedback_forensics.router.strategies import (
    ASSUMED_OUTPUT_TOKENS,
    STRATEGIES,
    _output_tokens,
    make_plan,
    strategy,
)
from feedback_forensics.router.testutils import (
    FIXED,
    FIXED_END,
    MIDDLE_END,
    MODEL,
    PROFILE,
    PROFILES,
    make_call,
    make_calls,
    make_router,
)
from feedback_forensics.router.transports import AccountError, TransportError

HOUR = 3600
LATER = dict(deadline=timedelta(hours=30))


def run(router, start=0.0, **policy):
    """Run the router with virtual time (starting at `start` seconds)."""
    return run_virtual(router.arun(Policy(**policy)), start=start)


def stored_lines(path) -> list[dict]:
    """All lines of the call files of a store."""
    files = [
        f
        for f in path.rglob("*.jsonl")
        if f.relative_to(path).parts[0] not in ("pieces", "failures", ".router")
    ]
    return [json.loads(line) for f in files for line in f.read_text().splitlines()]


# --- Queue, run, collect ------------------------------------------------------


def test_queue_run_collect(tmp_path):
    router, fake = make_router(tmp_path)
    calls = make_calls(groups=3, per_group=4)
    keys = router.add(calls, task="annotation", group="openai/gpt-x")
    assert keys == [call.key for call in calls]
    assert fake.sent == []  # nothing is sent before `run`

    report = run(router)
    assert (report.calls, report.sent, report.sent_live, report.reused) == (
        12,
        12,
        12,
        0,
    )
    assert report.complete and report.strategy == "live_ordered"
    assert report.gave_up == () and report.pending == () and report.problems == ()
    assert report.cost_usd == pytest.approx(
        sum(call["usage"]["cost"] for call in fake.calls)
    )
    assert 0 < report.cost_usd < report.estimated_usd  # (answers are short)
    assert report.input_tokens == sum(len(call.text) for call in calls)

    results = router.collect(keys)
    assert list(results) == keys
    for call in calls:
        result = results[call.key]
        assert result.ok and result.text == f"answer {call.key[:8]}"
        assert result.tag is call.tag  # returned untouched
        assert (result.route, result.finish_reason) == ("live", "stop")
        assert result.usage.input_tokens == len(call.text)
    # Stored in the folder the caller named
    file = tmp_path / "annotation" / MODEL.replace("/", "_") / "openai_gpt-x.jsonl"
    assert len(file.read_text().splitlines()) == 12


def test_duplicate_calls_are_answered_once(tmp_path):
    router, fake = make_router(tmp_path)
    calls = make_calls(groups=2, per_group=2)
    copies = [replace(call, tag="copy") for call in calls]
    keys = router.add(calls + calls[:1])
    assert router.add(copies, task="elsewhere") == keys[:4]
    report = run(router)
    assert (report.calls, report.sent) == (4, 4)
    assert sorted(fake.sent) == sorted(set(keys))
    assert len(stored_lines(tmp_path)) == 4
    # Both callers get the result, with the tag of the call queued first
    results = router.collect(keys)
    assert len(results) == 4
    assert results[calls[0].key].tag is calls[0].tag


def test_stored_results_are_reused_across_runs(tmp_path):
    calls = make_calls(groups=2, per_group=3)
    router, fake = make_router(tmp_path)
    keys = router.add(calls)
    first = run(router)
    assert (first.sent, first.reused) == (6, 0)
    assert run(router).sent == 0  # running again sends nothing

    # A new process: only the new call is sent
    router, fake = make_router(tmp_path)
    new_call = make_call(5, 0)
    router.add(calls + [new_call])
    report = run(router)
    assert (report.calls, report.reused, report.sent) == (7, 6, 1)
    assert fake.sent == [new_call.key]
    results = router.collect(keys + [new_call.key])
    assert {results[key].route for key in keys} == {"store"}
    assert results[new_call.key].route == "live"
    assert results[keys[0]].text == f"answer {keys[0][:8]}"
    assert results[keys[0]].tag is calls[0].tag
    assert len(stored_lines(tmp_path)) == 7


def test_collect_without_answer(tmp_path):
    router, _ = make_router(tmp_path)
    (key,) = router.add(make_calls(1, 1))
    result = router.collect([key, "unknown"])
    assert not result[key].ok and "not run" in result[key].error
    assert result[key].text is None and result[key].route is None
    assert not result["unknown"].ok


def test_dry_run_sends_nothing(tmp_path):
    router, fake = make_router(tmp_path / "calls", strategy="auto")
    router.add(make_calls(groups=2, per_group=3))
    plan, layout = router.dry_run(Policy())
    assert layout is None
    assert plan.strategy == "live_ordered" and len(plan.steps) == 6
    assert plan.estimate.planned_usd < plan.estimate.as_given_usd
    plan, layout = router.dry_run(Policy(**LATER), check_layout=True)
    assert layout is not None and layout.findings == ()
    assert fake.sent == [] and fake.submissions == []
    assert not (tmp_path / "calls" / ".router").exists()
    # Calls with a stored answer are not planned
    run(router)
    router.add([make_call(4, 0)])
    assert len(router.dry_run()[0].steps) == 1


def test_only_one_run_per_store(tmp_path):
    router, _ = make_router(tmp_path)
    router.add(make_calls(1, 2))
    other, fake = make_router(tmp_path)
    other.add(make_calls(1, 2))

    async def run_both():
        from filelock import FileLock

        (tmp_path / ".router").mkdir()
        with FileLock(tmp_path / ".router" / "lock"):
            await other.arun()

    with pytest.raises(RouterBusyError):
        run_virtual(run_both())
    assert fake.sent == []


# --- Ordering on the live lane ------------------------------------------------


def test_no_call_starts_before_its_prefix_is_written(tmp_path):
    router, fake = make_router(tmp_path, latency=7.0)
    calls = make_calls(groups=5, per_group=6)
    random.Random(0).shuffle(calls)
    router.add(calls)
    plan, _ = router.dry_run(Policy(max_concurrency=4))
    report = run(router, max_concurrency=4)
    assert report.sent == 30

    times = {call["key"]: call for call in fake.calls}
    waiting = [step for step in plan.steps if step.after]
    assert len(waiting) == 29
    for step in waiting:
        assert times[step.call.key]["start"] >= times[step.after]["end"]
    # Hence every prefix is written exactly once, by one call, and read by all
    # other calls that share it: the fixed start and five middle parts
    assert report.cache_write_tokens == MIDDLE_END + 4 * (MIDDLE_END - FIXED_END)
    assert report.cached_tokens == 25 * MIDDLE_END + 4 * FIXED_END
    assert report.cached_share == report.cached_tokens / report.input_tokens
    # The concurrency cap holds
    events = sorted(
        [(c["start"], 1) for c in fake.calls] + [(c["end"], -1) for c in fake.calls],
        key=lambda e: (e[0], e[1]),
    )
    in_flight = peak = 0
    for _, change in events:
        in_flight += change
        peak = max(peak, in_flight)
    assert peak == 4
    # Calls that share a prefix run close together: one group after another
    order = sorted(fake.calls, key=lambda c: c["start"])
    groups = [router.collect([c["key"]])[c["key"]].tag["group"] for c in order]
    assert sum(a != b for a, b in zip(groups, groups[1:])) <= 2 * 4


@pytest.fixture
def arbitrary_order():
    """Strategy: the calls and breakpoints of `live_ordered`, sent in arbitrary
    order, without waiting for the calls that write the prefixes."""

    @strategy("arbitrary_order")
    def arbitrary(tree, profiles, policy):
        plan = STRATEGIES["live_ordered"](tree, profiles, policy)
        steps = [replace(step, after=None) for step in plan.steps]
        random.Random(0).shuffle(steps)
        return replace(plan, strategy="arbitrary_order", stages=(Stage(tuple(steps)),))

    yield "arbitrary_order"
    del STRATEGIES["arbitrary_order"]


def test_cached_share_of_ordered_against_arbitrary_order(tmp_path, arbitrary_order):
    """On a provider cache (entries are written when a call finishes, expire
    5 minutes after their last use, and are read only by later calls),
    `live_ordered` reads every shared prefix from the cache but once. The same
    calls with the same breakpoints in arbitrary order read much less, and
    write the same prefixes again and again."""
    # 40 groups of 6 calls. As in the annotation case, the part a group shares
    # (1,200 tokens) is longer than the fixed start (624) and the unique end
    calls = make_calls(groups=40, per_group=6, middle_lines=40)
    middle_end = FIXED_END + 40 * 30
    reports = {}
    for name in ("live_ordered", arbitrary_order):
        router, fake = make_router(tmp_path / name, strategy=name, latency=30.0)
        router.add(calls)
        reports[name] = run(router, max_concurrency=4)
        assert reports[name].sent == 240 and reports[name].complete
    ordered, arbitrary = reports["live_ordered"], reports[arbitrary_order]
    assert ordered.input_tokens == arbitrary.input_tokens

    # Ordered: the most that can be read (all but the first call of each group
    # read the middle part too, the first of each group but one the fixed
    # start), and every prefix is written once
    best = 200 * middle_end + 39 * FIXED_END
    assert ordered.cached_tokens == best
    assert ordered.cache_write_tokens == middle_end + 39 * (middle_end - FIXED_END)
    assert ordered.cached_share == pytest.approx(0.83, abs=0.005)
    # Arbitrary order: calls of a group are minutes apart (their middle part
    # has expired) or in flight together (each writes it)
    assert arbitrary.cached_share == pytest.approx(0.63, abs=0.02)
    assert arbitrary.cache_write_tokens > 2.5 * ordered.cache_write_tokens
    assert ordered.cost_usd < 0.6 * arbitrary.cost_usd
    # The plan's estimate of the cached tokens is what the provider reports
    plan = make_plan(calls, PROFILES, Policy(max_concurrency=4), "live_ordered")
    assert plan.estimate.cached_tokens == best


def test_first_call_is_replaced_if_it_fails(tmp_path):
    """If the call that writes a prefix fails, one of the calls waiting for it
    takes its place (they do not all write the prefix)."""
    router, fake = make_router(tmp_path)
    calls = make_calls(groups=1, per_group=5)
    router.add(calls)
    plan, _ = router.dry_run()
    first = plan.steps[0].call.key
    fake.live_errors[first] = [TransportError("bad request", 400)]
    report = run(router)
    assert report.gave_up == ((first, "TransportError: bad request"),)
    assert report.sent == 5 and len(fake.calls) == 4
    assert report.cache_write_tokens == MIDDLE_END  # written once
    assert report.cached_tokens == 3 * MIDDLE_END
    result = router.collect([first])[first]
    assert not result.ok and "bad request" in result.error


# --- Budget and retries -------------------------------------------------------


def test_budget_stop(tmp_path):
    calls = make_calls(groups=2, per_group=5)
    router, fake = make_router(tmp_path)
    keys = router.add(calls)
    plan, _ = router.dry_run()
    budget = sum(step.estimated_usd for step in plan.steps[:4]) * 1.001
    report = run(router, budget_usd=budget, max_concurrency=2)
    assert 1 <= report.sent < 10 and not report.complete
    assert report.cost_usd <= budget
    assert len(report.gave_up) == 10 - report.sent
    assert {reason for _, reason in report.gave_up} == {f"budget of ${budget} reached"}
    results = router.collect(keys)
    assert sum(r.ok for r in results.values()) == report.sent
    assert all("budget" in r.error for r in results.values() if not r.ok)

    # Running again without the limit sends the remaining calls only
    router, fake = make_router(tmp_path)
    router.add(calls)
    second = run(router)
    assert second.complete and second.sent == 10 - report.sent
    assert second.reused == report.sent


def test_budget_stop_for_batches(tmp_path):
    router, fake = make_router(tmp_path, strategy="batch")
    router.add(make_calls(groups=2, per_group=3))
    report = run(router, budget_usd=1e-9, **LATER)
    assert fake.submissions == [] and report.sent == 0
    assert len(report.gave_up) == 6 and "budget" in report.gave_up[0][1]


def accept(result: Result) -> bool:
    return "bad" not in result.text


def failures(path) -> list[dict]:
    """All lines of the files of failed attempts of a store."""
    files = (path / "failures").rglob("*.jsonl")
    return [json.loads(line) for f in files for line in f.read_text().splitlines()]


def test_rejected_answers_are_asked_again_once(tmp_path):
    calls = make_calls(groups=1, per_group=3)
    flaky, hopeless, fine = (call.key for call in calls)
    attempts: dict[str, int] = {}

    def answer(request):
        attempts[request.key] = attempts.get(request.key, 0) + 1
        if request.key == hopeless:
            return f"bad answer {attempts[request.key]}"
        if request.key == flaky and attempts[request.key] == 1:
            return "bad answer"
        return "good answer"

    router, fake = make_router(tmp_path, answer=answer)
    keys = router.add(calls, task="check")
    report = run(router, accept=accept)
    # A rejected answer is asked again, once
    assert attempts == {flaky: 2, hopeless: 2, fine: 1}
    assert report.sent_live == 5 and report.failed_attempts == 3
    assert report.gave_up == ((hopeless, "answer rejected"),)
    assert not report.complete
    results = router.collect(keys)
    assert results[flaky].text == results[fine].text == "good answer"
    # Still bad: reported, with its last answer
    assert not results[hopeless].ok and results[hopeless].text == "bad answer 2"
    assert report.cost_usd == pytest.approx(sum(c["usage"]["cost"] for c in fake.calls))

    # Only usable answers are answers of the calls. Every failed attempt is
    # recorded, with the rejected answer (it was paid for)
    assert sorted(line["key"] for line in stored_lines(tmp_path)) == sorted(
        [flaky, fine]
    )
    recorded = failures(tmp_path)
    assert sorted(
        (f["key"], f["attempt"], f["reason"], f["text"]) for f in recorded
    ) == sorted(
        [
            (flaky, 1, "rejected", "bad answer"),
            (hopeless, 1, "rejected", "bad answer 1"),
            (hopeless, 2, "rejected", "bad answer 2"),
        ]
    )
    assert all(
        f["usage"]["input_tokens"] > 0 and f["route"] == "live" for f in recorded
    )
    file = tmp_path / "failures" / "check" / (MODEL.replace("/", "_") + ".jsonl")
    assert len(file.read_text().splitlines()) == 3

    # Running again: the call without usable answer is asked again
    router, fake = make_router(tmp_path, answer=lambda request: "good at last")
    router.add(calls, task="check")
    report = run(router, accept=accept)
    assert (report.reused, report.sent) == (2, 1) and report.complete
    assert fake.sent == [hopeless]
    assert router.collect([hopeless])[hopeless].text == "good at last"
    # Without the caller's check, every answer is usable
    router, fake = make_router(tmp_path / "other", answer=lambda request: "bad")
    router.add(calls)
    assert len(run(router, accept=accept, retries=0).gave_up) == 3
    assert len(fake.sent) == 3 and len(failures(tmp_path / "other")) == 3
    assert run(router).complete and len(fake.sent) == 6


def test_failed_calls_are_sent_again(tmp_path):
    calls = make_calls(groups=1, per_group=3)
    flaky, broken, invalid = (call.key for call in calls)
    router, fake = make_router(tmp_path)
    fake.live_errors = {
        flaky: [TransportError("overloaded", 529, retryable=True)] * 5,
        broken: [TransportError("overloaded", 529, retryable=True)] * 9,
        # Not worth repeating
        invalid: [TransportError("invalid request", 400)] * 5,
    }
    router.add(calls)
    report = run(router)
    # Up to five further attempts after a failure without answer
    assert fake.sent.count(flaky) == 6
    assert fake.sent.count(broken) == 6
    assert fake.sent.count(invalid) == 1
    assert dict(report.gave_up) == {
        broken: "TransportError: overloaded",
        invalid: "TransportError: invalid request",
    }
    assert router.collect([flaky])[flaky].ok
    assert report.sent_live == 13 and report.failed_attempts == 12
    recorded = failures(tmp_path)
    assert len(recorded) == 12
    assert {(f["reason"], f["text"]) for f in recorded} == {("error", None)}
    assert [f["attempt"] for f in recorded if f["key"] == broken] == [1, 2, 3, 4, 5, 6]
    assert {f["error"] for f in recorded if f["key"] == invalid} == {
        "TransportError: invalid request"
    }
    assert {f["error"] for f in recorded if f["key"] != invalid} == {
        "TransportError: overloaded"
    }
    # The next run tries the failed calls again
    fake.live_errors = {}
    assert run(router).complete and len(fake.sent) == 15
    assert run(router, transport_retries=0).reused == 3


def test_account_error_stops_the_run(tmp_path):
    calls = make_calls(groups=1, per_group=6)
    router, fake = make_router(tmp_path)
    keys = router.add(calls)
    plan, _ = router.dry_run()
    third = plan.steps[2].call.key
    fake.live_errors[third] = [AccountError("no credits left", 402)]
    with pytest.raises(AccountError, match="no credits"):
        run(router, max_concurrency=1)
    # No further calls were sent; answers received before are stored
    assert len(fake.sent) == 3
    results = router.collect(keys)
    assert sum(r.ok for r in results.values()) == 2
    assert all("account" in r.error for r in results.values() if not r.ok)
    assert run(router).complete and len(fake.sent) == 3 + 4


# --- Resuming -----------------------------------------------------------------


def test_resume_after_interruption_on_the_live_lane(tmp_path):
    calls = make_calls(groups=3, per_group=5)
    router, fake = make_router(tmp_path)
    router.add(calls)
    fake.crash_after = 8
    with pytest.raises(SimulatedCrash):
        run(router, max_concurrency=3)
    answered = {line["key"] for line in stored_lines(tmp_path)}
    assert answered == {call["key"] for call in fake.calls} and 1 <= len(answered) <= 8
    in_flight = set(fake.sent) - answered

    # The same script again: answered calls are not sent a second time
    router, fake = make_router(tmp_path)
    keys = router.add(calls)
    report = run(router, max_concurrency=3)
    assert report.complete and report.reused == len(answered)
    assert not set(fake.sent) & answered
    assert len(fake.sent) == len(set(fake.sent)) == 15 - len(answered)
    # Calls in flight at the interruption have no answer: sent again, reported
    assert report.interrupted == len(in_flight) >= 1
    assert all(r.ok for r in router.collect(keys).values())
    assert len(stored_lines(tmp_path)) == 15
    # The prefixes are written again (once): those of the first run have expired
    assert fake.calls[0]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert report.cache_write_tokens <= MIDDLE_END + 2 * (MIDDLE_END - FIXED_END)
    assert report.cache_write_tokens >= MIDDLE_END


def test_batches(tmp_path):
    router, fake = make_router(tmp_path, strategy="batch")
    calls = make_calls(groups=2, per_group=3)
    keys = router.add(calls, task="generation")
    report = run(router, **LATER)
    assert (report.sent_batch, report.sent_live, report.complete) == (6, 0, True)
    assert report.strategy == "batch"
    assert sorted(fake.submissions[0]) == sorted(keys) and fake.sent == []
    results = router.collect(keys)
    assert {r.route for r in results.values()} == {"batch"}
    assert all(r.text == f"answer {key[:8]}" for key, r in results.items())
    assert {line["batch_id"] for line in stored_lines(tmp_path)} == {"batch_1"}
    # At half the price, without caching
    assert report.cached_tokens == 0
    assert report.cost_usd == pytest.approx(report.estimated_usd, rel=0.2)
    assert not (tmp_path / ".router" / "batches.json").exists()
    assert not (tmp_path / ".router" / "plan.json").exists()


def test_pending_batch_is_collected_by_a_later_run(tmp_path):
    """A batch still pending at the deadline: running again collects it,
    without submitting anything again."""
    calls = make_calls(groups=2, per_group=3)
    router, fake = make_router(tmp_path, strategy="batch", batch_delay=40 * HOUR)
    keys = router.add(calls)
    report = run(router, **LATER)
    assert report.sent_batch == 6 and not report.complete
    assert report.pending == tuple(sorted(keys)) and report.gave_up == ()
    assert "pending" in router.collect(keys)[keys[0]].error
    assert fake.polls > 100  # it waited until the deadline

    # Later, a new process with the same provider
    router = Router(tmp_path, strategy="batch", profiles=PROFILES, transport=fake)
    router.add(calls)
    still = run(router, start=31 * HOUR, deadline=timedelta(hours=1))
    assert still.pending == report.pending and still.sent == 0
    # Results are needed now: the calls of the pending batch are not sent live
    now = run(router, start=32 * HOUR, deadline=None)
    assert now.pending == report.pending and now.sent == 0 and fake.sent == []

    done = run(router, start=41 * HOUR, **LATER)
    assert done.complete and done.sent == 0 and len(fake.submissions) == 1
    assert done.cost_usd > 0
    assert all(r.ok and r.route == "batch" for r in router.collect(keys).values())
    assert len(stored_lines(tmp_path)) == 6
    assert run(router, start=42 * HOUR, **LATER).reused == 6


@pytest.mark.parametrize("created", [True, False])
def test_interrupted_batch_submission(tmp_path, created):
    """The response to a submission is lost: the batch is found again if it was
    created, and submitted again only if it was not."""
    calls = make_calls(groups=2, per_group=3)
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(calls)
    fake.lose_submit_response = True if created else "not_created"
    report = run(router, **LATER)
    assert report.sent == 0 and not report.complete
    assert "not known whether it was created" in report.problems[0]
    assert len(fake.submissions) == (1 if created else 0)
    state = json.loads((tmp_path / ".router" / "batches.json").read_text())
    assert state["batches"][0]["batch_id"] is None
    assert sorted(state["batches"][0]["custom_ids"]) == sorted(keys)
    # Its calls count as pending: they are not sent again in the meantime
    assert report.pending == tuple(sorted(keys))

    fake.lose_submit_response = False
    router, _ = make_router(tmp_path, strategy="batch")
    router.transport = fake
    router.add(calls)
    report = run(router, start=2 * HOUR, **LATER)
    assert report.complete and len(fake.submissions) == 1
    assert report.sent_batch == (0 if created else 6)
    assert len(stored_lines(tmp_path)) == 6
    states = (tmp_path / ".router" / "state.jsonl").read_text()
    assert states.count('"submitted"') == (0 if created else 6)


def test_batches_are_split_by_size(tmp_path, monkeypatch):
    calls = make_calls(groups=1, per_group=6)
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(calls)
    # (room for two requests of about 400 bytes per batch, not for three)
    monkeypatch.setattr(router_module, "MAX_BATCH_BYTES", 1000)
    assert run(router, **LATER).complete
    sizes = [len(submission) for submission in fake.submissions]
    assert len(sizes) > 1 and sum(sizes) == 6
    assert sorted(key for s in fake.submissions for key in s) == sorted(keys)


def test_rejected_batch_submission(tmp_path):
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(make_calls(groups=1, per_group=3))
    fake.reject_submit = True
    report = run(router, **LATER)
    assert len(report.gave_up) == 3 and "rejected" in report.gave_up[0][1]
    assert not (tmp_path / ".router" / "batches.json").exists()
    fake.reject_submit = False
    assert run(router, **LATER).complete and len(fake.submissions) == 1


@pytest.fixture
def repeat_any_share(monkeypatch):
    """Tests on batches of a few requests: all of them may be repeated live."""
    monkeypatch.setattr(router_module, "MAX_LIVE_REPEAT_SHARE", 1.0)


def test_many_requests_failed_in_a_batch_are_not_repeated_live(tmp_path):
    """More than a fifth of a batch without usable answer: left to the next run."""
    calls = make_calls(groups=1, per_group=10)
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(calls)
    fake.failed_in_batch = set(keys[:3])
    report = run(router, **LATER)
    assert fake.sent == [] and report.sent_live == 0
    assert sorted(key for key, _ in report.gave_up) == sorted(keys[:3])
    assert any("not repeated on the live lane" in p for p in report.problems)
    # Two of ten are repeated
    router, fake = make_router(tmp_path / "few", strategy="batch")
    keys = router.add(calls)
    fake.failed_in_batch = set(keys[:2])
    report = run(router, **LATER)
    assert sorted(fake.sent) == sorted(keys[:2]) and report.complete
    # A single one always is, also in a small batch
    router, fake = make_router(tmp_path / "small", strategy="batch")
    keys = router.add(make_calls(groups=1, per_group=3))
    fake.failed_in_batch = {keys[0]}
    report = run(router, **LATER)
    assert fake.sent == [keys[0]] and report.complete


def test_requests_failed_in_a_batch_are_repeated_live(tmp_path, repeat_any_share):
    calls = make_calls(groups=1, per_group=4)
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(calls)
    fake.failed_in_batch = {keys[1]}
    # A result that cannot be read, and one of an unknown request
    fake.extra_results = [
        {"custom_id": keys[2], "response": {"status_code": 200, "body": {}}},
        {"custom_id": "unknown", "response": {"status_code": 200, "body": {}}},
    ]
    report = run(router, **LATER)
    assert report.complete and report.sent_batch == 4
    assert sorted(fake.sent) == sorted([keys[1]])
    routes = {key: r.route for key, r in router.collect(keys).items()}
    assert routes == {
        keys[0]: "batch",
        keys[1]: "live",
        keys[2]: "batch",
        keys[3]: "batch",
    }
    # Kept as received
    unmatched = json.loads(
        (tmp_path / ".router" / "unmatched" / "batch_1.json").read_text()
    )
    assert [r["custom_id"] for r in unmatched["results"]] == ["unknown"]
    assert "not of a call of the batch" in report.problems[0]


def test_unreadable_batch_result_is_kept_and_repeated(tmp_path, repeat_any_share):
    calls = make_calls(groups=1, per_group=2)
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(calls)
    fake.failed_in_batch = {keys[0]}
    fake.partial_results = 0
    fake.extra_results = [
        {
            "custom_id": keys[0],
            "response": {"status_code": 200, "body": {"choices": []}},
        },
        "not even an object",
    ]
    report = run(router, **LATER)
    assert sorted(fake.sent) == sorted(keys) and report.complete
    unmatched = json.loads(
        (tmp_path / ".router" / "unmatched" / "batch_1.json").read_text()
    )
    assert len(unmatched["results"]) == 2


def test_incomplete_batch_keeps_partial_results(tmp_path):
    """A batch that expired: its results are stored, the remaining calls are
    reported, not silently sent at the full price of the live lane."""
    calls = make_calls(groups=1, per_group=5)
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(calls)
    fake.batch_status, fake.partial_results = "expired", 2
    report = run(router, **LATER)
    assert fake.sent == [] and not report.complete
    assert len(report.gave_up) == 3 and report.pending == ()
    assert "no result (batch batch_1 expired)" in report.gave_up[0][1]
    assert "did not complete" in report.problems[0]
    assert sum(r.ok for r in router.collect(keys).values()) == 2
    # Running again submits the remaining calls
    fake.batch_status, fake.partial_results = "completed", None
    report = run(router, start=2 * HOUR, **LATER)
    assert report.complete and report.reused == 2
    assert [len(s) for s in fake.submissions] == [5, 3]


def test_batch_unknown_to_the_provider_is_kept(tmp_path):
    calls = make_calls(groups=1, per_group=3)
    router, fake = make_router(tmp_path, strategy="batch", batch_delay=40 * HOUR)
    keys = router.add(calls)
    run(router, **LATER)
    fake.unknown_batches = True
    report = run(router, start=41 * HOUR, **LATER)
    # It may be running nonetheless: kept, and its calls are not sent again
    assert report.pending == tuple(sorted(keys)) and report.sent == 0
    assert "not found" in report.problems[0] and "abandon" in report.problems[0]
    assert (tmp_path / ".router" / "batches.json").exists()
    fake.unknown_batches = False
    assert run(router, start=42 * HOUR, **LATER).complete
    assert len(fake.submissions) == 1


def test_batch_results_are_stored_once_if_storing_is_interrupted(tmp_path, monkeypatch):
    calls = make_calls(groups=1, per_group=5)
    router, fake = make_router(tmp_path, strategy="batch", batch_delay=40 * HOUR)
    router.add(calls)
    run(router, **LATER)

    put, count = router.store.put, 0

    def interrupted_put(*args, **kwargs):
        nonlocal count
        count += 1
        if count > 2:
            raise SimulatedCrash()
        return put(*args, **kwargs)

    monkeypatch.setattr(router.store, "put", interrupted_put)
    with pytest.raises(SimulatedCrash):
        run(router, start=41 * HOUR, **LATER)
    assert len(stored_lines(tmp_path)) == 2

    router = Router(tmp_path, strategy="batch", profiles=PROFILES, transport=fake)
    router.add(calls)
    report = run(router, start=42 * HOUR, **LATER)
    assert report.complete and len(fake.submissions) == 1 and fake.sent == []
    lines = stored_lines(tmp_path)
    assert len(lines) == 5 and len({line["key"] for line in lines}) == 5


def test_rejected_batch_answers_are_retried_live(tmp_path, repeat_any_share):
    calls = make_calls(groups=1, per_group=3)
    seen = set()

    def answer(request):
        first = request.key not in seen
        seen.add(request.key)
        return "bad" if first and request.key == calls[0].key else "good"

    router, fake = make_router(tmp_path, strategy="batch", answer=answer)
    keys = router.add(calls)
    report = run(router, accept=accept, **LATER)
    assert report.complete and fake.sent == [keys[0]]
    assert {r.text for r in router.collect(keys).values()} == {"good"}


# --- Strategies with stages ---------------------------------------------------


def cached(fake, lane) -> list[int]:
    return [
        c["usage"]["prompt_tokens_details"]["cached_tokens"]
        for c in fake.calls
        if c["lane"] == lane
    ]


def test_warm_then_batch(tmp_path):
    """Stage 1: one live call writes the fixed prefix (1-hour lifetime).
    Stage 2: batches that read it. The hit rate is recorded in the profile."""
    calls = make_calls(groups=3, per_group=4)
    router, fake = make_router(tmp_path, strategy="warm_then_batch")
    keys = router.add(calls)
    report = run(router, **LATER)
    assert report.complete and (report.sent_live, report.sent_batch) == (1, 11)
    assert report.strategy == "warm_then_batch"
    # The live call came first, with a 1-hour breakpoint on the fixed prefix
    (request,) = fake.requests
    blocks = request.body["messages"][1]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert len(request.body["messages"][0]["content"] + blocks[0]["text"]) == FIXED_END
    assert fake.calls[0]["lane"] == "live"
    assert fake.calls[0]["end"] <= min(c["start"] for c in fake.calls[1:])
    assert cached(fake, "batch") == [FIXED_END] * 11
    assert report.cached_tokens == 11 * FIXED_END
    assert report.cost_usd == pytest.approx(sum(c["usage"]["cost"] for c in fake.calls))

    # All batch requests read the prefix: recorded, also for later processes
    assert router.profiles[PROFILE.model].observed_hit_rate == 1.0
    router, _ = make_router(tmp_path / "other")
    assert router.profiles[PROFILE.model].observed_hit_rate is None
    router, _ = make_router(tmp_path)
    assert router.profiles[PROFILE.model].observed_hit_rate == 1.0
    assert router.profiles[PROFILE.model].cache_in_batch is True


def test_observed_hit_rate_guides_auto(tmp_path):
    """If batches turn out not to read a prefix written live, `auto` stops
    planning for it."""
    from feedback_forensics.router.strategies_test import mostly_unique_calls

    calls = mostly_unique_calls(60)
    later = Policy(**LATER)
    measured = {PROFILE.model: replace(PROFILE, observed_hit_rate=1.0)}
    router, fake = make_router(
        tmp_path, strategy="auto", profiles=measured, batch_reads_live_cache=False
    )
    router.add(calls[:30])
    assert router.dry_run(later)[0].strategy == "warm_then_batch"
    report = run(router, **LATER)
    assert report.complete and report.strategy == "warm_then_batch"
    assert report.cached_tokens == 0
    assert router.profiles[PROFILE.model].observed_hit_rate == 0.0
    assert router.profiles[PROFILE.model].cache_in_batch is False

    # A later process, with the same profiles as before: the observation counts
    router, fake = make_router(tmp_path, strategy="auto", profiles=measured)
    assert router.profiles[PROFILE.model].observed_hit_rate == 0.0
    router.add(calls)
    assert router.dry_run(later)[0].strategy == "batch"


def test_batch_chain_continues_across_runs(tmp_path):
    """Stage 1 (a small batch writes the prefix) is still pending at the
    deadline. Running again continues the same plan: stage 2 follows, and no
    second batch is sent to write the prefix."""
    calls = make_calls(groups=3, per_group=4)
    router, fake = make_router(tmp_path, strategy="batch_chain", batch_delay=20 * HOUR)
    keys = router.add(calls)
    first = run(router, deadline=timedelta(hours=10))
    assert [len(s) for s in fake.submissions] == [1]
    assert len(first.pending) == 1 and len(first.gave_up) == 11
    assert (tmp_path / ".router" / "plan.json").exists()

    router = Router(tmp_path, strategy="batch_chain", profiles=PROFILES, transport=fake)
    router.add(calls)
    second = run(router, start=20.5 * HOUR, deadline=timedelta(hours=10))
    assert [len(s) for s in fake.submissions] == [1, 11]
    assert second.reused == 0 and second.sent_batch == 11
    assert len(second.pending) == 11 and second.gave_up == ()
    # Stage 1 ended at an unknown time before this run: its prefix may have
    # expired (1-hour lifetime). Stage 2 is sent without breakpoints, rather
    # than have every request pay to write the prefix again.
    assert cached(fake, "batch") == [0] * 12

    third = run(router, start=42 * HOUR, deadline=timedelta(hours=10))
    assert third.complete and third.sent == 0
    assert [len(s) for s in fake.submissions] == [1, 11]
    assert all(r.ok for r in router.collect(keys).values())
    assert third.cache_write_tokens == 0
    # No request was sent to read the prefix: no hit rate is recorded
    assert router.profiles[PROFILE.model].observed_hit_rate is None
    assert not (tmp_path / ".router" / "plan.json").exists()
    state = (tmp_path / ".router" / "state.jsonl").read_text().splitlines()
    states = [json.loads(line)["state"] for line in state]
    assert states.count("submitted") == states.count("answered") == 12


def test_batch_chain_in_one_run(tmp_path):
    router, fake = make_router(tmp_path, strategy="batch_chain", batch_delay=HOUR)
    router.add(make_calls(groups=3, per_group=4))
    report = run(router, deadline=timedelta(hours=60))
    assert report.complete and [len(s) for s in fake.submissions] == [1, 11]
    # Stage 2 was submitted once the prefix was written: its requests read it
    assert cached(fake, "batch") == [0] + [FIXED_END] * 11
    assert report.cache_write_tokens == FIXED_END
    assert router.profiles[PROFILE.model].observed_hit_rate == 1.0


def test_calls_of_several_models(tmp_path):
    other = replace(PROFILE, model="x/other", batch_model=None, max_breakpoints=0)
    profiles = {**PROFILES, other.model: other}
    router, fake = make_router(tmp_path, strategy="auto", profiles=profiles)
    calls = make_calls(groups=2, per_group=3) + make_calls(
        groups=2, per_group=3, model="openrouter/x/other"
    )
    keys = router.add(calls, task="generation")
    report = run(router)
    assert report.complete and report.sent_live == 12
    # The model without breakpoints gets none, and caches nothing
    for request in fake.requests:
        blocks = isinstance(request.body["messages"][1]["content"], list)
        assert blocks == (request.model == MODEL)
    files = sorted(f.name for f in (tmp_path / "generation").iterdir())
    assert files == [
        "openrouter_anthropic_claude-haiku-5.5.jsonl",
        "openrouter_x_other.jsonl",
    ]


def test_failed_request_to_the_batch_api_keeps_the_batches(tmp_path, monkeypatch):
    calls = make_calls(groups=1, per_group=3)
    router, fake = make_router(tmp_path, strategy="batch")
    keys = router.add(calls)
    poll = fake.poll

    async def failing_poll(entry):
        raise TransportError("service unavailable", 503, retryable=True)

    monkeypatch.setattr(fake, "poll", failing_poll)
    for start in (0, 2 * HOUR):  # while waiting, and when a run starts
        report = run(router, start=start, **LATER)
        assert report.pending == tuple(sorted(keys)) and fake.sent == []
        assert "Request to the batch API failed" in report.problems[0]
        assert len(fake.submissions) == 1
    monkeypatch.setattr(fake, "poll", poll)
    assert run(router, start=3 * HOUR, **LATER).complete
    assert len(fake.submissions) == 1


def test_no_retries(tmp_path, repeat_any_share):
    calls = make_calls(groups=1, per_group=2)
    router, fake = make_router(tmp_path, strategy="batch", answer=lambda r: "bad")
    keys = router.add(calls)
    fake.failed_in_batch = {keys[0]}
    report = run(router, accept=accept, retries=0, transport_retries=0, **LATER)
    # Nothing is repeated on the live lane; the reasons are kept
    assert fake.sent == []
    assert sorted(f["reason"] for f in failures(tmp_path)) == ["error", "rejected"]
    assert {f["batch_id"] for f in failures(tmp_path)} == {"batch_1"}
    assert dict(report.gave_up) == {
        keys[0]: "request failed in batch batch_1",
        keys[1]: "answer rejected",
    }


# --- Found in review ----------------------------------------------------------


def test_batch_of_another_queue_is_left_alone(tmp_path):
    """Two scripts share a store. A run of one does not consume the pending
    batch of the other (it could not store its answers)."""
    mine, theirs = (
        make_calls(groups=1, per_group=3),
        make_calls(groups=2, per_group=3)[3:],
    )
    router_a, fake = make_router(tmp_path, strategy="batch", batch_delay=40 * HOUR)
    keys = router_a.add(mine)
    assert len(run(router_a, **LATER).pending) == 3

    router_b = Router(tmp_path, strategy="batch", profiles=PROFILES, transport=fake)
    router_b.add(theirs)
    fake.batch_delay = HOUR
    report = run(router_b, start=41 * HOUR, **LATER)
    assert report.complete and report.problems == ()
    assert not (tmp_path / ".router" / "unmatched").exists()
    state = json.loads((tmp_path / ".router" / "batches.json").read_text())
    assert [sorted(e["custom_ids"]) for e in state["batches"]] == [sorted(keys)]

    router_a = Router(tmp_path, strategy="batch", profiles=PROFILES, transport=fake)
    router_a.add(mine)
    report = run(router_a, start=45 * HOUR, **LATER)
    assert report.complete and report.sent == 0
    assert [len(s) for s in fake.submissions] == [3, 3]


def test_batch_shared_by_two_queues(tmp_path):
    """A run that has only some calls of a batch stores those, and leaves the
    others tracked for the run that has them."""
    calls = make_calls(groups=1, per_group=4)
    router, fake = make_router(tmp_path, strategy="batch", batch_delay=40 * HOUR)
    router.add(calls)
    run(router, **LATER)

    part = Router(tmp_path, strategy="batch", profiles=PROFILES, transport=fake)
    part.add(calls[:1])
    report = run(part, start=41 * HOUR, **LATER)
    assert report.complete and report.sent == 0 and report.problems == ()
    state = json.loads((tmp_path / ".router" / "batches.json").read_text())
    assert sorted(state["batches"][0]["custom_ids"]) == sorted(c.key for c in calls[1:])

    router = Router(tmp_path, strategy="batch", profiles=PROFILES, transport=fake)
    keys = router.add(calls)
    report = run(router, start=42 * HOUR, **LATER)
    assert report.complete and report.sent == 0 and report.problems == ()
    assert len(fake.submissions) == 1 and len(stored_lines(tmp_path)) == 4
    assert not (tmp_path / ".router" / "batches.json").exists()
    assert all(r.ok for r in router.collect(keys).values())


def test_router_sees_answers_stored_after_it_was_created(tmp_path):
    calls = make_calls(groups=1, per_group=4)
    first, fake = make_router(tmp_path)
    second = Router(
        tmp_path, strategy="live_ordered", profiles=PROFILES, transport=fake
    )
    first.add(calls)
    second.add(calls)
    assert run(first).sent == 4
    report = run(second)
    assert (report.sent, report.reused) == (0, 4) and len(fake.sent) == 4


def test_resumed_plan_continues_past_a_call_that_keeps_failing(tmp_path):
    """On a resumed plan, a call that fails again does not hold up the calls
    after it (also beyond the window of calls started ahead)."""
    calls = make_calls(groups=3, per_group=6)
    by_tag = {(c.tag["group"], c.tag["i"]): c.key for c in calls}
    done = {by_tag[0, 0], by_tag[1, 0]} | {by_tag[0, i] for i in range(2, 6)}
    broken = by_tag[0, 1]
    router, fake = make_router(tmp_path)
    router.add(calls)
    fake.live_errors = {
        key: [TransportError("overloaded", 529, retryable=True)]
        for key in by_tag.values()
        if key not in done
    }
    fake.live_errors[broken] = [TransportError("bad request", 400)] * 9
    first = run(router, transport_retries=0, max_concurrency=1)
    assert {key for key, _ in first.gave_up} == set(by_tag.values()) - done

    router, _ = make_router(tmp_path)
    router.transport = fake
    router.add(calls)
    second = run(router, transport_retries=0, max_concurrency=1)
    assert second.gave_up == ((broken, "TransportError: bad request"),)
    assert second.sent == 12


def test_calls_added_while_a_batch_is_pending_are_planned_once(tmp_path):
    calls = make_calls(groups=2, per_group=4)
    router, fake = make_router(
        tmp_path, strategy="warm_then_batch", batch_delay=90 * HOUR
    )
    router.add(calls[:4])
    run(router, **LATER)
    assert len(fake.sent) == 1 and [len(s) for s in fake.submissions] == [3]
    for start in (31, 62):
        router = Router(
            tmp_path, strategy="warm_then_batch", profiles=PROFILES, transport=fake
        )
        router.add(calls)
        report = run(router, start=start * HOUR, deadline=timedelta(hours=1))
        assert len(report.pending) == 6
        # The new calls were sent by the first of these runs, and only then
        assert len(fake.sent) == 2 and [len(s) for s in fake.submissions] == [3, 3]


def test_breakpoints_only_for_prefixes_written_in_this_run(tmp_path):
    """Two fixed prefixes, and the call writing one of them fails: the batch
    requests of its group are sent without breakpoint (they would each pay to
    write the prefix), and do not count as cache misses."""
    calls = make_calls(groups=1, per_group=5) + make_calls(
        groups=1, per_group=5, fixed=lines_other()
    )
    router, fake = make_router(tmp_path, strategy="warm_then_batch")
    keys = router.add(calls)
    plan, _ = router.dry_run(Policy(**LATER))
    writers = [step.call.key for step in plan.stages[0].steps]
    assert len(writers) == 2
    fake.live_errors[writers[0]] = [TransportError("bad request", 400)]
    report = run(router, transport_retries=0, **LATER)
    assert report.gave_up == ((writers[0], "TransportError: bad request"),)
    assert sorted(cached(fake, "batch")) == [0] * 4 + [MIDDLE_END] * 4
    assert report.cache_write_tokens == MIDDLE_END  # by the other writer only
    assert router.profiles[PROFILE.model].observed_hit_rate == 1.0


def lines_other() -> str:
    from feedback_forensics.router.testutils import lines

    return lines("other instructions", 20)


def test_models_do_not_wait_for_each_other(tmp_path):
    """A model whose plan is one batch does not delay the second stage of
    another model's plan (its 1-hour prefix would expire)."""
    other = replace(PROFILE, model="x/other", max_breakpoints=0)
    profiles = {**PROFILES, other.model: other}
    router, fake = make_router(
        tmp_path, strategy="warm_then_batch", profiles=profiles, batch_delay=5 * HOUR
    )
    router.add(make_calls(groups=1, per_group=4))
    router.add(make_calls(groups=1, per_group=4, model="openrouter/x/other"))
    report = run(router, **LATER)
    assert report.complete and [len(s) for s in fake.submissions] == [4, 3]
    # The second stage was submitted right after the live call, and read its prefix
    assert sorted(cached(fake, "batch")) == [0] * 4 + [MIDDLE_END] * 3
    starts = {c["start"] for c in fake.calls if c["lane"] == "batch"}
    assert max(starts) < HOUR


def test_provider_error_within_a_completion_is_retried(tmp_path):
    router, fake = make_router(tmp_path)
    (key,) = router.add(make_calls(1, 1))
    serve, attempts = fake._serve, []

    def failing_once(request, lane, now):
        completion, writes = serve(request, lane, now)
        attempts.append(request.key)
        if len(attempts) == 1:
            completion["choices"][0].update(finish_reason="error", error={"code": 502})
            completion["choices"][0]["message"]["content"] = ""
        return completion, writes

    fake._serve = failing_once
    report = run(router)
    assert report.complete and len(attempts) == 2
    assert router.collect([key])[key].text.startswith("answer")
    assert len(stored_lines(tmp_path)) == 1


def test_tags_and_task_names_are_checked_when_queued(tmp_path):
    router, fake = make_router(tmp_path)
    (call,) = make_calls(1, 1)
    with pytest.raises(ValueError, match="cannot be stored as JSON"):
        router.add([replace(call, tag={(1, 2): "tuple key"})])
    with pytest.raises(ValueError, match="task name"):
        router.add([call], task="pieces")
    router.add([replace(call, tag={"when": timedelta(1)})])  # (stored as text)
    assert run(router).complete


def test_answer_with_characters_that_cannot_be_encoded_is_kept(tmp_path):
    router, fake = make_router(tmp_path, answer=lambda request: "half \ud83d emoji")
    (key,) = router.add(make_calls(1, 1))
    assert run(router).complete and len(fake.sent) == 1
    router, fake = make_router(tmp_path)
    router.add(make_calls(1, 1))
    assert run(router).reused == 1
    assert router.collect([key])[key].text == "half \ud83d emoji"


def test_unknown_batch_is_reported_once_and_not_waited_for(tmp_path):
    router, fake = make_router(tmp_path, strategy="batch", batch_delay=40 * HOUR)
    router.add(make_calls(groups=1, per_group=3))
    run(router, deadline=timedelta(hours=1))
    fake.unknown_batches, polls = True, fake.polls
    report = run(router, start=2 * HOUR, **LATER)
    assert len(report.problems) == 1 and len(report.pending) == 3
    assert fake.polls == polls + 1


def test_custom_strategy_cannot_send_batches_without_deadline(tmp_path):
    from feedback_forensics.router.strategies import Draft, finish_plan

    @strategy("all_batch")
    def all_batch(tree, profiles, policy):
        drafts = [Draft(call, "batch") for call in tree.calls]
        return finish_plan("all_batch", tree, PROFILE, policy, [drafts])

    try:
        router, fake = make_router(tmp_path, strategy="auto")
        router.add(make_calls(groups=1, per_group=3))
        # Results are needed now: `auto` leaves the strategy out
        assert router.dry_run(Policy())[0].strategy == "live_ordered"
        router.strategy = "all_batch"
        with pytest.raises(ValueError, match="deadline"):
            run(router)
        assert fake.submissions == []
    finally:
        del STRATEGIES["all_batch"]


def test_max_wait_is_separate_from_the_deadline(tmp_path):
    """The deadline says when results are needed (so whether batches are an
    option), `max_wait` how long this run waits for them."""
    calls = make_calls(groups=1, per_group=3)
    router, fake = make_router(tmp_path, strategy="batch", batch_delay=2 * HOUR)
    keys = router.add(calls)
    report = run(router, max_wait=timedelta(0), **LATER)
    # Submitted, not waited for
    assert len(report.pending) == 3 and fake.polls <= 1
    report = run(router, start=HOUR, max_wait=timedelta(minutes=30), **LATER)
    assert len(report.pending) == 3 and len(fake.submissions) == 1
    report = run(router, start=3 * HOUR, max_wait=timedelta(0), **LATER)
    assert report.complete and all(r.ok for r in router.collect(keys).values())


# --- Found in the second review -----------------------------------------------


def test_budget_is_not_held_while_a_failed_call_waits(tmp_path, monkeypatch):
    """A call that failed releases its share of the budget before it waits to
    be sent again: the other calls are not stopped for it."""
    monkeypatch.setattr(router_module.random, "uniform", lambda a, b: 20.0)
    calls = make_calls(groups=1, per_group=4)
    router, fake = make_router(tmp_path)
    router.add(calls)
    plan, _ = router.dry_run(Policy(max_concurrency=2))
    fake.live_errors[plan.steps[1].call.key] = [
        TransportError("overloaded", 529, retryable=True)
    ]
    # Enough for all four calls, with little to spare
    budget = sum(step.estimated_usd for step in plan.steps) * 1.01
    report = run(router, budget_usd=budget, max_concurrency=2)
    assert report.complete and report.sent_live == 5


def test_collect_agrees_with_the_run_about_rejected_calls(tmp_path):
    """The store has an answer that the check now rejects, and the call is
    given up again: `collect` does not hand out the old answer as usable."""
    calls = make_calls(groups=1, per_group=2)
    router, fake = make_router(tmp_path, answer=lambda request: "bad old answer")
    keys = router.add(calls)
    assert run(router).complete
    assert all(r.ok for r in router.collect(keys).values())

    router, fake = make_router(tmp_path, answer=lambda request: "bad new answer")
    router.add(calls)
    report = run(router, accept=accept)
    assert len(report.gave_up) == 2
    results = router.collect(keys)
    assert all(not r.ok and r.error == "answer rejected" for r in results.values())
    assert {r.text for r in results.values()} == {"bad new answer"}


def test_send_switched_off(tmp_path):
    """With `send=False` nothing is sent and no batch is collected, whatever
    the calls cost: only the answers in the store are taken."""
    free = replace(PROFILE, input_price=0.0, output_price=0.0)
    calls = make_calls(groups=1, per_group=3)
    router, fake = make_router(
        tmp_path, strategy="batch", profiles={free.model: free}, batch_delay=HOUR
    )
    keys = router.add(calls)
    report = run(router, send=False)
    assert report.sent == 0 and fake.sent == [] and fake.submissions == []
    assert len(report.gave_up) == 3 and "switched off" in report.gave_up[0][1]

    run(router, max_wait=timedelta(0), **LATER)  # submits the batch
    polls = fake.polls
    report = run(router, start=2 * HOUR, send=False, **LATER)
    # The batch has ended, but is left for a run that sends (it would ask
    # rejected answers again)
    assert len(report.pending) == 3 and fake.polls == polls
    assert (tmp_path / ".router" / "plan.json").exists()
    assert run(router, start=3 * HOUR, **LATER).complete
    assert run(router, start=4 * HOUR, send=False).reused == 3
    assert all(r.ok for r in router.collect(keys).values())


def test_resume_after_interruption_while_storing_failed_batch_results(
    tmp_path, monkeypatch, repeat_any_share
):
    """A batch with a rejected answer, a failed request and a request without
    result; storing its results is interrupted. The next run records nothing
    twice and repeats these calls on the live lane, as without interruption."""
    calls = make_calls(groups=1, per_group=4)
    usable, rejected_key, failed_key, missing_key = (call.key for call in calls)

    def answer(request):
        first = request.key not in seen
        seen.add(request.key)
        return "bad" if first and request.key == rejected_key else "good"

    seen: set = set()
    router, fake = make_router(
        tmp_path, strategy="batch", answer=answer, batch_delay=40 * HOUR
    )
    router.add(calls)
    fake.failed_in_batch = {failed_key}
    run(router, **LATER)
    batch = fake.batches["batch_1"]
    batch["results"] = [r for r in batch["results"] if r["custom_id"] != missing_key]

    # Interrupted right before the batch is removed from the state
    save = router_module._Run._save_batches

    def interrupted(self):
        if not any(e.get("batch_id") == "batch_1" for e in self.batches):
            raise SimulatedCrash()
        save(self)

    monkeypatch.setattr(router_module._Run, "_save_batches", interrupted)
    with pytest.raises(SimulatedCrash):
        run(router, start=41 * HOUR, accept=accept, **LATER)
    assert len(failures(tmp_path)) == 3
    monkeypatch.setattr(router_module._Run, "_save_batches", save)

    router = Router(tmp_path, strategy="batch", profiles=PROFILES, transport=fake)
    keys = router.add(calls)
    report = run(router, start=42 * HOUR, accept=accept, **LATER)
    assert report.complete and len(fake.submissions) == 1
    assert sorted(fake.sent) == sorted([rejected_key, failed_key, missing_key])
    recorded = [(f["key"], f["reason"]) for f in failures(tmp_path)]
    assert sorted(recorded) == sorted(
        [(rejected_key, "rejected"), (failed_key, "error"), (missing_key, "error")]
    )
    assert {r.text for r in router.collect(keys).values()} == {"good"}


def test_run_inside_a_running_event_loop(tmp_path):
    """`run` also works where a loop is running (e.g. in a notebook)."""
    import asyncio

    router, fake = make_router(tmp_path, latency=0.0)
    router.add(make_calls(1, 2))

    async def in_a_loop():
        return router.run(Policy())

    assert asyncio.run(in_a_loop()).complete


# --- Output tokens measured from the call store ---------------------------------

LOW = Params(max_tokens=12000, reasoning_effort="low")
MEDIUM = Params(max_tokens=12000, reasoning_effort="medium")


def reasoning_call(group, i, params=LOW, **kwargs):
    return replace(make_call(group, i, **kwargs), params=params)


def store_answer(store, call, output_tokens):
    usage = Usage(output_tokens=output_tokens)
    store.put(call, Result(key=call.key, text="answer", usage=usage))


def test_observed_output_tokens_from_store(tmp_path):
    """Means per model and settings, and per model over all settings. Lines
    without model, settings or a numeric token count are left out."""
    store = Store(tmp_path)
    for i, tokens in enumerate([1000, 3000]):
        store_answer(store, reasoning_call(0, i), tokens)
    store_answer(store, reasoning_call(1, 0, MEDIUM), 5000)
    store_answer(store, reasoning_call(2, 0, model="openrouter/other/model"), 70)
    store_answer(store, reasoning_call(3, 0), None)
    file = store.file_for(reasoning_call(0, 0))
    with open(file, "a", encoding="utf-8") as f:
        usage = {"output_tokens": 9000}
        f.write(json.dumps({"key": "no-model", "params": {}, "usage": usage}) + "\n")
        odd = {"key": "odd", "model": MODEL, "params": {}}
        f.write(json.dumps({**odd, "usage": {"output_tokens": "many"}}) + "\n")
        f.write(json.dumps({**odd, "key": "odd-usage", "usage": "none"}) + "\n")
    observed = router_module._observed_output_tokens(Store(tmp_path))
    assert observed == {
        PROFILE.model: {
            LOW.signature(): 2000,
            MEDIUM.signature(): 5000,
            ANY_SETTINGS: 3000,
        },
        "other/model": {LOW.signature(): 70, ANY_SETTINGS: 70},
    }
    # The router puts them into the profiles of its models
    router, _ = make_router(tmp_path)
    assert dict(router.profiles[PROFILE.model].observed_output_tokens) == (
        observed[PROFILE.model]
    )


def test_expected_output_tokens():
    """The mean of the same settings, else that of the model, else the
    assumption; at most `max_tokens`."""
    observed = ((LOW.signature(), 2000.0), (ANY_SETTINGS, 3000.0))
    profile = replace(PROFILE, observed_output_tokens=observed)
    assert _output_tokens(reasoning_call(0, 0), profile) == 2000
    assert _output_tokens(reasoning_call(0, 0, MEDIUM), profile) == 3000
    assert _output_tokens(reasoning_call(0, 0), PROFILE) == ASSUMED_OUTPUT_TOKENS
    assert _output_tokens(make_call(0, 0), profile) == 50  # (max_tokens)
    unlimited = Params(reasoning_effort="low")
    assert _output_tokens(reasoning_call(0, 0, unlimited), profile) == 3000


def test_auto_uses_batches_by_default_for_long_answers(tmp_path):
    """With the default deadline of the CLIs: live calls are the cheapest while
    300 output tokens are assumed (the long fixed start is read from the
    cache), batches once the store shows that answers are long."""
    from feedback_forensics.tools.ff_annotate import DEFAULT_DEADLINE

    policy = Policy(deadline=timedelta(minutes=DEFAULT_DEADLINE))
    fixed = FIXED * 20
    calls = [reasoning_call(g, i, fixed=fixed) for g in range(3) for i in range(4)]

    def planned():
        router = Router(tmp_path, profiles=PROFILES)
        router.add(calls)
        return router.dry_run(policy)[0]

    plan = planned()
    assert plan.strategy == "live_ordered"
    assert {step.lane for step in plan.steps} == {LIVE}
    store = Store(tmp_path)
    for i in range(3):
        store_answer(store, reasoning_call(9, i, MEDIUM), 3000)
    plan = planned()
    assert plan.strategy == "batch"
    assert {step.lane for step in plan.steps} == {BATCH}
    assert plan.estimate.output_tokens == 3000 * len(calls)
    # With a measured cache hit rate, the cheaper plan with a live call that
    # fills the cache first also meets the default deadline
    profile = replace(PROFILE, observed_hit_rate=1.0)
    router = Router(tmp_path, profiles={profile.model: profile})
    router.add(calls)
    assert router.dry_run(policy)[0].strategy == "warm_then_batch"
