"""Tests of the adapter from annotation requests to router calls."""

from dataclasses import replace

from feedback_forensics.annotation.prompts import render_v2
from feedback_forensics.annotation.voting import VotingConfig, _VoteRequest
from feedback_forensics.router.adapters import call_from_vote_request
from feedback_forensics.router.datatypes import Policy
from feedback_forensics.router.layout import check_layout
from feedback_forensics.router.profiles import HAIKU_5_5
from feedback_forensics.router.strategies import make_plan
from feedback_forensics.router.wire import build_body

MODEL = "openrouter/anthropic/claude-haiku-5.5"
PRINCIPLES = [f"Select the response that is more {x}" for x in ("concise", "formal")]
PROFILES = {HAIKU_5_5.model: HAIKU_5_5}


def vote_request(prompt=None, response="b", flipped=False):
    """A request with the former ("v1") prompt, or (given a user prompt) with
    the "v2" prompt."""
    hashes = {
        principle: f"hash-{i}-{flipped}" for i, principle in enumerate(PRINCIPLES)
    }
    return _VoteRequest(
        preferred="Reference response " * 20,
        rejected=f"Response of model {response} " * 20,
        flipped=flipped,
        hashes=hashes,
        prompt=prompt,
        traits=None if prompt is None else render_v2.traits_for(PRINCIPLES),
    )


def test_call_matches_the_request_annotation_sends_today():
    for reasoning_effort in (None, "low"):
        config = VotingConfig(
            model=MODEL, max_output_tokens=2000, reasoning_effort=reasoning_effort
        )
        request = vote_request()
        call = call_from_vote_request(request, config)
        assert call.model == MODEL
        assert [(m.role, m.text) for m in call.messages] == [
            (m["role"], m["content"]) for m in request.messages
        ]
        # The request as sent (without breakpoints): messages and settings
        expected = {
            "messages": request.messages,
            "max_tokens": 2000,
            "temperature": 0.0,
            "usage": {"include": True},
        }
        if reasoning_effort is not None:
            expected["reasoning"] = {"effort": reasoning_effort}
        assert build_body(call) == expected
        assert call.tag == request.request_id
        assert call_from_vote_request(request, config, tag="mine").tag == "mine"
        assert call_from_vote_request(request, config).key == call.key
    other = call_from_vote_request(vote_request(flipped=True), config)
    assert other.key != call.key
    assert call_from_vote_request(request, VotingConfig(model=MODEL)).key != call.key
    # Another cache seed: another call (the same request, asked again)
    seeded = call_from_vote_request(request, replace(config, cache_seed=2))
    assert seeded.key != call.key and build_body(seeded) == build_body(call)


def test_annotation_calls_fit_the_planner():
    """Calls with the "v2" prompt for the same user prompt share their start
    (the system message, the traits, the user prompt and, if the reference
    response is shown as A, that response): the planner finds it without being
    told."""
    config = VotingConfig(model=MODEL)
    prompt = "Explain prompt caching. " * 150

    def calls_for(flipped):
        return [
            call_from_vote_request(vote_request(prompt, response, flipped), config)
            for response in "bcdef"
        ]

    # Reference response shown as A: shared up to where response B starts
    calls = calls_for(flipped=False)
    plan = make_plan(calls, PROFILES, Policy(), "live_ordered")
    shared = calls[0].text.index("<response_b>\n") + len("<response_b>\n")
    assert {step.breakpoints for step in plan.steps} == {(shared,)}
    assert sum(step.after is None for step in plan.steps) == 1
    # Only the short text after response B repeats behind what differs
    finding = check_layout(calls, PROFILES).findings[0]
    assert finding.calls == 5 and finding.preview.startswith("## Counts")

    # Reference response shown as B: shared up to where response A starts. The
    # reference follows the response that differs between the calls, where no
    # cache can reach it: the layout check points at it
    calls = calls_for(flipped=True)
    plan = make_plan(calls, PROFILES, Policy(), "live_ordered")
    shared = calls[0].text.index("<response_a>\n") + len("<response_a>\n")
    assert {step.breakpoints for step in plan.steps} == {(shared,)}
    finding = check_layout(calls, PROFILES).findings[0]
    assert finding.calls == 5
    assert finding.preview.startswith("<response_b>\nReference")
