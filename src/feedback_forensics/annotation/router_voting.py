"""Sending the requests of an annotation through the model-call router
(`feedback_forensics.router`).

The requests are queued in the router, which answers them from its call store,
orders them so that the provider's prompt cache is hit, and uses batches if
there is time (`VotingConfig.deadline`). Answers are stored as received, and
votes are parsed from them each time.

To annotate several datasets, queue all of them first (`queue_requests`) and
run the router once: it then sees what their requests share. Annotating each
dataset afterwards with the same call store finds its answers there.
"""

import json
from datetime import timedelta

from loguru import logger

from feedback_forensics.annotation.usage import UsageTracker
from feedback_forensics.annotation.voting import (
    INVALID_VOTE,
    AnnotationPendingError,
    AnnotatorAccountError,
    VotingConfig,
    _VoteRequest,
    parse_vote_response,
    warn_if_incomplete,
)
from feedback_forensics.router import AccountError, Policy, Result, Router
from feedback_forensics.router.adapters import call_from_vote_request
from feedback_forensics.router.store import DEFAULT_STORE

TASK = "annotation"


class _NoCount:
    """Stands in for a usage tracker where responses are only checked."""

    def record_unparsable_response(self) -> None:
        pass


def open_router(config: VotingConfig) -> Router:
    """The router of an annotation (on its call store, with the profile of the
    annotator model)."""
    return Router.for_models(
        config.cache_dir or DEFAULT_STORE, [config.model], strategy=config.strategy
    )


def router_policy(config: VotingConfig, requests_by_key: dict) -> Policy:
    """The policy of an annotation: an answer is usable if it has a valid vote.
    Others are asked again, once in a run (and again by later runs)."""

    def accept(result: Result) -> bool:
        request = requests_by_key.get(result.key)
        if request is None:
            return True
        vote = parse_vote_response(
            result.text, request.principles, request.flipped, _NoCount()
        )
        return any(v != INVALID_VOTE for v in vote.values())

    deadline, max_wait = config.deadline, config.max_wait
    return Policy(
        deadline=timedelta(minutes=deadline) if deadline is not None else None,
        max_wait=timedelta(minutes=max_wait) if max_wait is not None else None,
        max_concurrency=config.max_concurrent_tasks,
        accept=accept,
        # (a budget of nothing: no call is sent)
        budget_usd=None if config.send else 0.0,
    )


def queue_requests(
    router: Router, requests: list[_VoteRequest], config: VotingConfig
) -> dict[str, _VoteRequest]:
    """Queue the requests of an annotation in a router. Returns them by the key
    of their call. Answers are stored under
    `annotation/<annotator>/<config.cache_group>.jsonl`."""
    by_key = {}
    for request in requests:
        call = call_from_vote_request(request, config)
        by_key[call.key] = request
        router.add([call], task=TASK, group=config.cache_group)
    return by_key


async def get_votes_via_router(
    requests: list[_VoteRequest], config: VotingConfig, usage_tracker: UsageTracker
) -> dict:
    """Get the votes of all requests through the router, returns hash -> vote.

    Raises:
        AnnotatorAccountError: The API rejected the API key or account.
        AnnotationPendingError: Requests are in batches that are still pending
            after `config.deadline`: run again to collect them.
    """
    router = open_router(config)
    by_key = queue_requests(router, requests, config)
    try:
        report = await router.arun(router_policy(config, by_key))
    except AccountError as e:
        raise AnnotatorAccountError(
            f"The API of annotator {config.model} rejected the API key or account "
            f"(e.g. no credits left, spending limit of the key reached, or invalid "
            f"key): {e}. Annotation stopped. Answers received so far are kept in "
            f"the call store ({router.store.path}): fix the API key or account "
            "(e.g. add credits), then re-run to continue.",
            status_code=e.status_code or 401,
        ) from e
    logger.info(f"Router: {report}")
    if report.pending:
        raise AnnotationPendingError(
            f"{len(report.pending)} annotation requests for {config.model} are in "
            "batches that are still pending. Re-run later with the same settings "
            "to collect the results (nothing is submitted again)."
        )

    hashed_votes = {}
    results = router.collect(by_key)
    # The usage of every answer and failed attempt is logged once per output
    # directory, also of those already in the call store (e.g. obtained by a
    # run of the router for several datasets at once): it is the usage of
    # these annotations
    logged = _logged_call_ids(usage_tracker)
    for key, request in by_key.items():
        result = results[key]
        for failure in router.store.failures(key):
            call_id = f"{key}:{failure['created']}"
            if call_id in logged:
                continue
            if failure["reason"] == "rejected":
                # An answer without valid vote: a call that succeeded
                usage_tracker.record(
                    config.model,
                    response=_as_completion(failure),
                    messages=request.messages if usage_tracker.log_content else None,
                    call_id=call_id,
                    route=failure["route"],
                    rejected=True,
                )
                usage_tracker.record_unparsable_response()
            else:
                usage_tracker.record(
                    config.model,
                    error=RuntimeError(failure["error"]),
                    call_id=call_id,
                    route=failure["route"],
                )
        if not result.ok:
            # No usable answer (failed or rejected after retries, or not sent)
            if not router.store.failures(key):
                usage_tracker.record(config.model, error=RuntimeError(result.error))
            if result.text is None:
                usage_tracker.record_request_without_answer()
                logger.error(f"No answer for an annotation request: {result.error}")
            vote = {}
        else:
            if key not in logged:
                record = router.store.record(key)
                usage_tracker.record(
                    config.model,
                    response=_as_completion(record),
                    messages=request.messages if usage_tracker.log_content else None,
                    call_id=key,
                    num_principles=len(request.principles),
                    flipped=request.flipped,
                    route=record["route"],
                )
                warn_if_incomplete(result.finish_reason)
            vote = parse_vote_response(
                result.text, request.principles, request.flipped, usage_tracker
            )
        for principle, hash_str in request.hashes.items():
            hashed_votes[hash_str] = vote.get(principle, INVALID_VOTE)
    return hashed_votes


def _logged_call_ids(usage_tracker: UsageTracker) -> set:
    """Ids of the calls whose result is in the log file of the tracker."""
    ids = set()
    if usage_tracker.log_path is None or not usage_tracker.log_path.exists():
        return ids
    with open(usage_tracker.log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not entry.get("started") and entry.get("call_id"):
                ids.add(entry["call_id"])
    return ids


def _as_completion(record: dict) -> dict:
    """A line of the call store (an answer or a failed attempt) as a chat
    completion, as the usage log reads them."""
    usage = record["usage"]
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": record["text"]},
                "finish_reason": record["finish_reason"],
            }
        ],
        "usage": {
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "completion_tokens_details": {
                "reasoning_tokens": usage["reasoning_tokens"]
            },
            "cost": usage["cost_usd"],
        },
    }
