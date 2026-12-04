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
    AnnotationBatchError,
    AnnotationPendingError,
    AnnotatorAccountError,
    VotingConfig,
    _VoteRequest,
    parse_request_response,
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
        requests = requests_by_key.get(result.key)
        if not requests:
            return True
        # (requests with the same call have the same messages: whether the
        # answer has a valid vote is the same for all of them)
        vote, _ = parse_request_response(requests[0], result.text, _NoCount())
        return any(v != INVALID_VOTE for v in vote.values())

    deadline, max_wait = config.deadline, config.max_wait
    return Policy(
        deadline=timedelta(minutes=deadline) if deadline is not None else None,
        max_wait=timedelta(minutes=max_wait) if max_wait is not None else None,
        max_concurrency=config.max_concurrent_tasks,
        accept=accept,
        send=config.send,
    )


def queue_requests(
    router: Router, requests: list[_VoteRequest], config: VotingConfig
) -> dict[str, list[_VoteRequest]]:
    """Queue the requests of an annotation in a router. Returns them by the key
    of their call: requests with the same messages (e.g. the two orders of a
    comparison of two equal texts, or the same comparison with the other text
    preferred) are one call. Answers are stored under
    `annotation/<annotator>/<config.cache_group>.jsonl`."""
    by_key: dict[str, list[_VoteRequest]] = {}
    for request in requests:
        call = call_from_vote_request(request, config)
        by_key.setdefault(call.key, []).append(request)
        router.add([call], task=TASK, group=config.cache_group)
    return by_key


async def get_votes_via_router(
    requests: list[_VoteRequest], config: VotingConfig, usage_tracker: UsageTracker
) -> dict:
    """Get the votes of all requests through the router. Returns (hash -> vote,
    hash -> confidence and marks of the vote, hash -> (key of the call that
    gave the vote, its token usage and cost)). Confidence and marks only for
    votes for a response obtained with the "v2" prompt.

    Raises:
        AnnotatorAccountError: The API rejected the API key or account.
        AnnotationPendingError: Requests are in batches that are still pending
            after `config.deadline`: run again to collect them.
        AnnotationBatchError: Requests got no answer because a batch did not
            complete or could not be submitted.
    """
    router = open_router(config)
    by_key = queue_requests(router, requests, config)
    account_error = report = None
    try:
        report = await router.arun(router_policy(config, by_key))
    except AccountError as e:
        account_error = e
    finally:
        # Also if the run did not complete: what was paid for is logged
        results = router.collect(by_key)
        _log_usage(router, by_key, results, config, usage_tracker)
    if account_error is not None:
        raise AnnotatorAccountError(
            f"The API of annotator {config.model} rejected the API key or account "
            f"(e.g. no credits left, spending limit of the key reached, or invalid "
            f"key): {account_error}. Annotation stopped. Answers received so far "
            f"are kept in the call store ({router.store.path}): fix the API key or "
            "account (e.g. add credits), then re-run to continue.",
            status_code=account_error.status_code or 401,
        ) from account_error
    logger.info(f"Router: {report}")
    for _ in range(report.interrupted):
        # Calls an interrupted run had sent without recording an answer: they
        # may have been billed (counted as unfinished calls)
        usage_tracker.record_start(config.model, interrupted=True)
    problems = " ".join(report.problems)
    if report.pending:
        raise AnnotationPendingError(
            f"{len(report.pending)} annotation requests for {config.model} are in "
            "batches that are still pending. Re-run later with the same settings "
            "to collect the results (nothing is submitted again)."
            + (f" {problems}" if problems else "")
        )
    lost_in_batch = [
        key
        for key in by_key
        if results[key].text is None and "batch" in (results[key].error or "")
    ]
    if lost_in_batch:
        # Not written as (invalid) votes of a completed annotation
        raise AnnotationBatchError(
            f"{len(lost_in_batch)} annotation requests for {config.model} got no "
            f"answer, as their batch did not complete or could not be submitted "
            f"({results[lost_in_batch[0]].error}). {problems} Answers received are "
            "kept in the call store: re-run to send the remaining requests."
        )

    hashed_votes, hashed_details, hashed_calls = {}, {}, {}
    for key, key_requests in by_key.items():
        result = results[key]
        if result.text is None:
            usage_tracker.record_request_without_answer()
            logger.error(f"No answer for an annotation request: {result.error}")
        for request in key_requests:
            vote, details = {}, {}
            if result.ok:
                vote, details = parse_request_response(
                    request, result.text, usage_tracker
                )
            _record_votes(
                request,
                vote,
                details,
                (key, result.usage) if result.ok else None,
                hashed_votes,
                hashed_details,
                hashed_calls,
            )
    return hashed_votes, hashed_details, hashed_calls


def _record_votes(
    request, vote, details, call, hashed_votes, hashed_details, hashed_calls
) -> None:
    """Record the votes of a request, with their details and the call that gave
    them, by vote hash.

    Rows with the same texts and prompt have the same hashes, and may be two
    calls (the other response order) with other answers: vote, details and call
    of a hash are always those of the same request (the last one)."""
    for principle, hash_str in request.hashes.items():
        hashed_votes[hash_str] = vote.get(principle, INVALID_VOTE)
        hashed_details.pop(hash_str, None)
        hashed_calls.pop(hash_str, None)
        if principle in details:
            hashed_details[hash_str] = details[principle]
        if call is not None:
            hashed_calls[hash_str] = call


def _log_usage(router, by_key, results, config, usage_tracker) -> None:
    """Log the usage of every answer and failed attempt of the requests, once
    per output directory: also of those already in the call store (e.g. obtained
    by a run of the router for several datasets at once), as it is the usage of
    these annotations. Requests that were not sent are not logged."""
    logged = _logged_call_ids(usage_tracker)
    with_content = usage_tracker.log_content
    for key, key_requests in by_key.items():
        request = key_requests[0]
        messages = request.messages if with_content else None
        for failure in router.store.failures(key):
            call_id = f"{key}:{failure['created']}"
            if call_id in logged:
                continue
            common = dict(
                call_id=call_id, route=failure["route"], batch_id=failure["batch_id"]
            )
            if failure["reason"] == "rejected":
                # An answer without valid vote: a call that succeeded
                usage_tracker.record(
                    config.model,
                    response=_as_completion(failure),
                    messages=messages,
                    rejected=True,
                    **common,
                )
                usage_tracker.record_unparsable_response()
            else:
                usage_tracker.record(
                    config.model, error=RuntimeError(failure["error"]), **common
                )
        if results[key].ok and key not in logged:
            record = router.store.record(key)
            usage_tracker.record(
                config.model,
                response=_as_completion(record),
                messages=messages,
                call_id=key,
                num_principles=len(request.principles),
                flipped=request.flipped,
                route=record["route"],
                batch_id=record["batch_id"],
            )
            warn_if_incomplete(results[key].finish_reason)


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
