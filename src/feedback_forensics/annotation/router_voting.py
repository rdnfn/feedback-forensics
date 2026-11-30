"""Annotation through the model-call router (`feedback_forensics.router`).

With `VotingConfig.router_store`, the requests of an annotation are queued in
the router, which answers them from its call store, orders them so that the
provider's prompt cache is hit, and uses batches if there is time
(`VotingConfig.router_deadline`). The call store takes the place of the vote
cache: answers are stored as received, and votes are parsed from them each time.

To annotate several datasets, queue all of them first (`queue_requests`) and
run the router once: it then sees what their requests share. Annotating each
dataset afterwards with the same store finds its answers there.
"""

from datetime import timedelta

from loguru import logger

from feedback_forensics.annotation.usage import UsageTracker
from feedback_forensics.annotation.voting import (
    INVALID_VOTE,
    AnnotatorAccountError,
    VotingConfig,
    _VoteRequest,
    parse_vote_response,
    warn_if_incomplete,
)
from feedback_forensics.router import AccountError, Policy, Result, Router
from feedback_forensics.router.adapters import call_from_vote_request

TASK = "annotation"


class _NoCount:
    """Stands in for a usage tracker where responses are only checked."""

    def record_unparsable_response(self) -> None:
        pass


def router_policy(config: VotingConfig, requests_by_key: dict) -> Policy:
    """The policy of an annotation: an answer is usable if it has a valid vote
    (others are asked again, as invalid votes are when a run is resumed)."""

    def accept(result: Result) -> bool:
        request = requests_by_key.get(result.key)
        if request is None:
            return True
        vote = parse_vote_response(
            result.text, request.principles, request.flipped, _NoCount()
        )
        return any(v != INVALID_VOTE for v in vote.values())

    deadline = config.router_deadline
    return Policy(
        deadline=timedelta(minutes=deadline) if deadline is not None else None,
        max_concurrency=config.max_concurrent_tasks,
        accept=accept,
    )


def queue_requests(
    router: Router, requests: list[_VoteRequest], config: VotingConfig
) -> dict[str, _VoteRequest]:
    """Queue the requests of an annotation in a router. Returns them by the key
    of their call. Answers are stored under
    `annotation/<annotator>/<config.router_group>.jsonl`."""
    by_key = {}
    for request in requests:
        call = call_from_vote_request(request, config)
        by_key[call.key] = request
        router.add([call], task=TASK, group=config.router_group)
    return by_key


async def get_votes_via_router(
    requests: list[_VoteRequest], config: VotingConfig, usage_tracker: UsageTracker
) -> dict:
    """Get the votes of all requests through the router, returns hash -> vote.

    Raises:
        AnnotatorAccountError: The API rejected the API key or account.
        BatchPendingError: Batches are still pending after
            `config.router_deadline`: run again to collect them.
    """
    from feedback_forensics.annotation.batch import BatchPendingError

    router = Router.for_models(
        config.router_store, [config.model], strategy=config.router_strategy
    )
    by_key = queue_requests(router, requests, config)
    try:
        report = await router.arun(router_policy(config, by_key))
    except AccountError as e:
        raise AnnotatorAccountError(
            f"The API of annotator {config.model} rejected the API key or account: "
            f"{e}. Answers received so far are kept in the call store "
            f"({config.router_store}): fix the key or account, then re-run.",
            status_code=e.status_code or 401,
        ) from e
    logger.info(f"Router: {report}")
    if report.pending:
        raise BatchPendingError(
            f"{len(report.pending)} annotation requests for {config.model} are in "
            "batches that are still pending. Re-run later with the same settings "
            "to collect the results (nothing is submitted again)."
        )

    hashed_votes = {}
    results = router.collect(by_key)
    # The usage of every answer is logged once per output directory, also of
    # answers already in the call store (e.g. obtained by a run of the router
    # for several datasets at once): it is the usage of these annotations
    logged = _logged_call_ids(usage_tracker)
    for key, request in by_key.items():
        result = results[key]
        if result.text is None:
            # No answer (failed after retries, or not sent, e.g. budget)
            usage_tracker.record(config.model, error=RuntimeError(result.error))
            vote = {}
        else:
            if key not in logged:
                usage_tracker.record(
                    config.model,
                    response=_as_completion(result),
                    call_id=key,
                    num_principles=len(request.principles),
                    flipped=request.flipped,
                    route=result.route,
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
    import json

    ids = set()
    if usage_tracker.log_path is None or not usage_tracker.log_path.exists():
        return ids
    with open(usage_tracker.log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("success") and entry.get("call_id"):
                ids.add(entry["call_id"])
    return ids


def _as_completion(result: Result) -> dict:
    """A result as a chat completion (as the usage log reads them)."""
    usage = result.usage
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
            "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
            "cost": usage.cost_usd,
        },
    }
