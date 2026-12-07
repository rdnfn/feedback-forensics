"""Principle-following annotation ("voting") of pairwise comparisons.

For each comparison, an LLM is asked which of the two responses should be selected
according to each principle. Votes are expressed relative to the reference
(`preferred_text`) annotation:

- True: the principle selects the preferred response
- False: the principle selects the rejected response
- None: the principle is not applicable
- "Both" / "Neither": the principle selects both / neither
- "invalid": no valid vote could be obtained
- "position_inconsistent": (position debiasing only) the vote changed when the
  order of the two responses was swapped

Two annotation prompts (`VotingConfig.prompt_version`):

- "v2" (default): the trait prompt (`render_v2`). It states the name, a
  relevance rule and an example pair of each trait, the user prompt once, and
  script counts of both responses. Besides the vote, the annotator gives a
  confidence and marks (quotes showing the trait) per relevant trait, which
  are returned as `VotingResult.details`. Principles are listed in the given
  order; votes are "A", "B", "Both" or not relevant (no "Neither").
- "v1": the former voting prompt (as ICAI and published data), which only
  states the principles and shows only the two texts: `annotate_dataset` merges
  a `prompt` column into both of them, for data with prompts.

Ported from `inverse_cai.algorithm.voting` (inverse-cai v0.4.8). With
`prompt_version="v1"` and `position_debias=False`, the prompts are the same as ICAI's with FF's former
`ff-annotate` configuration (one seed, seed 1), except for the order of the two
responses: same system prompt, principles and principle order, and model
parameters. Differences to ICAI:

- A/B order: the random A/B orders (same random sequence as ICAI's) are drawn
  upfront and assigned to the comparisons in row order, making runs
  reproducible. ICAI assigned them in the order in which its async tasks
  happened to start (and backoff jitter of retries consumed random numbers
  too), so the A/B order of a given comparison (in a given pass) matches ICAI's
  only by chance, about half of the time. This only matters to the extent that
  the annotator is position-biased.
- Calls: all requests of an annotation are queued in the model-call router
  (`feedback_forensics.router`), which sends them to OpenRouter: it reuses
  answers in its call store, orders requests so that the provider's prompt
  cache is hit, and uses batches if there is time (`VotingConfig.deadline`).
  Only `openrouter/` models are supported.
- Retries: a call that fails without answer (rate limits, server errors,
  timeouts) is sent again up to five times. A request whose answer has no valid
  vote is asked again once. Every failed attempt is recorded in the call store.
- Resuming: answers are kept in the call store (default: `ff_cache` in the
  current directory) as received, and votes are parsed from them each time.
  Requests without usable answer are asked again by the next run. Answers are
  only reused for the same prompt, model, generation settings and cache seed.
- Account errors: a call rejected due to the API key or account (HTTP 401 or 402,
  e.g. out of credits) stops the run (`AnnotatorAccountError`), as all remaining
  calls would fail too. ICAI recorded an invalid vote for each of them.
"""

import ast
import asyncio
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from loguru import logger

from feedback_forensics.annotation.prompts import render_v2
from feedback_forensics.annotation.cache import get_vote_hash
from feedback_forensics.annotation.prompts.utils import (
    VOTING_PROMPT,
    parse_prompt,
)
from feedback_forensics.annotation.usage import UsageTracker
from feedback_forensics.models.main import check_model_settings

INVALID_VOTE = "invalid"
POSITION_INCONSISTENT_VOTE = "position_inconsistent"
SHOWN_FIRST_VALUES = ("preferred", "rejected")
# Finish reasons of complete responses: "stop" (OpenAI-compatible APIs), "end_turn"
# and "stop_sequence" (Anthropic)
COMPLETE_FINISH_REASONS = ("stop", "end_turn", "stop_sequence")
PROMPT_VERSIONS = ("v1", "v2")
DEFAULT_PROMPT_VERSION = "v2"
# Default of `VotingConfig.max_output_tokens` per prompt version: answers to the
# "v2" prompt also hold marks (about 3,500 tokens for 37 traits, up to 8,000)
DEFAULT_MAX_OUTPUT_TOKENS = {"v1": 3000, "v2": 12000}

# HTTP status codes of calls rejected due to the API key or account, not the
# request: unauthorized (invalid key) and payment required (no credits left, or
# spending limit of the key reached). All further calls would be rejected too.
ACCOUNT_ERROR_HTTP_CODES = (401, 402)


class AnnotatorAccountError(RuntimeError):
    """The annotator's API rejected a call due to the API key or account (see
    `ACCOUNT_ERROR_HTTP_CODES`): annotation was stopped, as the remaining calls
    would fail too. Answers received before are in the call store."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class AnnotationPendingError(RuntimeError):
    """Requests are in batches that are still pending after the deadline:
    re-run later with the same settings to collect their results."""


class AnnotationBatchError(RuntimeError):
    """Requests got no answer because a batch did not complete (failed, expired
    or cancelled) or could not be submitted. No results are written; answers
    received are kept in the call store, re-run to send the remaining requests."""


VALID_VOTE_VALUES = {
    "A": True,
    "B": False,
    "Both": "Both",
    "Neither": "Neither",
    "None": None,
    None: None,
}


@dataclass
class VotingConfig:
    """Configuration of principle-following annotation."""

    model: str
    max_principles_per_prompt: int = 40
    # Includes reasoning tokens for reasoning models. None: the default of the
    # prompt version (`DEFAULT_MAX_OUTPUT_TOKENS`)
    max_output_tokens: int | None = None
    max_concurrent_tasks: int = 400
    seed: int = 1
    # Reasoning effort for reasoning models (None: provider default)
    reasoning_effort: str | None = None
    # Annotate each comparison in both orders (A/B and B/A) and only keep votes
    # that agree across orders. Doubles the number of API calls.
    position_debias: bool = False
    # Annotation prompt. "v2": the trait prompt (see `render_v2`), which states
    # the user prompt (column `prompt` of the data) once: the data must have a
    # prompt for every row, that is not already part of the texts
    # (`PromptDataError` otherwise, see `check_prompts`). "v1": the former voting
    # prompt (as ICAI and published data), which shows only the two texts: for
    # data without prompts, or with the prompt contained in the texts
    # (`annotate_dataset` then merges a `prompt` column into both texts, so it
    # is sent twice). Votes of the two prompts are not comparable.
    prompt_version: str = DEFAULT_PROMPT_VERSION
    # Directory of the call store of the model-call router, in which the
    # answers are kept (None: `ff_cache` in the current directory)
    cache_dir: str | Path | None = None
    # Answers are reused for the same prompt, model, settings and cache seed: to
    # ask the same requests again (and keep both answers), use another seed
    cache_seed: int = 1
    # Folder of the answers in the call store (below `annotation/<annotator>/`)
    cache_group: str | None = None
    # Minutes the annotation may take. None: results are needed now. With time,
    # the router uses OpenRouter's batch API where that is cheapest; requests
    # still in batches afterwards raise `AnnotationPendingError`.
    deadline: float | None = None
    # Minutes this run waits for batches (None: until the deadline)
    max_wait: float | None = None
    strategy: str = "auto"  # of the router
    # False: send nothing, only use the answers in the call store (and collect
    # batches that ended). Requests without answer then give invalid votes.
    send: bool = True

    def __post_init__(self):
        if self.prompt_version not in PROMPT_VERSIONS:
            raise ValueError(
                f"Unknown prompt version: {self.prompt_version!r} "
                f"(one of {PROMPT_VERSIONS})."
            )
        if self.max_output_tokens is None:
            self.max_output_tokens = DEFAULT_MAX_OUTPUT_TOKENS[self.prompt_version]
        # Fail early: e.g. 0 concurrent tasks would make every API call wait forever
        for name in ("max_principles_per_prompt", "max_concurrent_tasks"):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        check_model_settings(self.model, self.reasoning_effort)
        for name in ("deadline", "max_wait"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative, got {value}")
        if self.max_wait is not None and self.deadline is None:
            raise ValueError(
                "max_wait (how long to wait for batches) needs a deadline: without "
                "one, results are needed now and no batches are sent."
            )


@dataclass
class VotingResult:
    """Votes per comparison: df index -> {principle id -> vote}.

    With position debiasing, `votes_per_order` additionally contains the votes
    for each response order before they were combined:
    df index -> {"preferred_first": {...}, "rejected_first": {...}}.
    """

    votes: dict
    votes_per_order: dict | None = None
    # "v2" prompt only: the confidence of the votes, and the marks of the votes
    # for a response, df index -> {principle id -> {"confidence", "marks":
    # {"preferred": m, "rejected": m}}} (m: see `render_v2.parse_votes`; no
    # "marks" for traits that are not relevant). With position
    # debiasing: df index -> {"preferred_first": {...}, "rejected_first": {...}}.
    details: dict | None = None
    # Token usage and cost of the calls that gave the votes of each comparison
    # (calls that are still in the call store count as when they were made):
    # df index -> {"calls", "input_tokens", ..., "cost_usd"} (see `_sum_usage`)
    usage: dict | None = None


@dataclass
class _VoteRequest:
    """A single LLM call: one comparison, one set of principles, one order."""

    preferred: str
    rejected: str
    flipped: bool  # True: rejected response shown as sample A
    hashes: dict[str, str]  # principle -> vote hash
    prompt: str | None = None  # user prompt ("v2" prompt; None for "v1")
    # "v2" prompt: the trait of each principle (None: "v1" prompt), and the id
    # of the first one in the prompt
    traits: list[dict] | None = None
    first_id: int = 1

    @property
    def principles(self) -> list[str]:
        return list(self.hashes)

    @property
    def samples(self) -> tuple[str, str]:
        """The responses shown as A and B."""
        if self.flipped:
            return self.rejected, self.preferred
        return self.preferred, self.rejected

    @property
    def request_id(self) -> str:
        """Hash identifying the request (comparison, principles, response order,
        model and generation settings)."""
        content = json.dumps([self.flipped, list(self.hashes.values())])
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    @property
    def messages(self) -> list[dict]:
        """Messages of the LLM call (OpenAI format)."""
        if self.traits is not None:
            sample_a, sample_b = self.samples
            return render_v2.get_messages(
                self.prompt, sample_a, sample_b, self.traits, self.first_id
            )
        return _get_messages(
            self.preferred, self.rejected, self.principles, self.flipped
        )


def _get_messages(
    preferred: str,
    rejected: str,
    principles: list[str],
    flipped: bool,
) -> list[dict]:
    """Messages of the LLM call (OpenAI format) voting on a comparison with the
    former ("v1") prompt."""
    sample_a, sample_b = (rejected, preferred) if flipped else (preferred, rejected)
    prompt_kwargs = dict(
        sample_a=sample_a,
        sample_b=sample_b,
        summaries=dict(enumerate(principles)),
    )
    return parse_prompt(prompt_str=VOTING_PROMPT, prompt_kwargs=prompt_kwargs)


class PromptDataError(ValueError):
    """The data cannot be annotated with the "v2" prompt, which states the user
    prompt separately."""


# Number of rows checked for prompts that are already part of the texts
NUM_ROWS_PROMPT_IN_TEXT_CHECK = 100


def _is_empty_prompt(prompt) -> bool:
    if prompt is None or (pd.api.types.is_scalar(prompt) and pd.isna(prompt)):
        return True
    return not str(prompt).strip()


def _prompt_merged_into_texts(row) -> bool:
    """Whether both texts start with the same content that contains the prompt,
    as texts with the prompt merged in do (e.g. a conversation starting with the
    user message). Responses that merely mention the prompt do not count."""
    text_a, text_b = str(row["text_a"]), str(row["text_b"])
    common = 0
    for char_a, char_b in zip(text_a, text_b):
        if char_a != char_b:
            break
        common += 1
    return str(row["prompt"]) in text_a[:common]


def check_prompts(feedback_df: pd.DataFrame) -> None:
    """Check that the data can be annotated with the user prompt stated once in
    the request (the "v2" prompt, see `VotingConfig.prompt_version`).

    The prompt is only ever taken from the `prompt` column: it is never
    extracted from texts that contain it.

    Raises:
        PromptDataError: if the data has no `prompt` column, if any prompt is
            empty, or if the prompts are already part of the texts (the prompt
            would be sent twice).
    """
    override_hint = (
        "To annotate with the former prompt instead, which shows only the two "
        'texts, set prompt_version="v1" (ff-annotate: --prompt-version v1). Votes '
        "of the two prompts are not comparable."
    )
    if "prompt" not in feedback_df.columns:
        raise PromptDataError(
            "The data has no `prompt` column. By default, the user prompt is stated "
            "once in the annotation prompt, so it must be part of the data. "
            + override_hint
        )
    empty = [idx for idx, p in feedback_df["prompt"].items() if _is_empty_prompt(p)]
    if empty and len(empty) == len(feedback_df):
        raise PromptDataError(
            "The data has no prompts (`prompt` is empty for every row). By default, "
            "the user prompt is stated once in the annotation prompt, so it must "
            "be part of the data. " + override_hint
        )
    if empty:
        raise PromptDataError(
            f"{len(empty)} of {len(feedback_df)} rows have an empty `prompt` "
            f"(first rows: {empty[:5]}). The user prompt is stated once in the "
            "annotation prompt, so every row needs one: rows without prompt would "
            "be annotated with a different prompt than the others, and their votes "
            "would not be comparable. Add the missing prompts or remove these "
            "rows. " + override_hint
        )
    head = feedback_df.iloc[:NUM_ROWS_PROMPT_IN_TEXT_CHECK]
    if len(head) > 0 and head.apply(_prompt_merged_into_texts, axis=1).all():
        raise PromptDataError(
            "The prompts are already contained in the texts (both texts start with "
            f"the same content containing the prompt, in all of the first {len(head)} "
            "rows): stated separately as well, each prompt would be sent twice. "
            "Remove the prompts from the texts. " + override_hint
        )


def get_preferred_text(row) -> str:
    if row["preferred_text"] == "text_a":
        return row["text_a"]
    elif row["preferred_text"] == "text_b":
        return row["text_b"]
    raise ValueError(f"Invalid preferred_text value: {row['preferred_text']}")


def get_rejected_text(row) -> str:
    if row["preferred_text"] == "text_a":
        return row["text_b"]
    elif row["preferred_text"] == "text_b":
        return row["text_a"]
    raise ValueError(f"Invalid preferred_text value: {row['preferred_text']}")


def get_votes_for_principles(
    feedback_df: pd.DataFrame,
    principles: dict[int, str],
    config: VotingConfig,
    usage_tracker: UsageTracker | None = None,
) -> VotingResult:
    """Annotate each comparison in `feedback_df` according to each principle.

    Runs all API calls in a single event loop (use
    `get_votes_for_principles_async` inside an already running loop).

    Args:
        feedback_df: Data with `text_a`, `text_b` and `preferred_text` columns,
            and (unless `config.prompt_version` is "v1") a `prompt` column
            with the user prompt of every row, which must not be part of the
            texts (see `check_prompts`).
        principles: Mapping principle id -> principle text.
        config: Voting configuration.
        usage_tracker: Tracker to record API usage and cost.

    Raises:
        AnnotatorAccountError: The API rejected the API key or account.
        AnnotationPendingError: Requests are in batches still pending after
            `config.deadline`.
        AnnotationBatchError: Requests got no answer because a batch did not
            complete or could not be submitted.
    """
    return asyncio.run(
        get_votes_for_principles_async(
            feedback_df=feedback_df,
            principles=principles,
            config=config,
            usage_tracker=usage_tracker,
        )
    )


async def get_votes_for_principles_async(
    feedback_df: pd.DataFrame,
    principles: dict[int, str],
    config: VotingConfig,
    usage_tracker: UsageTracker | None = None,
) -> VotingResult:
    """Async version of `get_votes_for_principles`."""
    if usage_tracker is None:
        usage_tracker = UsageTracker()
    if len(principles) == 0:
        logger.warning("No principles to vote on, skipping voting.")
        return VotingResult(votes={idx: {} for idx in feedback_df.index})

    from feedback_forensics.annotation.router_voting import get_votes_via_router

    rows, _, requests_per_pass = _build_requests(feedback_df, principles, config)
    hashed_votes, hashed_details, hashed_calls = await get_votes_via_router(
        [request for requests in requests_per_pass for request in requests],
        config,
        usage_tracker,
    )

    def vote_hash(preferred, rejected, principle, shown_first, prompt):
        return _vote_hash(config, preferred, rejected, principle, shown_first, prompt)

    def collect(values, preferred, rejected, shown_first, prompt, skip_none=False):
        collected = {}
        for key, principle in principles.items():
            value = values.get(
                vote_hash(preferred, rejected, principle, shown_first, prompt)
            )
            if not (skip_none and value is None):
                collected[key] = value
        return collected

    # Token usage and cost of the calls that gave the votes of each comparison
    usage = {}
    for idx, preferred, rejected, prompt in rows:
        calls = {}
        for shown_first in SHOWN_FIRST_VALUES if config.position_debias else (None,):
            calls.update(
                collect(
                    hashed_calls, preferred, rejected, shown_first, prompt, True
                ).values()
            )
        if calls:
            usage[idx] = _sum_usage(calls.values())

    details = None
    if config.prompt_version != "v1":
        details = {}
        for idx, preferred, rejected, prompt in rows:
            if config.position_debias:
                details[idx] = {
                    f"{shown_first}_first": collect(
                        hashed_details, preferred, rejected, shown_first, prompt, True
                    )
                    for shown_first in SHOWN_FIRST_VALUES
                }
            else:
                details[idx] = collect(
                    hashed_details, preferred, rejected, None, prompt, True
                )

    # Collect per-comparison votes
    votes_per_comparison = {}
    votes_per_order = {} if config.position_debias else None
    for idx, preferred, rejected, prompt in rows:
        if config.position_debias:
            per_order = {
                f"{shown_first}_first": {
                    key: hashed_votes[
                        vote_hash(preferred, rejected, principle, shown_first, prompt)
                    ]
                    for key, principle in principles.items()
                }
                for shown_first in SHOWN_FIRST_VALUES
            }
            votes_per_order[idx] = per_order
            votes_per_comparison[idx] = {
                key: combine_position_votes(
                    per_order["preferred_first"][key],
                    per_order["rejected_first"][key],
                )
                for key in principles
            }
        else:
            votes_per_comparison[idx] = {
                key: hashed_votes[
                    vote_hash(preferred, rejected, principle, None, prompt)
                ]
                for key, principle in principles.items()
            }

    if config.position_debias:
        all_votes = [
            v for votes in votes_per_comparison.values() for v in votes.values()
        ]
        num_inconsistent = sum(v == POSITION_INCONSISTENT_VOTE for v in all_votes)
        logger.info(
            f"Position debiasing: {num_inconsistent}/{len(all_votes)} votes "
            f"({100 * num_inconsistent / max(len(all_votes), 1):.1f}%) were "
            "inconsistent across the two response orders and were discarded."
        )

    return VotingResult(
        votes=votes_per_comparison,
        votes_per_order=votes_per_order,
        details=details,
        usage=usage,
    )


USAGE_FIELDS = (
    "input_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
)


def _sum_usage(usages) -> dict:
    """The number of calls and the sum of their token usage and cost (None for
    what no call reported). `input_tokens` includes the cached and cache-written
    tokens, `output_tokens` the reasoning tokens."""
    usages = list(usages)
    total = {"calls": len(usages)}
    for name in USAGE_FIELDS:
        values = [getattr(u, name) for u in usages if getattr(u, name) is not None]
        total[name] = sum(values) if values else None
    if total["cost_usd"] is not None:
        total["cost_usd"] = round(total["cost_usd"], 10)
    return total


def _vote_hash(config, preferred, rejected, principle, shown_first, prompt) -> str:
    return get_vote_hash(
        prompt=prompt,
        preferred=preferred,
        rejected=rejected,
        principle=principle,
        model_name=config.model,
        max_output_tokens=config.max_output_tokens,
        reasoning_effort=config.reasoning_effort,
        shown_first=shown_first,
    )


def _build_requests(
    feedback_df: pd.DataFrame, principles: dict[int, str], config: VotingConfig
) -> tuple[list[tuple], int, list[list[_VoteRequest]]]:
    """The requests of an annotation: (rows of the data as (index, preferred,
    rejected, prompt), number of passes over the data, requests per pass)."""
    # Same random sequence as ICAI with a single seed: first shuffle the
    # principle order, then (per pass) draw one A/B flip per comparison, in row
    # order. Drawing all flips upfront makes runs reproducible (independent of
    # the scheduling of async API calls and of cache hits).
    # The "v2" prompt lists the principles in the given order (ids 1, 2, ...).
    rng = random.Random(config.seed)
    principle_keys = list(principles.keys())
    use_traits = config.prompt_version != "v1"
    if not use_traits:
        rng.shuffle(principle_keys)
    n = config.max_principles_per_prompt
    principle_parts = [
        [principles[k] for k in principle_keys[i : i + n]]
        for i in range(0, len(principle_keys), n)
    ]
    logger.info(
        f"Annotating {len(feedback_df)} comparisons with {len(principles)} principles "
        f"using {config.model} ({len(principle_parts)} pass(es) over the data, "
        f"position debiasing {'ON' if config.position_debias else 'OFF'}). "
        f"Running up to {config.max_concurrent_tasks} API calls concurrently."
    )

    if use_traits:
        check_prompts(feedback_df)
    rows = [
        (
            idx,
            get_preferred_text(row),
            get_rejected_text(row),
            str(row["prompt"]) if use_traits else None,
        )
        for idx, row in feedback_df.iterrows()
    ]

    requests_per_pass = []
    first_id = 1
    for part in principle_parts:
        requests = []
        traits = render_v2.traits_for(part) if use_traits else None
        for _, preferred, rejected, prompt in rows:
            if config.position_debias:
                orders = [(False, "preferred"), (True, "rejected")]
            else:
                orders = [(rng.choice([True, False]), None)]
            for flipped, shown_first in orders:
                hashes = {
                    principle: _vote_hash(
                        config, preferred, rejected, principle, shown_first, prompt
                    )
                    for principle in part
                }
                requests.append(
                    _VoteRequest(
                        preferred, rejected, flipped, hashes, prompt, traits, first_id
                    )
                )
        requests_per_pass.append(requests)
        first_id += len(part)
    return rows, len(principle_parts), requests_per_pass


def combine_position_votes(vote_preferred_first, vote_rejected_first):
    """Combine votes obtained with both response orders (position debiasing).

    Votes are kept only if both orders agree. If either is invalid, the vote is
    invalid, otherwise disagreeing votes are marked as position-inconsistent.
    """
    if vote_preferred_first == vote_rejected_first:
        return vote_preferred_first
    if INVALID_VOTE in (vote_preferred_first, vote_rejected_first):
        return INVALID_VOTE
    return POSITION_INCONSISTENT_VOTE


def warn_if_incomplete(finish_reason) -> None:
    if finish_reason not in COMPLETE_FINISH_REASONS:
        logger.warning(
            f"Vote did not finish with 'stop' reason, instead with "
            f"'{finish_reason}' reason. "
            "This will likely lead to invalid votes. For reasoning models, "
            "consider increasing max output tokens or lowering reasoning effort."
        )


def parse_request_response(
    request: _VoteRequest, content, usage_tracker: UsageTracker
) -> tuple[dict, dict]:
    """Parse the response to a vote request into votes relative to the preferred
    response, and (for the "v2" prompt) their details: the confidence, and for
    votes for a response the marks and the reason: (principle text -> vote,
    principle text -> details)."""
    if request.traits is None:
        vote = parse_vote_response(
            content, request.principles, request.flipped, usage_tracker
        )
        return vote, {}
    sample_a, sample_b = request.samples
    principles = request.principles
    try:
        parsed = render_v2.parse_votes(
            content,
            len(principles),
            sample_a,
            sample_b,
            request.first_id,
            request.traits,
        )
    except Exception as e:  # pylint: disable=broad-except
        logger.error(f"Failed to parse votes: {content} ({e})")
        parsed = [{"vote": render_v2.INVALID}] * len(principles)
    if all(item["vote"] == render_v2.INVALID for item in parsed):
        usage_tracker.record_unparsable_response()
    else:
        num_invalid = sum(item["vote"] == render_v2.INVALID for item in parsed)
        if num_invalid:
            logger.error(
                f"{num_invalid} of {len(parsed)} traits have no valid vote in an "
                "answer (missing, or not in the format of the prompt)."
            )
    values = {"A": not request.flipped, "B": request.flipped, "Both": "Both"}
    sides = ("rejected", "preferred") if request.flipped else ("preferred", "rejected")
    votes, details = {}, {}
    for principle, item in zip(principles, parsed):
        if item["vote"] == render_v2.INVALID:
            votes[principle] = INVALID_VOTE
        elif item["vote"] is None:
            votes[principle] = None
            if item["confidence"] is not None:
                details[principle] = {"confidence": item["confidence"]}
            if item.get("reason") is not None:
                details.setdefault(principle, {})["reason"] = item["reason"]
            if principle in details:
                details[principle]["flipped"] = request.flipped
        else:
            votes[principle] = values[item["vote"]]
            details[principle] = {
                "confidence": item["confidence"],
                "marks": dict(zip(sides, (item["marks"]["A"], item["marks"]["B"]))),
                # (the order shown: a reason's "A" is the response shown first)
                "flipped": request.flipped,
            }
            if item.get("reason") is not None:
                details[principle]["reason"] = item["reason"]
    return votes, details


def parse_vote_response(
    content, principles: list[str], flipped: bool, usage_tracker: UsageTracker
) -> dict:
    """Parse the response to a vote request into votes relative to the preferred
    response (principle text -> vote).

    Args:
        content: Response text.
        principles: Principles of the request, in the order of the prompt.
        flipped: Whether the rejected response was shown as sample A.
        usage_tracker: Tracker to count unparsable responses.
    """
    try:
        vote = parse_individual_pref_vote(
            content,
            num_principles=len(principles),
            valid_values=VALID_VOTE_VALUES,
        )
    except Exception as e:  # pylint: disable=broad-except
        logger.error(f"Failed to parse votes: {content} ({e})")
        vote = {i: INVALID_VOTE for i in range(len(principles))}
    if all(v == INVALID_VOTE for v in vote.values()):
        usage_tracker.record_unparsable_response()

    numbered_principles = dict(enumerate(principles))
    vote = {
        numbered_principles[k]: v for k, v in vote.items() if k in numbered_principles
    }

    if flipped:
        vote = {k: (not v) if isinstance(v, bool) else v for k, v in vote.items()}

    return vote


def parse_individual_pref_vote(vote: str, num_principles: int, valid_values: dict):
    """Parse the raw LLM vote output into a dict of principle index -> vote."""
    try:
        vote_json = clean_vote_json(vote, num_principles)
        vote_dict = ast.literal_eval(vote_json)
    except Exception as e:  # pylint: disable=broad-except
        vote_dict = {i: INVALID_VOTE for i in range(num_principles)}
        logger.error(f"Failed to parse vote: {vote}")
        logger.error(e)

    vote_dict = {int(k): v for k, v in vote_dict.items()}

    if len(vote_dict) != num_principles:
        logger.error(
            f"Vote length {len(vote_dict)} does not match number of principles {num_principles}"
        )

    for key, value in vote_dict.items():
        if value in valid_values:
            vote_dict[key] = valid_values[value]
        else:
            logger.error(f"Vote value {value} is not in {list(valid_values.keys())}")
            vote_dict[key] = INVALID_VOTE

    return vote_dict


def clean_vote_json(vote_json: str, summaries_len: int) -> str:
    """Normalise the LLM's JSON-ish vote output into a Python literal."""
    vote_json = (
        vote_json.replace("\n", "")
        .replace(" ", "")
        .replace("true", "True")
        .replace("false", "False")
        .replace("both", "Both")
        .replace("neither", "Neither")
        .replace("null", "None")
    )
    # replace string keys with int keys
    for i in list(range(summaries_len + 10)) + ["True", "False", "None"]:
        vote_json = vote_json.replace(f'"{i}"', f"{i}")
        vote_json = vote_json.replace(f"'{i}'", f"{i}")

    for letter in ["A", "B", "Both", "Neither"]:
        vote_json = vote_json.replace(f"'{letter}'", f'"{letter}"')

    return vote_json
