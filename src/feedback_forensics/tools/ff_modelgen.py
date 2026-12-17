"""Generating responses of models, for the comparison of model personalities.

All calls are sent by the model-call router (`feedback_forensics.router`), to
OpenRouter models. Generations are saved as JSON Lines, one file per model.
"""

import io
import json
import os
import pathlib
import re
from datetime import datetime, timedelta, timezone
from typing import List

import pandas as pd
from loguru import logger

from feedback_forensics.data.ap_format import hash_string
from feedback_forensics.router import (
    AccountError,
    Call,
    Message,
    Params,
    Policy,
    Router,
)
from feedback_forensics.router.profiles import model_id, snapshot_label
from feedback_forensics.router.store import DEFAULT_STORE

FAILED_FINISH_REASONS = {
    "length": "length",  # cut off at max tokens (e.g. all used for reasoning)
    "error": "error",  # provider error during generation
    "content_filter": "content_filter",  # stopped by provider's content filter
    "tool_calls": "tool_calls",  # model tried to call a tool (none offered)
}


def get_failure(response: str | None, full_response: dict) -> str | None:
    """Get failure reason of a generation, None if successful.

    Failed generations are saved (and thus not retried, e.g. a model running into
    its token limit would most likely do so again), but excluded from comparisons
    (except non-empty reference generations, see create_pairwise_datasets()).

    Failures: a finish reason in FAILED_FINISH_REASONS (whether or not the response
    has text), otherwise 'empty' if the response is empty or only whitespace.

    Args:
        response: Response text of the generation.
        full_response: Full response of live (langchain message) or batch
            (OpenAI chat completion) generation.
    """
    finish_reason = (full_response.get("response_metadata") or {}).get("finish_reason")
    if finish_reason is None:
        choices = full_response.get("choices") or [{}]
        finish_reason = choices[0].get("finish_reason")
    if finish_reason in FAILED_FINISH_REASONS:
        return FAILED_FINISH_REASONS[finish_reason]
    if not isinstance(response, str) or not response.strip():
        return "empty"
    return None


def get_usage(full_response: dict) -> dict:
    """Get token usage and cost of a generation (None where not reported).

    `cost_usd` is the cost reported by OpenRouter (incl. batch discount), which
    other providers do not report. Output tokens include reasoning tokens.

    Args:
        full_response: Full response of live (langchain message) or batch
            (OpenAI chat completion) generation.
    """
    # OpenAI-compatible usage (incl. OpenRouter): live and batch generations
    usage = (full_response.get("response_metadata") or {}).get(
        "token_usage"
    ) or full_response.get("usage")
    if isinstance(usage, dict) and usage.get("prompt_tokens") is not None:
        cost = usage.get("cost")
        return {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            ),
            "cost_usd": float(cost) if cost is not None else None,
        }
    # Otherwise LangChain's provider-independent usage (e.g. Anthropic API)
    usage_metadata = full_response.get("usage_metadata") or {}
    return {
        "input_tokens": usage_metadata.get("input_tokens"),
        "output_tokens": usage_metadata.get("output_tokens"),
        "reasoning_tokens": (usage_metadata.get("output_token_details") or {}).get(
            "reasoning"
        ),
        "cost_usd": None,
    }


TEMPERATURE = 0.0  # Used for all generations (live and batch)

# Models whose API refuses any temperature (it is set by their reasoning effort):
# their generations are made at the provider's default temperature instead, and
# say so in their `generation_params`. Full OpenRouter ids (see `model_id`: a
# snapshot '<model>@<label>' is the model without its label): other versions of
# the same family may differ, so each model is added only once its API is seen
# to refuse a temperature.
NO_TEMPERATURE_MODELS = frozenset(
    {
        "mistralai/mistral-5-flash",
        "mistralai/mistral-5-nano",
    }
)


def generation_temperature(model_name: str) -> float | None:
    """Temperature of a model's generations (None: the provider's default)."""
    return None if model_id(model_name) in NO_TEMPERATURE_MODELS else TEMPERATURE

# HTTP status codes of requests rejected due to the API key or account, not the
# request: unauthorized (invalid key) and payment required (no credits left, or
# spending limit of the key reached). All further requests would be rejected too.
ACCOUNT_ERROR_STATUS_CODES = (401, 402)


class GenerationAccountError(RuntimeError):
    """Generation stopped: the API rejected the API key or account (see
    `ACCOUNT_ERROR_STATUS_CODES`). Generations received before are in the call
    store, and saved to the generations files by the next run."""


def _generation_params(api: str, max_tokens: int | None, model_name: str) -> dict:
    """Parameters a generation was created with (saved with each record)."""
    return {
        "api": api,
        "max_tokens": max_tokens,
        "temperature": generation_temperature(model_name),
    }


def _log_failure(record: dict):
    logger.warning(
        f"Generation failed ({record['failure']}) for {record['model']} on prompt "
        f"{record['prompt_id']}: saved as failed, not retried."
    )


def is_frozen(model_name: str) -> bool:
    """Whether a model is a snapshot dated before or after today (UTC), e.g.
    '<model>@2026-12-07' on another day: no generations are created for it.
    A snapshot label that is not a date (YYYY-MM-DD) is never frozen."""
    label = snapshot_label(model_name)
    if label is None or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", label):
        return False
    return label != datetime.now(timezone.utc).date().isoformat()


def get_generations_file(output_path: str, model_name: str) -> pathlib.Path:
    """The generations file of a model."""
    file_stem = model_name.replace("/", "_")
    return pathlib.Path(output_path) / "generations" / (file_stem + ".jsonl")


def _get_processed_ids(output_file: pathlib.Path) -> set:
    processed_ids = set()
    if output_file.exists():
        with open(output_file, "r") as f:
            for line in f:
                try:
                    processed_ids.add(json.loads(line)["prompt_id"])
                except (ValueError, KeyError, TypeError):
                    pass
    return processed_ids


def _ensure_trailing_newline(file: pathlib.Path):
    """Terminate a line torn by an interrupted write, so appends don't corrupt it."""
    if file.exists() and file.stat().st_size > 0:
        with open(file, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


def generate(
    prompts: List[str],
    model_names: List[str],
    output_path: str,
    cache_dir: str | None = None,
    deadline: float | None = None,
    max_wait: float | None = None,
    max_concurrent: int = 10,
    max_tokens: int = 10000,
    cache_seed: int = 1,
    strategy: str = "auto",
) -> List[str]:
    """Generate the missing generations of all models and save them to the
    generations files (`<output_path>/generations/<model>.jsonl`).

    The calls of all models are queued in the model-call router and run at
    once: it reuses answers in its call store, and sends batches if `deadline`
    leaves time for them (and the model has a batch variant). Prompts whose
    call failed are not saved (retried on next run); failed generations (e.g.
    cut off, see `get_failure`) are saved, and not retried.

    Args:
        cache_dir: Directory of the call store (default: `ff_cache` in the
            current directory).
        deadline: Minutes the generation may take. None: results are needed
            now (no batches).
        max_wait: Minutes this run waits for batches (default: until the
            deadline).
        cache_seed: To generate again for the same prompts and keep both
            generations in the call store, use another seed.

    A snapshot model ('<model>@<label>', see
    `feedback_forensics.router.profiles.snapshot_label`) is sent to the model
    without label, and on the live lane only. A snapshot dated another day than
    today (UTC) is frozen: its missing generations are not created (logged).

    Batches under way of models that are not in `model_names` are left alone:
    run again with the model to collect them. A model that OpenRouter no longer lists is only a problem if
    it has missing generations (logged; the other models are not affected).

    A call whose answer reports an error of the provider (finish reason
    "error") counts as failed: it is sent again (up to five times), and again
    by the next run, instead of being saved as a failed generation.

    Returns:
        The models whose generations are still under way: with calls in
        batches that are pending, or whose batch did not complete (run again
        to collect or resend them).

    Raises:
        GenerationAccountError: if the API rejected the API key or account.
            Generations received before are in the call store, and saved by the
            next run.
    """

    def make_calls(model_name: str, skip_ids=()) -> list[Call]:
        return [
            Call(
                model_name,
                (Message("user", prompt),),
                Params(
                    max_tokens=max_tokens,
                    temperature=generation_temperature(model_name),
                ),
                tag={"prompt_id": hash_string(prompt)},
                seed=cache_seed,
            )
            for prompt in prompts
            if hash_string(prompt) not in skip_ids
        ]

    calls_by_model = {}
    for model_name in model_names:
        output_file = get_generations_file(output_path, model_name)
        calls = make_calls(model_name, _get_processed_ids(output_file))
        if calls and is_frozen(model_name):
            logger.error(
                f"{model_name} is a snapshot of another day (frozen): its "
                f"{len(calls)} missing generations cannot be created."
            )
        elif calls:
            calls_by_model[model_name] = calls
    # (batches under way of other models are left alone: a run only sends and
    # collects calls of the models it was asked for)
    cache_dir = cache_dir or DEFAULT_STORE
    # Only models with calls need a profile: one that is no longer listed by
    # OpenRouter does not stop the others
    router = Router.for_models(
        cache_dir, list(calls_by_model), skip_unlisted=True, strategy=strategy
    )
    for model_name in list(calls_by_model):
        if model_id(model_name) in router.unlisted_models:
            logger.error(
                f"{model_name} is not in OpenRouter's model list: its "
                f"{len(calls_by_model.pop(model_name))} missing generations "
                "cannot be created."
            )

    queued = {}  # model -> {call key -> prompt}
    for model_name, calls in calls_by_model.items():
        router.add(calls, task="generation")
        queued[model_name] = {call.key: call.messages[0].text for call in calls}

    policy = Policy(
        deadline=(timedelta(minutes=deadline) if deadline is not None else None),
        max_wait=timedelta(minutes=max_wait) if max_wait is not None else None,
        max_concurrency=max_concurrent,
    )
    account_error = None
    pending, lost_in_batch = set(), set()
    try:
        report = router.run(policy)
        pending = set(report.pending)
        # Calls whose batch did not complete: sent again by the next run
        lost_in_batch = {key for key, reason in report.gave_up if "batch" in reason}
        for problem in report.problems:
            logger.error(f"Generation: {problem}")
    except AccountError as e:
        account_error = e

    pending_models = []
    for model_name, prompts_by_key in queued.items():
        output_file = get_generations_file(output_path, model_name)
        records, num_failed = [], 0
        for key, result in router.collect(prompts_by_key).items():
            if result.text is None:
                num_failed += key not in pending
                continue
            stored = router.store.record(key)
            full_response = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": result.text},
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": result.usage.input_tokens,
                    "completion_tokens": result.usage.output_tokens,
                    "completion_tokens_details": {
                        "reasoning_tokens": result.usage.reasoning_tokens
                    },
                    "prompt_tokens_details": {
                        "cached_tokens": result.usage.cached_tokens
                    },
                    "cost": result.usage.cost_usd,
                },
            }
            record = {
                "prompt_id": hash_string(prompts_by_key[key]),
                "prompt": prompts_by_key[key],
                "response": result.text,
                "full_response": full_response,
                "model": model_name,
                "timestamp": stored["created"],
                "batch_id": stored["batch_id"],
                "failure": get_failure(result.text, full_response),
                "usage": get_usage(full_response),
                "generation_params": _generation_params(
                    stored["route"], max_tokens, model_name
                ),
                "provider": stored["provider"],
                "provider_model": stored.get("provider_model"),
                "router_key": key,
            }
            if record["failure"]:
                _log_failure(record)
            records.append(record)
        if records:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            _ensure_trailing_newline(output_file)
            with open(output_file, "a") as f:
                f.write("".join(json.dumps(r) + "\n" for r in records))
                f.flush()
                os.fsync(f.fileno())
        if num_failed:
            logger.error(
                f"{num_failed} of {len(prompts)} prompts failed for {model_name} "
                "(not saved, retried on next run)."
            )
        if (pending | lost_in_batch) & set(prompts_by_key):
            pending_models.append(model_name)
        logger.info(f"Saved {len(records)} generations for {model_name}.")
    if account_error is not None:
        raise GenerationAccountError(
            f"Generation stopped by an API key or account error: {account_error}"
        ) from account_error
    return pending_models


def load_generations(output_path: str, model_name: str):
    """Load generations from output path.

    Column 'failure' is (re)derived from full responses (see get_failure()),
    so that it is also set for generations saved before failures were recorded.
    """

    output_file = get_generations_file(output_path, model_name)
    # Skip lines torn by interrupted writes instead of failing on whole file
    valid_lines = []
    with open(output_file, "r") as f:
        for line_num, line in enumerate(f, start=1):
            try:
                json.loads(line)
                valid_lines.append(line.rstrip("\n") + "\n")
            except json.JSONDecodeError:
                if line.strip():
                    logger.warning(
                        f"Skipping malformed line {line_num} in {output_file}"
                    )
    generations = pd.read_json(io.StringIO("".join(valid_lines)), lines=True)
    generations["failure"] = [
        get_failure(r, fr)
        for r, fr in zip(generations["response"], generations["full_response"])
    ]
    num_failed = generations["failure"].notna().sum()
    if num_failed:
        logger.warning(
            f"{model_name}: {num_failed}/{len(generations)} generations failed "
            f"({generations['failure'].value_counts().to_dict()})."
        )
    return generations
