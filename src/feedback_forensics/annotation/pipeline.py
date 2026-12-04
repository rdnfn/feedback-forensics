"""End-to-end annotation of a pairwise dataset with principle-following annotators.

Output directory layout (kept compatible with the former ICAI-based `ff-annotate`):

    <output_dir>/
        main.log                                 log of the run
        api_calls.jsonl                          start and result of each LLM API
                                                 call (tokens, cost, duration,
                                                 errors)
        results/
            000_train_data.csv                   input data as annotated
            030_distilled_principles_per_cluster.json   principle id -> principle
            040_votes_per_comparison.csv         votes per comparison
            041_votes_per_comparison_per_order.csv      (position debiasing only)
                                                 votes for each response order
            070_annotations_train_ap.json        annotated dataset (AnnotatedPairs
                                                 format 2.1, see
                                                 `feedback_forensics.data.ap_format`)
            080_api_usage_summary.json           tokens, cost and failed calls of
                                                 all runs with this output dir
                                                 (and of the last run: "this_run"),
                                                 number of invalid votes; written
                                                 when a run completes

The annotator's answers are kept in the call store of the model-call router
(`cache_dir`, default: `ff_cache` in the current directory), which enables
resuming runs and is shared by all annotations and generations that use it.
"""

import datetime
import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from loguru import logger

from feedback_forensics.annotation.prompts.render_v2 import COUNTS, traits_for
from feedback_forensics.annotation.prompts.utils import load_prompt_template
from feedback_forensics.annotation.traits import load_traits_v2
from feedback_forensics.annotation.usage import (
    UsageTracker,
    log_usage_summary,
    summarise_usage,
)
from feedback_forensics.annotation.voting import (
    DEFAULT_PROMPT_VERSION,
    INVALID_VOTE,
    VotingConfig,
    get_votes_for_principles,
    check_prompts,
)
from feedback_forensics.data.ap_format import (
    create_annotated_pairs,
    load_preference_data,
    save_annotated_pairs_to_file,
)
from feedback_forensics.models.main import check_model_settings

AP_OUTPUT_FILENAME = "070_annotations_train_ap.json"
PER_ORDER_VOTES_FILENAME = "041_votes_per_comparison_per_order.csv"
USAGE_SUMMARY_FILENAME = "080_api_usage_summary.json"
API_CALLS_LOG_FILENAME = "api_calls.jsonl"


def default_output_dir() -> Path:
    return Path("exp/outputs") / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def annotate_dataset(
    datapath: str | Path,
    principles: list[str],
    model: str,
    output_dir: str | Path | None = None,
    position_debias: bool = False,
    max_concurrent_tasks: int = 400,
    max_principles_per_prompt: int = 40,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
    log_api_calls: bool = False,
    dataset_name: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    cache_dir: str | Path | None = None,
    cache_seed: int = 1,
    cache_group: str | None = None,
    deadline: float | None = None,
    max_wait: float | None = None,
    strategy: str = "auto",
    send: bool = True,
) -> Path:
    """Annotate a dataset with principle-following AI annotators.

    Args:
        datapath: CSV (columns text_a, text_b, optionally preferred_text, prompt,
            model_a, model_b, ...) or AnnotatedPairs JSON file.
        principles: Principles to annotate with
            (e.g. "Select the response that is more concise").
        model: Annotator model, e.g. "openrouter/google/gemini-2.5-flash".
        output_dir: Output directory (default: exp/outputs/<datetime>).
        position_debias: Annotate each comparison in both response orders and
            only keep votes that agree (2x API calls).
        max_concurrent_tasks: Maximum number of concurrent API calls.
        max_principles_per_prompt: Maximum principles per annotation prompt.
        max_output_tokens: Maximum output tokens per annotation call (including
            reasoning tokens of reasoning models). Default: 12000 with the "v2"
            prompt, 3000 with "v1".
        reasoning_effort: Reasoning effort for reasoning models (None: default).
        log_api_calls: Also log full request messages and responses
            in api_calls.jsonl (token usage and cost are always logged).
        dataset_name: Name of the resulting dataset.
        prompt_version: Annotation prompt. "v2" (default): the trait prompt
            (`feedback_forensics.annotation.prompts.render_v2`), which states name,
            relevance rule and example pair of the default "v2" traits (other
            principles get a general rule), the user prompt once, and script
            counts of both responses. The data must have a `prompt` column.
            The annotator also gives a confidence and marks (quotes showing
            the trait) per vote for a response, which are written to the
            annotations of the annotated dataset. "v1": the former voting prompt
            (as published data and ICAI), which only states the principles and
            shows only the two texts: a `prompt` column is merged into both of
            them as a chat conversation, so the prompt is sent twice per API
            call. For data without prompts, or with the prompts contained in
            the texts. Votes of the two prompts are not comparable.
        cache_dir: Directory of the call store, in which the annotator's
            answers are kept (default: `ff_cache` in the current directory).
            All calls are sent by the model-call router
            (`feedback_forensics.router`), which reuses the answers in the
            store: re-running resumes, and API calls that produced no valid
            vote (e.g. failed calls) are repeated. Answers are reused for the
            same prompt, model, settings and `cache_seed`. The store can be
            kept in a git repository (e.g. of a Hugging Face dataset).
        cache_seed: To ask the same requests again and keep both answers, use
            another seed.
        cache_group: Name of the file of the answers in the call store,
            `annotation/<annotator>/<group>.jsonl` (default: name of the data
            file).
        deadline: Minutes the annotation may take. None (default): results are
            needed now. With time (about a day), the router uses OpenRouter's
            batch API, at reduced price, where that is cheapest.
        max_wait: Minutes this run waits for batches (default: until the
            deadline). E.g. 0: submit them, and collect them with a later run.
        strategy: Strategy of the router.
        send: False: send nothing, only use the answers already in the call
            store (e.g. after the requests of several datasets were sent in one
            run of the router, see `queue_annotation`). Requests without answer
            then give invalid votes.

    Returns:
        Path to the AnnotatedPairs JSON file with the annotations.

    Raises:
        PromptDataError: ("v2" prompt) if the data has no `prompt`
            column, a row without prompt, or prompts already contained in the
            texts. Raised before any API call or file is written.
        AnnotationPendingError: requests are in batches that are still pending
            after `deadline`. Re-run with the same settings to collect them.
        AnnotationBatchError: requests got no answer because a batch did not
            complete or could not be submitted. No results are written.
        OldOutputDirError: the output directory has pending batches of an
            annotation made before the call store existed.
        AnnotatorAccountError: if the annotator's API rejected the API key or
            account (HTTP 401 or 402, e.g. out of credits). Annotation stops
            without writing results: answers received so far stay in the call
            store, re-run to continue.
    """
    # Validate settings before writing any files
    principles = _check_principles(principles)
    config = VotingConfig(
        model=model,
        max_principles_per_prompt=max_principles_per_prompt,
        max_output_tokens=max_output_tokens,
        max_concurrent_tasks=max_concurrent_tasks,
        reasoning_effort=reasoning_effort,
        position_debias=position_debias,
        prompt_version=prompt_version,
        cache_dir=cache_dir,
        cache_seed=cache_seed,
        cache_group=cache_group or Path(datapath).stem,
        deadline=deadline,
        max_wait=max_wait,
        strategy=strategy,
        send=send,
    )
    check_model_settings(model, reasoning_effort)
    data = None
    if config.prompt_version != "v1":
        data = load_preference_data(
            datapath, merge_prompts=False, use_metadata_prompts=True
        )
        check_prompts(data)
    output_dir = Path(output_dir) if output_dir is not None else default_output_dir()
    results_path = output_dir / "results"
    _check_no_former_cache(results_path / "cache")
    results_path.mkdir(parents=True, exist_ok=True)
    log_handler_id = logger.add(output_dir / "main.log")
    try:
        # Deduplicate principles while keeping order
        principles = list(dict.fromkeys(principles))
        principle_index_to_text = {i: p for i, p in enumerate(principles)}
        logger.info(f"Principles to be tested: {principles}")

        if data is None:  # loaded here, so that its messages are in main.log
            data = load_preference_data(datapath, merge_prompts=True)

        added_pseudo_preferred_text = "preferred_text" not in data.columns
        if added_pseudo_preferred_text:
            logger.warning(
                "Data has no preferred_text column. Adding pseudo preferred_text "
                "column that always selects the first text (text_a)."
            )
            data["preferred_text"] = "text_a"
        data.to_csv(
            results_path / "000_train_data.csv", index=True, index_label="index"
        )
        _save_json(
            principle_index_to_text,
            results_path / "030_distilled_principles_per_cluster.json",
        )

        usage_tracker = UsageTracker(
            output_dir / API_CALLS_LOG_FILENAME, log_content=log_api_calls
        )

        result = get_votes_for_principles(
            feedback_df=data,
            principles=principle_index_to_text,
            config=config,
            usage_tracker=usage_tracker,
        )

        pd.Series(result.votes, name="votes", dtype=object).to_csv(
            results_path / "040_votes_per_comparison.csv",
            index=True,
            index_label="index",
        )
        if result.votes_per_order is not None:
            pd.DataFrame.from_dict(result.votes_per_order, orient="index").to_csv(
                results_path / PER_ORDER_VOTES_FILENAME,
                index=True,
                index_label="index",
            )
        else:
            # Remove per-order votes of an earlier position-debiased run
            (results_path / PER_ORDER_VOTES_FILENAME).unlink(missing_ok=True)
        # Settings of the annotation: written to the annotated dataset as its
        # annotation config. Also read by ff-model-comparison, to only reuse
        # annotations created with the same settings (see
        # `check_annotation_settings` there)
        annotation_config = {
            "annotator_model": model,
            "position_debias": position_debias,
            "max_output_tokens": config.max_output_tokens,
            "reasoning_effort": reasoning_effort,
        }
        if config.prompt_version != "v1":
            # Only recorded for newer prompts: files without it were annotated
            # with the former ("v1") prompt
            annotation_config["prompt_version"] = config.prompt_version
        if cache_seed != 1:
            annotation_config["cache_seed"] = cache_seed
        trait_names = {t["instruction"]: t["name"] for t in load_traits_v2()}
        principle_details = None
        if config.prompt_version == "v2":
            # What the prompt states, so that the file records exactly what the
            # annotator saw: the template, the counts it shows for both
            # responses, and each trait's relevance rule and example
            annotation_config["prompt_template"] = load_prompt_template("v2")
            annotation_config["prompt_counts"] = [label for label, _ in COUNTS]
            principle_details = {
                principle: {
                    key: trait[key]
                    for key in ("relevant_if_either_response", "example")
                    if key in trait
                }
                for principle, trait in zip(principles, traits_for(principles))
            }

        annotated_pairs = create_annotated_pairs(
            df=data,
            principle_index_to_text=principle_index_to_text,
            comparison_votes=result.votes,
            dataset_name=dataset_name
            or f"Feedback Forensics Dataset - {output_dir.name}",
            auto_detect_annotators=True,
            # Prompts stated separately are written to the `prompt` field. Else as
            # before (and ICAI): a `prompt` column is only kept in the metadata.
            prompt_column="input" if config.prompt_version == "v1" else "prompt",
            annotation_config=annotation_config,
            principle_names={p: trait_names[p] for p in principles if p in trait_names},
            principle_details=principle_details,
            votes_per_order=result.votes_per_order,
            vote_details=result.details,
            annotation_usage=result.usage,
        )
        all_votes = [v for votes in result.votes.values() for v in votes.values()]
        usage_summary = summarise_usage(
            usage_tracker,
            num_votes=len(all_votes),
            num_invalid_votes=sum(v == INVALID_VOTE for v in all_votes),
        )
        # Cost and token usage of all API calls that created these annotations
        # (incl. interrupted runs with the same output directory), under the
        # name of the annotation config (the one config of the file)
        (config_name,) = annotated_pairs["metadata"]["annotation_configs"]
        annotated_pairs["metadata"]["annotation_usage"] = {
            config_name: {k: v for k, v in usage_summary.items() if k != "this_run"}
        }
        usage_summary = {
            "config_name": config_name,
            "annotator_model": model,
            **usage_summary,
        }
        ap_path = results_path / AP_OUTPUT_FILENAME
        save_annotated_pairs_to_file(annotated_pairs, ap_path)

        log_usage_summary(usage_summary)
        _save_json(usage_summary, results_path / USAGE_SUMMARY_FILENAME)

        if added_pseudo_preferred_text:
            logger.warning(
                "Used synthetic preferred_text column (always text_a). Interpret "
                "principle votes relative to text_a."
            )
        logger.info(
            f"Annotation finished. To inspect the results, run:\n\n"
            f"    feedback-forensics -d {ap_path}\n"
        )
        return ap_path
    finally:
        logger.remove(log_handler_id)


class OldOutputDirError(RuntimeError):
    """The output directory has pending batches of an annotation made before
    answers were kept in the call store."""


def _check_no_former_cache(cache_dir: Path) -> None:
    """Output directories of annotations made before answers were kept in the
    call store have a vote cache, which is not used anymore: all requests are
    sent (and paid for) again. Warns about it, and refuses to do so while
    batches of that annotation are pending (they would be paid for twice)."""
    if not cache_dir.is_dir():
        return
    pending = sorted(cache_dir.glob("*_batches.json"))
    if pending:
        raise OldOutputDirError(
            f"The output directory has pending annotation batches ({pending[0]}) "
            "submitted by an earlier version, which this version cannot collect: "
            "annotating would send (and pay for) their requests again. Collect "
            "them with the version that submitted them, or delete the file to "
            "abandon them (they may still be billed)."
        )
    if any(cache_dir.glob("*.jsonl")):
        logger.warning(
            f"The output directory has a vote cache of an earlier version "
            f"({cache_dir}), which is not used anymore: answers are now kept in "
            "the call store (cache_dir). All requests without an answer there are "
            "sent (and billed) again."
        )


def _check_principles(principles) -> list[str]:
    """Principles as a list; TypeError if not a list (or other iterable) of strings,
    e.g. a string or a dict, which would be iterated over as characters or keys."""
    if not isinstance(principles, (str, Mapping)):
        principles = list(principles)
        if all(isinstance(principle, str) for principle in principles):
            return principles
    raise TypeError(
        f"principles must be a list of strings, got {principles!r:.200} (for a "
        "dict of id -> principle, pass its values)"
    )


def _save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def queue_annotation(
    router,
    datapath: str | Path,
    principles: list[str],
    model: str,
    position_debias: bool = False,
    max_principles_per_prompt: int = 40,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    cache_seed: int = 1,
    cache_group: str | None = None,
):
    """Queue the requests that `annotate_dataset` makes (with the same
    arguments) in a model-call router, without sending anything.

    To annotate several datasets at the lowest cost: queue all of them, run the
    router once, then call `annotate_dataset` for each with the same `cache_dir`:
    the answers are then in the call store.

    Returns:
        (config, requests by call key), see
        `feedback_forensics.annotation.router_voting`.
    """
    from feedback_forensics.annotation.router_voting import queue_requests
    from feedback_forensics.annotation.voting import _build_requests

    principles = list(dict.fromkeys(_check_principles(principles)))
    config = VotingConfig(
        model=model,
        max_principles_per_prompt=max_principles_per_prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        position_debias=position_debias,
        prompt_version=prompt_version,
        cache_dir=router.store.path,
        cache_seed=cache_seed,
        cache_group=cache_group or Path(datapath).stem,
    )
    if config.prompt_version == "v1":
        data = load_preference_data(datapath, merge_prompts=True)
    else:
        data = load_preference_data(
            datapath, merge_prompts=False, use_metadata_prompts=True
        )
    if "preferred_text" not in data.columns:
        data["preferred_text"] = "text_a"  # as `annotate_dataset`
    _, _, requests_per_pass = _build_requests(data, dict(enumerate(principles)), config)
    requests = [request for requests in requests_per_pass for request in requests]
    return config, queue_requests(router, requests, config)
