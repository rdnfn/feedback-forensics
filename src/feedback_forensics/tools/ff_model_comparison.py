"""Tools to compare models' personalities.

Uses generations created by ff_modelgen."""

import asyncio
import pathlib
import time
import pandas as pd
import requests
import shutil
import feedback_forensics.tools.ff_modelgen as modelgen
from loguru import logger
import argparse
import json
from feedback_forensics.data.operations import load_ap, save_ap, merge_ap, csv_to_ap
from feedback_forensics.annotation import (
    AnnotatorAccountError,
    annotate_dataset,
    get_default_principles,
)
from feedback_forensics.annotation.batch import (
    BatchError,
    BatchPendingError,
    BatchUnavailableError,
)
from feedback_forensics.annotation.pipeline import USAGE_SUMMARY_FILENAME
from feedback_forensics.annotation.usage import combine_usage_summaries
from feedback_forensics.tools.ff_annotate import (
    DEFAULT_ANNOTATOR_MODEL,
    EXIT_CODE_BATCH_PENDING,
)

COMBINED_AP_FILENAME = "combined_ap.json"


class BatchSubmissionError(RuntimeError):
    """Batch of at least one model could not be submitted (others were collected)."""


class AnnotationFailedError(RuntimeError):
    """Annotations of at least one pairwise dataset are incomplete (API calls
    failed, or annotation was stopped by an API key or account error): they were
    not saved, as later runs would reuse them."""


def _annotate_via_router(
    csv_files: list, annotation_settings: dict, router_store: str, deadline
) -> None:
    """Send the annotation requests of all given pairwise datasets through the
    model-call router, in one run. Problems (pending batches, failed calls, a
    rejected API key) are not raised here: they show when each dataset is
    annotated from the call store afterwards."""
    from feedback_forensics.annotation.pipeline import queue_annotation
    from feedback_forensics.annotation.router_voting import router_policy
    from feedback_forensics.router import AccountError, Router

    if not csv_files:
        return
    model = annotation_settings["annotator_model"]
    router = Router.for_models(router_store, [model])
    requests_by_key = {}
    for csv_file in csv_files:
        config, requests = queue_annotation(
            router,
            csv_file,
            get_default_principles(),
            model=model,
            position_debias=annotation_settings["position_debias"],
            max_output_tokens=annotation_settings["max_output_tokens"],
            reasoning_effort=annotation_settings["reasoning_effort"],
            without_separate_prompt=True,
        )
        requests_by_key.update(requests)
    config.router_deadline = deadline
    try:
        report = router.run(router_policy(config, requests_by_key))
    except AccountError as e:
        logger.error(f"Annotation calls stopped: {e}")
        return
    logger.info(f"Annotation calls of {len(csv_files)} datasets: {report}")


def get_annotation_settings(annotator_model: str, position_debias: bool) -> dict:
    """Annotation settings of compare_models (as in `metadata.annotation` of ff-annotate
    output). Only the annotator model and position debiasing are configurable: the
    other settings are fixed to keep annotations of models added over time comparable.
    """
    return {
        "annotator_model": annotator_model,
        "position_debias": position_debias,
        "max_output_tokens": 3000,
        "reasoning_effort": None,
    }


# Settings of annotation files without `metadata.annotation` (or null): created by
# the former ICAI-based ff-annotate, which always used these settings.
LEGACY_ANNOTATION_SETTINGS = get_annotation_settings(
    annotator_model="openrouter/google/gemini-2.5-flash", position_debias=False
)


class AnnotationSettingsError(ValueError):
    """Existing annotations were created with other settings than requested."""


def check_annotation_settings(annotations_dir: pathlib.Path, settings: dict) -> None:
    """Check that all annotation files in a directory were created with `settings`.

    Existing annotation files are reused (not annotated again) and merged into the
    combined dataset, so files annotated with other settings would be mixed in.

    Raises:
        AnnotationSettingsError: if any file was created with other settings.
    """
    mismatches = []
    for path in sorted(annotations_dir.glob("*.json")):
        recorded = load_ap(path)["metadata"].get("annotation")
        if recorded is None:
            recorded = LEGACY_ANNOTATION_SETTINGS
        differences = [
            f"{key}={recorded.get(key)!r} (requested: {value!r})"
            for key, value in settings.items()
            if recorded.get(key) != value
        ]
        if differences:
            mismatches.append(f"  - {path}: {', '.join(differences)}")
    if mismatches:
        raise AnnotationSettingsError(
            f"Existing annotations in {annotations_dir} were created with other "
            "annotation settings than requested:\n"
            + "\n".join(mismatches)
            + "\nThey would be reused and merged with new annotations. Use a new "
            "output path (--output-path), or delete these files to annotate again "
            "with the requested settings."
        )


def _is_failed(row) -> bool:
    """Whether generation failed (see ff_modelgen.get_failure())."""
    failure = row.get("failure")
    return isinstance(failure, str) and bool(failure)


def create_pairwise_datasets(
    model_names: list[str],
    reference_models: list[str],
    generations: dict[str, pd.DataFrame],
    output_path: str = "output/tmp/pairwise_datasets",
):
    """Create pairwise dataset for each model against the reference models.

    Args:
        model_names (list[str]): List of model names to compare.
        reference_models (list[str]): List of reference model names to compare against.
        generations (dict[str, pd.DataFrame]): Dictionary of generations for each model.
        output_path (str): Path to save the pairwise datasets.
    """
    save_path = pathlib.Path(output_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # Create pairwise dataset for each model against the reference models
    for model_name in model_names:
        if model_name in reference_models:
            continue  # Skip self-comparison

        filename = f"{model_name.replace('/', '_')}.csv"
        if (save_path / filename).exists():
            logger.info(
                f"Pairwise dataset already exists for {model_name}. Skipping..."
            )
            continue

        logger.info(f"Creating pairwise dataset for {model_name}")
        data = []
        model_gens = generations[model_name]

        for reference_model in reference_models:
            ref_rows = {
                row["prompt"]: row for _, row in generations[reference_model].iterrows()
            }
            skipped = {"model failed": 0, "reference missing": 0, "reference empty": 0}

            # Create pairwise comparisons for each prompt
            for _, model_row in model_gens.iterrows():
                prompt = model_row["prompt"]
                ref_row = ref_rows.get(prompt)
                if _is_failed(model_row):
                    skipped["model failed"] += 1
                    continue
                if ref_row is None:
                    skipped["reference missing"] += 1
                    continue
                if _is_failed(ref_row):
                    # Kept (e.g. reference stuck in a loop is its real behavior),
                    # unless empty, since it is shared by all comparisons
                    if not str(ref_row["response"] or "").strip():
                        skipped["reference empty"] += 1
                        continue
                    logger.warning(
                        f"Keeping failed ({ref_row['failure']}) but non-empty "
                        f"reference generation of {reference_model} for prompt "
                        f"{ref_row['prompt_id']}."
                    )
                data.append(
                    {
                        "prompt": prompt,
                        "text_a": model_row["response"],
                        "text_b": ref_row["response"],
                        "model_a": model_name,
                        "model_b": reference_model,
                    }
                )
            if any(skipped.values()):
                logger.warning(
                    f"Skipped prompts for {model_name} vs {reference_model}: "
                    f"{ {k: v for k, v in skipped.items() if v} }"
                )

        # Save pairwise dataset
        if data:
            df = pd.DataFrame(data)
            df.to_csv(save_path / filename, index=False)
            logger.info(f"Saved {len(data)} comparisons to {save_path / filename}")
        else:
            logger.warning(f"No data to save for {model_name} vs {reference_models}")


def compare_models(
    prompts: list[str],
    model_names: list[str],
    reference_models: list[str],
    output_path: str = "output/",
    batch_max_wait: float = 24 * 60,
    annotator_model: str = DEFAULT_ANNOTATOR_MODEL,
    position_debias: bool = False,
    batch_annotation: bool = False,
    router_store: str | None = None,
    router_deadline: float | None = None,
):
    """Compare models' personalities.

    First creates generations for the given set of prompts.
    Then creates pairwise dataset for each model against the reference models.
    Then annotates the pairwise datasets with principle-following AI annotators.

    Args:
        prompts: List of prompts to compare.
        model_names: List of model names to compare. New OpenRouter models are
            generated via batch API if available, unless suffix ':nonbatch' is
            added (e.g. 'openrouter/openai/gpt-6-sol:nonbatch').
        reference_models: List of reference model names to compare against.
        output_path: Path to save the results.
        batch_max_wait: Minutes to wait for batches. Models with batches still
            pending afterwards are skipped (and picked up again in next run).
            With batch_annotation, the same time is waited again for the
            annotation batches.
        annotator_model: Model used to annotate the pairwise datasets.
        position_debias: Annotate in both response orders, only keep agreeing votes.
        batch_annotation: Annotate via OpenRouter's batch API, at reduced price
            (live API is used if annotator model has no batch variant). Models
            with annotation batches still pending after batch_max_wait are
            skipped (and picked up again in next run).

        router_store: Send all generation and annotation calls through the
            model-call router (see `feedback_forensics.router`): directory of
            its call store. It takes the place of the batch handling above
            (`batch_max_wait`, `batch_annotation` and the ':nonbatch' suffix
            are not used). Default (None): not used.
        router_deadline: Minutes the router may take for each of generation
            and annotation. None: results are needed now, so no batches. With
            time for batches, the router uses them where that is cheapest;
            calls still pending afterwards are collected by the next run.

    Returns:
        Pairwise datasets (file names) not annotated in this run, by reason:
        {"pending": [...], "failed": [...]}. 'pending': annotation batch still
        pending, 'failed': batch annotation failed (see log). They are missing
        in the combined dataset until annotated by a later run.

    Raises:
        AnnotationSettingsError: if existing annotations in the output path were
            created with other annotation settings (checked before any API calls).
        BatchSubmissionError: if a batch could not be submitted.
        modelgen.LiveGenerationAccountError: if live generation was rejected due
            to the API key or account (e.g. out of credits). As for failed batch
            submissions, generations are kept and nothing is annotated.
        AnnotationFailedError: if annotation API calls failed for at least one
            pairwise dataset. Its annotations are not saved to `annotations/`
            (where later runs would reuse them), those of other datasets are.
    """

    # Existing annotations are reused: check their settings before any API calls
    annotation_settings = get_annotation_settings(annotator_model, position_debias)
    final_annotations_dir = pathlib.Path(output_path) / "annotations"
    check_annotation_settings(final_annotations_dir, annotation_settings)
    if batch_annotation and not annotator_model.startswith("openrouter/"):
        # As for generation (OpenRouter models without batch variant: see annotate)
        logger.warning(
            f"No batch API available for annotator model {annotator_model}, "
            "annotating via live API."
        )
        batch_annotation = False

    use_router = router_store is not None
    if use_router:
        batch_annotation = False  # (the router sends batches itself)
    batch_models = (
        [] if use_router else modelgen.get_batch_models(model_names, output_path)
    )
    model_names = [modelgen.strip_nonbatch_suffix(m) for m in model_names]
    reference_models = [modelgen.strip_nonbatch_suffix(m) for m in reference_models]

    logger.info(f"Comparing models: {model_names} against {reference_models}")
    logger.info(f"Number of prompts: {len(prompts)}")

    # Sanity checks
    for reference_model in reference_models:
        assert (
            reference_model in model_names
        ), f"Reference model {reference_model} not in model_names"

    assert len(model_names) == len(set(model_names)), "Model names must be unique"
    assert len(reference_models) == len(
        set(reference_models)
    ), "Reference models must be unique"
    assert len(prompts) == len(set(prompts)), "Prompts must be unique"

    ### STAGE 1: Generation ###
    logger.info(f"Stage 1: Creating generations for {model_names}")

    # Submit batches first, so they are processed while live generations run.
    # A failed submission (e.g. API key spend limit reached) must not prevent
    # collecting the other (already paid) batches, so run only fails after these
    # are collected.
    deadline = time.time() + batch_max_wait * 60
    failed_submissions = {}
    for model_name in batch_models:
        try:
            modelgen.submit_batch(prompts, model_name, output_path)
        except (modelgen.OpenRouterError, requests.RequestException) as e:
            logger.error(f"Could not submit batch for {model_name}: {e}")
            failed_submissions[model_name] = e

    # Create generations for each model
    pending_models = []
    live_account_error = None
    if use_router:
        try:
            pending_models = modelgen.run_models_via_router(
                prompts, model_names, output_path, router_store, router_deadline
            )
        except modelgen.LiveGenerationAccountError as e:
            logger.error(str(e))
            live_account_error = e
    for model_name in [] if use_router else model_names:
        if model_name in failed_submissions:
            # (may have state file without batch id, recovered by next run)
            continue
        if model_name in batch_models and not modelgen.collect_batch(
            prompts, model_name, output_path, deadline=deadline
        ):
            pending_models.append(model_name)
            continue
        if live_account_error is not None:
            # Live generation would be rejected again (batches above are still
            # collected: already paid)
            continue
        logger.info(f"Creating generations for {model_name}")
        # Second pass retries prompts that failed in first pass
        # (for batch models: requests that failed within batch)
        try:
            for _ in range(2):
                asyncio.run(
                    modelgen.run_model_on_prompts_async(
                        prompts, model_name, output_path, max_concurrent=10
                    )
                )
        except modelgen.LiveGenerationAccountError as e:
            logger.error(f"{e}\nSkipping live generation of the remaining models.")
            live_account_error = e

    # Collect batches of models no longer compared, so that paid results are saved
    # (and their state files do not trigger follow-up runs forever)
    for model_name in modelgen.get_pending_batch_models(output_path):
        if model_name not in model_names:
            logger.warning(f"Collecting batch of model {model_name} not in models.")
            modelgen.collect_batch(prompts, model_name, output_path, deadline=deadline)

    # Fail before annotation, which would likely fail for the same reason
    if failed_submissions:
        raise BatchSubmissionError(
            f"Batch submission failed for {list(failed_submissions)} "
            f"({'; '.join(str(e) for e in failed_submissions.values())}). "
            "Other generations were saved, run again once the cause is fixed."
        )
    if live_account_error is not None:
        # (its message tells what was saved and, if known, how to fix the cause)
        raise live_account_error

    if pending_models:
        logger.warning(
            f"Batches still pending for {pending_models}. "
            "Skipping these models until next run."
        )
        assert not set(pending_models) & set(
            reference_models
        ), "Batch for reference model still pending, run again later."
        model_names = [m for m in model_names if m not in pending_models]

    # Load generations for each model
    generations = {}
    for model_name in model_names:
        generations[model_name] = modelgen.load_generations(output_path, model_name)

    ### STAGE 2: pairwise dataset creation ###
    logger.info("Stage 2: Creating pairwise datasets")
    pairwise_path = pathlib.Path(output_path) / "tmp" / "pairwise_datasets"
    create_pairwise_datasets(model_names, reference_models, generations, pairwise_path)

    ### STAGE 3: annotation ###
    logger.info("Stage 3: Annotating pairwise datasets")
    # Annotate each pairwise dataset
    annotation_tmp_dir = pathlib.Path(output_path) / "tmp" / "annotations"
    annotation_tmp_dir.mkdir(parents=True, exist_ok=True)
    final_annotations_dir.mkdir(parents=True, exist_ok=True)

    csv_files = list(pairwise_path.glob("*.csv"))

    def get_final_annotation_path(csv_file: pathlib.Path) -> pathlib.Path:
        return final_annotations_dir / (csv_file.stem + "_ap.json")

    # Annotation files not saved (-> reason): files in `annotations/` are reused by
    # later runs and never annotated again, so only complete annotations are saved
    unsaved = {}
    account_error = None

    def annotate(csv_file: pathlib.Path, batch_max_wait: float) -> str | None:
        """Annotate dataset and save the annotation to the final output path.

        Returns:
            None, or the reason why the annotation was not saved.
        """
        tmp_output_dir = annotation_tmp_dir / csv_file.stem
        final_annotation_path = get_final_annotation_path(csv_file)
        kwargs = dict(
            datapath=csv_file,
            principles=get_default_principles(),
            model=annotation_settings["annotator_model"],
            output_dir=tmp_output_dir,
            position_debias=annotation_settings["position_debias"],
            max_output_tokens=annotation_settings["max_output_tokens"],
            reasoning_effort=annotation_settings["reasoning_effort"],
            # Fixed, as the other annotation settings: annotations of models added
            # over time must stay comparable (existing ones used the former prompt)
            without_separate_prompt=True,
        )
        if use_router:
            kwargs.update(router_store=router_store, router_deadline=router_deadline)
        try:
            ap_path = annotate_dataset(
                **kwargs, batch=batch_annotation, batch_max_wait=batch_max_wait
            )
        except BatchUnavailableError:
            # Only raised once no batch of the dataset is pending anymore (e.g.
            # submitted before the batch variant was removed)
            logger.warning(
                f"No batch variant available for annotator model {annotator_model}"
                f", annotating {csv_file} via live API."
            )
            ap_path = annotate_dataset(**kwargs)

        with open(ap_path.parent / USAGE_SUMMARY_FILENAME) as f:
            this_run = json.load(f)["this_run"]
        # Requests that failed within a batch were repeated via the live API:
        # only those that failed there as well are without response
        failed = this_run["num_failed_calls"] - this_run.get(
            "num_failed_batch_calls", 0
        )
        truncated = this_run["num_truncated_calls"]
        unparsable = this_run["num_unparsable_responses"]
        if failed:
            # Failed calls (no response after retries, e.g. provider errors) are
            # not the annotator's behaviour: repeated by the next run
            logger.error(
                f"While annotating {csv_file}, {failed} of {this_run['num_calls']} "
                f"API calls failed (no response after retries, votes invalid). Not "
                f"saving its annotations to {final_annotation_path}."
            )
            return f"{failed} of {this_run['num_calls']} API calls failed"

        # Move the annotation to the final output path
        shutil.copyfile(src=ap_path, dst=final_annotation_path)
        if truncated or unparsable:
            # Annotator's behaviour: saved. Unlike with annotate_dataset,
            # re-running does not repeat these calls
            logger.warning(
                f"While annotating {csv_file}, {truncated} API calls were "
                f"truncated and {unparsable} had an unparsable response (votes "
                f"invalid). Later runs reuse its annotations: to repeat these "
                f"calls, delete {final_annotation_path} and re-run (other calls "
                f"are not repeated as long as {tmp_output_dir} is kept)."
            )
        return None

    not_annotated = {"pending": [], "failed": []}

    def try_annotate(csv_file: pathlib.Path, batch_max_wait: float) -> str | None:
        """Annotate dataset, returns reason if not annotated: "pending" or
        "failed" (see not_annotated), or "unsaved" (see unsaved).

        Batch errors of one dataset (e.g. failed batch, or batches pending while
        annotating without batch API) must not stop the annotation of the others.
        """
        nonlocal account_error
        final_annotation_path = get_final_annotation_path(csv_file)
        if account_error is not None:
            # Would be rejected like the calls before
            unsaved[final_annotation_path] = "not annotated (stopped before)"
            return "unsaved"
        try:
            reason = annotate(csv_file, batch_max_wait)
        except BatchPendingError as e:
            logger.warning(f"{e} Skipping {csv_file} until next run.")
            return "pending"
        except BatchError as e:
            logger.error(f"Could not annotate {csv_file}, skipping it: {e}")
            return "failed"
        except AnnotatorAccountError as e:
            logger.error(
                f"Annotation of {csv_file} stopped, not annotating the remaining "
                f"pairwise datasets: {e}"
            )
            account_error = e
            reason = f"stopped by API key or account error (HTTP {e.status_code})"
        if reason:
            unsaved[final_annotation_path] = reason
            return "unsaved"
        return None

    if use_router:
        # Queue the requests of all datasets and run the router once: it then
        # sees what they share (e.g. the same prompt, answered by each model).
        # Annotating each dataset below finds its answers in the call store.
        _annotate_via_router(
            [f for f in csv_files if not get_final_annotation_path(f).exists()],
            annotation_settings,
            router_store,
            router_deadline,
        )

    # Datasets not annotated when submitting (-> reason): not tried again
    not_submitted = {}
    if batch_annotation:
        # Submit the batches of all datasets first, so they are processed in
        # parallel (annotates datasets whose batches have already completed)
        for csv_file in csv_files:
            if not get_final_annotation_path(csv_file).exists():
                logger.info(f"Submitting annotation batch for {csv_file}")
                reason = try_annotate(csv_file, batch_max_wait=0)
                if reason in ("failed", "unsaved"):
                    not_submitted[csv_file] = reason
    annotation_deadline = time.time() + batch_max_wait * 60

    for csv_file in csv_files:
        logger.info(f"Annotating {csv_file}")
        if get_final_annotation_path(csv_file).exists():
            logger.info(f"Annotation already exists for {csv_file}. Skipping...")
            continue
        reason = not_submitted.get(csv_file) or try_annotate(
            csv_file,
            batch_max_wait=max(0.0, (annotation_deadline - time.time()) / 60),
        )
        if reason in not_annotated:
            not_annotated[reason].append(csv_file.name)

    if unsaved:
        # Before merging: the combined dataset would lack these models
        raise AnnotationFailedError(
            f"Annotations of {len(unsaved)} pairwise dataset(s) are incomplete and "
            "were not saved:\n"
            + "\n".join(f"  - {path}: {reason}" for path, reason in unsaved.items())
            + "\nComplete annotations and all generations were saved. Run again "
            "once the cause is fixed (e.g. credits added): only these are "
            f"annotated then (calls that succeeded are not repeated as long as "
            f"{annotation_tmp_dir} is kept)."
        )

    # Merge annotations
    logger.info("Merging annotations")

    # Not the combined file of an earlier run: it may contain outdated votes
    # (e.g. of annotation files deleted to annotate again), which could take
    # precedence when merging
    ap_paths = sorted(
        path
        for path in final_annotations_dir.glob("*.json")
        if path.name != COMBINED_AP_FILENAME
    )
    if not ap_paths:
        logger.warning(f"No annotations to merge yet (not annotated: {not_annotated}).")
        return not_annotated
    ap_files = [load_ap(path) for path in ap_paths]
    usage_per_file = {
        path.name: ap["metadata"].get("annotation_usage")
        for path, ap in zip(ap_paths, ap_files)
    }
    for ap in ap_files:
        # All files were created with these settings (checked above), also those
        # without recorded settings (ICAI-era)
        ap["metadata"]["annotation"] = annotation_settings
    combined_ap = ap_files[0]
    if len(ap_files) > 1:
        for ap_file in ap_files[1:]:
            combined_ap = merge_ap(
                combined_ap,
                ap_file,
                dataset_name="🎭 Model Personality Comparison",
                description="Model Personality Comparison dataset between "
                + ", ".join(model_names)
                + ". Using "
                + ", ".join(reference_models)
                + " as reference model(s). "
                + "Created and annotated using Feedback Forensics, "
                + "see https://huggingface.co/datasets/rdnfn/ff-model-personality "
                + "for more details.",
            )
    # API usage (tokens, cost) of annotating all merged files, and of each file
    combined_ap["metadata"]["annotation_usage"] = combine_usage_summaries(
        list(usage_per_file.values())
    )
    combined_ap["metadata"]["annotation_usage_per_file"] = usage_per_file
    combined_path = final_annotations_dir / COMBINED_AP_FILENAME
    save_ap(combined_ap, combined_path)
    logger.info(f"Saved combined annotation to {combined_path}")

    if any(not_annotated.values()):
        logger.warning(
            f"Comparison incomplete: datasets not annotated yet ({not_annotated}) are "
            f"missing in {combined_path}. Run again to annotate them."
        )
    else:
        logger.info(f"Comparison complete. Results in {output_path}")
    return not_annotated


def run():
    """CLI entry point for model comparison."""
    parser = argparse.ArgumentParser(
        description="Compare models' personalities using Feedback Forensics pipeline."
    )

    # Prompts input
    prompts_group = parser.add_mutually_exclusive_group(required=True)
    prompts_group.add_argument(
        "-p", "--prompts", nargs="+", help="List of prompts to compare models on"
    )
    prompts_group.add_argument(
        "--prompts-file",
        type=str,
        help="Path to file containing prompts in JSON array format",
    )

    # Model configuration
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        required=True,
        help="List of model names to compare",
    )

    parser.add_argument(
        "-r",
        "--reference-models",
        nargs="+",
        required=True,
        help="List of reference model names to compare against",
    )

    # Output configuration
    parser.add_argument(
        "-o",
        "--output-path",
        type=str,
        default="output/",
        help="Path to save results (default: output/)",
    )

    parser.add_argument(
        "--batch-max-wait",
        type=float,
        default=24 * 60,
        help=(
            "Minutes to wait for batch generations (used by default for new "
            "OpenRouter models, disable per model with ':nonbatch' suffix). "
            "Models with pending batches are picked up again in next run "
            "(default: 1440). Also applies to --batch-annotation."
        ),
    )
    parser.add_argument(
        "--batch-annotation",
        action="store_true",
        help=(
            "Annotate via OpenRouter's batch API, at reduced price but with results "
            "taking up to 24 hours (live API is used if annotator model has no "
            "batch variant). Models whose annotation batch is still pending after "
            "--batch-max-wait are picked up again in next run: the command then "
            f"exits with code {EXIT_CODE_BATCH_PENDING} (1 if batch annotation "
            "failed for a model)."
        ),
    )
    parser.add_argument(
        "--router-store",
        type=str,
        default=None,
        help=(
            "Send all generation and annotation calls through the model-call "
            "router, which reuses stored answers, orders calls so that the "
            "provider's prompt cache is hit, and uses batches if "
            "--router-deadline leaves time: directory of its call store. Takes "
            "the place of --batch-max-wait and --batch-annotation."
        ),
    )
    parser.add_argument(
        "--router-deadline",
        type=float,
        default=None,
        help=(
            "Minutes the router may take for each of generation and annotation "
            "(default: results are needed now, no batches)."
        ),
    )
    parser.add_argument(
        "--annotator-model",
        type=str,
        default=DEFAULT_ANNOTATOR_MODEL,
        help=f"Model used to annotate the comparisons (default: {DEFAULT_ANNOTATOR_MODEL})",
    )
    parser.add_argument(
        "--position-debias",
        action="store_true",
        help="Annotate each comparison in both response orders and only keep "
        "votes that agree (~2x annotation cost). See ff-annotate --help.",
    )

    args = parser.parse_args()

    # Parse prompts
    if args.prompts:
        prompts = args.prompts
    else:
        prompts_file = pathlib.Path(args.prompts_file)
        if not prompts_file.exists():
            logger.error(f"Prompts file not found: {prompts_file}")
            return 1

        try:
            with open(prompts_file) as f:
                prompts = json.load(f)
            if not isinstance(prompts, list):
                logger.error("JSON file must contain an array of strings")
                return 1
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in prompts file: {e}")
            return 1

    if not prompts:
        logger.error("No prompts provided")
        return 1

    try:
        not_annotated = compare_models(
            prompts=prompts,
            model_names=args.models,
            reference_models=args.reference_models,
            output_path=args.output_path,
            batch_max_wait=args.batch_max_wait,
            annotator_model=args.annotator_model,
            position_debias=args.position_debias,
            batch_annotation=args.batch_annotation,
            router_store=args.router_store,
            router_deadline=args.router_deadline,
        )
    except (
        AnnotationSettingsError,
        AnnotationFailedError,
        BatchSubmissionError,
        modelgen.OpenRouterError,
        modelgen.LiveGenerationAccountError,
    ) as e:
        # Messages state the problem (and fix, if known): shown without traceback
        logger.error(str(e))
        return 1
    if not_annotated["failed"]:
        logger.error(
            f"Batch annotation failed for {not_annotated['failed']} (see above)."
        )
        return 1
    if not_annotated["pending"]:
        logger.warning(
            f"Annotation batches still pending for {not_annotated['pending']}. "
            "Run this command again later to complete the comparison."
        )
        return EXIT_CODE_BATCH_PENDING
    logger.success(
        f"Model personality comparison data generated successfully! To see results, run\n   feedback-forensics -d {args.output_path}/annotations/combined_ap.json"
    )
    return 0


if __name__ == "__main__":
    exit(run())
