"""Tools to compare models' personalities.

Uses generations created by ff_modelgen."""

import pathlib
import pandas as pd
import shutil
import feedback_forensics.tools.ff_modelgen as modelgen
from loguru import logger
import argparse
import json
from feedback_forensics.data.ap_format import (
    get_annotation_settings as get_recorded_annotation_settings,
    set_annotation_config,
)
from feedback_forensics.data.operations import load_ap, save_ap, merge_ap, csv_to_ap
from feedback_forensics.annotation import (
    AnnotatorAccountError,
    annotate_dataset,
    get_default_principles,
)
from feedback_forensics.annotation.pipeline import (
    USAGE_SUMMARY_FILENAME,
    queue_annotation,
)
from feedback_forensics.annotation.router_voting import router_policy
from feedback_forensics.annotation.voting import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    PROMPT_VERSIONS,
    AnnotationBatchError,
    AnnotationPendingError,
)
from feedback_forensics.models.openrouter import OpenRouterError
from feedback_forensics.router import AccountError, Router
from feedback_forensics.tools.ff_annotate import (
    FORMER_DEFAULT_ANNOTATOR_MODEL as DEFAULT_ANNOTATOR_MODEL,
    EXIT_CODE_PENDING,
    non_negative_float,
)

CACHE_DIRNAME = "ff_cache"  # call store, in the output path
COMBINED_AP_FILENAME = "combined_ap.json"
# Minutes: time for batches, so the cheapest way is used (a batch is assumed to
# take a day; a live call that fills the cache before it needs a little more)
DEFAULT_DEADLINE = 1500.0


class GenerationMissingError(RuntimeError):
    """A reference model has no generations."""


class AnnotationFailedError(RuntimeError):
    """Annotations of at least one pairwise dataset are incomplete (API calls
    failed, or annotation was stopped by an API key or account error): they were
    not saved, as later runs would reuse them."""


def _send_annotation_calls(
    csv_files: list, annotation_settings: dict, cache_dir: str, deadline, max_wait
) -> AccountError | None:
    """Send the annotation requests of all given pairwise datasets through the
    model-call router, in one run: it then sees what they share (e.g. the same
    prompt, answered by each model). Problems (pending batches, failed calls)
    are not raised here: they show when each dataset is annotated from the call
    store afterwards. Returns the error if the API key or account was rejected
    (the calls were then stopped)."""
    if not csv_files:
        return None
    model = annotation_settings["annotator_model"]
    router = Router.for_models(cache_dir, [model])
    requests_by_key = {}
    for csv_file in csv_files:
        config, requests = queue_annotation(
            router,
            csv_file,
            get_default_principles(_prompt_version(annotation_settings)),
            model=model,
            position_debias=annotation_settings["position_debias"],
            max_output_tokens=annotation_settings["max_output_tokens"],
            reasoning_effort=annotation_settings["reasoning_effort"],
            prompt_version=_prompt_version(annotation_settings),
        )
        for key, key_requests in requests.items():
            requests_by_key.setdefault(key, []).extend(key_requests)
    config.deadline, config.max_wait = deadline, max_wait
    try:
        report = router.run(router_policy(config, requests_by_key))
    except AccountError as e:
        logger.error(
            f"Annotation calls stopped, the API rejected the API key or account: {e}"
        )
        return e
    logger.info(f"Annotation calls of {len(csv_files)} datasets: {report}")
    return None


def get_annotation_settings(
    annotator_model: str,
    position_debias: bool,
    prompt_version: str = "v1",
    reasoning_effort: str | None = None,
) -> dict:
    """Annotation settings of compare_models (as in `metadata.annotation` of ff-annotate
    output). They are fixed per output path (e.g. version of a dataset), to keep
    annotations of models added over time comparable.

    The prompt version also sets the principles (those of the same version) and
    the maximum output tokens (the default of the prompt). As in ff-annotate
    output, it is only recorded if it is not the former one ("v1").
    """
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(
            f"Unknown prompt version: {prompt_version!r} (one of {PROMPT_VERSIONS})."
        )
    settings = {
        "annotator_model": annotator_model,
        "position_debias": position_debias,
        "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS[prompt_version],
        "reasoning_effort": reasoning_effort,
    }
    if prompt_version != "v1":
        settings["prompt_version"] = prompt_version
    return settings


def _prompt_version(settings: dict) -> str:
    return settings.get("prompt_version", "v1")


# Settings of annotation files without `metadata.annotation` (or null): created by
# the former ICAI-based ff-annotate, which always used these settings.
LEGACY_ANNOTATION_SETTINGS = get_annotation_settings(
    annotator_model="openrouter/google/gemini-2.5-flash", position_debias=False
)


class AnnotationSettingsError(ValueError):
    """Existing annotations were created with other settings than requested."""


def check_annotation_settings(annotations_dir: pathlib.Path, settings: dict) -> None:
    """Check that all annotation files in a directory were created with `settings`.

    Existing annotation files are reused (not annotated again) and, with
    `combine`, merged into the combined dataset, so files annotated with other
    settings would be mixed in. The combined file of an earlier run is skipped
    (never loaded: it can be very large).

    Raises:
        AnnotationSettingsError: if any file was created with other settings.
    """
    mismatches = []
    for path in sorted(annotations_dir.glob("*.json")):
        if path.name == COMBINED_AP_FILENAME:
            continue
        try:
            recorded = get_recorded_annotation_settings(load_ap(path))
        except ValueError as e:
            mismatches.append(f"  - {path}: {e}")
            continue
        if recorded is None:
            recorded = LEGACY_ANNOTATION_SETTINGS
        # (files without prompt version were annotated with the former prompt)
        recorded = {"prompt_version": "v1", **recorded}
        differences = [
            f"{key}={recorded.get(key)!r} (requested: {value!r})"
            for key, value in {"prompt_version": "v1", **settings}.items()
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
    keep: set[str] | None = None,
):
    """Create pairwise dataset for each model against the reference models.

    Args:
        model_names (list[str]): List of model names to compare.
        reference_models (list[str]): List of reference model names to compare against.
        generations (dict[str, pd.DataFrame]): Dictionary of generations for each model.
        output_path (str): Path to save the pairwise datasets.
        keep: File names of existing datasets to keep as they are (default:
            all). Others are created again, from the generations there are now
            (e.g. after generations that failed before were completed).
    """
    save_path = pathlib.Path(output_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # Create pairwise dataset for each model against the reference models
    for model_name in model_names:
        if model_name in reference_models:
            continue  # Skip self-comparison

        filename = f"{model_name.replace('/', '_')}.csv"
        if (save_path / filename).exists() and (keep is None or filename in keep):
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
    annotator_model: str = DEFAULT_ANNOTATOR_MODEL,
    position_debias: bool = False,
    cache_dir: str | None = None,
    deadline: float | None = None,
    max_wait: float | None = None,
    prompt_version: str = "v1",
    reasoning_effort: str | None = None,
    combine: bool = False,
):
    """Compare models' personalities.

    First creates generations for the given set of prompts.
    Then creates pairwise dataset for each model against the reference models.
    Then annotates the pairwise datasets with principle-following AI annotators.

    All API calls are sent by the model-call router (`feedback_forensics.router`):
    the generation calls of all models are queued and run at once, then the
    annotation calls of all pairwise datasets. It reuses the answers in its
    call store, so re-running only sends what is missing.

    Args:
        prompts: List of prompts to compare.
        model_names: List of model names to compare ('openrouter/provider/model').
        reference_models: List of reference model names to compare against.
        output_path: Path to save the results.
        annotator_model: Model used to annotate the pairwise datasets.
        position_debias: Annotate in both response orders, only keep agreeing votes.
        cache_dir: Directory of the call store (default: `ff_cache` in the
            output path, so that it is kept with the data, e.g. in the
            repository of a Hugging Face dataset).
        deadline: Minutes each of generation and annotation may take. None:
            results are needed now. With time (about a day), OpenRouter's batch
            API is used, at reduced price, where that is cheapest. Models with
            calls still in batches afterwards are skipped, and picked up again
            in the next run.
        max_wait: Minutes each of generation and annotation waits for its
            batches in this run (default: until the deadline).
        prompt_version: Annotation prompt and principles (see `annotate_dataset`
            and `get_default_principles`): "v1" (the former ones) or "v2".
        reasoning_effort: Reasoning effort of the annotator (None: provider
            default).
        combine: Also merge all annotation files in `annotations/` into
            `annotations/combined_ap.json` (off by default: with many models the
            file gets very large).

    Returns:
        What is not done yet: {"pending": [...], "failed": [...],
        "pending_models": [...]}. 'pending': pairwise datasets (file names)
        whose annotation calls are in batches still pending. 'failed': those
        whose annotation batch did not complete or could not be submitted (see
        log). 'pending_models': models whose generations are still under way
        (in batches), which were skipped; if a reference model is among them,
        nothing is compared yet. All of these are missing in `annotations/`
        (and in the combined dataset) until a later run completes them.

    Raises:
        AnnotationSettingsError: if existing annotations in the output path were
            created with other annotation settings (checked before any API calls).
        modelgen.GenerationAccountError: if generation was rejected due to the
            API key or account (e.g. out of credits). Generations are kept and
            nothing is annotated.
        AnnotationFailedError: if annotation API calls failed for at least one
            pairwise dataset. Its annotations are not saved to `annotations/`
            (where later runs would reuse them), those of other datasets are.
    """
    if cache_dir is None:
        cache_dir = str(pathlib.Path(output_path) / CACHE_DIRNAME)

    # Existing annotations are reused: check their settings before any API calls
    annotation_settings = get_annotation_settings(
        annotator_model, position_debias, prompt_version, reasoning_effort
    )
    final_annotations_dir = pathlib.Path(output_path) / "annotations"
    check_annotation_settings(final_annotations_dir, annotation_settings)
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

    pending_models = modelgen.generate(
        prompts,
        model_names,
        output_path,
        cache_dir=cache_dir,
        deadline=deadline,
        max_wait=max_wait,
    )

    not_annotated = {"pending": [], "failed": [], "pending_models": pending_models}
    if pending_models:
        logger.warning(
            f"Generations still under way (in batches) for {pending_models}. "
            "Skipping these models until next run."
        )
        if set(pending_models) & set(reference_models):
            logger.warning(
                "A reference model is among them: nothing can be compared yet, "
                "run again later."
            )
            return not_annotated
        model_names = [m for m in model_names if m not in pending_models]

    # Load generations for each model
    generations = {}
    for model_name in list(model_names):
        try:
            generations[model_name] = modelgen.load_generations(output_path, model_name)
        except FileNotFoundError:
            # (e.g. all its calls failed, or OpenRouter no longer lists it)
            if model_name in reference_models:
                raise GenerationMissingError(
                    f"There are no generations of reference model {model_name} "
                    "(see the errors above): nothing can be compared."
                ) from None
            logger.error(f"No generations of {model_name}: skipping this model.")
            model_names.remove(model_name)

    ### STAGE 2: pairwise dataset creation ###
    logger.info("Stage 2: Creating pairwise datasets")
    pairwise_path = pathlib.Path(output_path) / "tmp" / "pairwise_datasets"
    # Datasets that are already annotated are kept. The others are created
    # again: generations that were missing in an earlier run may be there now.
    annotated = {
        path.name.removesuffix("_ap.json") + ".csv"
        for path in final_annotations_dir.glob("*_ap.json")
    }
    create_pairwise_datasets(
        model_names, reference_models, generations, pairwise_path, keep=annotated
    )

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

    def annotate(csv_file: pathlib.Path) -> str | None:
        """Annotate dataset and save the annotation to the final output path.

        Returns:
            None, or the reason why the annotation was not saved.
        """
        tmp_output_dir = annotation_tmp_dir / csv_file.stem
        final_annotation_path = get_final_annotation_path(csv_file)
        ap_path = annotate_dataset(
            datapath=csv_file,
            principles=get_default_principles(_prompt_version(annotation_settings)),
            model=annotation_settings["annotator_model"],
            output_dir=tmp_output_dir,
            position_debias=annotation_settings["position_debias"],
            max_output_tokens=annotation_settings["max_output_tokens"],
            reasoning_effort=annotation_settings["reasoning_effort"],
            prompt_version=_prompt_version(annotation_settings),
            cache_dir=cache_dir,
            # Its requests were sent before, with those of the other datasets:
            # only the answers in the call store are used
            send=False,
            deadline=deadline,
        )

        with open(ap_path.parent / USAGE_SUMMARY_FILENAME) as f:
            this_run = json.load(f)["this_run"]
        # Requests without any answer after all retries (not those whose
        # answers have no valid vote)
        failed = this_run["num_requests_without_answer"]
        truncated = this_run["num_truncated_calls"]
        unparsable = this_run["num_unparsable_responses"]
        if failed and stopped is not None:
            return f"stopped by API key or account error (HTTP {stopped.status_code})"
        if failed:
            # Failed calls (no response after retries, e.g. provider errors) are
            # not the annotator's behaviour: repeated by the next run
            logger.error(
                f"While annotating {csv_file}, {failed} requests got no answer "
                f"(after retries, votes invalid). Not saving its annotations to "
                f"{final_annotation_path}."
            )
            return f"{failed} requests got no answer"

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
                f"are not repeated: their answers are in the call store)."
            )
        return None

    def try_annotate(csv_file: pathlib.Path) -> str | None:
        """Annotate dataset, returns reason if not annotated: "pending" or
        "failed" (see not_annotated), or "unsaved" (see unsaved).

        Pending batches of one dataset must not stop the annotation of the others.
        """
        nonlocal account_error
        final_annotation_path = get_final_annotation_path(csv_file)
        if account_error is not None:
            # Would be rejected like the calls before
            unsaved[final_annotation_path] = "not annotated (stopped before)"
            return "unsaved"
        try:
            reason = annotate(csv_file)
        except AnnotationPendingError as e:
            logger.warning(f"{e} Skipping {csv_file} until next run.")
            return "pending"
        except AnnotationBatchError as e:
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

    # Queue the requests of all datasets and run the router once. Annotating
    # each dataset below finds its answers in the call store.
    stopped = _send_annotation_calls(
        [f for f in csv_files if not get_final_annotation_path(f).exists()],
        annotation_settings,
        cache_dir,
        deadline,
        max_wait,
    )

    for csv_file in csv_files:
        logger.info(f"Annotating {csv_file}")
        if get_final_annotation_path(csv_file).exists():
            logger.info(f"Annotation already exists for {csv_file}. Skipping...")
            continue
        reason = try_annotate(csv_file)
        if reason in not_annotated:
            not_annotated[reason].append(csv_file.name)

    if unsaved:
        # Before merging (if combining): results would lack these models
        raise AnnotationFailedError(
            f"Annotations of {len(unsaved)} pairwise dataset(s) are incomplete and "
            "were not saved:\n"
            + "\n".join(f"  - {path}: {reason}" for path, reason in unsaved.items())
            + "\nComplete annotations and all generations were saved. Run again "
            "once the cause is fixed (e.g. credits added): only these are "
            f"annotated then (calls that succeeded are not repeated: their "
            f"answers are in the call store, {cache_dir})."
        )

    if not combine:
        if any(not_annotated.values()):
            logger.warning(
                f"Comparison incomplete: datasets not annotated yet ({not_annotated}) "
                f"are missing in {final_annotations_dir}. Run again to annotate them."
            )
        else:
            logger.info(
                f"Comparison complete. Per-model annotation files in "
                f"{final_annotations_dir}"
            )
        return not_annotated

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
    for ap in ap_files:
        # All files were created with these settings (checked above), also those
        # without recorded settings (ICAI-era)
        set_annotation_config(ap, annotation_settings)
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
        "--cache-dir",
        type=str,
        default=None,
        help=(
            "Directory of the call store, in which all answers of the models are "
            f"kept (default: {CACHE_DIRNAME} in the output path). Re-running "
            "reuses them: only missing calls are sent. It can be kept in a git "
            "repository, e.g. that of the dataset."
        ),
    )
    parser.add_argument(
        "--deadline",
        type=non_negative_float,
        default=DEFAULT_DEADLINE,
        help=(
            "Minutes each of generation and annotation may take (default: "
            f"{DEFAULT_DEADLINE:g}, about a day): the cheapest way is used, "
            "OpenRouter's batch API at reduced price where that is cheapest. "
            "0: results are needed now (no batches). Models with calls still in "
            "batches afterwards (generation or annotation) are picked up again "
            f"in the next run: the command then exits with code {EXIT_CODE_PENDING}."
        ),
    )
    parser.add_argument(
        "--max-wait",
        type=non_negative_float,
        default=None,
        help=(
            "Minutes each of generation and annotation waits for its batches in "
            "this run (default: until --deadline)."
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

    parser.add_argument(
        "--prompt-version",
        type=str,
        choices=PROMPT_VERSIONS,
        default="v1",
        help=(
            "Annotation prompt and principles: v1 (the former ones, default) or v2 "
            "(see ff-annotate --help). Fixed per output path: existing annotations "
            "made with the other version are not reused (the command fails)."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["minimal", "low", "medium", "high"],
        help="Reasoning effort of the annotator (default: provider default).",
    )
    parser.add_argument(
        "--combine",
        action="store_true",
        help=(
            f"Build the combined dataset annotations/{COMBINED_AP_FILENAME} from all "
            "annotation files. Off by default: the file gets very large with many "
            "models."
        ),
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

    if args.max_wait is not None and not args.deadline:
        parser.error(
            "--max-wait needs a --deadline above 0: with --deadline 0, results are "
            "needed now and no batches are sent."
        )

    try:
        not_annotated = compare_models(
            prompts=prompts,
            model_names=args.models,
            reference_models=args.reference_models,
            output_path=args.output_path,
            annotator_model=args.annotator_model,
            position_debias=args.position_debias,
            cache_dir=args.cache_dir,
            deadline=args.deadline or None,  # (0: results are needed now)
            max_wait=args.max_wait,
            prompt_version=args.prompt_version,
            reasoning_effort=args.reasoning_effort,
            combine=args.combine,
        )
    except (
        AnnotationSettingsError,
        AnnotationFailedError,
        OpenRouterError,
        modelgen.GenerationAccountError,
        GenerationMissingError,
    ) as e:
        # Messages state the problem (and fix, if known): shown without traceback
        logger.error(str(e))
        return 1
    if not_annotated["failed"]:
        logger.error(
            f"Annotation batches did not complete for {not_annotated['failed']} "
            "(see above). Run this command again to send the remaining calls."
        )
        return 1
    if not_annotated["pending"] or not_annotated["pending_models"]:
        logger.warning(
            f"Still in batches: annotation calls for {not_annotated['pending']}, "
            f"generations of {not_annotated['pending_models']}. Run this command "
            "again later to complete the comparison."
        )
        return EXIT_CODE_PENDING
    annotations_dir = pathlib.Path(args.output_path) / "annotations"
    if args.combine:
        logger.success(
            "Model personality comparison data generated successfully! To see "
            f"results, run\n   feedback-forensics -d {annotations_dir / COMBINED_AP_FILENAME}"
        )
    else:
        logger.success(
            "Model personality comparison data generated successfully! Per-model "
            f"annotation files are in {annotations_dir}/"
        )
    return 0


if __name__ == "__main__":
    exit(run())
