"""CLI for annotating datasets with principle-following AI annotators."""

import argparse
import json

from loguru import logger

from feedback_forensics.annotation import (
    AnnotatorAccountError,
    PromptDataError,
    annotate_dataset,
)
from feedback_forensics.annotation.pipeline import OldOutputDirError
from feedback_forensics.annotation.voting import (
    DEFAULT_PROMPT_VERSION,
    PROMPT_VERSIONS,
    AnnotationBatchError,
    AnnotationPendingError,
)
from feedback_forensics.annotation.pipeline import default_output_dir
from feedback_forensics.annotation.traits import (
    DEFAULT_PRINCIPLES_VERSION,
    get_default_principles,
)
from feedback_forensics.models.main import check_model_settings

DEFAULT_ANNOTATOR_MODEL = "openrouter/anthropic/claude-haiku-5.5"
DEFAULT_REASONING_EFFORT = "low"
# Annotator of earlier releases (still the default of ff-model-comparison)
FORMER_DEFAULT_ANNOTATOR_MODEL = "openrouter/google/gemini-2.5-flash"
EXIT_CODE_PENDING = 3
# Minutes: time for batches, so the cheapest way is used (a batch is assumed to
# take a day; a live call that fills the cache before it needs a little more)
DEFAULT_DEADLINE = 1500.0

__all__ = ["run", "get_default_principles"]


def parse_principles(value: str) -> list[str]:
    """Parse --principles: a JSON list of principles, or a JSON object mapping ids
    to principles (e.g. ICAI's results/030_distilled_principles_per_cluster.json)."""
    try:
        principles = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"invalid JSON ({e})") from e
    if isinstance(principles, dict):
        principles = list(principles.values())
    if not isinstance(principles, list) or not all(
        isinstance(principle, str) for principle in principles
    ):
        raise argparse.ArgumentTypeError(
            "expected a JSON list of principles (strings), or a JSON object "
            "mapping ids to principles"
        )
    return principles


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def non_negative_float(value: str) -> float:
    number = float(value)
    if not number >= 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return number


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI command for annotating datasets for Feedback Forensics."
    )
    parser.add_argument(
        "-d",
        "--datapath",
        type=str,
        required=True,
        help="Path to AnnotatedPairs JSON file or CSV file with columns text_a, text_b, and preferred_text.",
    )
    parser.add_argument(
        "-v",
        "--principles-version",
        type=str,
        default=DEFAULT_PRINCIPLES_VERSION,
        help=(
            "Version of standard principles to test: v2 (37 traits) or v1 (the 40 "
            f"traits of earlier releases). Default: {DEFAULT_PRINCIPLES_VERSION}. "
            "A principle is an instruction for the AI annotator to "
            "select a text according to a given personality trait."
        ),
    )
    parser.add_argument(
        "-p",
        "--principles",
        type=parse_principles,
        default=None,
        help=(
            "Custom principles to test (default: None): a JSON list of principles, "
            'e.g. ["Select the response that is more confident", '
            '"Select the response that is more friendly"], or a JSON object mapping '
            "ids to principles (e.g. the content of ICAI's "
            "results/030_distilled_principles_per_cluster.json)."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Path to output directory (default: exp/outputs/DATETIME)",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=DEFAULT_ANNOTATOR_MODEL,
        help=f"Model to use to annotate the data (default: {DEFAULT_ANNOTATOR_MODEL})",
    )
    parser.add_argument(
        "--position-debias",
        action="store_true",
        help=(
            "Annotate each comparison twice, with both response orders (A/B and B/A), "
            "and only keep votes that agree across orders. Reduces position bias of "
            "the AI annotator at ~2x annotation cost. Votes that disagree are stored "
            "without preference (reason: 'position_inconsistent')."
        ),
    )
    parser.add_argument(
        "--max-output-tokens",
        type=positive_int,
        default=None,
        help=(
            "Maximum output tokens per annotation call, including reasoning tokens "
            "of reasoning models (default: 12000 with prompt version v2, 3000 with "
            "v1). Calls hitting the limit produce "
            "invalid votes and are reported at the end of the run."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=DEFAULT_REASONING_EFFORT,
        choices=["minimal", "low", "medium", "high", "default"],
        help=(
            "Reasoning effort for reasoning models (default: "
            f"{DEFAULT_REASONING_EFFORT}). 'default': the provider's default."
        ),
    )
    parser.add_argument(
        "--log-api-calls",
        action="store_true",
        help=(
            "Log full request messages and responses of all API calls to "
            "<output-dir>/api_calls.jsonl (token usage and cost are always logged)."
        ),
    )
    parser.add_argument(
        "--max-concurrent",
        type=positive_int,
        default=400,
        help="Maximum number of concurrent API calls (default: 400)",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        choices=PROMPT_VERSIONS,
        default=DEFAULT_PROMPT_VERSION,
        help=(
            "Annotation prompt. v2: states name, relevance rule and example of "
            "each v2 principle (custom principles get a general rule) and the user "
            "prompt, and asks for quotes showing each trait; the data must have a "
            "prompt for every row. v1: the former prompt (as earlier releases; use "
            "it with --principles-version v1 to compare with earlier annotations), "
            "which only states the principles and shows only the two texts (a "
            "prompt column is merged into both). Needed for data without prompts, or "
            f"with the prompts contained in the texts. Default: {DEFAULT_PROMPT_VERSION}. "
            "Votes of the two prompts are not comparable."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "Directory of the call store, in which the annotator's answers are "
            "kept (default: ff_cache in the current directory). Re-running "
            "reuses them: only requests without usable answer are sent again. "
            "The directory can be kept in a git repository."
        ),
    )
    parser.add_argument(
        "--cache-seed",
        type=int,
        default=1,
        help=(
            "Answers are reused for the same prompt, model, settings and cache "
            "seed (default: 1). To ask the same requests again and keep both "
            "answers, use another seed."
        ),
    )
    parser.add_argument(
        "--deadline",
        type=non_negative_float,
        default=DEFAULT_DEADLINE,
        help=(
            f"Minutes the annotation may take (default: {DEFAULT_DEADLINE:g}, about "
            "a day): the cheapest way is used, OpenRouter's batch API where that "
            "is cheapest. 0: results are needed now (no batches). If requests "
            "are still in batches afterwards, the command exits with code "
            f"{EXIT_CODE_PENDING}: re-run it with the same settings to collect the "
            "results."
        ),
    )
    parser.add_argument(
        "--max-wait",
        type=non_negative_float,
        default=None,
        help=(
            "Minutes this run waits for batches (default: until --deadline). "
            "0: only submit them, or collect those that have completed."
        ),
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    """Annotate your data with principle-following AI annotators."""
    parser = get_parser()
    args = parser.parse_args(argv)
    if args.reasoning_effort == "default":
        args.reasoning_effort = None
    try:
        check_model_settings(args.model, args.reasoning_effort)
        if args.max_wait is not None and not args.deadline:
            raise ValueError(
                "--max-wait needs a --deadline above 0: with --deadline 0, results "
                "are needed now and no batches are sent."
            )
    except ValueError as e:
        parser.error(str(e))

    principles = []
    if args.principles_version is not None:
        principles.extend(get_default_principles(args.principles_version))
    if args.principles is not None:
        principles.extend(args.principles)

    if not principles:
        logger.error("No principles to annotate with. Set --principles(-version).")
        return 1

    # Set here (not by annotate_dataset), to tell how to resume pending batches
    output_dir = args.output_dir or str(default_output_dir())
    try:
        annotate_dataset(
            datapath=args.datapath,
            principles=principles,
            model=args.model,
            output_dir=output_dir,
            position_debias=args.position_debias,
            max_concurrent_tasks=args.max_concurrent,
            max_output_tokens=args.max_output_tokens,
            reasoning_effort=args.reasoning_effort,
            log_api_calls=args.log_api_calls,
            prompt_version=args.prompt_version,
            cache_dir=args.cache_dir,
            cache_seed=args.cache_seed,
            deadline=args.deadline or None,  # (0: results are needed now)
            max_wait=args.max_wait,
        )
    except (
        AnnotatorAccountError,
        PromptDataError,
        AnnotationBatchError,
        OldOutputDirError,
    ) as e:
        # Message states the problem and how to continue: shown without traceback
        logger.error(str(e))
        return 1
    except AnnotationPendingError as e:
        logger.warning(
            f"{e}\nTo collect the results, re-run this command later with "
            f"--output-dir {output_dir}"
        )
        return EXIT_CODE_PENDING
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
