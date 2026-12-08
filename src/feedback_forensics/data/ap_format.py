"""AnnotatedPairs (AP) format: creation, hashing, loading, saving and merging.

Ported from `inverse_cai.data.annotated_pairs_format` (inverse-cai v0.4.8) so that
standard annotation does not depend on the ICAI package. Hashing functions MUST stay
byte-for-byte identical to the ICAI implementation: comparison ids and annotator ids
of existing published datasets depend on them (pinned by golden values in
`ap_format_test.py`).

Format 2.1 (written here; `annotated_pairs_example_v2_1.jsonc` is a commented
example) adds to 2.0, which can still be read:

- readable annotator ids, which are only unique within a file (2.0: hashes of the
  annotator's description);
- the id of a comparison is the hash of its prompt and responses (2.0: of its
  responses, and of the prompt only if it was in the `input` column);
- `metadata.annotation_configs` (name -> settings of an AI annotation), named by
  the `config` of principle annotators (2.0: one `metadata.annotation`);
- per annotation of a principle annotator: `confidence`, `marks` (what shows the
  trait in each response, for votes for a response), `reason` (one sentence on
  what decided the vote; for "not applicable" only when the annotator was
  unsure), `order` (the response shown first, "a_first" or "b_first": the "A"
  of a reason is that response), and `per_order` (the annotation for each order
  the responses were shown in, with position debiasing);
- per comparison: `metadata.annotation.usage` (tokens and cost of its annotation
  calls, per config; see `ANNOTATION_METADATA_KEY`);
- `metadata.annotation_usage` (API usage summary of the annotation runs, per
  config).
"""

import datetime
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import pandas as pd
from loguru import logger

# Constants
DEFAULT_ANNOTATOR_DESCRIPTION = (
    "Default annotator from original dataset (from column `preferred_text`)"
)
FORMAT_VERSION = "2.1"
DEFAULT_ANNOTATOR_TYPE = "unknown"
DEFAULT_PREFERENCE_KEY = "pref"
DEFAULT_PREFERENCE_COLUMN = "preferred_text"
PRINCIPLE_ANNOTATOR_TYPE = "principle"
PRINCIPLE_PREFIX = "Select the response that "
MAX_ID_CHARS_FROM_PRINCIPLE = 60
CONFIDENCE_LEVELS = ("low", "medium", "high")  # ascending
# `config` of annotators that are not the result of a known AI annotation
UNKNOWN_CONFIG = "unknown"
DEFAULT_DATASET_DESCRIPTION = (
    "Annotated pairs dataset with annotations from Feedback Forensics"
)

PREFERENCE_ALIAS_MAPPING = {
    "a": "a",
    "b": "b",
    "text_a": "a",
    "text_b": "b",
}

# Special (non-a/b) vote values and the `no_pref_reason` they map to.
# "position_inconsistent" is only produced by position-debiased annotation
# (vote differs depending on which response is shown first).
SPECIAL_VOTE_REASONS = ("invalid", "both", "neither", "position_inconsistent")


def slugify(name: str) -> str:
    """A name as part of a readable id: lower case, "-" for spaces, and only
    letters, digits, "-", "_" and "."."""
    slug = re.sub(r"\s+", "-", str(name).strip().lower())
    slug = re.sub(r"[^a-z0-9._-]", "", slug)
    return re.sub(r"-{2,}", "-", slug).strip("-") or "annotator"


def unused_name(name: str, taken) -> str:
    """The name, or (if it is taken) the name with "-v2", "-v3", ... added: the
    first that is not taken. The "v" keeps the number apart from one that is
    part of the name (e.g. the version of a model: "gpt-4-v2")."""
    if name not in taken:
        return name
    number = 2
    while f"{name}-v{number}" in taken:
        number += 1
    return f"{name}-v{number}"


def get_config_name(settings: Mapping, taken=()) -> str:
    """Name of an annotation config (see `metadata.annotation_configs`): the
    name of its annotator model, with a number if that is taken."""
    model = str(settings.get("annotator_model") or "config")
    return unused_name(slugify(model.split("/")[-1]), taken)


def get_principle_annotator_id(
    principle: str, name: str | None, config_name: str | None, taken=()
) -> str:
    """Readable id of a principle annotator: its name (without one, the start of
    its instruction) and the name of its annotation config ("name-config"),
    with a number if that is taken. Ids are only unique within a file."""
    if name is None:
        name = principle.removeprefix(PRINCIPLE_PREFIX)[:MAX_ID_CHARS_FROM_PRINCIPLE]
    slug = slugify(name)
    if config_name is not None:
        slug = f"{slug}-{config_name}"
    return unused_name(slug, taken)


def get_annotation_settings(annotated_pairs: Mapping) -> Dict | None:
    """The settings of the AI annotation of a dataset: its annotation config
    (format 2.1), or `metadata.annotation` (format 2.0). None if it has none.

    Raises:
        ValueError: The dataset has several annotation configs.
    """
    metadata = annotated_pairs["metadata"]
    configs = metadata.get("annotation_configs")
    if configs is None:
        return metadata.get("annotation")
    if len(configs) != 1:
        raise ValueError(
            f"Expected one annotation config, the dataset has {len(configs)}: "
            f"{list(configs)}"
        )
    return dict(next(iter(configs.values())))


def set_annotation_config(annotated_pairs: Dict, settings: Mapping) -> None:
    """Give a dataset without annotation configs (format 2.0) the config of its
    AI annotation (in place): the settings become its annotation config, which
    its principle annotators then refer to. Ids are not changed. Datasets
    with annotation configs are left as they are."""
    metadata = annotated_pairs["metadata"]
    if "annotation_configs" not in metadata:
        name = get_config_name(settings)
        metadata["annotation_configs"] = {name: dict(settings)}
        for annotator in annotated_pairs["annotators"].values():
            is_principle = annotator.get("type") == PRINCIPLE_ANNOTATOR_TYPE
            if is_principle and annotator.get("config") in (None, UNKNOWN_CONFIG):
                annotator["config"] = name
        metadata["version"] = FORMAT_VERSION
    metadata.pop("annotation", None)


MARK_STATUSES = ("exact", "normalised", "edge", "other_response", "not_found")
NO_PREF_REASONS = ("not_applicable", *SPECIAL_VOTE_REASONS)
# Key in the metadata of a comparison with information on its AI annotation:
# {"usage": {config name: tokens and cost of the calls}}. Not a metadata column
# (not in `available_metadata_keys_per_comparison`, nor in the app's data).
# Only a dictionary under this key is such information: another value is a
# metadata column of that name (possible in files created before the key was
# reserved).
ANNOTATION_METADATA_KEY = "annotation"
USAGE_KEYS = (
    "calls",
    "input_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
)


def _check_marks(marks, texts: Mapping[str, str], where: str) -> List[str]:
    if not isinstance(marks, dict) or set(marks) != {"a", "b"}:
        return [f'{where}: marks must have the keys "a" and "b"']
    problems = []
    for side, side_marks in marks.items():
        if side_marks == "*":
            continue
        if not isinstance(side_marks, list):
            problems.append(f'{where}: marks of {side} must be "*" or a list')
            continue
        for mark in side_marks:
            if not isinstance(mark, dict) or set(mark) != {
                "quote",
                "status",
                "start",
                "end",
            }:
                problems.append(f"{where}: a mark needs quote, status, start, end")
            elif mark["status"] not in MARK_STATUSES:
                problems.append(f"{where}: unknown mark status {mark['status']!r}")
            elif mark["status"] in ("other_response", "not_found"):
                if mark["start"] is not None or mark["end"] is not None:
                    problems.append(
                        f"{where}: a mark that was not found has a position"
                    )
            elif not (
                isinstance(mark["start"], int)
                and isinstance(mark["end"], int)
                and 0 <= mark["start"] < mark["end"] <= len(texts[side])
            ):
                problems.append(f"{where}: position of a mark outside response {side}")
    return problems


def _check_principle_annotation(
    annotation, texts: Mapping[str, str], where: str, in_order: bool = False
) -> List[str]:
    allowed = {
        DEFAULT_PREFERENCE_KEY,
        "no_pref_reason",
        "confidence",
        "marks",
        "reason",
    }
    if not in_order:
        allowed |= {"per_order", "order"}
    if not isinstance(annotation, dict) or DEFAULT_PREFERENCE_KEY not in annotation:
        return [f'{where}: an annotation needs "pref"']
    problems = []
    if set(annotation) - allowed:
        problems.append(f"{where}: unknown keys {sorted(set(annotation) - allowed)}")
    pref = annotation[DEFAULT_PREFERENCE_KEY]
    if pref not in ("a", "b", None):
        problems.append(f'{where}: pref must be "a", "b" or null')
    if (pref is None) != ("no_pref_reason" in annotation):
        problems.append(
            f"{where}: no_pref_reason is given if (and only if) pref is null"
        )
    elif pref is None and annotation["no_pref_reason"] not in NO_PREF_REASONS:
        problems.append(
            f"{where}: unknown no_pref_reason {annotation['no_pref_reason']!r}"
        )
    reason = annotation.get("no_pref_reason")
    if reason in ("not_applicable", "invalid") and "marks" in annotation:
        problems.append(f"{where}: marks without a vote for a response")
    if reason == "invalid" and "reason" in annotation:
        problems.append(f"{where}: reason for an invalid vote")
    if "reason" in annotation and not isinstance(annotation["reason"], str):
        problems.append(f"{where}: reason must be a string")
    if "reason" in annotation and "per_order" in annotation:
        problems.append(f"{where}: with per_order, reasons are given per order")
    if reason == "invalid" and "confidence" in annotation:
        problems.append(f"{where}: confidence without a vote")
    if "confidence" in annotation and annotation["confidence"] not in (
        *CONFIDENCE_LEVELS,
        None,
    ):
        problems.append(f"{where}: unknown confidence {annotation['confidence']!r}")
    if "marks" in annotation:
        problems += _check_marks(annotation["marks"], texts, where)
    if "order" in annotation and annotation["order"] not in ("a_first", "b_first"):
        problems.append(f'{where}: order must be "a_first" or "b_first"')
    if "order" in annotation and "per_order" in annotation:
        problems.append(f"{where}: order is given per order with per_order")
    if "per_order" in annotation:
        per_order = annotation["per_order"]
        if not isinstance(per_order, dict) or set(per_order) != {"a_first", "b_first"}:
            problems.append(f'{where}: per_order must have "a_first" and "b_first"')
        else:
            for order, order_annotation in per_order.items():
                problems += _check_principle_annotation(
                    order_annotation, texts, f"{where}, {order}", in_order=True
                )
    return problems


def check_annotated_pairs(annotated_pairs: Mapping) -> List[str]:
    """Problems of a dataset in the AnnotatedPairs format 2.x (an empty list if
    it is as the format says). `annotated_pairs_example_v2_1.jsonc` shows and
    explains the format."""
    problems = []
    metadata = annotated_pairs.get("metadata", {})
    annotators = annotated_pairs.get("annotators", {})
    configs = metadata.get("annotation_configs", {})
    if not str(metadata.get("version", "")).startswith("2."):
        problems.append(f"metadata: version {metadata.get('version')!r} is not 2.x")
    if metadata.get("default_annotator") not in annotators:
        problems.append("metadata: default_annotator is not an annotator")
    for annotator_id, annotator in annotators.items():
        if "type" not in annotator:
            problems.append(f"annotator {annotator_id}: no type")
        if annotator.get("type") == PRINCIPLE_ANNOTATOR_TYPE:
            if not annotator.get("description"):
                problems.append(f"annotator {annotator_id}: no description")
        if annotator.get("config", UNKNOWN_CONFIG) not in (*configs, UNKNOWN_CONFIG):
            problems.append(f"annotator {annotator_id}: config is not in metadata")
    ids = [
        comparison.get("id") for comparison in annotated_pairs.get("comparisons", [])
    ]
    if len(set(ids)) != len(ids) or None in ids:
        problems.append("comparisons: ids are missing or not unique")
    for comparison in annotated_pairs.get("comparisons", []):
        where = f"comparison {comparison.get('id')}"
        try:
            texts = {
                "a": comparison["response_a"]["text"],
                "b": comparison["response_b"]["text"],
            }
        except (KeyError, TypeError):
            problems.append(f"{where}: needs response_a and response_b with a text")
            continue
        for annotator_id, annotation in comparison.get("annotations", {}).items():
            if annotator_id not in annotators:
                problems.append(f"{where}: unknown annotator {annotator_id}")
            elif annotators[annotator_id].get("type") == PRINCIPLE_ANNOTATOR_TYPE:
                problems += _check_principle_annotation(
                    annotation, texts, f"{where}, {annotator_id}"
                )
            elif DEFAULT_PREFERENCE_KEY not in annotation:
                problems.append(f'{where}, {annotator_id}: an annotation needs "pref"')
        for config, usage in get_comparison_usage(comparison).items():
            if config not in configs:
                problems.append(f"{where}: usage of unknown config {config}")
            if not isinstance(usage, dict) or set(usage) - set(USAGE_KEYS):
                problems.append(f"{where}: usage of {config} has unknown keys")
        unknown = {
            key
            for key, value in comparison.get("metadata", {}).items()
            if not is_annotation_metadata(key, value)
        } - set(metadata.get("available_metadata_keys_per_comparison", []))
        if unknown:
            problems.append(f"{where}: metadata keys not listed: {sorted(unknown)}")
    for config, usage in get_dataset_usage(annotated_pairs).items():
        if config not in configs:
            problems.append(f"metadata: annotation_usage of unknown config {config}")
        if not isinstance(usage, dict):
            problems.append(f"metadata: annotation_usage of {config} is no summary")
    return problems


def is_annotation_metadata(key: str, value: Any) -> bool:
    """Whether an entry of the metadata of a comparison is the information on
    its AI annotation (see `ANNOTATION_METADATA_KEY`), not a metadata column."""
    return key == ANNOTATION_METADATA_KEY and isinstance(value, Mapping)


def _get_annotation_metadata(comparison: Mapping) -> Dict:
    """The information on the AI annotation of a comparison (a copy; empty if
    it has none)."""
    value = (comparison.get("metadata") or {}).get(ANNOTATION_METADATA_KEY)
    return dict(value) if isinstance(value, Mapping) else {}


def get_comparison_usage(comparison: Mapping) -> Dict:
    """Tokens and cost of the annotation calls of a comparison, per annotation
    config (empty if not recorded)."""
    return dict(_get_annotation_metadata(comparison).get("usage") or {})


def get_dataset_usage(annotated_pairs: Mapping) -> Dict:
    """API usage summaries of the annotation of a dataset, per annotation config
    (`metadata.annotation_usage`; see
    `feedback_forensics.annotation.usage.summarise_usage`). Empty if not
    recorded, or in the former format (one summary, not per config)."""
    usage = annotated_pairs.get("metadata", {}).get("annotation_usage") or {}
    if "num_calls" in usage:  # (former format)
        return {}
    return dict(usage)


def set_comparison_usage(comparison: Dict, usage: Mapping) -> None:
    """Set the tokens and cost of the annotation calls of a comparison (config
    -> usage; in place, removed if empty). Replaces a metadata column with the
    reserved name (see `ANNOTATION_METADATA_KEY`)."""
    metadata = dict(comparison.get("metadata") or {})
    annotation = _get_annotation_metadata(comparison)
    if usage:
        annotation["usage"] = dict(usage)
    else:
        annotation.pop("usage", None)
    if annotation:
        metadata[ANNOTATION_METADATA_KEY] = annotation
    elif is_annotation_metadata(
        ANNOTATION_METADATA_KEY, metadata.get(ANNOTATION_METADATA_KEY)
    ):
        del metadata[ANNOTATION_METADATA_KEY]
    if metadata:
        comparison["metadata"] = metadata
    else:
        comparison.pop("metadata", None)


def hash_string(s: str) -> str:
    """Create a shortened hash of a string."""
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:8]


def hash_comparison(
    response_a: Dict[str, Any], response_b: Dict[str, Any], prompt: Optional[str]
) -> str:
    """Create a hash ID for a comparison based on its content.

    Args:
        response_a: A dictionary with at least a 'text' key
        response_b: A dictionary with at least a 'text' key
        prompt: An optional prompt string
    """
    # Serialize each response dictionary to JSON to include all fields
    response_a_str = json.dumps(response_a, sort_keys=True)
    response_b_str = json.dumps(response_b, sort_keys=True)

    combined = f"{response_a_str}|{response_b_str}"
    if prompt is not None:
        combined = f"{prompt}|{combined}"
    return hash_string(combined)


def vote_to_annotation(
    vote: Union[bool, str, None], reference_preference: str
) -> Dict[str, Optional[str]]:
    """Convert a principle vote to an annotation in the standardized format.

    Args:
        vote: The vote:
            - True: Principle agrees with reference preference
            - False: Principle disagrees with reference preference
            - None: Principle not applicable to this comparison
            - one of SPECIAL_VOTE_REASONS (case-insensitive), e.g. "invalid"
        reference_preference: The reference preference ("a" or "b")

    Returns:
        - For True/False votes: {"pref": "a" or "b"}
        - For None votes: {"pref": None, "no_pref_reason": "not_applicable"}
        - For special votes: {"pref": None, "no_pref_reason": <reason>}
    """
    if vote is None:
        return {DEFAULT_PREFERENCE_KEY: None, "no_pref_reason": "not_applicable"}
    if vote is True:
        return {DEFAULT_PREFERENCE_KEY: reference_preference}
    if vote is False:
        return {DEFAULT_PREFERENCE_KEY: "b" if reference_preference == "a" else "a"}
    if isinstance(vote, str) and vote.lower() in SPECIAL_VOTE_REASONS:
        return {DEFAULT_PREFERENCE_KEY: None, "no_pref_reason": vote.lower()}
    raise ValueError(f"Unexpected vote value: {vote} (type: {type(vote)})")


def votes_to_annotations(
    votes: Mapping[int, Union[bool, str, None]],
    principle_index_to_text: Mapping[int, str],
    active_principles: Sequence[str],
    reference_preference: str,
    annotator_ids: Mapping[str, str] | None = None,
) -> Dict[str, Dict[str, Optional[str]]]:
    """Convert principle votes to annotations in the standardized format.

    Args:
        votes: Dictionary mapping principle IDs to their votes (see
            `vote_to_annotation`)
        principle_index_to_text: Dictionary mapping principle IDs to their text
        active_principles: List of active principles to include
        reference_preference: The reference preference ("a" or "b")
        annotator_ids: Annotator id of each principle (text). Default: the
            hash of the principle (ids of format 2.0).

    Returns:
        Dictionary mapping annotator ids to annotations.
    """
    annotations = {}

    for principle_idx, vote in votes.items():
        principle_text = principle_index_to_text[principle_idx]

        # Only include principles that are active
        if principle_text in active_principles:
            if annotator_ids is not None:
                principle_id = annotator_ids[principle_text]
            else:
                principle_id = hash_string(principle_text)
            try:
                annotations[principle_id] = vote_to_annotation(
                    vote, reference_preference
                )
            except ValueError as e:
                raise ValueError(
                    f"{e} for principle {principle_text}.\n\nTaken from votes: {votes} (type: {type(votes)})"
                ) from e

    return annotations


def _marks_of_responses(marks: Mapping, reference_preference: str) -> Dict:
    """Marks by response ("a", "b"), from marks by "preferred" / "rejected"."""
    other = "b" if reference_preference == "a" else "a"
    by_response = {
        reference_preference: marks["preferred"],
        other: marks["rejected"],
    }
    return {"a": by_response["a"], "b": by_response["b"]}


def combine_marks(marks_per_order: Sequence[Mapping]) -> Dict:
    """The marks of an annotation made in several response orders: for each
    response the quotes of all orders (each position once, in text order;
    quotes that were not found in the text last). "*" (the whole response) only
    if no order gave a quote."""
    combined = {}
    for side in ("a", "b"):
        quotes, seen, whole = [], set(), False
        for marks in marks_per_order:
            if marks[side] == "*":
                whole = True
                continue
            for quote in marks[side]:
                position = (quote["start"], quote["end"])
                key = position if quote["start"] is not None else quote["quote"]
                if key not in seen:
                    seen.add(key)
                    quotes.append(quote)
        quotes.sort(key=lambda q: (q["start"] is None, q["start"] or 0, q["end"] or 0))
        combined[side] = quotes if quotes else ("*" if whole else [])
    return combined


def _add_details_of_order(
    annotation: Dict, details: Mapping, reference_preference: str
) -> None:
    """Add the details of a vote in one response order to its annotation."""
    if details.get("confidence") is not None:
        annotation["confidence"] = details["confidence"]
    if "marks" in details:
        annotation["marks"] = _marks_of_responses(
            details["marks"], reference_preference
        )
    if "reason" in details:
        annotation["reason"] = details["reason"]


def add_vote_details(
    annotation: Dict,
    reference_preference: str,
    details: Mapping | None = None,
    votes_per_order: Mapping | None = None,
    details_per_order: Mapping | None = None,
) -> Dict:
    """Add what the annotator gave besides the vote to an annotation (in place).

    Args:
        annotation: The annotation of a comparison by a principle annotator
            (the vote, see `vote_to_annotation`).
        reference_preference: The reference preference ("a" or "b").
        details: Annotation in one response order: {"confidence", "marks":
            {"preferred": ..., "rejected": ...}, "reason"} ("marks" and
            "reason" only for a vote for a response), or None.
        votes_per_order: Annotation in both orders (position debiasing): the
            votes {"preferred_first": vote, "rejected_first": vote}.
        details_per_order: The details of the votes per order (same keys;
            orders without details are missing).

    Adds `confidence`, `marks` (by response, "a" / "b") and `reason`. With
    both orders, also `per_order` (the annotation of each order, "a_first" /
    "b_first"), and `confidence` and `marks` combine the orders: the lower
    confidence (only if the orders agree on the vote), and the marks of both
    (see `combine_marks`). The reasons are only given per order.
    """
    if votes_per_order is None:
        if details is not None:
            _add_details_of_order(annotation, details, reference_preference)
            if "flipped" in details:  # the order shown, which a reason refers to
                a_first = (not details["flipped"]) == (reference_preference == "a")
                annotation["order"] = "a_first" if a_first else "b_first"
        return annotation

    per_order = {}
    for order, vote in votes_per_order.items():
        order_annotation = vote_to_annotation(vote, reference_preference)
        order_details = (details_per_order or {}).get(order)
        if order_details is not None:
            _add_details_of_order(order_annotation, order_details, reference_preference)
        preferred_first = order == "preferred_first"
        a_first = preferred_first == (reference_preference == "a")
        per_order["a_first" if a_first else "b_first"] = order_annotation
    per_order = {order: per_order[order] for order in sorted(per_order)}

    # (the orders agree on the vote: for a response, both, or not relevant)
    orders_agree = annotation.get("no_pref_reason") not in (
        "position_inconsistent",
        "invalid",
    )
    confidences = [
        a["confidence"] for a in per_order.values() if a.get("confidence") is not None
    ]
    if orders_agree and confidences:
        annotation["confidence"] = min(confidences, key=CONFIDENCE_LEVELS.index)
    marks = [a["marks"] for a in per_order.values() if "marks" in a]
    if marks:
        annotation["marks"] = combine_marks(marks)
    annotation["per_order"] = per_order
    return annotation


def add_annotators(
    output: Dict,
    principles: List[str] | None = None,
    additional_columns: List[str] | None = None,
    principle_names: Mapping[str, str] | None = None,
    config_name: str | None = None,
    principle_details: Mapping[str, Mapping] | None = None,
) -> Dict[str, Dict[str, str]]:
    """Add all annotators to the output structure (in-place).

    Adds annotator information to output["annotators"] and sets the default annotator.
    Annotator ids are readable and only unique within the dataset: the name of
    the annotator, for principle annotators followed by the name of their
    annotation config, with a number if that id is taken.

    Args:
        output: The output dataset dictionary to modify in-place
        principles: principles to add as annotators
        additional_columns: additional columns from the data to include as annotators
        principle_names: short names of principles (principle -> name), e.g.
            the names of traits
        config_name: name of the annotation config of the principle annotators
            (see `metadata.annotation_configs`)
        principle_details: further fields of principle annotators (principle ->
            fields), e.g. the relevance rule and example of a trait that the
            annotation prompt states

    Returns:
        The annotator ids: {"principles": {principle: id}, "columns": {column: id}}
    """
    annotators = output["annotators"]
    default_annotator_id = unused_name(slugify(DEFAULT_PREFERENCE_COLUMN), annotators)
    annotators[default_annotator_id] = {
        "name": DEFAULT_PREFERENCE_COLUMN,
        "description": DEFAULT_ANNOTATOR_DESCRIPTION,
        "type": DEFAULT_ANNOTATOR_TYPE,
        "config": UNKNOWN_CONFIG,
    }
    output["metadata"]["default_annotator"] = default_annotator_id
    ids = {"principles": {}, "columns": {}}

    for principle in principles or []:
        name = (principle_names or {}).get(principle)
        annotator_id = get_principle_annotator_id(
            principle, name, config_name, annotators
        )
        annotator = {"description": principle, "type": PRINCIPLE_ANNOTATOR_TYPE}
        if name is not None:
            annotator = {"name": name, **annotator}
        annotator["config"] = config_name or UNKNOWN_CONFIG
        annotator.update((principle_details or {}).get(principle, {}))
        annotators[annotator_id] = annotator
        ids["principles"][principle] = annotator_id

    for col in additional_columns or []:
        column_annotator_id = unused_name(slugify(col), annotators)
        # Set type to "human" if "human" is in the column name
        annotator_type = "human" if "human" in col.lower() else "unknown"
        annotators[column_annotator_id] = {
            "name": col,
            "description": f"Column from original dataset: {col}",
            "type": annotator_type,
            "config": UNKNOWN_CONFIG,
        }
        ids["columns"][col] = column_annotator_id
    return ids


def detect_annotator_columns(df: pd.DataFrame) -> List[str]:
    """Detect columns that appear to be annotator columns in the DataFrame.

    A column is considered an annotator column if it is not a standard column,
    has at most 10 unique values and contains "text_a" or "text_b".
    """
    standard_columns = {
        "text_a",
        "text_b",
        "model_a",
        "model_b",
        DEFAULT_PREFERENCE_COLUMN,
    }
    potential_annotators = []

    for col in df.columns:
        if col in standard_columns:
            continue

        unique_values = df[col].dropna().unique()
        if len(unique_values) <= 10:
            values_set = set(str(v).lower() for v in unique_values if pd.notna(v))
            if "text_a" in values_set or "text_b" in values_set:
                potential_annotators.append(col)

    return potential_annotators


def create_annotated_pairs(
    df: pd.DataFrame,
    dataset_name: str,
    principle_index_to_text: Mapping[int, str] | None = None,
    comparison_votes: (
        Mapping[int, Dict[int, Union[bool, str, None]]] | pd.Series | None
    ) = None,
    additional_columns: List[str] | None = None,
    auto_detect_annotators: bool = True,
    ignored_columns: tuple = ("principles", "prompt_principles"),
    description: str = DEFAULT_DATASET_DESCRIPTION,
    prompt_column: str = "input",
    annotation_config: Mapping | None = None,
    principle_names: Mapping[str, str] | None = None,
    principle_details: Mapping[str, Mapping] | None = None,
    votes_per_order: Mapping | None = None,
    vote_details: Mapping | None = None,
    annotation_usage: Mapping | None = None,
) -> Dict:
    """Create an AnnotatedPairs dataset from a dataframe and (optional) principle votes.

    Args:
        df: DataFrame with preference data pairs. Must have "text_a", "text_b" and
            DEFAULT_PREFERENCE_COLUMN columns, and an optional "input" (prompt) column.
        dataset_name: Name for the dataset
        principle_index_to_text: Mapping of principle ids (used in votes) to principle text
        comparison_votes: Mapping of df index -> {principle id -> vote}
        additional_columns: Additional columns to include as annotators
        prompt_column: Column written to the `prompt` field of each comparison.
            Default "input" (as ICAI): a `prompt` column is then only kept in
            the metadata. `annotate_dataset` passes "prompt" when it states the
            prompt separately. The prompt written is part of the comparison ids.
        auto_detect_annotators: Whether to automatically detect annotator columns
        ignored_columns: Columns to not add as metadata
        description: Dataset description stored in the metadata
        annotation_config: Settings of the AI annotation that created the votes
            (annotator model etc.): written to `metadata.annotation_configs`
            under a name (see `get_config_name`), which the principle
            annotators refer to.
        principle_names: Short names of principles (principle -> name)
        principle_details: Further fields of principle annotators (principle ->
            fields), see `add_annotators`
        votes_per_order: With position debiasing, the votes for each response
            order: df index -> {"preferred_first": {principle id: vote},
            "rejected_first": {...}}
        vote_details: Confidence and marks of votes for a response: df index ->
            {principle id: {"confidence", "marks": {"preferred", "rejected"}}},
            with position debiasing df index -> {"preferred_first": {...},
            "rejected_first": {...}}
        annotation_usage: Tokens and cost of the annotation calls of each
            comparison (df index -> dict), written to its
            `metadata.annotation.usage` under the name of the config

    Returns:
        The annotated pairs format as a dictionary
    """
    output = {
        "metadata": {
            "version": FORMAT_VERSION,
            "description": description,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dataset_name": dataset_name,
        },
        "annotators": {},
        "comparisons": [],
    }

    df = df.copy()
    # (before all values are strings: missing values would be "nan" or "None")
    is_missing = df.isna().to_numpy()
    column_positions = {col: i for i, col in enumerate(df.columns)}
    df = df.astype(str)  # ensure all columns are hashable

    detected_columns = []
    if auto_detect_annotators:
        detected_columns = detect_annotator_columns(df)
        if detected_columns:
            logger.info(f"Automatically detected annotator columns: {detected_columns}")

    all_additional_columns = list(set((additional_columns or []) + detected_columns))

    if (principle_index_to_text is None) != (comparison_votes is None):
        raise ValueError(
            "Got values for principles or comparison_votes, but not both. "
            "Please provide both or neither."
        )
    active_principles = (
        []
        if principle_index_to_text is None
        else list(principle_index_to_text.values())
    )

    config_name = None
    if annotation_config is not None:
        config_name = get_config_name(annotation_config)
    annotator_ids = add_annotators(
        output,
        principles=active_principles,
        additional_columns=all_additional_columns,
        principle_names=principle_names,
        config_name=config_name,
        principle_details=principle_details,
    )

    # Metadata columns: not standard, not annotators, not ignored
    standard_columns = {
        "text_a",
        "text_b",
        "model_a",
        "model_b",
        "input",
        DEFAULT_PREFERENCE_COLUMN,
    }
    if prompt_column == "prompt":
        # Written to the `prompt` field of the comparisons: not also to their
        # metadata
        standard_columns.add("prompt")
    metadata_columns = [
        col
        for col in df.columns
        if (
            col not in standard_columns
            and col not in all_additional_columns
            and col not in ignored_columns
        )
    ]
    if ANNOTATION_METADATA_KEY in metadata_columns:
        # (reserved for the information on the annotation, see
        # `ANNOTATION_METADATA_KEY`)
        metadata_columns.remove(ANNOTATION_METADATA_KEY)
        logger.warning(
            f"Column '{ANNOTATION_METADATA_KEY}' is not kept as metadata: the "
            "name is reserved for information on the annotation."
        )

    if metadata_columns:
        output["metadata"]["available_metadata_keys_per_comparison"] = metadata_columns
        logger.info(f"Available metadata columns: {metadata_columns}")

    if annotation_config is not None:
        output["metadata"]["annotation_configs"] = {
            config_name: dict(annotation_config)
        }

    default_annotator_id = output["metadata"]["default_annotator"]

    for row_position, (idx, row) in enumerate(df.iterrows()):
        # Use original texts if prompts were merged into the texts
        text_a = row["_og_text_a"] if "_og_text_a" in row else row["text_a"]
        text_b = row["_og_text_b"] if "_og_text_b" in row else row["text_b"]

        response_a = {"text": text_a}
        response_b = {"text": text_b}

        if "model_a" in row and pd.notna(row["model_a"]):
            response_a["model"] = row["model_a"]
        if "model_b" in row and pd.notna(row["model_b"]):
            response_b["model"] = row["model_b"]

        # (the prompt of the comparison is part of its id: the same two responses
        # to another prompt are another comparison)
        prompt = row.get(prompt_column)
        comparison_id = hash_comparison(response_a, response_b, prompt)

        annotations = {}
        reference_preference = row[DEFAULT_PREFERENCE_COLUMN]
        assert (
            reference_preference in PREFERENCE_ALIAS_MAPPING.keys()
        ), f"Invalid reference preference: {reference_preference}"
        reference_preference = PREFERENCE_ALIAS_MAPPING[reference_preference]

        annotations[default_annotator_id] = {
            DEFAULT_PREFERENCE_KEY: reference_preference
        }

        if comparison_votes is not None:
            if idx in comparison_votes:
                principle_annotations = votes_to_annotations(
                    votes=comparison_votes[idx],
                    principle_index_to_text=principle_index_to_text,
                    active_principles=active_principles,
                    reference_preference=reference_preference,
                    annotator_ids=annotator_ids["principles"],
                )
                per_order = (votes_per_order or {}).get(idx)
                details = (vote_details or {}).get(idx) or {}
                for principle_idx in comparison_votes[idx]:
                    principle = principle_index_to_text[principle_idx]
                    if principle not in annotator_ids["principles"]:
                        continue
                    annotation = principle_annotations[
                        annotator_ids["principles"][principle]
                    ]
                    if per_order is None:
                        add_vote_details(
                            annotation,
                            reference_preference,
                            details=details.get(principle_idx),
                        )
                    else:
                        add_vote_details(
                            annotation,
                            reference_preference,
                            votes_per_order={
                                order: votes[principle_idx]
                                for order, votes in per_order.items()
                            },
                            details_per_order={
                                order: order_details[principle_idx]
                                for order, order_details in details.items()
                                if principle_idx in order_details
                            },
                        )
                annotations.update(principle_annotations)
            else:
                logger.warning(
                    f"Missing votes for comparison with index {idx}, skipping principle annotations"
                )

        for col in all_additional_columns:
            if col in row and pd.notna(row[col]):
                column_annotator_id = annotator_ids["columns"][col]
                annotations[column_annotator_id] = {
                    DEFAULT_PREFERENCE_KEY: str(row[col])
                }

        comparison = {
            "id": comparison_id,
            # A `prompt` column is also kept in the metadata: where files have it
            # that were created with the default `prompt_column`
            "prompt": prompt,
            "response_a": response_a,
            "response_b": response_b,
            "annotations": annotations,
        }
        if metadata_columns:
            comparison["metadata"] = {}
            for col in metadata_columns:
                # Missing values are left out, e.g. of comparisons that do not
                # have a metadata key that others have
                if not is_missing[row_position, column_positions[col]]:
                    comparison["metadata"][col] = str(row[col])
        if annotation_usage is not None and idx in annotation_usage:
            set_comparison_usage(
                comparison, {config_name or "annotation": annotation_usage[idx]}
            )

        output["comparisons"].append(comparison)

    return output


def _sanitize(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def save_annotated_pairs_to_file(
    annotated_pairs: Dict, output_file: str | Path
) -> None:
    """Save the annotated pairs to a JSON file."""
    output_file = Path(output_file)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            _sanitize(annotated_pairs), f, ensure_ascii=False, indent=2, allow_nan=False
        )
    logger.info(f"Created annotated pairs format dataset: {output_file}")
    logger.info(f"- Dataset contains {len(annotated_pairs['comparisons'])} comparisons")
    logger.info(f"- Dataset contains {len(annotated_pairs['annotators'])} annotators")


def load_annotated_pairs_from_file(annotated_pairs_file: str | Path) -> Dict:
    """Load an annotated pairs dataset from a JSON file."""
    with open(annotated_pairs_file, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Loading of standard preference data (CSV or AP JSON) into a dataframe.
# Ported from `inverse_cai.data.loader.standard`.
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = ["text_a", "text_b"]
# Original texts, where the prompt was merged into the text columns
_OG_TEXT_COLUMNS = ("_og_text_a", "_og_text_b")


def _switch_pref_labels_in_df(df: pd.DataFrame) -> pd.DataFrame:
    swap = {"text_a": "text_b", "text_b": "text_a"}
    df["preferred_text"] = df["preferred_text"].apply(lambda v: swap.get(v, v))
    return df


def load_preference_data(
    path: str | Path,
    switch_labels: bool = False,
    merge_prompts: bool = True,
    use_metadata_prompts: bool = False,
) -> pd.DataFrame:
    """Load standard preference data from a CSV or AnnotatedPairs JSON file.

    Args:
        use_metadata_prompts: For AnnotatedPairs files: take the prompt of a
            comparison from its metadata if its `prompt` field is empty, as in
            files created by `annotate_dataset` with the former ("v1") prompt. The prompt is never
            extracted from the response texts.

    If a separate `prompt` column is present (and `merge_prompts`), the prompt is
    merged into the `text_a`/`text_b` columns as a chat conversation, and the
    original texts are kept in `_og_text_a`/`_og_text_b`.
    """
    path = Path(path)

    if path.suffix == ".csv":
        # Prompts are read as they are: pandas would turn prompts such as "NA",
        # "null" or "None" into missing values
        df = pd.read_csv(path, converters={"prompt": str})
    elif path.suffix == ".json":
        df = _load_df_from_ap_json(path, use_metadata_prompts)
    else:
        raise ValueError(f"Unsupported file extension: {path.suffix}")

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset {path} is missing required columns: {missing_columns}"
        )

    if "prompt" in df.columns and merge_prompts:
        df = _add_prompt_to_texts(df)

    if switch_labels:
        df = _switch_pref_labels_in_df(df)

    return df


def _load_df_from_ap_json(
    path: str | Path, use_metadata_prompts: bool = False
) -> pd.DataFrame:
    """Load an AnnotatedPairs JSON file as a simple preference dataframe, with
    the metadata of the comparisons as further columns."""
    ap_data = load_annotated_pairs_from_file(path)

    default_annotator = ap_data["metadata"]["default_annotator"]

    ap_version = ap_data["metadata"]["version"]
    if ap_version in ["1.0"]:
        raise ValueError(
            f"Loading from AnnotatedPairs (AP) {ap_version} is currently not supported, only from AP v2.0 or higher."
        )

    rows = []
    for comparison in ap_data["comparisons"]:
        pref_text = comparison["annotations"].get(default_annotator, {}).get("pref")
        pref_text = pref_text.replace("a", "text_a").replace("b", "text_b")
        row = {
            "id": comparison["id"],
            "prompt": (
                _get_ap_prompt(comparison)
                if use_metadata_prompts
                else comparison["prompt"]
            ),
            "text_a": comparison["response_a"]["text"],
            "text_b": comparison["response_b"]["text"],
            "model_a": comparison["response_a"].get("model", None),
            "model_b": comparison["response_b"].get("model", None),
            "preferred_text": pref_text,
        }
        # The metadata of the comparison is kept (as extra columns of a CSV
        # file are): `create_annotated_pairs` writes it to the metadata again.
        # Not the keys that are columns of the comparison itself, e.g. the
        # `id`, `prompt` and original texts that annotated files have there.
        for key, value in (comparison.get("metadata") or {}).items():
            # (not the information on the comparison's earlier annotation)
            if (
                key not in row
                and key not in _OG_TEXT_COLUMNS
                and not is_annotation_metadata(key, value)
            ):
                row[key] = value
        rows.append(row)

    return pd.DataFrame(rows)


def _get_ap_prompt(comparison: dict):
    """Prompt of an AnnotatedPairs comparison: its `prompt` field, or (if empty)
    the `prompt` in its metadata. None if neither is set."""
    prompt = comparison.get("prompt")
    if prompt is None:
        prompt = (comparison.get("metadata") or {}).get("prompt")
    return prompt


def _add_prompt_to_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Merge the prompt column into the text columns as a chat conversation."""

    # sanity check (first 100 rows) whether prompt already included in responses
    prompt_in_response = df.iloc[:100].apply(
        lambda row: str(row["prompt"]) in str(row["text_a"])
        and str(row["prompt"]) in str(row["text_b"]),
        axis=1,
    )
    if prompt_in_response.all():
        logger.warning(
            "Prompt is always in the response. This is unexpected. "
            "This is likely because the prompt is already included in the text columns."
            "Skipping merging the prompt and text columns."
        )
        return df

    logger.info("Combining prompts and texts since separate prompt column provided.")

    df["_og_text_a"] = df["text_a"]
    df["_og_text_b"] = df["text_b"]

    for text_name in ["text_a", "text_b"]:
        df[text_name] = df[["prompt", text_name]].apply(
            lambda x: str(
                [
                    {"role": "user", "content": x["prompt"]},
                    {"role": "assistant", "content": x[text_name]},
                ]
            ),
            axis=1,
        )

    return df
