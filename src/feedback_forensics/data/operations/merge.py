"""Merge operation for AnnotatedPairs datasets."""

from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
import copy
import datetime
import json
import re

from feedback_forensics.data.ap_format import (
    UNKNOWN_CONFIG,
    hash_comparison,
    unused_name,
)


def merge_ap(
    first_data: Dict[str, Any],
    second_data: Dict[str, Any],
    dataset_name: Optional[str] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge two AnnotatedPairs datasets.

    Args:
        first_data: First AnnotatedPairs dataset (takes precedence in conflicts)
        second_data: Second AnnotatedPairs dataset
        dataset_name: Override dataset name for merged result
        description: Override description for merged result

    Returns:
        Merged AnnotatedPairs data structure

    Raises:
        ValueError: If inputs are invalid
    """
    logger.info(f"Merging AnnotatedPairs datasets")
    logger.info(
        f"First dataset: {len(first_data['comparisons'])} comparisons, {len(first_data['annotators'])} annotators"
    )
    logger.info(
        f"Second dataset: {len(second_data['comparisons'])} comparisons, {len(second_data['annotators'])} annotators"
    )

    # Annotator ids and config names only need to be unique within a file: the
    # second dataset is given those of the first where they mean the same, and
    # new ones where they would clash
    second_data = _align_with_first(first_data, second_data)

    paired, first_only, second_only = _categorize_comparisons(
        first_data["comparisons"], second_data["comparisons"]
    )

    logger.info(
        f"Found {len(paired)} matching comparisons, {len(first_only)} unique to first, {len(second_only)} unique to second"
    )

    merged_comparisons = []

    for first_idx, second_idx in paired:
        merged_comp = _merge_single_comparison(
            first_data["comparisons"][first_idx], second_data["comparisons"][second_idx]
        )
        merged_comparisons.append(merged_comp)

    for idx in first_only:
        merged_comparisons.append(first_data["comparisons"][idx])

    for idx in second_only:
        merged_comparisons.append(second_data["comparisons"][idx])

    merged_metadata = _merge_metadata(first_data["metadata"], second_data["metadata"])

    if dataset_name is not None:
        merged_metadata["dataset_name"] = dataset_name
    if description is not None:
        merged_metadata["description"] = description

    merged_data = {
        "metadata": merged_metadata,
        "annotators": _merge_annotators(
            first_data["annotators"], second_data["annotators"]
        ),
        "comparisons": merged_comparisons,
    }

    logger.info(
        f"Merged result: {len(merged_data['comparisons'])} comparisons, {len(merged_data['annotators'])} annotators"
    )

    return merged_data


def _annotator_content(annotator: Dict, configs: Dict) -> str:
    """What makes two annotators the same one: type and description (or, without
    description, name), and the settings of the annotation config (the content
    of the config, not its name)."""
    config = annotator.get("config")
    if config == UNKNOWN_CONFIG:
        config = None  # (as annotators of format 2.0, which name no config)
    content = {
        "type": annotator.get("type"),
        "description": annotator.get("description") or annotator.get("name"),
        "config": configs.get(config, config) if config is not None else None,
    }
    return json.dumps(content, sort_keys=True, default=str)


def _align_with_first(first_data: Dict, second_data: Dict) -> Dict:
    """A copy of the second dataset in which annotators and annotation configs
    have the ids and names they have in the first dataset.

    Annotators are matched by content (see `_annotator_content`), configs by
    their settings. An annotator or config of the second dataset that is not in
    the first keeps its id or name, unless the first dataset uses it for
    something else: then it gets a new one (see `unused_name`).
    """
    first_configs = first_data["metadata"].get("annotation_configs", {})
    second_configs = second_data["metadata"].get("annotation_configs", {})

    # Configs: name in the second dataset -> name in the merged dataset
    config_names, taken = {}, set(first_configs)
    by_settings = {
        json.dumps(settings, sort_keys=True, default=str): name
        for name, settings in reversed(list(first_configs.items()))
    }
    for name, settings in second_configs.items():
        same = by_settings.get(json.dumps(settings, sort_keys=True, default=str))
        config_names[name] = same if same is not None else unused_name(name, taken)
        taken.add(config_names[name])

    # Annotators: id in the second dataset -> id in the merged dataset
    annotator_ids, taken = {}, set(first_data["annotators"])
    by_content = {
        _annotator_content(annotator, first_configs): annotator_id
        for annotator_id, annotator in reversed(list(first_data["annotators"].items()))
    }
    for annotator_id, annotator in second_data["annotators"].items():
        same = by_content.get(_annotator_content(annotator, second_configs))
        if same is None:
            same = unused_name(annotator_id, taken)
        elif same in annotator_ids.values():
            # (two annotators of the second dataset with the same content)
            same = unused_name(annotator_id, taken)
        annotator_ids[annotator_id] = same
        taken.add(same)

    if all(k == v for k, v in {**config_names, **annotator_ids}.items()):
        return second_data

    aligned = dict(second_data)
    aligned["metadata"] = dict(second_data["metadata"])
    if second_configs:
        aligned["metadata"]["annotation_configs"] = {
            config_names[name]: settings for name, settings in second_configs.items()
        }
    default_annotator = aligned["metadata"].get("default_annotator")
    if default_annotator in annotator_ids:
        aligned["metadata"]["default_annotator"] = annotator_ids[default_annotator]
    aligned["annotators"] = {}
    for annotator_id, annotator in second_data["annotators"].items():
        annotator = dict(annotator)
        if annotator.get("config") in config_names:
            annotator["config"] = config_names[annotator["config"]]
        aligned["annotators"][annotator_ids[annotator_id]] = annotator
    aligned["comparisons"] = []
    for comparison in second_data["comparisons"]:
        comparison = copy.copy(comparison)
        comparison["annotations"] = {
            annotator_ids.get(annotator_id, annotator_id): annotation
            for annotator_id, annotation in comparison.get("annotations", {}).items()
        }
        if "annotation_usage" in comparison:
            comparison["annotation_usage"] = {
                config_names.get(name, name): usage
                for name, usage in comparison["annotation_usage"].items()
            }
        aligned["comparisons"].append(comparison)
    return aligned


def _categorize_comparisons(
    comps1: List[Dict], comps2: List[Dict]
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Categorize comparisons between datasets by ID overlap.

    Returns:
        Tuple of:
        - paired: List of (first_idx, second_idx) tuples for matches
        - first_only: List of indices only in first dataset
        - second_only: List of indices only in second dataset
    """
    first_id_map = {}
    second_id_map = {}

    for i, comp in enumerate(comps1):
        comp_id = comp.get("id")
        if comp_id is None:
            comp_id = hash_comparison(
                comp.get("response_a", {}),
                comp.get("response_b", {}),
                comp.get("prompt"),
            )
            comp["id"] = comp_id
        first_id_map[comp_id] = i

    for i, comp in enumerate(comps2):
        comp_id = comp.get("id")
        if comp_id is None:
            comp_id = hash_comparison(
                comp.get("response_a", {}),
                comp.get("response_b", {}),
                comp.get("prompt"),
            )
            comp["id"] = comp_id
        second_id_map[comp_id] = i

    paired = []
    first_ids = set(first_id_map.keys())
    second_ids = set(second_id_map.keys())

    for comp_id in first_ids & second_ids:
        paired.append((first_id_map[comp_id], second_id_map[comp_id]))

    first_only = [first_id_map[comp_id] for comp_id in first_ids - second_ids]
    second_only = [second_id_map[comp_id] for comp_id in second_ids - first_ids]

    return (paired, first_only, second_only)


def _merge_single_comparison(comp1: Dict, comp2: Dict) -> Dict:
    """Merge two comparisons, first takes precedence in conflicts."""
    merged = {
        "id": comp1.get("id") or comp2.get("id"),
        "prompt": _merge_prompt(comp1, comp2),
        "response_a": _merge_response(comp1, comp2, "response_a"),
        "response_b": _merge_response(comp1, comp2, "response_b"),
        "annotations": _merge_annotations(comp1, comp2),
        # (tokens and cost of the annotation calls, per annotation config)
        "annotation_usage": {
            **comp2.get("annotation_usage", {}),
            **comp1.get("annotation_usage", {}),
        }
        or None,
        "metadata": _merge_comparison_metadata(comp1, comp2),
    }

    # Drop None values returned by the individual merge calls
    return {k: v for k, v in merged.items() if v is not None}


def _merge_value(value1: Any, value2: Any, context: str, strict: bool) -> Any:
    """Generic value merging with conflict checking."""
    if value1 is None:
        return value2
    if value2 is None:
        return value1
    if value1 == value2:
        return value1

    base_msg = f"{context}: '{value1}' vs '{value2}'"
    if strict:
        raise ValueError(f"{base_msg}. No mismatch allowed in this field.")
    else:
        logger.warning(f"{base_msg}, using first dataset value")

    return value1


def _merge_dict(dict1: Dict, dict2: Dict, context: str, strict: bool) -> Dict:
    """Generic dictionary merging with optional strict conflict checking."""
    _nan_values = ["nan", "NaN", "null", "None"]
    for key in dict1.keys() & dict2.keys():
        if dict1[key] != dict2[key]:
            base_msg = f'Conflicting value for "{key}" key in {context}: "{dict1[key]}" vs "{dict2[key]}"'
            if str(dict1[key]) == str(dict2[key]):
                logger.warning(
                    f"Letting pass because string values identical for key {key} (str value: {dict1[key]}, types:{type(dict1[key])}, {type(dict2[key])})."
                )
            elif str(dict1[key]) in _nan_values and str(dict2[key]) in _nan_values:
                logger.warning(
                    f"Observed two different versions of nan values for key {key}, letting pass (values: {str(dict1[key])}, {str(dict2[key])})."
                )
            elif strict:
                raise ValueError(f"{base_msg}. No mismatch allowed in this field.")
            else:
                logger.warning(f"{base_msg}, using first dataset value")

    return {**dict2, **dict1}


def _merge_prompt(comp1: Dict, comp2: Dict) -> Optional[str]:
    """Merge prompt strings from two comparisons, raising on conflicts."""
    comp_id = comp1.get("id") or comp2.get("id")
    return _merge_value(
        comp1.get("prompt"),
        comp2.get("prompt"),
        f"Prompt conflict in comparison {comp_id}",
        strict=True,
    )


def _merge_response(comp1: Dict, comp2: Dict, field_name: str) -> Optional[Dict]:
    """Merge response objects from two comparisons, raising on conflicts."""
    resp1 = comp1.get(field_name)
    resp2 = comp2.get(field_name)

    if resp1 is None:
        return resp2
    if resp2 is None:
        return resp1

    comp_id = comp1.get("id") or comp2.get("id")
    return _merge_dict(resp1, resp2, f"comparison {comp_id} {field_name}", strict=True)


def _merge_annotations(comp1: Dict, comp2: Dict) -> Dict:
    """Merge annotation dictionaries from two comparisons, warning on conflicts."""
    ann1 = comp1.get("annotations", {})
    ann2 = comp2.get("annotations", {})
    comp_id = comp1.get("id") or comp2.get("id")

    return _merge_dict(ann1, ann2, f'comparison "{comp_id}" annotations', strict=False)


def _merge_comparison_metadata(comp1: Dict, comp2: Dict) -> Dict:
    """Merge comparison-level metadata from two comparisons, detecting conflicts."""
    meta1 = comp1.get("metadata", {})
    meta2 = comp2.get("metadata", {})
    comp_id = comp1.get("id") or comp2.get("id")

    return _merge_dict(meta1, meta2, f'comparison dictionary "{comp_id}"', strict=False)


def _merge_annotators(ann1: Dict, ann2: Dict) -> Dict:
    """Merge annotator definitions (with the same ids for the same annotators,
    see `_align_with_first`). Fields of an annotator that only one dataset has
    (e.g. a name) are kept; otherwise the first dataset takes precedence."""
    merged = dict(ann1)
    for annotator_id, annotator in ann2.items():
        if annotator_id in merged:
            merged[annotator_id] = _merge_dict(
                merged[annotator_id], annotator, f"annotator {annotator_id}", False
            )
        else:
            merged[annotator_id] = annotator
    return merged


def _merge_name_or_description(
    value1: Optional[str], value2: Optional[str]
) -> Optional[str]:
    """Merge name or description fields, reusing if identical or creating combined name."""
    if value1 is None:
        return value2
    if value2 is None:
        return value1
    if value1 == value2:
        return value1
    return f"Merged: {value1} + {value2}"


def _merge_default_annotator(
    annotator1: Optional[str], annotator2: Optional[str]
) -> Optional[str]:
    """Merge default annotator fields with first precedence and warning on disagreement."""
    return _merge_value(
        annotator1, annotator2, "Default annotator conflict", strict=False
    )


def _merge_metadata(meta1: Dict, meta2: Dict) -> Dict:
    """Create merged metadata."""
    version1 = meta1.get("version", "2.0")
    version2 = meta2.get("version", "2.0")
    assert (
        version1.split(".")[0] == version2.split(".")[0]
    ), f"Dataset versions must have the same major version: {version1} vs {version2}"

    def version_key(version):
        return [int(part) if part.isdigit() else 0 for part in version.split(".")]

    merged_metadata = {
        # (minor versions only add fields: the newer one describes both)
        "version": max(version1, version2, key=version_key),
        "created_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_name": _merge_name_or_description(
            meta1.get("dataset_name") or "Dataset1",
            meta2.get("dataset_name") or "Dataset2",
        ),
        "description": _merge_name_or_description(
            meta1.get("description"), meta2.get("description")
        ),
        "default_annotator": _merge_default_annotator(
            meta1.get("default_annotator"), meta2.get("default_annotator")
        ),
    }

    for key, value in meta1.items():
        if key not in merged_metadata:
            merged_metadata[key] = value

    # (the configs of the second dataset have the names of the first where they
    # are the same, and other names where they are not: see `_align_with_first`)
    configs = {
        **meta2.get("annotation_configs", {}),
        **meta1.get("annotation_configs", {}),
    }
    if configs:
        merged_metadata["annotation_configs"] = configs

    # Annotation settings (see `annotate_dataset`) only apply to the merged dataset
    # if both datasets were annotated with the same settings
    if meta1.get("annotation") != meta2.get("annotation"):
        merged_metadata.pop("annotation", None)
        logger.warning(
            "Datasets with different annotation settings (metadata.annotation) "
            f"merged: {meta1.get('annotation')} vs {meta2.get('annotation')}. The "
            "merged dataset's metadata has no annotation settings."
        )
    # API usage of the first dataset's annotation does not describe the merged
    # dataset (ff-model-comparison adds the usage of all merged files itself)
    merged_metadata.pop("annotation_usage", None)
    merged_metadata.pop("annotation_usage_per_file", None)

    # Drop None values returned by the individual merge calls
    return {k: v for k, v in merged_metadata.items() if v is not None}
