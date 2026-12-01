"""
Tests for the data handler module.
"""

import pytest
import pandas as pd
from pathlib import Path

from feedback_forensics.data.handler import (
    DatasetHandler,
    _get_annotator_df_col_names,
)


class TestDatasetHandler:
    """Test class for the DatasetHandler module."""

    def test_init_empty(self):
        """Test initialization with empty parameters."""
        handler = DatasetHandler()

        assert handler.cache is None
        assert handler.avail_datasets is None
        assert handler.col_handlers == {}

    def test_init_with_params(self):
        """Test initialization with provided parameters."""
        cache = {}
        avail_datasets = {"test": object()}

        handler = DatasetHandler(cache=cache, avail_datasets=avail_datasets)

        assert handler.cache is cache
        assert handler.avail_datasets is avail_datasets

    def test_add_data_from_name(self):
        """Test error when avail_datasets is not provided."""
        handler = DatasetHandler()

        with pytest.raises(AssertionError):
            handler.add_data_from_name("test_dataset")

    def test_load_data_from_paths(self, setup_test_data):
        """Test loading data from file paths."""
        test_dir = setup_test_data
        handler = DatasetHandler(cache={})

        # Instead of loading multiple paths, we'll add a single path with a specific name
        path_name = "test_data"
        handler.add_data_from_path(test_dir, name=path_name)

        # Verify loading worked by checking if a handler was created with our name
        col_handler = handler.get_col_handler(path_name)
        assert col_handler is not None
        assert "comparison_id" in col_handler.df.columns
        assert "text_a" in col_handler.df.columns
        assert "text_b" in col_handler.df.columns

    def test_add_data_from_path(self, setup_annotated_pairs_json):
        """Test loading data from AnnotatedPairs JSON."""
        json_file = setup_annotated_pairs_json
        handler = DatasetHandler()

        # Use a custom name for the added data
        custom_name = "test_annotated_pairs"
        handler.add_data_from_path(json_file, custom_name)

        # Verify data loaded correctly using the custom name
        col_handler = handler.get_col_handler(custom_name)
        assert col_handler is not None

        # Verify columns are present and they match the fixture data
        df = col_handler.df
        annotator_metadata = col_handler.annotator_metadata

        assert "ba751e7b" in df.columns  # key of the default annotator
        assert "2f45a6d0" in df.columns  # principle annotator
        assert "435cef52" in df.columns  # principle annotator
        assert len(annotator_metadata) == 3


def test_get_annotator_df_col_names():
    """Test getting column names of annotators from visible names."""
    annotator_visible_names = ["Annotator 1", "Annotator 2", "Annotator 3"]
    votes_dicts = {
        "dataset1": {
            "annotator_metadata": {
                "col1": {"annotator_visible_name": "Annotator 1"},
                "col2": {"annotator_visible_name": "Annotator 2"},
                "col3": {"annotator_visible_name": "Annotator 3"},
            }
        },
        "dataset2": {
            "annotator_metadata": {
                "col1": {"annotator_visible_name": "Annotator 1"},
                "col2": {"annotator_visible_name": "Annotator 2"},
                # Annotator 3 missing from dataset2
            }
        },
    }

    result = _get_annotator_df_col_names(annotator_visible_names, votes_dicts)

    # Should only include annotators present in all datasets
    assert len(result) == 2
    assert "col1" in result
    assert "col2" in result
    assert "col3" not in result


def test_datasets_of_both_formats_can_be_compared(tmp_path):
    """A dataset of format 2.0 (hash ids, annotation settings in the metadata)
    and one of format 2.1 (readable ids, annotation config) with the same
    principles: the principles are the same annotators in the app, also if they
    were annotated with other settings."""
    import json

    from feedback_forensics.data.ap_format import create_annotated_pairs, hash_string

    principles = {
        0: "Select the response that is more verbose",
        1: "Select the response that is more polite",
    }
    settings = {"annotator_model": "openrouter/anthropic/claude-sonnet-4-5"}

    def dataset(seed, config):
        df = pd.DataFrame(
            [
                dict(
                    text_a=f"A{seed}{i} long text",
                    text_b=f"B{seed}{i}",
                    preferred_text="text_a" if i % 2 else "text_b",
                )
                for i in range(6)
            ]
        )
        votes = {i: {0: bool(i % 3), 1: None if i % 2 else False} for i in range(6)}
        return create_annotated_pairs(
            df, f"data {seed}", principles, votes, annotation_config=config
        )

    old = dataset("x", None)
    ids = {}
    for annotator_id, annotator in old["annotators"].items():
        del annotator["config"]
        ids[annotator_id] = hash_string(annotator["description"])
    old["annotators"] = {ids[k]: v for k, v in old["annotators"].items()}
    for comparison in old["comparisons"]:
        comparison["annotations"] = {
            ids[k]: v for k, v in comparison["annotations"].items()
        }
    old["metadata"].update(
        default_annotator=ids[old["metadata"]["default_annotator"]],
        version="2.0",
        annotation=settings,
    )
    datasets = {
        "old": old,
        "new": dataset("y", settings),
        "other settings": dataset("z", {**settings, "reasoning_effort": "low"}),
    }
    paths = {}
    for name, data in datasets.items():
        paths[name] = tmp_path / f"{name.replace(' ', '_')}_ap.json"
        paths[name].write_text(json.dumps(data), encoding="utf-8")

    for order in (["old", "new", "other settings"], ["other settings", "new", "old"]):
        handler = DatasetHandler()
        for name in order:
            handler.add_data_from_path(paths[name], name)
        names = handler.get_available_annotator_visible_names()
        principle_names = [name for name in names if "is more" in name]
        assert len(principle_names) == 2 and len(names) == 3
        handler.set_annotator_rows(principle_names)
        reference = handler.first_handler.reference_annotator_col
        handler.set_annotator_cols(
            [handler.first_handler.get_annotator_visible_name(reference)]
        )
        metrics = handler.get_annotator_metrics()
        assert len(metrics) == 3  # one per dataset
