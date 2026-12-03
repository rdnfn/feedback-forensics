"""Tests for merge operations module."""

import copy
from unittest.mock import patch

import pytest

from feedback_forensics.data.ap_format import check_annotated_pairs
from feedback_forensics.data.operations.merge import (
    merge_ap,
    _categorize_comparisons,
    _merge_single_comparison,
    _merge_metadata,
    _merge_value,
    _merge_dict,
)


@pytest.fixture
def sample_annotated_pairs_1():
    """First sample AnnotatedPairs dataset."""
    return {
        "metadata": {
            "version": "2.0",
            "dataset_name": "Dataset1",
            "default_annotator": "1262121b",
            "created_at": "2025-01-01T00:00:00Z",
        },
        "annotators": {
            "1262121b": {
                "name": "Human Annotator 1",
                "description": "Human annotator from dataset 1",
                "type": "human",
            },
            "bf731c7f": {
                "description": "Select the response that is more concise",
                "type": "principle",
            },
        },
        "comparisons": [
            {
                "id": "comp1",
                "prompt": "Explain AI",
                "response_a": {
                    "text": "AI is artificial intelligence",
                    "model": "model-1",
                },
                "response_b": {
                    "text": "Artificial intelligence (AI) refers to computer systems that can perform tasks typically requiring human intelligence",
                    "model": "model-2",
                },
                "annotations": {"1262121b": {"pref": "a"}, "bf731c7f": {"pref": "a"}},
                "metadata": {"index": "0"},
            },
            {
                "id": "comp2",
                "prompt": "What is ML?",
                "response_a": {"text": "Machine learning", "model": "model-1"},
                "response_b": {"text": "ML is a subset of AI", "model": "model-2"},
                "annotations": {"1262121b": {"pref": "b"}},
            },
        ],
    }


@pytest.fixture
def sample_annotated_pairs_2():
    """Second sample AnnotatedPairs dataset."""
    return {
        "metadata": {
            "version": "2.0",
            "dataset_name": "Dataset2",
            "default_annotator": "a1522ded",
            "created_at": "2025-01-02T00:00:00Z",
        },
        "annotators": {
            "a1522ded": {
                "name": "Human Annotator 2",
                "description": "Human annotator from dataset 2",
                "type": "human",
            },
            "9a1afb94": {
                "description": "Select the response that is more detailed",
                "type": "principle",
            },
        },
        "comparisons": [
            {
                "id": "comp1",
                "prompt": "Explain AI",
                "response_a": {
                    "text": "AI is artificial intelligence",
                    "model": "model-1",
                },
                "response_b": {
                    "text": "Artificial intelligence (AI) refers to computer systems that can perform tasks typically requiring human intelligence",
                    "model": "model-2",
                },
                "annotations": {"a1522ded": {"pref": "b"}, "9a1afb94": {"pref": "b"}},
            },
            {
                "id": "comp3",
                "prompt": "Define deep learning",
                "response_a": {
                    "text": "Deep learning is a type of ML",
                    "model": "model-1",
                },
                "response_b": {
                    "text": "Deep learning uses neural networks with multiple layers",
                    "model": "model-2",
                },
                "annotations": {"a1522ded": {"pref": "b"}},
            },
        ],
    }


class TestCategorizeComparisons:
    """Tests for _categorize_comparisons function."""

    def test_find_matches_with_ids(
        self, sample_annotated_pairs_1, sample_annotated_pairs_2
    ):
        """Test finding matches when comparisons have IDs."""
        comps1 = sample_annotated_pairs_1["comparisons"]
        comps2 = sample_annotated_pairs_2["comparisons"]

        paired, first_only, second_only = _categorize_comparisons(comps1, comps2)

        assert len(paired) == 1
        assert paired[0] == (0, 0)
        assert len(first_only) == 1
        assert first_only[0] == 1
        assert len(second_only) == 1
        assert second_only[0] == 1

    def test_find_matches_without_ids(self):
        """Test finding matches when comparisons don't have IDs (should generate them)."""
        comps1 = [
            {
                "prompt": "Test prompt",
                "response_a": {"text": "Response A"},
                "response_b": {"text": "Response B"},
            }
        ]
        comps2 = [
            {
                "prompt": "Test prompt",
                "response_a": {"text": "Response A"},
                "response_b": {"text": "Response B"},
            }
        ]

        paired, first_only, second_only = _categorize_comparisons(comps1, comps2)

        assert len(paired) == 1
        assert len(first_only) == 0
        assert len(second_only) == 0

        assert "id" in comps1[0]
        assert "id" in comps2[0]
        assert comps1[0]["id"] == comps2[0]["id"]


class TestMergeSingleComparison:
    """Tests for _merge_single_comparison function."""

    def test_merge_comparison_basic(self):
        """Test basic comparison merging."""
        comp1 = {
            "id": "test1",
            "prompt": "Test prompt",
            "response_a": {"text": "A1", "model": "model1"},
            "response_b": {"text": "B1", "model": "model2"},
            "annotations": {"ann1": {"pref": "a"}},
            "metadata": {"source": "first"},
        }
        comp2 = {
            "id": "test1",
            "response_a": {"text": "A1", "model": "model1"},
            "response_b": {"text": "B1", "model": "model2"},
            "annotations": {"ann2": {"pref": "b"}},
            "metadata": {"source": "second"},
        }

        merged = _merge_single_comparison(comp1, comp2)

        assert merged["id"] == "test1"
        assert merged["prompt"] == "Test prompt"
        assert merged["annotations"] == {"ann2": {"pref": "b"}, "ann1": {"pref": "a"}}
        assert merged["metadata"] == {"source": "first"}

    def test_merge_comparison_missing_fields(self):
        """Test merging when some fields are missing."""
        comp1 = {
            "id": "test1",
            "response_a": {"text": "A1"},
            "annotations": {"ann1": {"pref": "a"}},
        }
        comp2 = {
            "prompt": "Test prompt",
            "response_b": {"text": "B1"},
            "annotations": {"ann2": {"pref": "b"}},
        }

        merged = _merge_single_comparison(comp1, comp2)

        assert merged["id"] == "test1"
        assert merged["prompt"] == "Test prompt"
        assert merged["response_a"] == {"text": "A1"}
        assert merged["response_b"] == {"text": "B1"}
        assert merged["annotations"] == {"ann2": {"pref": "b"}, "ann1": {"pref": "a"}}

    def test_merge_prompt_conflict(self):
        """Test that conflicting prompts raise an error."""
        comp1 = {"id": "test1", "prompt": "What is AI?"}
        comp2 = {"id": "test1", "prompt": "What is ML?"}

        with pytest.raises(
            ValueError,
            match="Prompt conflict in comparison test1.*",
        ):
            _merge_single_comparison(comp1, comp2)

    def test_merge_response_text_conflict(self):
        """Test that conflicting response text raises an error."""
        comp1 = {
            "id": "test1",
            "response_a": {"text": "Text 1", "model": "model1"},
        }
        comp2 = {
            "id": "test1",
            "response_a": {"text": "Text 2", "model": "model1"},
        }

        with pytest.raises(
            ValueError,
            match='Conflicting value for "text" key in comparison test1 response_a.*',
        ):
            _merge_single_comparison(comp1, comp2)

    def test_merge_response_model_conflict(self):
        """Test that conflicting response models raise an error."""
        comp1 = {
            "id": "test1",
            "response_a": {"text": "Same text", "model": "model1"},
        }
        comp2 = {
            "id": "test1",
            "response_a": {"text": "Same text", "model": "model2"},
        }

        with pytest.raises(
            ValueError,
            match='Conflicting value for "model" key in comparison test1 response_a.*',
        ):
            _merge_single_comparison(comp1, comp2)

    @patch("feedback_forensics.data.operations.merge.logger")
    def test_merge_annotation_conflict(self, mock_logger):
        """Test that annotation conflicts log warnings but use first dataset."""
        comp1 = {
            "id": "test1",
            "annotations": {"shared_annotator": {"pref": "a"}},
        }
        comp2 = {
            "id": "test1",
            "annotations": {"shared_annotator": {"pref": "b"}},
        }

        merged = _merge_single_comparison(comp1, comp2)

        assert merged["annotations"]["shared_annotator"] == {"pref": "a"}
        mock_logger.warning.assert_called_with(
            "Conflicting value for \"shared_annotator\" key in comparison \"test1\" annotations: \"{'pref': 'a'}\" vs \"{'pref': 'b'}\", using first dataset value"
        )

    @patch("feedback_forensics.data.operations.merge.logger")
    def test_merge_metadata_conflict(self, mock_logger):
        """Test that metadata conflicts log warnings but use first dataset."""
        comp1 = {
            "id": "test1",
            "metadata": {"source": "dataset1"},
        }
        comp2 = {
            "id": "test1",
            "metadata": {"source": "dataset2"},
        }

        merged = _merge_single_comparison(comp1, comp2)

        assert merged["metadata"]["source"] == "dataset1"
        mock_logger.warning.assert_called_with(
            'Conflicting value for "source" key in comparison dictionary "test1": "dataset1" vs "dataset2", using first dataset value'
        )


class TestMergeMetadata:
    """Tests for _merge_metadata function."""

    def test_merge_metadata(self):
        """Test metadata merging."""
        meta1 = {
            "dataset_name": "Dataset A",
            "default_annotator": "1262121b",
            "custom_field": "value1",
        }
        meta2 = {
            "dataset_name": "Dataset B",
            "default_annotator": "a1522ded",
            "other_field": "value2",
        }

        merged = _merge_metadata(meta1, meta2)

        assert merged["version"] == "2.0"
        assert merged["dataset_name"] == "Merged: Dataset A + Dataset B"
        assert "description" not in merged
        assert merged["default_annotator"] == "1262121b"
        assert merged["custom_field"] == "value1"
        assert "created_at" in merged

    def test_merge_metadata_with_description(self):
        """Test metadata merging when datasets have descriptions."""
        meta1 = {
            "dataset_name": "Dataset A",
            "description": "First dataset description",
        }
        meta2 = {
            "dataset_name": "Dataset B",
        }

        merged = _merge_metadata(meta1, meta2)

        assert merged["description"] == "First dataset description"

        # Test merging different descriptions
        meta2["description"] = "Second dataset description"
        merged = _merge_metadata(meta1, meta2)
        assert (
            merged["description"]
            == "Merged: First dataset description + Second dataset description"
        )

    @patch("feedback_forensics.data.operations.merge.logger")
    def test_merge_metadata_annotation_settings(self, mock_logger):
        """Annotation settings (see `annotate_dataset`) are only kept if they are the
        same for both datasets: else they don't apply to the merged dataset."""
        settings = {"annotator_model": "openai/a", "position_debias": False}
        meta1 = {"dataset_name": "A", "annotation": settings}

        merged = _merge_metadata(meta1, {"dataset_name": "B", "annotation": settings})
        assert merged["annotation"] == settings
        mock_logger.warning.assert_not_called()

        for meta2 in [
            {"dataset_name": "B", "annotation": {**settings, "position_debias": True}},
            {"dataset_name": "B"},  # e.g. annotated by ICAI or not annotated
        ]:
            mock_logger.reset_mock()
            assert "annotation" not in _merge_metadata(meta1, meta2)
            assert "annotation" not in _merge_metadata(meta2, meta1)
            assert "annotation settings" in mock_logger.warning.call_args.args[0]

    def test_merge_metadata_drops_annotation_usage_of_former_format(self):
        """API usage not per annotation config (one summary, or per file) is
        ambiguous: it is not kept."""
        meta = {
            "dataset_name": "A",
            "annotation_usage": {"num_calls": 3},
            "annotation_usage_per_file": {"a_ap.json": {"num_calls": 3}},
        }
        for merged in (
            _merge_metadata(meta, {"dataset_name": "B"}),
            _merge_metadata(meta, meta),
        ):
            assert "annotation_usage" not in merged
            assert "annotation_usage_per_file" not in merged


class TestMergeAP:
    """Tests for merge_ap function (data-only merging)."""

    def test_merge_ap_basic(self, sample_annotated_pairs_1, sample_annotated_pairs_2):
        """Test basic merging of two datasets."""
        merged = merge_ap(sample_annotated_pairs_1, sample_annotated_pairs_2)

        assert "metadata" in merged
        assert "annotators" in merged
        assert "comparisons" in merged

        assert len(merged["annotators"]) == 4
        assert len(merged["comparisons"]) == 3

        merged_comp = next(c for c in merged["comparisons"] if c["id"] == "comp1")
        assert len(merged_comp["annotations"]) == 4

    def test_merge_ap_empty_datasets(self):
        """Test merging empty datasets."""
        empty1 = {
            "metadata": {"version": "2.0", "dataset_name": "Empty1"},
            "annotators": {},
            "comparisons": [],
        }
        empty2 = {
            "metadata": {"version": "2.0", "dataset_name": "Empty2"},
            "annotators": {},
            "comparisons": [],
        }

        merged = merge_ap(empty1, empty2)

        assert len(merged["annotators"]) == 0
        assert len(merged["comparisons"]) == 0
        assert "Empty1" in merged["metadata"]["dataset_name"]
        assert "Empty2" in merged["metadata"]["dataset_name"]

    def test_merge_ap_precedence(self):
        """Test that first dataset takes precedence in conflicts."""
        data1 = {
            "metadata": {"dataset_name": "First", "custom": "from_first"},
            "annotators": {"shared": {"type": "human"}},
            "comparisons": [],
        }
        data2 = {
            "metadata": {"dataset_name": "Second", "custom": "from_second"},
            "annotators": {"shared": {"type": "principle"}},
            "comparisons": [],
        }

        merged = merge_ap(data1, data2)

        assert merged["annotators"]["shared"]["type"] == "human"
        assert merged["metadata"]["custom"] == "from_first"

    def test_merge_ap_strict_validation_fails(self):
        """Test that merge fails with strict validation when core data conflicts."""
        data1 = {
            "metadata": {"dataset_name": "First"},
            "annotators": {},
            "comparisons": [
                {
                    "id": "comp1",
                    "prompt": "What is AI?",
                    "response_a": {"text": "AI is artificial intelligence"},
                    "response_b": {"text": "AI is machine learning"},
                    "annotations": {},
                }
            ],
        }
        data2 = {
            "metadata": {"dataset_name": "Second"},
            "annotators": {},
            "comparisons": [
                {
                    "id": "comp1",
                    "prompt": "What is ML?",
                    "response_a": {"text": "AI is artificial intelligence"},
                    "response_b": {"text": "AI is machine learning"},
                    "annotations": {},
                }
            ],
        }

        with pytest.raises(
            ValueError,
            match="Prompt conflict in comparison comp1.*",
        ):
            merge_ap(data1, data2)


class TestEdgeCases:
    """Tests for edge cases and error conditions."""

    def test_empty_datasets(self):
        """Test merging empty datasets."""
        empty1 = {
            "metadata": {"version": "2.0", "dataset_name": "Empty1"},
            "annotators": {},
            "comparisons": [],
        }
        empty2 = {
            "metadata": {"version": "2.0", "dataset_name": "Empty2"},
            "annotators": {},
            "comparisons": [],
        }

        result = merge_ap(empty1, empty2)

        assert len(result["annotators"]) == 0
        assert len(result["comparisons"]) == 0
        assert "Empty1" in result["metadata"]["dataset_name"]
        assert "Empty2" in result["metadata"]["dataset_name"]

    def test_missing_metadata_fields(self):
        """Test handling of missing metadata fields."""
        meta1 = {}
        meta2 = {"dataset_name": "Dataset2"}

        merged = _merge_metadata(meta1, meta2)

        assert merged["version"] == "2.0"
        assert "Dataset1" in merged["dataset_name"]
        assert "Dataset2" in merged["dataset_name"]


class TestGenericMergeFunctions:
    """Tests for generic _merge_value and _merge_dict functions."""

    def test_merge_value_strict_vs_non_strict(self):
        """Test _merge_value behavior with strict parameter."""
        with pytest.raises(ValueError, match="test context: 'value1' vs 'value2'.*"):
            _merge_value("value1", "value2", "test context", strict=True)

        with patch("feedback_forensics.data.operations.merge.logger") as mock_logger:
            result = _merge_value("value1", "value2", "test context", strict=False)
            assert result == "value1"
            mock_logger.warning.assert_called_with(
                "test context: 'value1' vs 'value2', using first dataset value"
            )

    def test_merge_dict_strict_vs_non_strict(self):
        """Test _merge_dict behavior with strict parameter."""
        dict1 = {"key": "value1"}
        dict2 = {"key": "value2"}

        with pytest.raises(
            ValueError,
            match='Conflicting value for "key" key in test: "value1" vs "value2".*',
        ):
            _merge_dict(dict1, dict2, "test", strict=True)

        with patch("feedback_forensics.data.operations.merge.logger") as mock_logger:
            result = _merge_dict(dict1, dict2, "test", strict=False)
            assert result == {"key": "value1"}
            mock_logger.warning.assert_called_with(
                'Conflicting value for "key" key in test: "value1" vs "value2", using first dataset value'
            )


HAIKU = {"annotator_model": "haiku", "prompt_version": "v2"}
GEMINI = {"annotator_model": "gemini", "prompt_version": "v2"}
VERBOSE = "Select the response that is more verbose"
WARM = "Select the response that is warmer"


def _dataset(default_id, configs, annotators, annotations, version="2.1"):
    """A dataset with one comparison (the same in every dataset)."""
    return {
        "metadata": {
            "version": version,
            "dataset_name": "d",
            "default_annotator": default_id,
            **({"annotation_configs": configs} if configs else {}),
        },
        "annotators": {
            default_id: {
                "name": "preferred_text",
                "description": "Default",
                "type": "unknown",
            },
            **annotators,
        },
        "comparisons": [
            {
                "id": "c1",
                "prompt": "p",
                "response_a": {"text": "a"},
                "response_b": {"text": "b"},
                "annotations": {default_id: {"pref": "a"}, **annotations},
            }
        ],
    }


def _principle(description, config=None, name=None):
    annotator = {"description": description, "type": "principle"}
    if name is not None:
        annotator["name"] = name
    if config is not None:
        annotator["config"] = config
    return annotator


def test_annotators_matched_by_content_not_id():
    """Ids only need to be unique within a file: the same annotator can have
    different ids in two files, and two annotators the same id."""
    first = _dataset(
        "preferred_text-1",
        {"config1": HAIKU},
        {
            "verbosity-config1-1": _principle(VERBOSE, "config1", "Verbosity"),
            "x-1": _principle(WARM, "config1"),
        },
        {"verbosity-config1-1": {"pref": "a"}, "x-1": {"pref": "b"}},
    )
    second = _dataset(
        "default",  # other id, same annotator
        # The settings of "config1" under another name, and other settings under
        # the name "config1"
        {"mine": HAIKU, "config1": GEMINI},
        {
            # same annotator as in the first dataset (same description and settings)
            "x-1": _principle(VERBOSE, "mine"),
            # same description, other settings: another annotator
            "verbosity-config1-1": _principle(VERBOSE, "config1"),
        },
        {"x-1": {"pref": "a"}, "verbosity-config1-1": {"pref": "b"}},
    )
    original = repr(second)
    merged = merge_ap(first, second)
    assert repr(second) == original  # not changed in place

    assert merged["metadata"]["annotation_configs"] == {
        "config1": HAIKU,
        "config1-v2": GEMINI,
    }
    assert merged["metadata"]["default_annotator"] == "preferred_text-1"
    assert merged["annotators"] == {
        "preferred_text-1": first["annotators"]["preferred_text-1"],
        "verbosity-config1-1": _principle(VERBOSE, "config1", "Verbosity"),
        "x-1": _principle(WARM, "config1"),
        "verbosity-config1-1-v2": _principle(VERBOSE, "config1-v2"),
    }
    assert merged["comparisons"][0]["annotations"] == {
        "preferred_text-1": {"pref": "a"},
        "verbosity-config1-1": {"pref": "a"},
        "x-1": {"pref": "b"},
        "verbosity-config1-1-v2": {"pref": "b"},
    }


def test_merge_of_minor_versions_and_hash_ids():
    """Files of format 2.0 (ids are hashes of the description, no configs) merge
    as before, also with a file of a newer minor version."""
    old = _dataset("ba751e7b", None, {"11bb8171": _principle(VERBOSE)}, {}, "2.0")
    old["comparisons"][0]["annotations"]["11bb8171"] = {"pref": "a"}
    new = _dataset(
        "ba751e7b",
        None,
        {"11bb8171": _principle(VERBOSE, name="Verbosity"), "w-1": _principle(WARM)},
        {"11bb8171": {"pref": "a"}, "w-1": {"pref": "b"}},
    )
    for first, second in ((old, new), (new, old)):
        merged = merge_ap(first, second)
        assert merged["metadata"]["version"] == "2.1"
        assert set(merged["annotators"]) == {"ba751e7b", "11bb8171", "w-1"}
        # (a field that only one of them has is kept)
        assert merged["annotators"]["11bb8171"]["name"] == "Verbosity"
        assert set(merged["comparisons"][0]["annotations"]) == set(merged["annotators"])
    with pytest.raises(AssertionError, match="major version"):
        merge_ap(old, _dataset("ba751e7b", None, {}, {}, "3.0"))


def test_settings_of_format_2_0_are_a_config_when_merging():
    """A 2.0 file with annotation settings and a 2.1 file whose config has the
    same settings: their principle annotators are the same, in either order."""
    old = _dataset("ba751e7b", None, {"11bb8171": _principle(VERBOSE)}, {}, "2.0")
    old["metadata"]["annotation"] = dict(HAIKU)
    old["comparisons"][0]["annotations"]["11bb8171"] = {"pref": "a"}
    new = _dataset(
        "preferred_text",
        {"haiku": HAIKU},
        {"verbosity-haiku": _principle(VERBOSE, "haiku", "Verbosity")},
        {"verbosity-haiku": {"pref": "a"}},
    )
    old_before = repr(old)
    for first, second in ((old, new), (new, old)):
        merged = merge_ap(first, second)
        assert len(merged["annotators"]) == 2
        assert len(merged["comparisons"][0]["annotations"]) == 2
        assert list(merged["metadata"]["annotation_configs"].values()) == [HAIKU]
        assert "annotation" not in merged["metadata"]
        (principle,) = [
            a for a in merged["annotators"].values() if a["type"] == "principle"
        ]
        assert principle["config"] in merged["metadata"]["annotation_configs"]
        assert principle["name"] == "Verbosity"
    assert repr(old) == old_before  # not changed in place

    # Other settings: another annotator
    old["metadata"]["annotation"] = dict(GEMINI)
    assert len(merge_ap(old, new)["annotators"]) == 3


def test_comparisons_with_other_ids_are_paired_by_content():
    """The id of a comparison covers its prompt since format 2.1. A file
    annotated with the former prompt (prompt only in the metadata, id without
    it) and one with the prompt in its `prompt` field pair by content."""
    from feedback_forensics.data.ap_format import hash_comparison

    responses = [({"text": "Yes."}, {"text": "Yes, it is."})] * 2 + [
        ({"text": "No."}, {"text": "Never."})
    ]
    prompts = ["Is 2 even?", "Is 4 even?", "Is 3 even?"]

    def dataset(new_format, annotator):
        comparisons = []
        for (response_a, response_b), prompt in zip(responses, prompts):
            comparisons.append(
                {
                    "id": hash_comparison(
                        response_a, response_b, prompt if new_format else None
                    ),
                    "prompt": prompt if new_format else None,
                    "response_a": response_a,
                    "response_b": response_b,
                    "annotations": {"d": {"pref": "a"}, annotator: {"pref": "b"}},
                    **({} if new_format else {"metadata": {"prompt": prompt}}),
                }
            )
        return {
            "metadata": {
                "version": "2.1" if new_format else "2.0",
                "dataset_name": "d",
                "default_annotator": "d",
            },
            "annotators": {
                "d": {"name": "preferred_text", "description": "D", "type": "unknown"},
                annotator: _principle(f"Select {annotator}"),
            },
            "comparisons": comparisons,
        }

    old, new = dataset(False, "x"), dataset(True, "y")
    # (in the old file, the first two comparisons even share an id)
    assert old["comparisons"][0]["id"] == old["comparisons"][1]["id"]
    for first, second in ((new, old), (old, new)):
        merged = merge_ap(first, second)
        by_prompt = {c["prompt"]: c for c in merged["comparisons"]}
        assert set(by_prompt) == set(prompts) and len(merged["comparisons"]) == 3
        for prompt, comparison in by_prompt.items():
            assert set(comparison["annotations"]) == {"d", "x", "y"}
            # The id by content, as format 2.1
            assert comparison["id"] == hash_comparison(
                comparison["response_a"], comparison["response_b"], prompt
            )


def _usage_summary(num_calls, cost_usd):
    return {
        "num_calls": num_calls,
        "input_tokens": 10 * num_calls,
        "cost_usd": cost_usd,
        "num_calls_with_cost": num_calls,
        "cost_complete": True,
        "list_price_cost_usd": None,
    }


def test_annotation_usage_is_merged_per_config():
    """The API usage of the annotation is kept per annotation config, in the
    dataset's metadata (summed where both datasets have a config) and in the
    metadata of each comparison (the first dataset's where both have it)."""
    first = _dataset(
        "default",
        {"config1": HAIKU},
        {"v-1": _principle(VERBOSE, "config1")},
        {"v-1": {"pref": "a"}},
    )
    first["metadata"]["annotation_usage"] = {"config1": _usage_summary(2, 0.5)}
    first["comparisons"][0]["metadata"] = {
        "annotation": {"usage": {"config1": {"calls": 2, "cost_usd": 0.5}}}
    }
    second = _dataset(
        "default",
        # (the settings of "config1" under another name, other settings under
        # the name "config1")
        {"mine": HAIKU, "config1": GEMINI},
        {"v-1": _principle(VERBOSE, "mine"), "w-1": _principle(WARM, "config1")},
        {"v-1": {"pref": "a"}, "w-1": {"pref": "b"}},
    )
    second["metadata"]["annotation_usage"] = {
        "mine": _usage_summary(3, 1.0),
        "config1": _usage_summary(1, 0.25),
    }
    second["comparisons"][0]["metadata"] = {
        "topic": "x",
        "annotation": {
            "usage": {
                "mine": {"calls": 3, "cost_usd": 1.0},
                "config1": {"calls": 1, "cost_usd": 0.25},
            }
        },
    }
    for dataset in (first, second):
        dataset["metadata"]["available_metadata_keys_per_comparison"] = ["topic"]

    with patch("feedback_forensics.data.operations.merge.logger") as mock_logger:
        merged = merge_ap(first, second)
    assert merged["metadata"]["annotation_configs"] == {
        "config1": HAIKU,
        "config1-v2": GEMINI,
    }
    # Both datasets have annotations of the comparison with the config: summed
    # as two annotation runs, with a warning (it could be the same run twice)
    (warning,) = [call.args[0] for call in mock_logger.warning.call_args_list]
    assert "'config1'" in warning and "counted twice" in warning
    usage = merged["metadata"]["annotation_usage"]
    assert list(usage) == ["config1", "config1-v2"]
    assert usage["config1"]["num_calls"] == 5
    assert usage["config1"]["num_annotation_runs"] == 2
    assert usage["config1"]["cost_usd"] == 1.5
    assert usage["config1"]["cost_complete"] is True
    assert usage["config1-v2"] == _usage_summary(1, 0.25)
    assert merged["comparisons"][0]["metadata"] == {
        "topic": "x",
        "annotation": {
            "usage": {
                "config1-v2": {"calls": 1, "cost_usd": 0.25},
                "config1": {"calls": 2, "cost_usd": 0.5},
            }
        },
    }
    assert check_annotated_pairs(merged) == []

    # Merging the result again adds up the runs
    third = copy.deepcopy(first)
    usage = merge_ap(merged, third)["metadata"]["annotation_usage"]
    assert usage["config1"]["num_annotation_runs"] == 3
    assert usage["config1"]["num_calls"] == 7

    # A dataset with the config, but without its usage: totals incomplete
    del third["metadata"]["annotation_usage"]
    usage = merge_ap(merged, third)["metadata"]["annotation_usage"]
    assert usage["config1"]["num_annotation_runs_without_usage"] == 1
    assert usage["config1"]["cost_complete"] is False

    # No warning if the datasets have no comparison in common
    third["comparisons"][0]["response_a"] = {"text": "another response"}
    third["comparisons"][0].pop("id", None)
    third["metadata"]["annotation_usage"] = {"config1": _usage_summary(2, 0.5)}
    with patch("feedback_forensics.data.operations.merge.logger") as mock_logger:
        usage = merge_ap(merged, third)["metadata"]["annotation_usage"]
    assert usage["config1"]["num_calls"] == 7
    mock_logger.warning.assert_not_called()
