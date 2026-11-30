"""Helpers for annotation tests: fixtures (mock LLM server, log messages), test
data, expected votes."""

import contextlib
import itertools

import pandas as pd
import pytest
from loguru import logger

from feedback_forensics.annotation.mock_api import (
    FAIL_ONCE_RANGE,
    MALFORMED_RANGE,
    MARKDOWN_RANGE,
    MISSING,
    TRUNCATED_RANGE,
    MockLLMServer,
    _h,
    mock_vote_value,
    pair_key,
)
from feedback_forensics.annotation.voting import combine_position_votes

MOCK_MODEL = "openrouter/mock/annotator"


def mock_profile(model: str):
    """Profile of a mock model: no prompt cache, no batch variant."""
    from feedback_forensics.router import ModelProfile

    return ModelProfile(model=model, input_price=0.1, output_price=0.4)


@pytest.fixture
def mock_llm_server(monkeypatch, tmp_path):
    """Factory fixture: start a mock LLM server and send all calls of the
    model-call router to it (as if it were OpenRouter). The current directory
    is a temporary one, so that the default call store (`ff_cache`) is new."""
    import feedback_forensics.models.main as models_main
    from feedback_forensics.router import profiles as profiles_module
    from feedback_forensics.router import router as router_module

    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv(var.lower(), raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        profiles_module,
        "fetch_profiles",
        lambda models: {model: mock_profile(model) for model in models},
    )
    # No waiting before a failed call is sent again
    monkeypatch.setattr(router_module, "MAX_RETRY_WAIT", 0)
    monkeypatch.setattr(
        "feedback_forensics.annotation.usage.get_openrouter_pricing", lambda model: None
    )

    with contextlib.ExitStack() as stack:

        def start(**kwargs) -> MockLLMServer:
            server = stack.enter_context(MockLLMServer(**kwargs))
            monkeypatch.setattr(models_main, "OPENROUTER_API_BASE", server.base_url)
            monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
            return server

        yield start


@pytest.fixture
def log_messages():
    """(level, message) of everything logged (INFO and above) during the test."""
    messages = []
    handler_id = logger.add(
        lambda m: messages.append((m.record["level"].name, m.record["message"])),
        level="INFO",
    )
    yield messages
    logger.remove(handler_id)


def make_pairs_df(
    n: int,
    with_prompt: bool = False,
    with_preferred: bool = True,
    with_extra_columns: bool = False,
    seed: str = "",
) -> pd.DataFrame:
    """Create a synthetic pairwise dataset.

    Contains at least `n` rows. Further rows are added until every pair-level
    behaviour of the mock API (transient error, malformed, markdown-wrapped and
    truncated response) occurs at least once.
    """
    required_ranges = [
        FAIL_ONCE_RANGE,
        MALFORMED_RANGE,
        MARKDOWN_RANGE,
        TRUNCATED_RANGE,
    ]
    covered = set()
    rows = []
    for i in itertools.count():
        row = _make_row(i, with_prompt, with_preferred, with_extra_columns, seed)
        # texts as sent to the API (prompt merged into texts if available)
        texts = [
            (
                str(
                    [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row[col]},
                    ]
                )
                if with_prompt
                else row[col]
            )
            for col in ("text_a", "text_b")
        ]
        pair_behaviour = _h(pair_key(*texts)) % 100
        newly_covered = {
            j for j, r in enumerate(required_ranges) if pair_behaviour in r
        } - covered
        if i < n or newly_covered:
            rows.append(row)
            covered |= newly_covered
        if i >= n - 1 and len(covered) == len(required_ranges):
            break
    return pd.DataFrame(rows)


def _make_row(i, with_prompt, with_preferred, with_extra_columns, seed) -> dict:
    row = {
        "text_a": f"Response {seed}{i} from model A." + " More detail." * (i % 4),
        "text_b": f"Answer {seed}{i} by model B!" + " Extra." * (i % 3),
    }
    if with_prompt:
        row["prompt"] = f"Prompt number {seed}{i}: please explain."
    if with_preferred:
        row["preferred_text"] = "text_a" if (i * 7) % 3 else "text_b"
    if with_extra_columns:
        row["model_a"] = "model-x"
        row["model_b"] = f"model-{i % 2}"
        row["human_label"] = "text_b" if i % 5 else "text_a"
        row["topic"] = f"topic {i % 4}"
    return row


def expected_order_vote(
    principle: str,
    preferred: str,
    rejected: str,
    preferred_shown_first: bool,
    position_bias: bool = False,
):
    """Vote (relative to preferred) that a correct pipeline must derive from the mock."""
    if _h(pair_key(preferred, rejected)) % 100 in (
        *MALFORMED_RANGE,
        *MARKDOWN_RANGE,
        *TRUNCATED_RANGE,
    ):
        return "invalid"
    sample_a, sample_b = (
        (preferred, rejected) if preferred_shown_first else (rejected, preferred)
    )
    raw = mock_vote_value(principle, sample_a, sample_b, position_bias)
    if raw is MISSING or raw == "C":
        return "invalid"
    mapping = {"None": None, "Both": "Both", "neither": "Neither"}
    if raw in mapping:
        return mapping[raw]
    selected = sample_a if raw == "A" else sample_b
    return selected == preferred


def expected_vote(
    principle: str,
    preferred: str,
    rejected: str,
    position_debias: bool,
    position_bias: bool = False,
):
    """Expected final vote. Without position bias in the mock, order is irrelevant."""
    if position_debias:
        return combine_position_votes(
            expected_order_vote(principle, preferred, rejected, True, position_bias),
            expected_order_vote(principle, preferred, rejected, False, position_bias),
        )
    assert not position_bias, "Without debiasing, the vote depends on the random order."
    return expected_order_vote(principle, preferred, rejected, True)


def annotate_without_separate_prompt(*args, **kwargs):
    """`annotate_dataset` with the former annotation prompt (`without_separate_prompt`): for
    tests on data without prompts, and of behaviour unrelated to the prompt."""
    from feedback_forensics.annotation import annotate_dataset

    return annotate_dataset(*args, without_separate_prompt=True, **kwargs)
