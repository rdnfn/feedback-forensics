"""Tests of generation and annotation through the model-call router (fake
provider, no network): the full model comparison pipeline, and annotation
giving the same votes as without the router."""

import json

import pandas as pd
import pytest

import feedback_forensics.tools.ff_modelgen as modelgen
from feedback_forensics.annotation import annotate_dataset
from feedback_forensics.annotation.mock_api import mock_response
from feedback_forensics.annotation.testutils import (  # noqa: F401
    annotate_without_separate_prompt,
    make_pairs_df,
    mock_llm_server,
)
from feedback_forensics.data.operations import load_ap
from feedback_forensics.router import ModelProfile
from feedback_forensics.router import profiles as profiles_module
from feedback_forensics.router import router as router_module
from feedback_forensics.router import transports
from feedback_forensics.router.fakes import FakeProvider
from feedback_forensics.tools import ff_model_comparison

PROMPTS = [f"Prompt {i}: please explain topic {i}." for i in range(4)]
REFERENCE = "openrouter/mock/reference"
MODEL_X = "openrouter/mock/model-x"
MODEL_Y = "openrouter/mock/model-y"
ANNOTATOR = "openrouter/mock/annotator"
PRINCIPLES = [
    "Select the response that is more concise",
    "Select the response that is more friendly",
    "Select the response that uses more formal language",
]


def profile(model: str) -> ModelProfile:
    return ModelProfile(
        model=model,
        input_price=1.0,
        output_price=2.0,
        cache_read_multiplier=0.1,
        cache_write_multiplier_5m=1.25,
        cache_write_multiplier_1h=2.0,
        min_cacheable_tokens=50,
        max_breakpoints=4,
        batch_model=model + ":batch",
    )


class Profiles(dict):
    """A profile for every model."""

    def get(self, model, default=None):
        return profile(model.removeprefix("openrouter/"))


def text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(block["text"] for block in content)


def answer(request) -> str:
    """Annotation requests are answered like the mock annotator API, other
    requests with a generation."""
    messages = [
        {"role": m["role"], "content": text(m["content"])}
        for m in request.body["messages"]
    ]
    if request.model == ANNOTATOR:
        return mock_response(messages)[0]
    return f"{request.model} answers: {messages[-1]['content']}"


@pytest.fixture
def provider(monkeypatch):
    """A fake provider that every router sends to (no network)."""
    fake = FakeProvider(Profiles(), latency=0.0, batch_delay=0.0, answer=answer)
    monkeypatch.setattr(transports, "OpenRouterTransport", lambda: fake)
    monkeypatch.setattr(
        profiles_module,
        "fetch_profiles",
        lambda models: {m: profile(m) for m in models},
    )
    monkeypatch.setattr(router_module, "POLL_INTERVAL", 0)
    monkeypatch.setattr(
        "feedback_forensics.annotation.usage.get_openrouter_pricing", lambda model: None
    )
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return fake


def read_votes(output_dir) -> dict:
    df = pd.read_csv(output_dir / "results" / "040_votes_per_comparison.csv")
    return dict(zip(df["index"], df["votes"]))


@pytest.mark.parametrize("position_debias", [False, True])
def test_annotation_gives_the_same_votes_as_without_router(
    tmp_path, provider, mock_llm_server, position_debias
):
    make_pairs_df(8, seed="router").to_csv(tmp_path / "data.csv", index=False)
    kwargs = dict(position_debias=position_debias)
    mock_llm_server()
    annotate_without_separate_prompt(
        tmp_path / "data.csv",
        PRINCIPLES,
        model="openai/mock-annotator",
        output_dir=tmp_path / "live",
        **kwargs,
    )
    expected = read_votes(tmp_path / "live")

    def annotate(output_dir):
        return annotate_without_separate_prompt(
            tmp_path / "data.csv",
            PRINCIPLES,
            model=ANNOTATOR,
            output_dir=output_dir,
            router_store=tmp_path / "calls",
            **kwargs,
        )

    ap_path = annotate(tmp_path / "router")
    assert read_votes(tmp_path / "router") == expected
    assert "invalid" in str(expected)  # (the mock also gives unusable answers)
    num_requests = len(expected) * (2 if position_debias else 1)
    # Answers without valid vote are asked again (twice at most)
    assert num_requests < len(provider.sent) <= 3 * num_requests
    summary = json.loads(
        (tmp_path / "router" / "results" / "080_api_usage_summary.json").read_text()
    )
    assert summary["this_run"]["num_calls"] == num_requests
    assert summary["this_run"]["cost_usd"] > 0
    annotation = load_ap(ap_path)["metadata"]["annotation"]
    assert annotation["annotator_model"] == ANNOTATOR
    stored = (
        tmp_path / "calls" / "annotation" / "openrouter_mock_annotator" / "data.jsonl"
    )
    assert stored.exists()

    # Another output directory, same call store: usable answers are reused
    sent = len(provider.sent)
    annotate(tmp_path / "again")
    assert read_votes(tmp_path / "again") == expected
    assert len(provider.sent) - sent < num_requests


def test_annotation_with_separate_prompt(tmp_path, provider):
    make_pairs_df(6, with_prompt=True).to_csv(tmp_path / "data.csv", index=False)
    annotate_dataset(
        tmp_path / "data.csv",
        PRINCIPLES,
        model=ANNOTATOR,
        output_dir=tmp_path / "out",
        router_store=tmp_path / "calls",
    )
    assert len(read_votes(tmp_path / "out")) >= 6
    with pytest.raises(ValueError, match="either the batch API"):
        annotate_dataset(
            tmp_path / "data.csv",
            PRINCIPLES,
            model=ANNOTATOR,
            output_dir=tmp_path / "out",
            router_store=tmp_path / "calls",
            batch=True,
        )


def compare(output_path, models, **kwargs):
    return ff_model_comparison.compare_models(
        prompts=PROMPTS,
        model_names=[REFERENCE, *models],
        reference_models=[REFERENCE],
        output_path=str(output_path),
        annotator_model=ANNOTATOR,
        router_store=str(output_path / "calls"),
        **kwargs,
    )


@pytest.mark.parametrize("deadline", [None, 25 * 60])  # (minutes: time for a batch)
def test_model_comparison_through_the_router(tmp_path, provider, deadline):
    """Generation, pairwise datasets and annotation, with every call going
    through the router (live, or in batches when there is time)."""
    not_annotated = compare(tmp_path, [MODEL_X, MODEL_Y], router_deadline=deadline)
    assert not_annotated == {"pending": [], "failed": []}

    # Stage 1: generations, in the format of live and batch generation
    for model in (REFERENCE, MODEL_X, MODEL_Y):
        generations = modelgen.load_generations(str(tmp_path), model)
        assert list(generations["prompt"]) == PROMPTS
        assert list(generations["response"]) == [
            f"{model} answers: {p}" for p in PROMPTS
        ]
        assert generations["failure"].isna().all()
        record = generations.iloc[0]
        assert record["usage"]["input_tokens"] > 0
        assert record["generation_params"]["max_tokens"] == 10000
        assert record["generation_params"]["api"] == ("batch" if deadline else "live")
    # Stage 3: annotations of both models, and the combined dataset
    for name in ("openrouter_mock_model-x", "openrouter_mock_model-y"):
        ap = load_ap(tmp_path / "annotations" / f"{name}_ap.json")
        assert len(ap["comparisons"]) == len(PROMPTS)
        assert ap["metadata"]["annotation"]["annotator_model"] == ANNOTATOR
    combined = load_ap(
        tmp_path / "annotations" / ff_model_comparison.COMBINED_AP_FILENAME
    )
    assert len(combined["comparisons"]) == 2 * len(PROMPTS)
    usage = combined["metadata"]["annotation_usage"]
    assert usage["num_calls"] == 2 * len(PROMPTS) and usage["cost_usd"] > 0
    assert usage["num_failed_calls"] == 0

    # Every call went through the router and is in its call store
    store = tmp_path / "calls"
    files = sorted(
        str(f.relative_to(store))
        for f in store.rglob("*.jsonl")
        if ".router" not in f.parts and "pieces" not in f.parts
    )
    assert files == [
        "annotation/openrouter_mock_annotator/openrouter_mock_model-x.jsonl",
        "annotation/openrouter_mock_annotator/openrouter_mock_model-y.jsonl",
        "generation/openrouter_mock_model-x.jsonl",
        "generation/openrouter_mock_model-y.jsonl",
        "generation/openrouter_mock_reference.jsonl",
    ]
    num_generation = sum(
        len((store / f).read_text().splitlines()) for f in files if f.startswith("gen")
    )
    assert num_generation == 3 * len(PROMPTS)
    sent = len(provider.sent) + sum(len(s) for s in provider.submissions)
    assert sent >= num_generation + 2 * len(PROMPTS)
    if deadline:
        assert provider.submissions  # batches were used

    # Running again sends no generation and repeats no usable annotation
    before = len(provider.sent), len(provider.submissions)
    compare(tmp_path, [MODEL_X, MODEL_Y], router_deadline=deadline)
    assert (len(provider.sent), len(provider.submissions)) == before

    # A model added later: only its calls are sent
    compare(
        tmp_path,
        [MODEL_X, MODEL_Y, "openrouter/mock/model-z"],
        router_deadline=deadline,
    )
    new = provider.sent[before[0] :] + [
        k for s in provider.submissions[before[1] :] for k in s
    ]
    assert len(set(new)) >= 2 * len(PROMPTS)
    assert (tmp_path / "annotations" / "openrouter_mock_model-z_ap.json").exists()
    assert len(modelgen.load_generations(str(tmp_path), REFERENCE)) == len(PROMPTS)


def test_generation_failures_are_retried_on_the_next_run(tmp_path, provider):
    from feedback_forensics.router import TransportError

    prompts = PROMPTS[:3]
    args = (prompts, [MODEL_X], str(tmp_path), str(tmp_path / "calls"))
    modelgen.run_models_via_router(*args)
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == 3
    sent = len(provider.sent)
    more = prompts + ["A prompt that fails."]
    provider.live_errors = {key: [TransportError("bad", 400)] for key in ()}
    original = provider.send

    async def failing(request):
        if "fails" in text(request.body["messages"][0]["content"]):
            provider.sent.append(request.key)
            raise TransportError("bad request", 400)
        return await original(request)

    provider.send = failing
    modelgen.run_models_via_router(
        more, [MODEL_X], str(tmp_path), str(tmp_path / "calls")
    )
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == 3
    assert len(provider.sent) == sent + 1  # only the new prompt was sent
    provider.send = original
    modelgen.run_models_via_router(
        more, [MODEL_X], str(tmp_path), str(tmp_path / "calls")
    )
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == 4
