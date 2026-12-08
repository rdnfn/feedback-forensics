"""Tests of generation and annotation with the fake provider of the model-call
router (no network): the full model comparison pipeline, with live calls and
with batches."""

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

import feedback_forensics.tools.ff_modelgen as modelgen
from feedback_forensics.data.ap_format import get_annotation_settings
from feedback_forensics.annotation import annotate_dataset
from feedback_forensics.annotation.mock_api import mock_response
from feedback_forensics.annotation.testutils import make_pairs_df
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
DONE = {"pending": [], "failed": [], "pending_models": []}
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


def test_annotation(tmp_path, provider, monkeypatch):
    """Annotation of one dataset: the answers are kept in `ff_cache` in the
    current directory by default, and reused by later runs."""
    monkeypatch.chdir(tmp_path)
    # (data for which the mock annotator also gives answers without valid vote)
    make_pairs_df(8, seed="router").to_csv(tmp_path / "data.csv", index=False)

    def annotate(output_dir, **kwargs):
        annotate_dataset(
            tmp_path / "data.csv",
            PRINCIPLES,
            ANNOTATOR,
            output_dir,
            prompt_version="v1",
            **kwargs,
        )
        return read_votes(output_dir)

    votes = annotate(tmp_path / "out")
    num_requests = len(votes)
    stored = tmp_path / "ff_cache" / "annotation" / "openrouter_mock_annotator"
    assert (stored / "data.jsonl").exists()
    # Every request once, and once more those answered without valid vote
    num_asked_again = len(provider.sent) - num_requests
    assert 0 < num_asked_again < num_requests
    assert len(set(provider.sent)) == num_requests
    # Another output directory: only the requests without usable answer are
    # sent (and, as in every run, asked once more)
    sent = len(provider.sent)
    assert annotate(tmp_path / "again") == votes
    assert len(provider.sent) - sent == 2 * num_asked_again
    assert len(set(provider.sent[sent:])) == num_asked_again
    # Another cache seed: everything is asked again, and both answers are kept
    sent = len(provider.sent)
    assert annotate(tmp_path / "seed2", cache_seed=2) == votes
    assert len(provider.sent) - sent == num_requests + num_asked_again
    lines = (stored / "data.jsonl").read_text().splitlines()
    assert sorted({json.loads(line)["seed"] for line in lines}) == [1, 2]
    # Another call store
    sent = len(provider.sent)
    annotate(tmp_path / "other", cache_dir=tmp_path / "elsewhere")
    assert len(provider.sent) - sent == num_requests + num_asked_again
    assert (tmp_path / "elsewhere" / "annotation").exists()


def compare(output_path, models, **kwargs):
    return ff_model_comparison.compare_models(
        prompts=PROMPTS,
        model_names=[REFERENCE, *models],
        reference_models=[REFERENCE],
        output_path=str(output_path),
        annotator_model=ANNOTATOR,
        **kwargs,
    )


@pytest.mark.parametrize("deadline", [None, 25 * 60])  # (minutes: time for a batch)
def test_model_comparison_through_the_router(tmp_path, provider, deadline):
    """Generation, pairwise datasets and annotation, with every call going
    through the router (live, or in batches when there is time)."""
    not_annotated = compare(
        tmp_path, [MODEL_X, MODEL_Y], deadline=deadline, combine=True
    )
    assert not_annotated == DONE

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
        assert get_annotation_settings(ap)["annotator_model"] == ANNOTATOR
    combined = load_ap(
        tmp_path / "annotations" / ff_model_comparison.COMBINED_AP_FILENAME
    )
    assert len(combined["comparisons"]) == 2 * len(PROMPTS)
    (usage,) = combined["metadata"]["annotation_usage"].values()
    # (answers without valid vote are asked again, once)
    assert usage["num_calls"] >= 2 * len(PROMPTS) and usage["cost_usd"] > 0
    assert usage["num_failed_calls"] == 0

    # Every call went through the router and is in its call store
    # ... which is kept with the data by default
    store = tmp_path / "ff_cache"
    files = sorted(
        str(f.relative_to(store))
        for f in store.rglob("*.jsonl")
        if not {".router", "pieces", "failures"} & set(f.parts)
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
    sent = provider.sent + [k for s in provider.submissions for k in s]
    # (answers without valid vote are asked again: counted once here)
    assert len(set(sent)) == num_generation + 2 * len(PROMPTS)
    if deadline:
        assert provider.submissions  # batches were used

    # Running again sends no generation and repeats no usable annotation
    before = len(provider.sent), len(provider.submissions)
    compare(tmp_path, [MODEL_X, MODEL_Y], deadline=deadline)
    assert (len(provider.sent), len(provider.submissions)) == before

    # A model added later: only its calls are sent
    compare(
        tmp_path,
        [MODEL_X, MODEL_Y, "openrouter/mock/model-z"],
        deadline=deadline,
    )
    new = provider.sent[before[0] :] + [
        k for s in provider.submissions[before[1] :] for k in s
    ]
    assert len(set(new)) == 2 * len(PROMPTS)  # its generations and annotations
    assert (tmp_path / "annotations" / "openrouter_mock_model-z_ap.json").exists()
    assert len(modelgen.load_generations(str(tmp_path), REFERENCE)) == len(PROMPTS)


def test_generation_failures_are_retried_on_the_next_run(tmp_path, provider):
    from feedback_forensics.router import TransportError

    prompts = PROMPTS[:3]
    cache = dict(cache_dir=str(tmp_path / "calls"))
    modelgen.generate(prompts, [MODEL_X], str(tmp_path), **cache)
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == 3
    sent = len(provider.sent)
    more = prompts + ["A prompt that fails."]
    original = provider.send

    async def failing(request):
        if "fails" in text(request.body["messages"][0]["content"]):
            provider.sent.append(request.key)
            raise TransportError("bad request", 400)
        return await original(request)

    provider.send = failing
    modelgen.generate(more, [MODEL_X], str(tmp_path), **cache)
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == 3
    assert len(provider.sent) == sent + 1  # only the new prompt was sent
    provider.send = original
    modelgen.generate(more, [MODEL_X], str(tmp_path), **cache)
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == 4


def test_snapshot_models_are_frozen_after_their_date(tmp_path, provider):
    """A snapshot dated today is generated for (live, though the deadline would
    allow batches), one dated another day is not; other models are not affected."""
    today = datetime.now(timezone.utc).date().isoformat()
    current, frozen = f"{MODEL_X}@{today}", f"{MODEL_X}@2026-01-01"
    output = str(tmp_path)
    pending = modelgen.generate(
        PROMPTS,
        [frozen, current, MODEL_Y],
        output,
        cache_dir=str(tmp_path / "calls"),
        deadline=1500,
        max_wait=1500,
    )
    assert pending == []
    assert {r.model for r in provider.requests} == {current}
    # (the requests of the model without label went in a batch)
    assert sum(map(len, provider.submissions)) == len(PROMPTS)
    assert not modelgen.get_generations_file(output, frozen).exists()
    assert modelgen.get_generations_file(output, current).name == (
        f"openrouter_mock_model-x@{today}.jsonl"
    )
    generations = modelgen.load_generations(output, current)
    assert len(generations) == len(PROMPTS)
    assert set(generations["provider_model"]) == {"mock/model-x"}
    assert len(modelgen.load_generations(output, MODEL_Y)) == len(PROMPTS)


def test_model_comparison_continues_when_batches_were_pending(tmp_path, provider):
    """Batches are submitted and not waited for (`max_wait` 0): the next runs
    collect them and go on, first with generation, then with annotation."""
    provider.batch_delay = 3600.0  # (seconds, real time: never ends in the test)
    kwargs = dict(deadline=25 * 60, max_wait=0)
    # The reference model is still generating: nothing is compared yet
    result = compare(tmp_path, [MODEL_X], **kwargs)
    assert result == {**DONE, "pending_models": [REFERENCE, MODEL_X]}
    assert [len(s) for s in provider.submissions] == [4, 4]

    def finish_batches():
        for batch in provider.batches.values():
            batch["ready"] = 0.0

    finish_batches()
    not_annotated = compare(tmp_path, [MODEL_X], **kwargs)
    # Generations collected, annotation calls submitted: pending
    assert not_annotated == {**DONE, "pending": ["openrouter_mock_model-x.csv"]}
    assert len(provider.submissions) == 3 and provider.sent == []
    assert not list((tmp_path / "annotations").glob("*.json"))

    finish_batches()
    provider.batch_delay = 0.0
    assert compare(tmp_path, [MODEL_X], **kwargs) == DONE
    assert (tmp_path / "annotations" / "openrouter_mock_model-x_ap.json").exists()
    assert len(modelgen.load_generations(str(tmp_path), MODEL_X)) == len(PROMPTS)
