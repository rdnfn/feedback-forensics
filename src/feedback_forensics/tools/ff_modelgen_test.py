"""Tests of generation helpers (reading generations, failures, usage) and of
OpenRouter request errors. Generation itself goes through the model-call
router: see `ff_router_pipeline_test.py`."""

import json

import pytest

import feedback_forensics.tools.ff_model_comparison as model_comparison
import feedback_forensics.tools.ff_modelgen as modelgen
from feedback_forensics.models import openrouter

MODEL = "openrouter/openai/gpt-6-sol"
OPENROUTER_USAGE = {
    "prompt_tokens": 12,
    "completion_tokens": 300,
    "completion_tokens_details": {"reasoning_tokens": 250},
    "cost": 0.0042,
}
EXPECTED_USAGE = {
    "input_tokens": 12,
    "output_tokens": 300,
    "reasoning_tokens": 250,
    "cost_usd": 0.0042,
}
NO_USAGE = dict.fromkeys(EXPECTED_USAGE)
KEY_LIMIT_RESPONSE = json.dumps(
    {
        "error": {
            "message": "Key limit exceeded (total limit). $409.73 of $250.00 used",
            "code": 403,
            "metadata": {
                "limit_source": "openrouter_key_limit",
                "limit_usd": 250,
                "spend_usd": 409.730414405,
            },
        }
    }
)


def test_post_not_retried_on_server_error(monkeypatch):
    calls = []

    class Response:
        status_code, ok, text = 502, False, "bad gateway"

    def fake_request(method, url, **kwargs):
        calls.append(method)
        return Response()

    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(openrouter.requests, "request", fake_request)
    monkeypatch.setattr(openrouter.time, "sleep", lambda s: None)
    with pytest.raises(openrouter.OpenRouterError):
        openrouter.openrouter_request("POST", "/batches", json={})
    assert calls == ["POST"]
    with pytest.raises(openrouter.OpenRouterError):
        openrouter.openrouter_request("GET", "/batches/x")
    assert calls.count("GET") == 5


@pytest.mark.parametrize(
    "response, finish_reason, expected",
    [
        ("text", "stop", None),
        ("text", None, None),  # some providers report no finish reason
        ("partial", "length", "length"),
        ("", "length", "length"),
        ("text", "error", "error"),
        ("text", "content_filter", "content_filter"),
        ("text", "tool_calls", "tool_calls"),
        ("", "stop", "empty"),
        ("  \n ", None, "empty"),
        (None, "stop", "empty"),
    ],
)
def test_get_failure(response, finish_reason, expected):
    live = {"response_metadata": {"finish_reason": finish_reason}}
    batch = {"choices": [{"finish_reason": finish_reason}]}
    assert modelgen.get_failure(response, live) == expected
    assert modelgen.get_failure(response, batch) == expected


def test_load_generations_derives_failure_for_old_records(tmp_path):
    output_file = modelgen.get_generations_file(tmp_path, MODEL)
    output_file.parent.mkdir(parents=True)
    # old records have no 'failure' field
    records = [
        {
            "prompt": "a",
            "response": "x",
            "full_response": {"response_metadata": {"finish_reason": "stop"}},
        },
        {
            "prompt": "b",
            "response": "",
            "full_response": {"response_metadata": {"finish_reason": "length"}},
        },
    ]
    output_file.write_text("".join(json.dumps(r) + "\n" for r in records))
    generations = modelgen.load_generations(tmp_path, MODEL)
    assert generations["failure"].tolist() == [None, "length"]


def test_pairwise_skips_failed_generations(tmp_path):
    import pandas as pd

    def gens(rows):
        return pd.DataFrame(
            [
                {"prompt": p, "prompt_id": p, "response": r, "failure": f}
                for p, r, f in rows
            ]
        )

    ref = "openrouter/openai/gpt-4o"
    generations = {
        ref: gens(
            [
                ("ok", "ref ok", None),
                ("model cut off", "ref ok", None),
                ("ref cut off", "ref partial", "length"),  # kept: non-empty
                ("ref empty", "", "length"),  # skipped
            ]
        ),
        MODEL: gens(
            [
                ("ok", "model ok", None),
                ("model cut off", "model partial", "length"),  # skipped
                ("ref cut off", "model ok", None),
                ("ref empty", "model ok", None),
                ("ref missing", "model ok", None),  # skipped
            ]
        ),
    }
    model_comparison.create_pairwise_datasets(
        [MODEL, ref], [ref], generations, tmp_path
    )
    df = pd.read_csv(tmp_path / f"{MODEL.replace('/', '_')}.csv")
    assert df["prompt"].tolist() == ["ok", "ref cut off"]


@pytest.mark.parametrize(
    "full_response, expected",
    [
        # live (LangChain message) and batch (chat completion) via OpenRouter
        ({"response_metadata": {"token_usage": OPENROUTER_USAGE}}, EXPECTED_USAGE),
        ({"choices": [], "usage": OPENROUTER_USAGE}, EXPECTED_USAGE),
        # cost not reported (e.g. older generations), no reasoning details
        (
            {"usage": {"prompt_tokens": 1, "completion_tokens": 2}},
            {**NO_USAGE, "input_tokens": 1, "output_tokens": 2},
        ),
        # e.g. Anthropic API via LangChain: only LangChain's usage metadata
        (
            {
                "response_metadata": {"usage": {"input_tokens": 5}},
                "usage_metadata": {
                    "input_tokens": 5,
                    "output_tokens": 7,
                    "output_token_details": {"reasoning": 3},
                },
            },
            {**NO_USAGE, "input_tokens": 5, "output_tokens": 7, "reasoning_tokens": 3},
        ),
        ({"choices": []}, NO_USAGE),
    ],
)
def test_get_usage(full_response, expected):
    assert modelgen.get_usage(full_response) == expected


def _fake_response(monkeypatch, status_code: int, text: str):
    class Response:
        ok = False

    Response.status_code, Response.text = status_code, text
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(openrouter.requests, "request", lambda *a, **k: Response())


@pytest.mark.parametrize(
    "status_code, text, expected",
    [
        (403, KEY_LIMIT_RESPONSE, ["$409.73 used of $250.00 limit", "settings/keys"]),
        # Without metadata, the original message is shown
        (
            403,
            '{"error": {"message": "Key limit exceeded (total limit)."}}',
            ["Key limit exceeded (total limit).", "settings/keys"],
        ),
        (
            402,
            '{"error": {"message": "Insufficient credits"}}',
            ["Insufficient credits", "settings/credits"],
        ),
        (401, '{"error": {"message": "No auth"}}', ["No auth", "OPENROUTER_API_KEY"]),
    ],
)
def test_account_errors_are_legible(monkeypatch, status_code, text, expected):
    """Key and account problems state the problem and how to fix it."""
    _fake_response(monkeypatch, status_code, text)
    with pytest.raises(openrouter.OpenRouterAccountError) as exc_info:
        openrouter.openrouter_request("POST", "/batches", json={})
    assert exc_info.value.status_code == status_code
    for part in expected + ["To fix:"]:
        assert part in str(exc_info.value)


@pytest.mark.parametrize(
    "status_code, text, expected",
    [
        # OpenRouter's message instead of raw JSON, fix only if known
        (
            403,
            '{"error": {"message": "Forbidden"}}',
            "OpenRouter API error 403: Forbidden",
        ),
        (400, "<html>\n  oops</html>", "OpenRouter API error 400: <html> oops</html>"),
        (400, "x" * 400, "OpenRouter API error 400: " + "x" * 300 + "..."),
        (400, "", "OpenRouter API error 400: (empty response)"),
        (
            404,
            '{"error": {"message": "No such model"}}',
            "OpenRouter API error 404: No such model\nTo fix: check that the model",
        ),
        (
            429,
            '{"error": {"message": "Slow down"}}',
            "OpenRouter API error 429: Slow down\nTo fix: rate limit still hit",
        ),
        (502, "bad gateway", "OpenRouter API error 502: bad gateway\nTo fix: likely"),
        # the provider's own message, which OpenRouter passes on in metadata.raw
        (
            400,
            json.dumps(
                {
                    "error": {
                        "message": "Provider returned error",
                        "code": 400,
                        "metadata": {
                            "raw": json.dumps(
                                {
                                    "object": "error",
                                    "message": "temperature is controlled by "
                                    "reasoning_effort for this model",
                                }
                            ),
                            "provider_name": "Mistral",
                        },
                    }
                }
            ),
            "OpenRouter API error 400: Provider returned error (Mistral: "
            "temperature is controlled by reasoning_effort for this model)",
        ),
        (
            400,
            '{"error": {"message": "Provider returned error", '
            '"metadata": {"raw": "upstream   said no"}}}',
            "OpenRouter API error 400: Provider returned error (upstream said no)",
        ),
    ],
)
def test_other_errors_are_legible(monkeypatch, status_code, text, expected):
    _fake_response(monkeypatch, status_code, text)
    monkeypatch.setattr(openrouter.time, "sleep", lambda s: None)
    with pytest.raises(openrouter.OpenRouterError) as exc_info:
        openrouter.openrouter_request("POST", "/batches", json={})
    assert not isinstance(exc_info.value, openrouter.OpenRouterAccountError)
    assert exc_info.value.status_code == status_code
    assert str(exc_info.value).startswith(expected)
    if status_code in (400, 403):
        assert str(exc_info.value) == expected


@pytest.mark.parametrize(
    "model_name, expected",
    [
        ("openrouter/openai/gpt-4o-2024-11-20", 0.0),
        ("openrouter/mistralai/mistral-large-4-0", 0.0),
        # Mistral 5 models refuse any temperature: the provider's default is used
        ("openrouter/mistralai/mistral-5-flash", None),
        ("openrouter/mistralai/mistral-5-nano", None),
        ("mistralai/mistral-5-nano", None),
        # only the models listed by full name: other versions may differ
        ("openrouter/mistralai/mistral-5-small", 0.0),
        ("openrouter/mistralai/mistral-5-flash-lite", 0.0),
        # a snapshot is sent to the model without its label
        ("openrouter/mistralai/mistral-5-flash@2026-12-17", None),
    ],
)
def test_generation_temperature(model_name, expected):
    assert modelgen.generation_temperature(model_name) == expected
    params = modelgen._generation_params("live", 10000, model_name)
    assert params == {"api": "live", "max_tokens": 10000, "temperature": expected}


@pytest.mark.parametrize("deadline", [None, 25 * 60])  # live and batch lane
def test_generations_without_temperature(tmp_path, monkeypatch, deadline):
    """The requests of a model that refuses a temperature have none, those of
    other models temperature 0; earlier failed attempts at temperature 0 do not
    get in the way, and answers are collected again from the store without
    being sent again."""
    from feedback_forensics.router import profiles as profiles_module
    from feedback_forensics.router import router as router_module
    from feedback_forensics.router import ModelProfile, transports
    from feedback_forensics.router.datatypes import Call, Message, Params
    from feedback_forensics.router.fakes import FakeProvider
    from feedback_forensics.router.store import Store

    prompts = [f"Prompt {i}" for i in range(3)]
    flash, other = "openrouter/mistralai/mistral-5-flash", "openrouter/mock/model-x"

    def profile(model):
        return ModelProfile(
            model=model, input_price=1.0, output_price=2.0,
            cache_read_multiplier=0.1, cache_write_multiplier_5m=1.25,
            cache_write_multiplier_1h=2.0, min_cacheable_tokens=50,
            max_breakpoints=4, batch_model=model + ":batch",
        )  # fmt: skip

    class Profiles(dict):
        def get(self, model, default=None):
            return profile(model.removeprefix("openrouter/"))

    sent = []

    def answer(request):
        sent.append((request.model, dict(request.body)))
        return "ok " + request.body["messages"][-1]["content"]

    fake = FakeProvider(Profiles(), latency=0.0, batch_delay=0.0, answer=answer)
    monkeypatch.setattr(transports, "OpenRouterTransport", lambda: fake)
    monkeypatch.setattr(
        profiles_module, "fetch_profiles", lambda models: {m: profile(m) for m in models}
    )
    monkeypatch.setattr(router_module, "POLL_INTERVAL", 0)

    store = tmp_path / "cache"
    for prompt in prompts:  # failed attempts of an earlier run, at temperature 0
        old = Call(flash, (Message("user", prompt),), Params(10000, temperature=0.0))
        Store(store).put_failure(
            old, "error", task="generation", attempt=1, lane="live", error="400"
        )

    def run():
        return modelgen.generate(
            prompts, [flash, other], str(tmp_path), cache_dir=str(store), deadline=deadline
        )

    assert run() == []
    assert len(sent) == 6
    for model, body in sent:
        if "mistral-5-flash" in model:
            assert "temperature" not in body, body
        else:
            assert body["temperature"] == 0.0
    records = [
        json.loads(line)
        for line in open(modelgen.get_generations_file(str(tmp_path), flash))
    ]
    assert len(records) == 3
    for record in records:
        assert record["failure"] is None
        assert record["generation_params"] == {
            "api": "batch" if deadline else "live",
            "max_tokens": 10000,
            "temperature": None,
        }
        assert Store(store).call(record["router_key"]).params.temperature is None

    # run again, and again without the generations file: nothing is sent
    run()
    modelgen.get_generations_file(str(tmp_path), flash).unlink()
    run()
    assert len(sent) == 6
    assert len(modelgen.load_generations(str(tmp_path), flash)) == 3
