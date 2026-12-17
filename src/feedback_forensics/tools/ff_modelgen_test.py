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
    ],
)
def test_generation_temperature(model_name, expected):
    assert modelgen.generation_temperature(model_name) == expected
    params = modelgen._generation_params("live", 10000, model_name)
    assert params == {"api": "live", "max_tokens": 10000, "temperature": expected}
