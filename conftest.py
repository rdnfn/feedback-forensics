"""Pytest options of the repository."""

import os

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--real-api",
        action="store_true",
        default=False,
        help="Also run the tests that make real (paid) API calls, marked "
        "`real_api`. Needs OPENROUTER_API_KEY. Off by default; can also be "
        "switched on with FF_REAL_API_TESTS=1.",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--real-api") or os.environ.get("FF_REAL_API_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="makes real API calls: run with --real-api")
    for item in items:
        if "real_api" in item.keywords:
            item.add_marker(skip)
