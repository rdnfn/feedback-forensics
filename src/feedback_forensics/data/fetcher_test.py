"""
Tests for the dataset fetching module.
"""

import subprocess

import pytest

from feedback_forensics.data import fetcher


def _stub_git(monkeypatch, calls, returncode=0):
    """Record every subprocess call and pretend git-lfs is installed."""

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if returncode:
            raise subprocess.CalledProcessError(returncode, args)
        return subprocess.CompletedProcess(args, returncode)

    monkeypatch.setattr(fetcher.subprocess, "run", run)
    monkeypatch.setattr(fetcher.shutil, "which", lambda name: "/usr/bin/" + name)


def test_clone_repo_passes_the_url_as_one_argument(tmp_path, monkeypatch):
    """git receives the clone command as argv, not as a line handed to a shell."""
    calls = []
    _stub_git(monkeypatch, calls)

    assert fetcher.clone_repo(
        "octocat", "hello-world", tmp_path, provider="example.com"
    )

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ["git", "clone", "https://example.com/octocat/hello-world.git"]
    assert "shell" not in kwargs
    assert kwargs["cwd"] == tmp_path


def test_clone_repo_does_not_execute_a_metacharacter(tmp_path, monkeypatch):
    """A shell metacharacter in a name stays part of the URL."""
    calls = []
    _stub_git(monkeypatch, calls)
    marker = tmp_path / "executed"
    payload = f"x;touch {marker};#"

    fetcher.clone_repo(payload, "repo", tmp_path, provider="example.com")

    args, _ = calls[0]
    assert args[2] == f"https://example.com/{payload}/repo.git"
    assert not marker.exists()


def test_clone_repo_reports_a_failed_git_run(tmp_path, monkeypatch):
    """check=True still turns a git failure into a False return value."""
    calls = []
    _stub_git(monkeypatch, calls, returncode=128)

    assert fetcher.clone_repo("octocat", "hello-world", tmp_path) is False
    assert len(calls) == 1


def test_clone_repo_skips_an_existing_checkout(tmp_path, monkeypatch):
    """An already cloned repository costs no subprocess at all."""
    calls = []
    _stub_git(monkeypatch, calls)
    (tmp_path / "hello-world").mkdir()

    assert fetcher.clone_repo("octocat", "hello-world", tmp_path) is True
    assert calls == []
