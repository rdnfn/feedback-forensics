"""The call store: raw answers on disk, in a layout that can be uploaded as part
of a dataset and read without this code (see `STORE_README`)."""

import hashlib
import json
import os
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from loguru import logger

from feedback_forensics.router.datatypes import Call, Message, Params, Result, Usage
from feedback_forensics.router.wire import split_pieces

ORIGIN_ROUTER, ORIGIN_MIGRATED = "router", "migrated"
DEFAULT_TASK = "calls"
DEFAULT_STORE = "ff_cache"  # in the current directory
MAX_PIECES_FILE_BYTES = 64 * 1024 * 1024

STORE_README = """\
# Call store

Raw answers of LLM calls, written by the model-call router of Feedback Forensics
(`feedback_forensics.router`). Everything is JSON Lines (UTF-8, one JSON object
per line) and can be read without that code.

```
README.md                    this file
pieces/part-000.jsonl        each distinct piece of prompt text, once
<task>/<model>.jsonl         one line per call, e.g. generation/<model>.jsonl
<task>/<model>/<group>.jsonl ... or, for calls added with a group, e.g.
                             annotation/<annotator>/<annotated model>.jsonl
failures/<task>/...          attempts without usable answer, in files named
                             like those of the calls
```

`<task>` and `<group>` are chosen by the caller (`Router.add(calls, task=...,
group=...)`), `<model>` is the model of the call. In file names, every run of
characters other than letters, digits, `.`, `_` and `-` is replaced by `_`.
A directory `.router/` may also be present: working state of the router. The
batches under way and the plan of an unfinished run are kept in the repository,
so that a run can be continued from another clone; the lock and the log of call
states are left out (`.gitignore`). It holds no answers of calls, except batch
results that could not be read or matched no call of their batch, kept as
received (`.router/unmatched/`). `.gitattributes`
marks the JSON Lines files for git LFS.

## Pieces (`pieces/part-*.jsonl`)

`{"hash": ..., "text": ...}`: `hash` is the SHA-256 (hex) of `text` (UTF-8).
Prompts are stored as pieces so that text shared by many calls is stored once.

## Calls

Fields of a line:

- `key`: identifies the call. SHA-256 (hex) of the UTF-8 JSON, with sorted keys,
  no spaces after `,` and `:`, and non-ASCII characters not escaped, of
  `{"messages": [[role, text], ...], "model": model, "params": params}`, with
  `"seed": seed` added if the seed is not 1.
  Numbers are written as Python's `json` module writes them: `temperature` is a
  float and always has a decimal point (0 is written as `0.0`), `max_tokens` is
  an integer. It does not depend on how the prompt is cut into pieces.
- `task`, `group`: as given by the caller (`group` may be null).
- `model`: e.g. `openrouter/<provider>/<model>`.
- `params`: `max_tokens`, `reasoning_effort`, `temperature` (null: provider default).
- `seed`: tells several answers to the same prompt apart (1 unless the caller
  asked for more than one). It is part of the key and is not sent to the provider.
- `messages`: the prompt, `[{"role": ..., "pieces": [hash, ...]}, ...]`. The text
  of a message is the texts of its pieces joined (without separator). Pieces
  end where a message ends and where the router placed a cache breakpoint.
- `tag`: the caller's data for the call, as given.
- `text`: the answer. `finish_reason`: as reported by the provider.
- `usage`: `input_tokens` (including `cached_tokens`, read from the provider's
  prompt cache, and `cache_write_tokens`, written to it), `output_tokens`
  (including `reasoning_tokens`), `cost_usd` (as reported by the provider);
  null where not reported.
- `route`: how the answer was obtained, `live` or `batch` (null: not known).
- `batch_id`: id of the batch (null for live calls).
- `provider`: the provider that served the call, if reported.
- `provider_model`: the model id the provider reported in its answer (for an
  alias, the model behind it), if reported.
- `created`: when the answer was received (ISO 8601).
- `origin`: `router`, or `migrated` (converted from files written before the
  router existed).

If a key appears on more than one line (in one file or in several), the line
with the latest `created` is the answer in use (the later line if they are
equal).

## Failed attempts (`failures/`)

One line per attempt that gave no usable answer: `key`, `task`, `group`, `model`,
`attempt` (1 for the first attempt of a run), `route`, `reason` (`error`: the
call failed, see `error`; `rejected`: the caller's check found the answer
unusable, e.g. it could not be parsed), and for rejected answers `text`,
`finish_reason` and `usage` (they were paid for), `batch_id`, `provider`,
`created`. A call can have failed attempts and an answer. Answers are stored as received, never parsed. A file whose last line is
incomplete (an interrupted write) is valid up to that line.
"""


RESERVED_NAMES = ("pieces", "failures")  # directories that hold no calls
LFS_POINTER = "version https://git-lfs"


class StoreError(RuntimeError):
    """The store cannot be read."""


def piece_hash(text: str) -> str:
    # (lone surrogates, which UTF-8 cannot encode, are hashed as they are)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def safe_name(name: str) -> str:
    """Name of a file or directory for a task, model or group."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).lstrip(".")
    if not name:
        raise ValueError("Empty name for a store file.")
    return name


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _time(record: dict) -> float:
    """When an answer was received (seconds; 0 if not known). Times without
    time zone are taken as UTC."""
    try:
        created = datetime.fromisoformat(record["created"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return created.timestamp()


def _drop_incomplete_last_line(path: Path) -> None:
    """Remove a last line without line end (left by an interrupted write)."""
    with open(path, "rb+") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size == 0:
            return
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        # Find the end of the last complete line
        position, last_line_end = size, 0
        while position > 0:
            step = min(65536, position)
            position -= step
            f.seek(position)
            found = f.read(step).rfind(b"\n")
            if found >= 0:
                last_line_end = position + found + 1
                break
        logger.warning(f"Removing an incomplete last line from {path}.")
        f.truncate(last_line_end)


def _append(path: Path, lines: list[str]) -> None:
    """Append complete lines and make sure they are on disk."""
    # Characters that UTF-8 cannot encode (lone surrogates, which a provider
    # may return) are written as JSON escapes: no answer is lost to them
    with open(path, "a", encoding="utf-8", errors="backslashreplace") as f:
        f.write("".join(line + "\n" for line in lines))
        f.flush()
        os.fsync(f.fileno())


class Store:
    """Answers by call key.

    One process writes to a store at a time (the router holds a lock while it
    runs). Every write appends complete lines and is flushed to disk before the
    call counts as answered; the pieces of a call are written before its line.
    Opening a store only reads: a last line without line end (an interrupted
    write, or a write under way in another process) is ignored, and removed
    only by `repair`, before this object first writes.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        for name, content in (
            ("README.md", STORE_README),
            # For a store kept in a git repository (e.g. of a Hugging Face
            # dataset): large files go to LFS. Of the working state, the
            # batches under way and the plan are kept (another machine can
            # then continue), the lock and the log of call states are not.
            (".gitignore", ".router/lock\n.router/state.jsonl\n"),
            (".gitattributes", "*.jsonl filter=lfs diff=lfs merge=lfs -text\n"),
        ):
            if not (self.path / name).exists():
                (self.path / name).write_text(content, encoding="utf-8")
        self._pieces_dir = self.path / "pieces"
        self._pieces_dir.mkdir(exist_ok=True)
        self._repaired = False
        self._load()

    def _load(self) -> None:
        self._piece_hashes: set[str] = set()
        self._pieces_file = self._pieces_dir / "part-000.jsonl"
        for file in sorted(self._pieces_dir.glob("part-*.jsonl")):
            self._pieces_file = file
            with open(file, encoding="utf-8") as f:
                for line in f:
                    # Lines start with '{"hash": "<64 characters>"'
                    self._check_not_pointer(file, line)
                    if line.endswith("\n"):
                        self._piece_hashes.add(line[10:74])
        self._records: dict[str, dict] = {}
        self._failures: dict[str, list[dict]] = {}
        for file in sorted(self.path.glob("failures/**/*.jsonl")):
            with open(file, encoding="utf-8") as f:
                for line in f:
                    try:
                        failure = json.loads(line) if line.endswith("\n") else None
                        if failure is not None:
                            self._failures.setdefault(failure["key"], []).append(
                                failure
                            )
                    except (ValueError, KeyError, TypeError):
                        self._check_not_pointer(file, line)
        for file in self.call_files():
            with open(file, encoding="utf-8") as f:
                for line in f:
                    if not line.endswith("\n"):
                        continue  # incomplete last line
                    self._check_not_pointer(file, line)
                    try:
                        record = json.loads(line)
                        current = self._records.get(record["key"])
                    except (ValueError, KeyError, TypeError):
                        logger.warning(f"Skipping malformed line in {file}.")
                        continue
                    # The latest answer of a call is the one in use, whichever
                    # file it is in
                    if current is None or _time(record) >= _time(current):
                        self._records[record["key"]] = record

    @staticmethod
    def _check_not_pointer(file: Path, line: str) -> None:
        if line.startswith(LFS_POINTER):
            raise StoreError(
                f"{file} is a git LFS pointer, not the file itself: fetch the "
                "files of the store first (`git lfs pull`)."
            )

    def repair(self) -> None:
        """Remove last lines without line end (left by interrupted writes).
        Only to be called by the process that may write to the store."""
        files = (
            sorted(self._pieces_dir.glob("part-*.jsonl"))
            + self.call_files()
            + sorted(self.path.glob("failures/**/*.jsonl"))
        )
        for file in files:
            _drop_incomplete_last_line(file)
        self._repaired = True

    def reload(self) -> None:
        """Repair the files and read them again (e.g. after another process
        wrote to the store). Only for the process that may write to it."""
        self.repair()
        self._load()

    def call_files(self) -> list[Path]:
        """The files with calls (everything but pieces and working state)."""
        return sorted(
            file
            for file in self.path.rglob("*.jsonl")
            if file.relative_to(self.path).parts[0]
            not in ("pieces", "failures", ".router")
        )

    def file_for(
        self, call: Call, task: str = DEFAULT_TASK, group=None, failures=False
    ) -> Path:
        """`<task>/<model>.jsonl`, or `<task>/<model>/<group>.jsonl` with a group
        (below `failures/` for the file of the failed attempts)."""
        if safe_name(task) in RESERVED_NAMES:
            raise ValueError(f"'{task}' cannot be used as a task name.")
        directory = self.path / ("failures" if failures else "") / safe_name(task)
        if group is None:
            return directory / (safe_name(call.model) + ".jsonl")
        return directory / safe_name(call.model) / (safe_name(group) + ".jsonl")

    def __contains__(self, key: str) -> bool:
        return key in self._records

    def __len__(self) -> int:
        return len(self._records)

    def keys(self) -> Iterator[str]:
        return iter(self._records)

    def record(self, key: str) -> dict | None:
        """The stored line of a call (None if it has no answer)."""
        return self._records.get(key)

    def result(self, key: str, tag: Any = None, route: str = "store") -> Result | None:
        """The stored answer of a call (None if it has none)."""
        record = self._records.get(key)
        if record is None:
            return None
        return Result(
            key=key,
            tag=tag,
            text=record.get("text"),
            finish_reason=record.get("finish_reason"),
            usage=Usage(**(record.get("usage") or {})),
            route=route,
        )

    def put(
        self,
        call: Call,
        result: Result,
        task: str = DEFAULT_TASK,
        group: str | None = None,
        breakpoints=(),
        origin: str = ORIGIN_ROUTER,
        batch_id: str | None = None,
        provider: str | None = None,
        created: str | None = None,
        provider_model: str | None = None,
    ) -> dict:
        """Store the answer of a call (replaces an earlier answer of the call)."""
        if result.error is not None or result.text is None:
            raise ValueError("Only answers are stored, not failed calls.")
        file = self.file_for(call, task, group)
        if not self._repaired:
            self.repair()
        messages, new_pieces, new_hashes = [], [], set()
        for message, pieces in zip(call.messages, split_pieces(call, breakpoints)):
            hashes = []
            for text, _ in pieces:
                digest = piece_hash(text)
                hashes.append(digest)
                if digest not in self._piece_hashes and digest not in new_hashes:
                    new_hashes.add(digest)
                    new_pieces.append(
                        json.dumps({"hash": digest, "text": text}, ensure_ascii=False)
                    )
            messages.append({"role": message.role, "pieces": hashes})
        if new_pieces:
            if (
                self._pieces_file.exists()
                and self._pieces_file.stat().st_size > MAX_PIECES_FILE_BYTES
            ):
                number = int(self._pieces_file.stem.split("-")[1]) + 1
                self._pieces_file = self._pieces_dir / f"part-{number:03d}.jsonl"
            _append(self._pieces_file, new_pieces)
            # (only now: if the write failed, they are written with a later call)
            self._piece_hashes |= new_hashes

        record = {
            "key": call.key,
            "task": task,
            "group": group,
            "model": call.model,
            "params": call.params.as_dict(),
            "seed": call.seed,
            "messages": messages,
            "tag": call.tag,
            "text": result.text,
            "finish_reason": result.finish_reason,
            "usage": asdict(result.usage),
            "route": result.route if result.route in ("live", "batch") else None,
            "batch_id": batch_id,
            "provider": provider,
            "provider_model": provider_model,
            "created": created or _now(),
            "origin": origin,
        }
        file.parent.mkdir(parents=True, exist_ok=True)
        _append(file, [json.dumps(record, ensure_ascii=False, default=str)])
        self._records[call.key] = record
        return record

    def call(self, key: str) -> Call | None:
        """The call of a stored answer, rebuilt from its pieces."""
        record = self._records.get(key)
        if record is None:
            return None
        needed = {h for m in record["messages"] for h in m["pieces"]}
        texts = {}
        for file in sorted(self._pieces_dir.glob("part-*.jsonl")):
            with open(file, encoding="utf-8") as f:
                for line in f:
                    if line.endswith("\n") and line[10:74] in needed:
                        texts[line[10:74]] = json.loads(line)["text"]
        return Call(
            model=record["model"],
            messages=tuple(
                Message(m["role"], "".join(texts[h] for h in m["pieces"]))
                for m in record["messages"]
            ),
            params=Params(**record["params"]),
            tag=record.get("tag"),
            seed=record.get("seed", 1),
        )

    def failures(self, key: str) -> list[dict]:
        """The failed attempts recorded for a call (oldest first)."""
        return list(self._failures.get(key, ()))

    def put_failure(
        self,
        call: Call,
        reason: str,
        task: str = DEFAULT_TASK,
        group: str | None = None,
        attempt: int = 1,
        lane: str | None = None,
        error: str | None = None,
        result: Result | None = None,
        batch_id: str | None = None,
        provider: str | None = None,
    ) -> dict:
        """Record an attempt that gave no usable answer: the call failed
        (`reason` "error"), or its answer was rejected by the caller's check
        (`reason` "rejected", with the answer in `result`: it was paid for)."""
        file = self.file_for(call, task, group, failures=True)
        if not self._repaired:
            self.repair()
        failure = {
            "key": call.key,
            "task": task,
            "group": group,
            "model": call.model,
            "attempt": attempt,
            "route": lane,
            "reason": reason,
            "error": error,
            "text": result.text if result is not None else None,
            "finish_reason": result.finish_reason if result is not None else None,
            "usage": asdict(result.usage) if result is not None else None,
            "batch_id": batch_id,
            "provider": provider,
            "created": _now(),
        }
        file.parent.mkdir(parents=True, exist_ok=True)
        _append(file, [json.dumps(failure, ensure_ascii=False, default=str)])
        self._failures.setdefault(call.key, []).append(failure)
        return failure
