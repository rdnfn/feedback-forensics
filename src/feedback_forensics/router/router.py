"""The router: queue calls, run them at the lowest cost, collect the answers.

See the package README. This module resolves calls against the store, asks the
planner for a plan and executes it; it knows nothing about what the calls are
for.

Working state is kept in `<store>/.router/`:

- `state.jsonl`: the state of every call before and after sending (a log).
- `batches.json`: the batches under way. An entry is written before a batch is
  submitted and removed once its results are stored, so a batch is never
  submitted twice, and a batch whose submission response was lost is found
  again (see `feedback_forensics.models.openrouter`).
- `plan.json`: how the calls of an unfinished run are sent (without their
  text), so that running again continues the same plan.
- `unmatched/<batch id>.json`: batch results that match no queued call or
  cannot be read, kept as received: no paid result is lost.
- `profiles.json`: cache hit rates observed in batches, per model.
"""

import asyncio
from dataclasses import replace
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from filelock import FileLock, Timeout
from loguru import logger

from feedback_forensics.models.openrouter import get_result_body, write_json_atomic
from feedback_forensics.router.layout import check_layout as _check_layout
from feedback_forensics.router.profiles import (
    as_profile_map,
    get_profile,
    model_id,
    with_observation,
)
from feedback_forensics.router.store import DEFAULT_STORE, DEFAULT_TASK, Store
from feedback_forensics.router.strategies import STRATEGIES, make_plan, plain_cost
from feedback_forensics.router.transports import (
    AccountError,
    BatchNotFound,
    Request,
    Transport,
    TransportError,
)
from feedback_forensics.router.datatypes import (
    ANY_SETTINGS,
    BATCH,
    LIVE,
    TTL_1H,
    Call,
    LayoutReport,
    Message,
    Plan,
    Policy,
    Result,
    RunReport,
    Stage,
    Step,
    Usage,
)
from feedback_forensics.router.wire import build_body, parse_completion

# Requests per batch (more are split into several batches): not a limit
# verified with OpenRouter, chosen to keep the size of submissions manageable.
MAX_REQUESTS_PER_BATCH = 10_000
# Size of the requests of a batch (as JSON, with escaped non-ASCII characters):
# OpenRouter rejects a batch input above 200 MB (error 413)
MAX_BATCH_BYTES = 150_000_000
POLL_INTERVAL = 60  # Seconds between status checks of pending batches
MAX_RETRY_WAIT = 60  # Seconds, upper bound of the wait before a retry
# Requests of a batch without usable answer are repeated on the live lane only
# if they are at most this share of the batch's requests (see `_save_batch_results`)
MAX_LIVE_REPEAT_SHARE = 0.2


class RouterBusyError(RuntimeError):
    """Another run is using the store (it could send the same calls)."""


class Router:
    """Gets a set of LLM calls answered at the lowest cost.

    Queue all calls with `add`, `run` once, then `collect` the results.

    Args:
        store: Directory of the call store (or a `Store`). Default: `ff_cache`
            in the current directory.
        strategy: Name of a registered strategy (see
            `feedback_forensics.router.strategies`).
        profiles: Model profiles (mapping or list). Default: the profiles in
            `feedback_forensics.router.profiles.DEFAULT_PROFILES`.
        transport: How requests are sent. Default: OpenRouter.
    """

    def __init__(
        self,
        store: str | Path | Store = DEFAULT_STORE,
        strategy: str = "auto",
        profiles=None,
        transport: Transport | None = None,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}' (known: {sorted(STRATEGIES)})."
            )
        self.store = store if isinstance(store, Store) else Store(store)
        self.strategy = strategy
        self.transport = transport
        self.state_dir = self.store.path / ".router"
        self.profiles = as_profile_map(profiles)
        for model, observed in _read_json(self.state_dir / "profiles.json").items():
            if model in self.profiles:
                self.profiles[model] = with_observation(
                    self.profiles[model], observed["observed_hit_rate"]
                )
        output_tokens = _observed_output_tokens(self.store)
        for name, profile in self.profiles.items():
            observed = output_tokens.get(model_id(name))
            if observed:
                self.profiles[name] = replace(
                    profile, observed_output_tokens=tuple(sorted(observed.items()))
                )
        self._queue: dict[str, Call] = {}
        self._folders: dict[str, tuple[str, str | None]] = {}
        # Of the last run: how answers were obtained, and calls without answer
        self._routes: dict[str, str] = {}
        self._failures: dict[str, str] = {}
        self.unlisted_models: list[str] = []  # see `for_models`

    @classmethod
    def for_models(
        cls, store, models: Iterable[str], skip_unlisted: bool = False, **kwargs
    ) -> "Router":
        """A router with the profiles of the given models: the default
        profiles, and for other models those built from OpenRouter's public
        model list (see `feedback_forensics.router.profiles.fetch_profiles`).

        Args:
            skip_unlisted: Do not raise for models that are not in the list:
                their names are in `unlisted_models` of the router (calls of
                these models cannot be planned).

        Raises:
            KeyError: A model is not in OpenRouter's model list.
        """
        from feedback_forensics.router import profiles as profiles_module

        profiles = dict(profiles_module.DEFAULT_PROFILES)
        missing = sorted({model_id(m) for m in models} - set(profiles))
        unlisted = []
        if missing:
            profiles.update(profiles_module.fetch_profiles(missing))
            unlisted = [model for model in missing if model not in profiles]
            if unlisted and not skip_unlisted:
                get_profile(profiles, unlisted[0])  # raises
        router = cls(store, profiles=profiles, **kwargs)
        router.unlisted_models = unlisted
        return router

    def add(
        self, calls: Iterable[Call], task: str = DEFAULT_TASK, group: str | None = None
    ) -> list[str]:
        """Queue calls (nothing is sent). Returns their keys, in order.

        A call queued twice (same model, params and messages) is answered once:
        both get the same result, with the tag of the call queued first.

        Args:
            task, group: Where the answers are stored:
                `<task>/<model>.jsonl`, or `<task>/<model>/<group>.jsonl` with
                a group (e.g. task "annotation", group: the annotated model).
        """
        if task is not None:
            self.store.file_for(Call("m", (Message("user", ""),)), task, group)
        keys = []
        for call in calls:
            keys.append(call.key)
            if call.key not in self._queue:
                try:
                    json.dumps(call.tag, default=str)
                except (TypeError, ValueError) as e:
                    raise ValueError(
                        f"The tag of a call cannot be stored as JSON ({e}): "
                        f"{call.tag!r}"
                    ) from e
                self._queue[call.key] = call
                self._folders[call.key] = (task, group)
        return keys

    def dry_run(
        self, policy: Policy = Policy(), check_layout: bool = False
    ) -> tuple[Plan, LayoutReport | None]:
        """The plan for the queued calls that have no stored answer (as `run`
        would make it for a new run), without sending anything or writing any
        state. With `check_layout`, also a report of text that repeats across
        the queued calls where no cache can reach it (see
        `feedback_forensics.router.layout`)."""
        todo = [c for c in self._queue.values() if not self._answered(c, policy)]
        plan = make_plan(todo, self.profiles, policy, self.strategy)
        layout = None
        if check_layout:
            layout = _check_layout(self._queue.values(), self.profiles)
        return plan, layout

    def run(self, policy: Policy = Policy()) -> RunReport:
        """Plan the queued calls, send them and wait until they are answered
        (see `arun`). Can also be called where an event loop is running, e.g.
        in a notebook."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(policy))
        # Called where an event loop is running (e.g. in a notebook): run in a
        # thread, with a loop of its own
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(asyncio.run, self.arun(policy)).result()

    async def arun(self, policy: Policy = Policy()) -> RunReport:
        """Plan the queued calls, send them and wait until they are answered.

        Resumable: every answer is stored as it arrives, and batches are
        tracked. If the run is interrupted, or batches are still pending at the
        deadline (`RunReport.pending`), running again continues: stored answers
        are not requested again and pending batches are not submitted again.
        Only live calls that were in flight when a run was interrupted are sent
        again (`RunReport.interrupted`).

        Raises:
            AccountError: The provider rejected the API key or account. No
                further calls were sent; answers received before are stored.
            RouterBusyError: Another run is using the store.
        """
        self.state_dir.mkdir(parents=True, exist_ok=True)
        lock = FileLock(self.state_dir / "lock")
        try:
            lock.acquire(timeout=0)
        except Timeout as e:
            raise RouterBusyError(
                f"Another run is using the call store {self.store.path}."
            ) from e
        if self.transport is None:
            from feedback_forensics.router.transports import OpenRouterTransport

            self.transport = OpenRouterTransport()
        try:
            # Answers another run stored since this router was created
            self.store.reload()
            return await _Run(self, policy).execute()
        finally:
            lock.release()
            close = getattr(self.transport, "aclose", None)
            if close is not None:
                await close()

    def collect(self, keys: Iterable[str]) -> dict[str, Result]:
        """The results of calls, by key. Every key gets a result: the stored
        answer (`route`: "live" or "batch" if it was obtained by the last run
        of this router, else "store"), or a result with `error` if there is
        none (with the text of its last rejected answer, if it had one). Tags
        are those of the queued calls."""
        results = {}
        for key in keys:
            call = self._queue.get(key)
            tag = call.tag if call is not None else None
            result = self.store.result(key, tag, self._routes.get(key, "store"))
            if result is None or key in self._failures:
                # (also if the store has an answer that the check of the last
                # run rejected: the call was then asked again, or given up)
                error = self._failures.get(key, "no answer (not run yet)")
                # (with the text of the last rejected answer, if there is one)
                rejected = [
                    f for f in self.store.failures(key) if f["text"] is not None
                ]
                last = rejected[-1] if rejected else {}
                result = Result(
                    key=key,
                    tag=tag,
                    text=last.get("text"),
                    finish_reason=last.get("finish_reason"),
                    error=error,
                )
            results[key] = result
        return results

    def _answered(self, call: Call, policy: Policy) -> bool:
        """Whether the store has a usable answer of a call."""
        result = self.store.result(call.key, call.tag)
        if result is None:
            return False
        return policy.accept is None or bool(policy.accept(result))


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _observed_output_tokens(store: Store) -> dict[str, dict[str, float]]:
    """Mean output tokens of the stored answers: model id -> {settings
    (`Params.signature`) -> mean}, with the mean of all answers of the model
    under ANY_SETTINGS. Answers without model, settings or token count are
    left out."""
    sums: dict[tuple[str, str], list[float]] = {}
    for key in store.keys():
        record = store.record(key)
        model = record.get("model")
        usage = record.get("usage")
        tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
        if (
            not isinstance(model, str)
            or not isinstance(tokens, (int, float))
            or isinstance(tokens, bool)
            or "params" not in record
        ):
            continue
        settings = json.dumps(record["params"], sort_keys=True)
        for name in (settings, ANY_SETTINGS):
            total = sums.setdefault((model_id(model), name), [0.0, 0])
            total[0] += tokens
            total[1] += 1
    observed: dict[str, dict[str, float]] = {}
    for (model, settings), (tokens, count) in sums.items():
        observed.setdefault(model, {})[settings] = tokens / count
    return observed


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _Run:
    """One run of a router."""

    def __init__(self, router: Router, policy: Policy):
        self.router = router
        self.policy = policy
        self.store = router.store
        self.transport = router.transport
        self.queue = router._queue
        self.state_dir = router.state_dir
        self.batches_file = self.state_dir / "batches.json"
        self.plan_file = self.state_dir / "plan.json"
        self.batches: list[dict] = _read_json(self.batches_file).get("batches", [])
        self.steps: dict[str, Step] = {}
        # Keys of calls that got a usable answer in this run, and of those
        # that got any answer (the cache entries they write are then written)
        self.answered: set[str] = set()
        self.written: set[str] = set()
        # Per call: [attempts that failed, answers that were rejected] in this run
        self.tries: dict[str, list[int]] = {}
        self.gave_up: dict[str, str] = {}
        self.problems: list[str] = []
        self.stopped: str | None = None  # why nothing more is sent
        # A request to the batch API failed: no further ones in this run
        self.batch_trouble = False
        # Batches submitted by this run without response (ids of their entries)
        self.unconfirmed: set[int] = set()
        self.reserved_batches: set[str] = set()  # their cost counts as reserved
        # Prefixes written while this run executed its stages (see
        # `_prefix_ids`): later stages can read them, they have not expired
        self.executing = False
        self.fresh: set[tuple] = set()
        # Ids of batches the provider does not know (reported once per run)
        self.not_found: set[str] = set()
        self.account_error: AccountError | None = None
        self.spent = self.reserved = self.estimated = 0.0
        self.sent_live = self.sent_batch = 0
        self.tokens = dict.fromkeys(
            ("input", "cached", "cache_write", "output", "reasoning"), 0
        )
        # model -> [batch requests that read a prefix, that were planned to]
        self.batch_reads: dict[str, list[int]] = {}
        router._routes, router._failures = {}, {}

    # --- State ----------------------------------------------------------------

    def _log(self, key: str, state: str, **fields) -> None:
        """Record the state of a call (before and after sending)."""
        entry = {"time": _now(), "key": key, "state": state, **fields}
        with open(self.state_dir / "state.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def _interrupted(self, keys: set[str]) -> int:
        """Number of calls (of `keys`) that an earlier run sent live without
        recording an answer or failure."""
        path = self.state_dir / "state.jsonl"
        if not path.exists():
            return 0
        last = {}
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    last[entry["key"]] = entry["state"]
                except (ValueError, KeyError, TypeError):
                    continue  # e.g. a line cut off by an interruption
        return sum(last.get(key) == "sent" for key in keys)

    def _save_batches(self) -> None:
        if self.batches:
            write_json_atomic(self.batches_file, {"batches": self.batches})
        else:
            self.batches_file.unlink(missing_ok=True)

    def _pending_keys(self) -> set[str]:
        return {key for entry in self.batches for key in entry["custom_ids"]}

    def _my_batches(self, models=None, keys=None) -> list[dict]:
        """The batches with calls of this run's queue that it can wait for
        (optionally only those of some models that hold any of `keys`). Batches
        of other queues on the same store are left alone: only their owner can
        store their results."""
        return [
            entry
            for entry in self.batches
            if any(key in self.queue for key in entry["custom_ids"])
            and entry.get("batch_id") not in self.not_found
            and (models is None or entry["model"] in models)
            and (keys is None or any(key in keys for key in entry["custom_ids"]))
        ]

    def _give_up(self, key: str, reason: str) -> None:
        self.gave_up[key] = reason
        self.router._failures[key] = reason

    # --- Plan -----------------------------------------------------------------

    def _load_plan(self, todo: set[str], unresolved: set[str]) -> Plan:
        """The plan of the run: that of an unfinished earlier run if it covers
        all calls to send (`todo`: those without answer that are not in a batch
        under way; same strategy and deadline), else a new one."""
        deadline = self.policy.deadline
        settings = {
            "strategy": self.router.strategy,
            "deadline_s": deadline.total_seconds() if deadline else None,
        }
        saved = _read_json(self.plan_file)
        stages = saved.get("stages", [])
        saved_keys = {step["key"] for stage in stages for step in stage}
        if (
            saved
            and all(saved.get(name) == value for name, value in settings.items())
            and todo <= saved_keys
        ):
            logger.info("Continuing the plan of an unfinished run.")
            return Plan(
                strategy=saved["plan_strategy"],
                stages=tuple(
                    Stage(
                        tuple(
                            Step(
                                call=self.queue[step["key"]],
                                lane=step["lane"],
                                breakpoints=tuple(step["breakpoints"]),
                                after=step["after"],
                                cache_ttl=step["cache_ttl"],
                                estimated_usd=step["estimated_usd"],
                            )
                            for step in stage
                            if step["key"] in unresolved
                        )
                    )
                    for stage in stages
                ),
            )
        calls = [call for key, call in self.queue.items() if key in todo]
        plan = make_plan(calls, self.router.profiles, self.policy, self.router.strategy)
        if plan.steps:
            saved = {
                **settings,
                "plan_strategy": plan.strategy,
                "stages": [
                    [
                        {
                            "key": step.call.key,
                            "lane": step.lane,
                            "breakpoints": list(step.breakpoints),
                            "after": step.after,
                            "cache_ttl": step.cache_ttl,
                            "estimated_usd": step.estimated_usd,
                        }
                        for step in stage.steps
                    ]
                    for stage in plan.stages
                ],
            }
            write_json_atomic(self.plan_file, saved)
        return plan

    # --- Execute --------------------------------------------------------------

    async def execute(self) -> RunReport:
        policy, queue = self.policy, self.queue
        loop = asyncio.get_running_loop()
        end = None  # until when the run waits for batches
        if policy.deadline is not None:
            wait = policy.deadline if policy.max_wait is None else policy.max_wait
            end = loop.time() + wait.total_seconds()

        reused = sum(self.router._answered(call, policy) for call in queue.values())
        if not policy.send:
            self.stopped = "sending is switched off"
        # Results of batches that ended since the last run
        retry = await self._poll_batches() if policy.send else []
        unresolved = {
            key
            for key, call in queue.items()
            if not self.router._answered(call, policy)
        }
        interrupted = self._interrupted(unresolved)
        if policy.send:
            plan = self._load_plan(unresolved - self._pending_keys(), unresolved)
        else:
            plan = Plan(strategy="none")
        self.steps = {step.call.key: step for step in plan.steps}
        await self._run_live(retry, repeat=True)

        async def wait_for_batches(*only) -> bool:
            """Wait (until the deadline) for this run's batches (`only`: see
            `_my_batches`). Returns whether any is still under way."""
            while self._my_batches(*only) and end is not None:
                if self.batch_trouble:
                    break
                await self._run_live(await self._poll_batches(), repeat=True)
                if not self._my_batches(*only) or self.batch_trouble:
                    break
                if loop.time() + POLL_INTERVAL > end:
                    break
                await asyncio.sleep(POLL_INTERVAL)
            return bool(self._my_batches(*only))

        self.executing = True
        waiting = False
        earlier: set[str] = set()  # keys of the stages so far
        for index, stage in enumerate(plan.stages):
            if self.stopped:
                break
            pending = self._pending_keys()
            steps = [
                step
                for step in stage.steps
                if step.call.key not in pending
                and step.call.key not in self.answered
                and step.call.key not in self.gave_up
                and not self.router._answered(step.call, policy)
            ]
            if index > 0:
                steps = self._without_stale_breakpoints(steps)
            await self._submit(
                [step for step in steps if step.lane == BATCH], reads_prefix=index > 0
            )
            await self._run_live([step for step in steps if step.lane == LIVE])
            # A later stage reads what the stages so far wrote: wait for their
            # batches, of the models it has calls of (not for other batches:
            # those of other models, whose plans are independent, or of calls
            # outside this plan)
            earlier.update(step.call.key for step in stage.steps)
            later = {
                step.call.model
                for later_stage in plan.stages[index + 1 :]
                for step in later_stage.steps
            }
            if later:
                waiting = await wait_for_batches(later, earlier)
                if waiting:
                    break
        if not waiting and not self.stopped:
            await wait_for_batches()

        pending = self._pending_keys()
        for key in unresolved:
            if key not in self.answered and key not in pending:
                self.gave_up.setdefault(key, self.stopped or "not sent")
                self.router._failures[key] = self.gave_up[key]
        for key in pending & set(queue):
            self.router._failures[key] = "pending (in a batch): run again to collect"
        if policy.send and not self._my_batches() and not self.gave_up:
            # The plan is done (unless it is that of another queue on the store)
            saved = _read_json(self.plan_file).get("stages", [])
            if all(step["key"] in queue for stage in saved for step in stage):
                self.plan_file.unlink(missing_ok=True)
        self._record_hit_rates()
        report = RunReport(
            strategy=plan.strategy if plan.steps else None,
            calls=len(queue),
            reused=reused,
            sent_live=self.sent_live,
            sent_batch=self.sent_batch,
            failed_attempts=sum(sum(tries) for tries in self.tries.values()),
            interrupted=interrupted,
            input_tokens=self.tokens["input"],
            cached_tokens=self.tokens["cached"],
            cache_write_tokens=self.tokens["cache_write"],
            output_tokens=self.tokens["output"],
            reasoning_tokens=self.tokens["reasoning"],
            cached_share=self.tokens["cached"] / max(self.tokens["input"], 1),
            cost_usd=self.spent,
            estimated_usd=self.estimated,
            gave_up=tuple(sorted(self.gave_up.items())),
            pending=tuple(sorted(pending & set(queue))),
            problems=tuple(self.problems),
        )
        logger.info(
            f"Router run: {report.calls} calls, {report.reused} answered from the "
            f"store, {report.sent_live} live and {report.sent_batch} batch requests "
            f"sent, {len(report.pending)} pending, {len(report.gave_up)} given up. "
            f"Input tokens: {report.input_tokens:,} ({report.cached_share:.0%} read "
            f"from cache). Cost: ${report.cost_usd:.4f} (estimated: "
            f"${report.estimated_usd:.4f})."
        )
        if self.account_error is not None:
            raise self.account_error
        return report

    def _prefix_ids(self, step: Step) -> list[tuple]:
        """Identify the prefixes at the breakpoints of a step (the cache entries
        it reads or writes)."""
        text = step.call.text
        return [
            (
                step.call.model,
                end,
                hashlib.sha1(text[:end].encode("utf-8", "surrogatepass")).hexdigest(),
            )
            for end in step.breakpoints
        ]

    def _without_stale_breakpoints(self, steps: list[Step]) -> list[Step]:
        """Batch steps of a later stage read a prefix that an earlier stage
        wrote. If its writer was not answered while this run executed (it
        failed, or was answered by an earlier run, or at an unknown time before
        this run started), the cache entry may not exist (anymore), and every
        request would pay to write it: such steps are sent without breakpoints,
        at the plain batch price."""
        result, num_stale = [], 0
        for step in steps:
            if (
                step.lane == BATCH
                and step.breakpoints
                and not all(prefix in self.fresh for prefix in self._prefix_ids(step))
            ):
                profile = get_profile(self.router.profiles, step.call.model)
                cost = plain_cost(step.call, profile, BATCH)
                step = Step(step.call, BATCH, estimated_usd=cost)
                self.steps[step.call.key] = step
                num_stale += 1
            result.append(step)
        if num_stale:
            logger.warning(
                f"{num_stale} batch requests were planned to read a prefix written "
                "by an earlier stage. It was not written during this run (it may "
                "have expired): they are sent without cache breakpoints."
            )
        return result

    def _batch_api_failed(self, error: TransportError) -> None:
        """A request about the batches under way failed: they stay tracked, and
        no further requests are made to the batch API in this run."""
        self.batch_trouble = True
        self.problems.append(
            f"Request to the batch API failed ({error}). Run again to continue: "
            "submitted batches are tracked."
        )

    def _over_budget(self, cost: float) -> bool:
        budget = self.policy.budget_usd
        if budget is None or self.spent + self.reserved + cost <= budget:
            return False
        if not self.stopped:
            self.stopped = f"budget of ${budget} reached"
            logger.warning(f"Router: {self.stopped}, sending nothing more.")
        return True

    def _request(self, step: Step) -> Request:
        ttl = step.cache_ttl if step.cache_ttl == TTL_1H else None
        body = build_body(step.call, step.breakpoints, ttl)
        return Request(step.call.key, step.call.model, body)

    def _fail(self, step: Step, lane: str, reason: str, **fields) -> None:
        """Record an attempt without usable answer (in the store, and in the
        log of call states)."""
        call = step.call
        tries = self.tries.setdefault(call.key, [0, 0])
        tries[reason == "rejected"] += 1
        task, group = self.router._folders[call.key]
        self.store.put_failure(
            call,
            reason,
            task=task,
            group=group,
            attempt=sum(tries),
            lane=lane,
            **fields,
        )
        logged = {k: v for k, v in fields.items() if k in ("error", "batch_id")}
        self._log(call.key, "failed", lane=lane, reason=reason, **logged)

    def _record(
        self,
        step: Step,
        parsed: tuple,
        body: dict,
        route: str,
        batch_id=None,
        reads_prefix=False,
    ) -> tuple[Result, bool]:
        """Account for the answer of a call (`parsed`: from `parse_completion`),
        and store it: as the answer of the call if it is usable, else as a
        failed attempt. `step`: as the call was sent. Returns the answer and
        whether it is usable."""
        call = step.call
        text, finish_reason, usage, provider = parsed
        result = Result(
            key=call.key,
            tag=call.tag,
            text=text,
            finish_reason=finish_reason,
            usage=usage,
            route=route,
            raw=body,
        )
        usable = self.policy.accept is None or bool(self.policy.accept(result))
        if usable:
            task, group = self.router._folders[call.key]
            self.store.put(
                call,
                result,
                task=task,
                group=group,
                breakpoints=step.breakpoints,
                batch_id=batch_id,
                provider=provider,
                provider_model=body.get("model"),
            )
            self._log(call.key, "answered", lane=route, batch_id=batch_id)
            self.answered.add(call.key)
            self.gave_up.pop(call.key, None)
            self.router._routes[call.key] = route
            self.router._failures.pop(call.key, None)
        else:
            self._fail(
                step,
                route,
                "rejected",
                result=result,
                batch_id=batch_id,
                provider=provider,
            )
            self._give_up(call.key, "answer rejected")
        self.written.add(call.key)
        if self.executing and step.breakpoints:
            self.fresh.update(self._prefix_ids(step))

        profile = get_profile(self.router.profiles, call.model)
        cost = usage.cost_usd
        if cost is None:
            cost = _cost_from_tokens(usage, profile, route, step.cache_ttl)
        self.spent += cost
        for name, value in (
            ("input", usage.input_tokens),
            ("cached", usage.cached_tokens),
            ("cache_write", usage.cache_write_tokens),
            ("output", usage.output_tokens),
            ("reasoning", usage.reasoning_tokens),
        ):
            self.tokens[name] += value or 0
        if reads_prefix and step.breakpoints:
            reads = self.batch_reads.setdefault(model_id(call.model), [0, 0])
            reads[0] += bool(usage.cached_tokens)
            reads[1] += 1
        return result, usable

    def _record_hit_rates(self) -> None:
        """Record the cache hit rate observed in batches in the model profiles."""
        path = self.state_dir / "profiles.json"
        observed = _read_json(path)
        for model, (hits, planned) in self.batch_reads.items():
            rate = hits / planned
            observed[model] = {"observed_hit_rate": rate, "time": _now()}
            self.router.profiles[model] = with_observation(
                get_profile(self.router.profiles, model), rate
            )
            logger.info(
                f"{model}: {hits} of {planned} batch requests with a cache "
                "breakpoint read from the cache (recorded in the model profile)."
            )
        if self.batch_reads:
            write_json_atomic(path, observed)

    # --- Live lane ------------------------------------------------------------

    async def _run_live(self, steps: list[Step], repeat: bool = False) -> None:
        """Send steps on the live lane, in order.

        A step with `after` starts once that call has an answer (the cache
        entry it reads is then written); the steps waiting for the same call
        then run in parallel. If that call is not part of this run or fails,
        the first step waiting for it takes its place. Steps are started close
        to their place in the order (not more than a window ahead of the first
        unfinished one), so that calls sharing a prefix run close together.
        """
        if not steps:
            return
        keys = [step.call.key for step in steps]
        by_key = {step.call.key: step for step in steps}
        after: dict[str, str | None] = {}
        waiting: dict[str, list[str]] = {}  # call -> keys of steps waiting for it

        def wait_for(key: str, other: str | None) -> None:
            after[key] = other
            if other is not None:
                waiting.setdefault(other, []).append(key)

        position = {key: i for i, key in enumerate(keys)}

        def replace(writer: str) -> str | None:
            """The first step (in order) waiting for `writer` takes its place."""
            waiters = sorted(waiting.pop(writer, []), key=position.get)
            if not waiters:
                return None
            after[waiters[0]] = None
            for key in waiters[1:]:
                wait_for(key, waiters[0])
            return waiters[0]

        for step in steps:
            other = None if repeat else step.after
            wait_for(step.call.key, None if other in self.written else other)
        # Calls whose writer is not part of this run (e.g. answered by an
        # earlier, interrupted run: its cache entry may have expired). They may
        # share a prefix among them, so all wait for the first of them.
        replacements = sorted(
            (replace(writer) for writer in [w for w in waiting if w not in by_key]),
            key=position.get,
        )
        for key in replacements[1:]:
            wait_for(key, replacements[0])

        window = 2 * self.policy.max_concurrency
        started: set[str] = set()
        finished: set[str] = set()
        running: set[asyncio.Task] = set()
        wake = asyncio.Event()
        first_unstarted = first_unfinished = 0

        async def run(step: Step) -> None:
            key = step.call.key
            try:
                if not await self._send_live(step):
                    replace(key)  # no answer: its cache entry is not written
            finally:
                finished.add(key)
                wake.set()

        try:
            while True:
                while (
                    first_unfinished < len(keys) and keys[first_unfinished] in finished
                ):
                    first_unfinished += 1
                while first_unstarted < len(keys) and keys[first_unstarted] in started:
                    first_unstarted += 1
                limit = min(len(keys), first_unfinished + window)
                for i in range(first_unstarted, limit):
                    if len(running) >= self.policy.max_concurrency or self.stopped:
                        break
                    key = keys[i]
                    if key in started:
                        continue
                    if after[key] is None or after[key] in self.written:
                        started.add(key)
                        running.add(asyncio.create_task(run(by_key[key])))
                if not running:
                    break  # all done, or stopped
                wake.clear()
                await wake.wait()
                for task in [t for t in running if t.done()]:
                    running.discard(task)
                    task.result()  # raises unexpected errors
        finally:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)

    async def _send_live(self, step: Step) -> bool:
        """Send a call on the live lane until it has a usable answer: it is
        asked again at most `policy.retries` times after a rejected answer,
        and sent again at most `policy.transport_retries` times after a failure
        without answer (counting attempts in batches of this run). Every
        attempt without usable answer is recorded. Returns whether it got any
        answer (usable or not)."""
        key, policy = step.call.key, self.policy
        errors, rejections = tries = self.tries.setdefault(key, [0, 0])
        answered = False
        reason = self.gave_up.get(key, "no attempts left")
        wait = 0.0
        while tries[0] <= policy.transport_retries and tries[1] <= policy.retries:
            if wait:
                # (after the reservation of the failed attempt was released)
                await asyncio.sleep(wait)
                wait = 0.0
            if self.stopped or self._over_budget(step.estimated_usd):
                reason = self.stopped
                break
            self._log(key, "sent", lane=LIVE, attempt=sum(tries) + 1)
            self.sent_live += 1
            self.estimated += step.estimated_usd
            self.reserved += step.estimated_usd
            try:
                body = await self.transport.send(self._request(step))
                parsed = parse_completion(body)
            except AccountError as e:
                self._fail(step, LIVE, "error", error=f"{type(e).__name__}: {e}")
                if self.account_error is None:
                    self.account_error = e
                    self.stopped = f"API key or account rejected: {e}"
                    logger.error(f"Router: {self.stopped} Sending nothing more.")
                reason = self.stopped
                break
            except (TransportError, KeyError, IndexError, TypeError, ValueError) as e:
                # (unreadable answers are treated like failed calls)
                reason = f"{type(e).__name__}: {e}"
                self._fail(step, LIVE, "error", error=reason)
                if not getattr(e, "retryable", True):
                    break
                # Before the next attempt: exponential backoff with full jitter
                wait = random.uniform(0, min(2 ** tries[0], MAX_RETRY_WAIT))
            else:
                # (a failure to store the answer is not one of the call: it
                # ends the run instead of paying for the call again)
                _, usable = self._record(step, parsed, body, LIVE)
                answered = True
                if usable:
                    return True
                reason = "answer rejected"
            finally:
                self.reserved -= step.estimated_usd
        self._give_up(key, reason)
        return answered

    # --- Batch lane -----------------------------------------------------------

    async def _submit(self, steps: list[Step], reads_prefix: bool = False) -> None:
        """Submit steps as batches (one or more per model).

        Args:
            reads_prefix: Whether the breakpoints of the steps are on prefixes
                written by an earlier stage (their requests are then counted
                for the cache hit rate observed in batches).
        """
        by_model: dict[str, list[Step]] = {}
        for step in steps:
            by_model.setdefault(step.call.model, []).append(step)
        for model, model_steps in by_model.items():
            profile = get_profile(self.router.profiles, model)
            if profile.batch_model is None:
                raise ValueError(f"{model} has no batch variant.")
            # Split by number of requests and by size of the submission
            chunks, size = [[]], 0
            for step in model_steps:
                step_size = len(json.dumps(self._request(step).body))
                full = len(chunks[-1]) >= MAX_REQUESTS_PER_BATCH
                if chunks[-1] and (full or size + step_size > MAX_BATCH_BYTES):
                    chunks.append([])
                    size = 0
                chunks[-1].append(step)
                size += step_size
            for chunk in chunks:
                cost = sum(step.estimated_usd for step in chunk)
                if self.stopped or self.batch_trouble or self._over_budget(cost):
                    return
                await self._submit_batch(model, chunk, cost, reads_prefix)

    async def _submit_batch(
        self, model: str, steps: list[Step], cost: float, reads_prefix: bool
    ) -> None:
        keys = [step.call.key for step in steps]
        # Breakpoints are kept with the batch: its results may be stored by a
        # later run, with another plan
        entry = {
            "model": model,
            "custom_ids": keys,
            "breakpoints": {
                step.call.key: list(step.breakpoints)
                for step in steps
                if step.breakpoints
            },
            "reads_prefix": reads_prefix,
            "estimated_usd": cost,
        }
        self.batches.append(entry)

        def discard():
            self.batches.remove(entry)
            self._save_batches()

        requests = [self._request(step) for step in steps]
        try:
            batch_id = await self.transport.submit(
                model, requests, entry, self._save_batches, discard
            )
        except TransportError as e:
            if "submitted_at" not in entry and entry in self.batches:
                self.batches.remove(entry)  # failed before anything was sent
            if entry not in self.batches:
                # Definitely not created
                for key in keys:
                    self._give_up(key, f"batch submission rejected: {e}")
            else:
                self.batch_trouble = True
                self.unconfirmed.add(id(entry))
                self.problems.append(
                    f"Submitting a batch for {model} failed ({e}): not known "
                    "whether it was created. Run again to find out; its calls "
                    "are not sent again until then."
                )
            if isinstance(e, AccountError):
                self.account_error = self.account_error or e
                self.stopped = f"API key or account rejected: {e}"
            return
        except BaseException:
            if "submitted_at" not in entry:
                self.batches.remove(entry)  # nothing was sent
            raise
        logger.info(f"Submitted batch {batch_id} with {len(keys)} requests ({model}).")
        self._submitted(entry)

    def _submitted(self, entry: dict) -> None:
        """Account for a batch that this run submitted."""
        for key in entry["custom_ids"]:
            self._log(key, "submitted", lane=BATCH, batch_id=entry["batch_id"])
        self.sent_batch += len(entry["custom_ids"])
        self.estimated += entry["estimated_usd"]
        self.reserved += entry["estimated_usd"]
        self.reserved_batches.add(entry["batch_id"])

    async def _poll_batches(self) -> list[Step]:
        """Check this run's batches once and store the results of those that
        ended. Batches without any call of this run's queue (of another script
        using the store) are left as they are.

        Returns:
            Steps to repeat on the live lane: requests that failed within a
            completed batch, and answers that were rejected (none if they are
            more than `MAX_LIVE_REPEAT_SHARE` of a batch).
        """
        retry: list[Step] = []
        resubmit: list[str] = []
        for entry in list(self.batches):
            if entry not in self._my_batches():
                continue
            try:
                if not entry.get("batch_id"):
                    # The submission was interrupted before the id was saved
                    resolved, batch_id = await self.transport.recover(
                        entry["model"],
                        entry,
                        [e["batch_id"] for e in self.batches if e.get("batch_id")],
                    )
                    if batch_id:
                        entry["batch_id"] = batch_id
                        logger.info(
                            f"Recovered batch {batch_id} (submission interrupted)."
                        )
                        if id(entry) in self.unconfirmed:
                            self._submitted(entry)
                    elif resolved:
                        self.batches.remove(entry)
                        resubmit += entry["custom_ids"]
                        logger.info(
                            "A batch submission was interrupted before the batch "
                            "was created: its requests are submitted again."
                        )
                    self._save_batches()
                    if not batch_id:
                        continue
                batch, status = await self.transport.poll(entry)
            except BatchNotFound as e:
                # Kept: it may be running (and billed) nonetheless
                self.not_found.add(entry["batch_id"])
                self.problems.append(
                    f"{e}. Its calls stay pending. To abandon the batch (it may "
                    f"still be billed), remove it from {self.batches_file}."
                )
                continue
            except TransportError as e:
                self._batch_api_failed(e)
                break
            if batch is None:
                continue
            retry += self._save_batch_results(batch, status, entry)
            # Only removed once its results are stored. Calls of the batch that
            # are not in this run's queue stay tracked, for the run that has them.
            ids = entry["custom_ids"]
            others = [key for key in ids if key not in self.queue]
            if others:
                entry["collected"] = entry.get("collected", []) + [
                    key for key in ids if key in self.queue
                ]
                entry["custom_ids"] = others
            else:
                self.batches.remove(entry)
            self._save_batches()
            if entry["batch_id"] in self.reserved_batches:
                self.reserved_batches.discard(entry["batch_id"])
                self.reserved -= entry["estimated_usd"]

        # Batches found not to exist are submitted again: by the stage of their
        # calls if the stages have not started yet, else here
        if self.executing and not self.batch_trouble:
            steps = []
            for key in resubmit:
                call = self.queue.get(key)
                if call is None or self.router._answered(call, self.policy):
                    continue
                profile = get_profile(self.router.profiles, call.model)
                steps.append(
                    self.steps.get(key)
                    or Step(call, BATCH, estimated_usd=plain_cost(call, profile, BATCH))
                )
            await self._submit(steps)
        return retry

    def _save_batch_results(self, batch: dict, status: str, entry: dict) -> list[Step]:
        """Store the results of a batch that ended (also the partial results of
        a batch that did not complete). Returns the steps to repeat live."""
        batch_id = batch.get("id") or entry["batch_id"]
        completed = status == "completed"
        keys = set(entry["custom_ids"])
        collected = set(entry.get("collected", ()))  # stored by an earlier run
        breakpoints = entry.get("breakpoints") or {}
        reads_prefix = entry.get("reads_prefix", False)
        failed, rejected, unmatched, seen = [], [], [], set()
        num_stored = 0

        def again(key: str) -> Step:
            """The step to repeat a call on the live lane: on its own, so
            without breakpoints (nothing would read what it writes)."""
            call = self.queue[key]
            profile = get_profile(self.router.profiles, call.model)
            return Step(call, LIVE, estimated_usd=plain_cost(call, profile, LIVE))

        def repeat_live(repeat: list[str]) -> list[Step]:
            """The steps to repeat calls of the batch on the live lane, if they
            are few. Many calls without usable answer point to a problem of the
            batch or model, and the live lane costs more: these are reported
            and left to the next run."""
            num_mine = sum(key in self.queue for key in keys)
            # (a single one always is: a small batch has no smaller share)
            if len(repeat) <= max(1, MAX_LIVE_REPEAT_SHARE * num_mine):
                return [again(key) for key in repeat]
            for key in repeat:
                self._give_up(key, f"no usable answer in batch {batch_id}")
            self.problems.append(
                f"{len(repeat)} of {num_mine} requests of batch {batch_id} for "
                f"{entry['model']} have no usable answer: more than "
                f"{MAX_LIVE_REPEAT_SHARE:.0%}, so they are not repeated on the "
                "live lane. Run again to send them."
            )
            return []

        def recorded_failure(key: str) -> dict | None:
            """The failed attempt recorded for a call in this batch, if any."""
            for failure in self.store.failures(key):
                if failure.get("batch_id") == batch_id:
                    return failure
            return None

        for result in batch.get("results") or []:
            key = result.get("custom_id") if isinstance(result, dict) else None
            if key in collected:
                continue
            if key not in keys:
                unmatched.append(result)  # not a call of this batch
                continue
            if key not in self.queue or key in seen:
                continue  # (of another queue: left for the run that has it)
            seen.add(key)
            # Results stored by a run that was interrupted while storing them
            # are not stored again
            record = self.store.record(key)
            if record is not None and record.get("batch_id") == batch_id:
                continue
            recorded = recorded_failure(key)
            if recorded is not None:
                is_rejected = recorded["reason"] == "rejected"
                tries = self.tries.setdefault(key, [0, 0])
                tries[is_rejected] = max(tries[is_rejected], 1)
                self._give_up(key, recorded["error"] or "answer rejected")
                (rejected if is_rejected else failed).append(key)
                continue
            try:
                body = get_result_body(result)
                parsed = parse_completion(body) if body is not None else None
            except (KeyError, IndexError, TypeError, AttributeError, ValueError) as e:
                logger.warning(f"Could not read a result of batch {batch_id}: {e!r}")
                unmatched.append(result)
                body = None
            # As it was sent (the plan may have changed since)
            sent = Step(self.queue[key], BATCH, tuple(breakpoints.get(key, ())))
            if body is None:
                reason = f"request failed in batch {batch_id}"
                self._fail(sent, BATCH, "error", error=reason, batch_id=batch_id)
                self._give_up(key, reason)
                failed.append(key)
                continue
            _, usable = self._record(sent, parsed, body, BATCH, batch_id, reads_prefix)
            num_stored += usable
            if not usable:
                rejected.append(key)

        missing = [
            key
            for key in entry["custom_ids"]
            if key in self.queue
            and key not in seen
            and not self.router._answered(self.queue[key], self.policy)
        ]
        for key in missing:
            reason = f"no result (batch {batch_id} {status})"
            if recorded_failure(key) is None:
                sent = Step(self.queue[key], BATCH, tuple(breakpoints.get(key, ())))
                self._fail(sent, BATCH, "error", error=reason, batch_id=batch_id)
            else:
                self.tries.setdefault(key, [0, 0])[0] = 1
            self._give_up(key, reason)
        if unmatched:
            path = self.state_dir / "unmatched" / f"{batch_id}.json"
            write_json_atomic(path, {"model": entry["model"], "results": unmatched})
            self.problems.append(
                f"{len(unmatched)} results of batch {batch_id} could not be read or "
                f"are not of a call of the batch: saved as received to {path}."
            )
        message = (
            f"Batch {batch_id} ({entry['model']}) {status}: stored {num_stored} "
            f"answers, {len(failed)} failed requests, {len(missing)} requests "
            f"without result. Cost: {(batch.get('usage') or {}).get('cost')}"
        )
        if completed:
            logger.info(message)
            return repeat_live(failed + rejected + missing)
        # Requests without answer are not repeated at the full price of the
        # live lane: reported instead
        logger.error(message)
        self.problems.append(
            f"Batch {batch_id} for {entry['model']} did not complete ({status}: "
            f"{batch.get('error')}). Answers received are stored. Run again to "
            "send the remaining calls."
        )
        return repeat_live(rejected)


def _cost_from_tokens(usage: Usage, profile, route: str, ttl: str) -> float:
    """Cost of a call from its tokens and the profile prices (used where the
    provider did not report the cost)."""
    cached = usage.cached_tokens or 0
    written = usage.cache_write_tokens or 0
    plain = (usage.input_tokens or 0) - cached - written
    price = profile.batch_price_multiplier if route == BATCH else 1.0
    return (
        price
        * (
            profile.input_price
            * (
                plain
                + cached * profile.cache_read_multiplier
                + written * profile.cache_write_multiplier(ttl)
            )
            + profile.output_price * (usage.output_tokens or 0)
        )
        / 1e6
    )
