"""Budgeted speculative prefill with a complete hybrid attention cache.

Never crop a hybrid cache. Reuse an exact completed prefix or restart. No draft
tokens, semantic guesses, altered frames, or benchmark targets are used.
"""

import concurrent.futures
import hashlib
import json
import threading
import time
from dataclasses import dataclass


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


@dataclass
class Input:
    session: str
    request: str
    batch: dict
    frames: list
    positions: object
    image_ranges: list
    stable_limit: int
    model_identity: str
    prompt_sha256: str

    @property
    def length(self):
        return self.batch["input_ids"].shape[1]

    def prefix_signature(self, n):
        if not 0 <= n <= self.length:
            raise ValueError("Prefix length exceeds Worker input")
        return digest(
            {
                "session": self.session,
                "request": self.request,
                "model": self.model_identity,
                "ids": self.batch["input_ids"][0, :n].tolist(),
                "positions": self.positions[:, :, :n].tolist(),
                "types": self.batch["mm_token_type_ids"][0, :n].tolist(),
                "images": [
                    (a, b, f.key) for (a, b), f in zip(self.image_ranges, self.frames) if a < n
                ],
            }
        )

    def safe_limit(self, budget):
        # Finish at an image boundary if the token budget cuts through a frame.
        limit = self.stable_limit if budget is None else min(int(budget), self.stable_limit)
        for a, b in self.image_ranges:
            if a < limit < b:
                limit = a
                break
        return limit


@dataclass
class Prefix:
    n: int
    signature: str
    cache: object
    hidden: object


class Preparation:
    def __init__(self, episode):
        self.episode = episode
        self.valid = True
        self.stop = threading.Event()
        self.done = threading.Event()
        self.prefix = None
        self.input = None
        self.error = None
        self.thread = None
        self.events = []


class BSP:
    POLICIES = ("ondemand", "unbudgeted", "uncancelled", "full")

    def __init__(self, worker, policy="full", budget=1024, chunk_tokens=128):
        if policy not in self.POLICIES or budget < 0 or chunk_tokens <= 0:
            raise ValueError("Invalid BSP policy or budget")
        self.worker, self.policy, self.budget, self.chunk_tokens = (
            worker,
            policy,
            budget,
            chunk_tokens,
        )
        self.job = None
        self.retired = []
        self.events = []
        self.episode = 0
        self.state_lock = threading.RLock()
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="bsp-answer"
        )
        self.futures = []
        self.busy = 0

    def event(self, name, **kw):
        self.events.append({"event": name, "wall_time": time.perf_counter(), **kw})

    def prep(self, builder):
        with self.state_lock:
            return self._prep(builder)

    def _prep(self, builder):
        if self.policy == "ondemand":
            self.event("prep_ignored_ondemand")
            return
        if self.busy:
            self.event("prep_skipped_answer_priority")
            return
        if self.job and self.job.valid:
            self.event("repeated_prep_no_restart", episode=self.job.episode)
            return
        if any((not j.done.is_set() for j in self.retired)):
            self.event("prep_skipped_single_task_capacity")
            return
        self.episode += 1
        j = Preparation(self.episode)
        self.job = j
        self.event("prep_start", episode=j.episode)

        def run():
            try:
                j.input = builder()
                limit = j.input.safe_limit(None if self.policy == "unbudgeted" else self.budget)
                self.event(
                    "prep_limit",
                    episode=j.episode,
                    limit=limit,
                    budget=None if self.policy == "unbudgeted" else self.budget,
                )
                start = 0
                while start < limit and (not j.stop.is_set()):
                    while self.worker.generation_waiting.is_set() and (not j.stop.is_set()):
                        time.sleep(0.001)
                    if j.stop.is_set():
                        break
                    end = min(start + self.chunk_tokens, limit)
                    p = self.worker.chunk(j.input, start, end, j.prefix, "speculative_prefill")
                    j.prefix = p
                    start = end
                self.event(
                    "prep_finished",
                    episode=j.episode,
                    tokens=start,
                    valid=j.valid,
                    stopped=j.stop.is_set(),
                )
                if not j.valid:
                    j.prefix = None
                    j.input = None
            except BaseException as e:
                j.error = repr(e)
                self.event("prep_failed", episode=j.episode, error=j.error)
            finally:
                j.done.set()

        j.thread = threading.Thread(target=run, name="bsp-prefill", daemon=False)
        j.thread.start()

    def cancel(self):
        with self.state_lock:
            return self._cancel()

    def _cancel(self):
        if self.job is None:
            self.event("cancel_without_prep")
            return
        j = self.job
        j.valid = False
        if self.policy != "uncancelled":
            j.stop.set()
        self.event("cancel", episode=j.episode, cooperative_stop=self.policy != "uncancelled")
        if j.done.is_set():
            j.prefix = None
            j.input = None
        self.retired.append(j)
        self.job = None

    def submit_commit(self, builder, max_new_tokens=None):
        commit_at = time.perf_counter()
        with self.state_lock:
            j = self.job
            self.job = None
            self.busy += 1
            self.worker.generation_waiting.set()
            if j:
                j.stop.set()
            f = self.executor.submit(self._execute_commit, builder, j, commit_at, max_new_tokens)
            self.futures.append(f)
            return f

    def commit(self, builder, max_new_tokens=None):
        return self.submit_commit(builder, max_new_tokens).result()

    def _execute_commit(self, builder, j, commit_at, max_new_tokens):
        prefix = None
        reason = "no_prep"
        try:
            if j:
                # Wait for the last complete chunk before accessing its hybrid state.
                j.stop.set()
                j.done.wait()
                reason = "prepare_failed" if j.error else "prefix_mismatch"
            inp = builder()
            if (
                j
                and j.valid
                and not j.error
                and j.prefix
                and j.prefix.n <= inp.length
                and j.prefix.signature == inp.prefix_signature(j.prefix.n)
            ):
                prefix = j.prefix
                reason = "matched_prefix"
            result = self.worker.answer(inp, prefix, max_new_tokens)
            result.update(
                commit_at=commit_at,
                ttft_ms=None
                if result["first_visible_at"] is None
                else (result["first_visible_at"] - commit_at) * 1000,
                reuse_reason=reason,
                policy=self.policy,
            )
            self.event(
                "commit_finished",
                reason=reason,
                reused_tokens=result["reused_tokens"],
                empty_output=result["empty_output"],
            )
            if j:
                j.valid = False
                j.prefix = None
                j.input = None
                self.retired.append(j)
            return result
        finally:
            with self.state_lock:
                self.busy -= 1
                if not self.busy:
                    self.worker.generation_waiting.clear()

    def close(self):
        try:
            for f in self.futures:
                f.result()
        finally:
            if self.job:
                self.cancel()
            for j in self.retired:
                j.done.wait()
                j.thread.join()
                j.prefix = None
                j.input = None

    def shutdown(self):
        try:
            self.close()
        finally:
            self.executor.shutdown(wait=True)

    def reset(self):
        self.close()
        self.retired = []
        self.events = []
        self.episode = 0
        self.futures = []
