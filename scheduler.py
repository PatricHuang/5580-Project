# scheduler.py: decide which batch the GPU should run next
# given the current queues (prefill/decode) and whether the GPU is idle
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from basic_types import Query
from service_model import Batch


@dataclass
class SystemQueues:
    """
    SystemQueues stores the two main queues in the system:
    - prefill_queue: queries waiting for prefill
    - decode_queue: queries waiting for or currently in the decode phase

    Schedulers use these two queues to decide which Batch should be dispatched next
    to the GPU.
    """
    prefill_queue: List[Query]
    decode_queue: List[Query]


class BaseScheduler:
    def select_next_batch(self, queues: SystemQueues, gpu_idle: bool) -> Batch | None:
        """
        select_next_batch(queues, gpu_idle) chooses the next Batch to run.
        If the GPU is busy or no work should be dispatched, return None.
        """
        raise NotImplementedError


class CompleteToEndScheduler(BaseScheduler):
    """
    Baseline scheduling policy: FCFS + decode-prioritizing
    (matches the requirement “process each query to completion in FCFS order”).

    Intuition:
    - Queries enter prefill_queue in arrival order.
    - After a query finishes prefill, it is moved into decode_queue.
    - Scheduling rules:
        1. If decode_queue is non-empty:
            - Always pick the *earliest arriving* query (front of the queue)
              and decode one batch (e.g., 1 token) for it.
            - Because the scheduler does NOT pop the query from decode_queue,
              the same query will be selected repeatedly until it is fully decoded.
              This implements: **once decoding begins, finish the query completely**.
        2. Only when decode_queue is empty, process prefill:
            - Take the first query from prefill_queue (FCFS),
              perform one prefill batch (up to max_prefill_tokens),
              and remove it from prefill_queue.
              The subsequent transition into decode_queue is handled
              by the service model / system logic.

    This policy satisfies:
    - FCFS (queue-ordered processing),
    - decode prioritization (never prefill if decode work exists),
    - per-query “finish-to-end” decoding once decoding starts.
    """

    def __init__(self,
                 max_prefill_tokens: int = 4096,
                 decode_tokens_per_step: int = 1):
        self.max_prefill_tokens = max_prefill_tokens
        self.decode_tokens_per_step = decode_tokens_per_step

    def select_next_batch(self, queues: SystemQueues, gpu_idle: bool) -> Batch | None:
        if not gpu_idle:
            return None

        # 1. decode-prioritizing: if decode_queue is non-empty, always decode first
        if queues.decode_queue:
            # FCFS: take the earliest arriving query (queue head)
            q = queues.decode_queue[0]
            # Decode a fixed number of tokens (default: 1) for this query
            token_load = self.decode_tokens_per_step
            return Batch(jobs=[q], mode="decode", token_load=token_load)

        # 2. If no decode work exists, process prefill_queue (also FCFS)
        if queues.prefill_queue:
            q = queues.prefill_queue.pop(0)  # FCFS
            token_load = min(q.L, self.max_prefill_tokens)
            return Batch(jobs=[q], mode="prefill", token_load=token_load)

        # 3. No work to run
        return None


class PrefillFirstScheduler(BaseScheduler):
    """
    Alternative scheduling policy: Prefill-first + batching
    (used as a contrast to the baseline policy).

    Intuition:
    - As long as prefill_queue is non-empty:
        - Try to pack multiple queries into one prefill batch
          until hitting max_prefill_tokens.
        - This improves GPU utilization during prefill.
    - Only when no prefill work remains, decoding begins.
    - Decode phase:
        - Take up to max_decode_batch_size queries from decode_queue
          and decode exactly one token per query
          (“one token per query per batch”).

    Comparison:
    - Baseline (CompleteToEndScheduler):
        - decode-prioritizing, FCFS, one query decoded to completion.
    - PrefillFirstScheduler:
        - prefill-prioritizing with batching,
        - increases prefill throughput,
        - but may delay decode tokens and affect TTFT/TBT behavior.
    """

    def __init__(self,
                 max_prefill_tokens: int = 4096,
                 max_decode_batch_size: int = 1024):
        self.max_prefill_tokens = max_prefill_tokens
        self.max_decode_batch_size = max_decode_batch_size

    def select_next_batch(self, queues: SystemQueues, gpu_idle: bool) -> Batch | None:
        if not gpu_idle:
            return None

        # 1. Prefill-first: batch prefill queries while token budget allows
        if queues.prefill_queue:
            jobs: List[Query] = []
            token_budget = self.max_prefill_tokens

            # Simple greedy: take queries in order until budget is exhausted
            while queues.prefill_queue and token_budget > 0:
                q = queues.prefill_queue[0]
                if q.L <= token_budget:
                    jobs.append(q)
                    token_budget -= q.L
                    queues.prefill_queue.pop(0)
                else:
                    # If query is too long to fit:
                    # - If the batch is empty, allocate a batch for it alone.
                    # - Otherwise, stop here and leave it for the next batch.
                    if not jobs:
                        jobs.append(q)
                        token_budget = 0
                        queues.prefill_queue.pop(0)
                    break

            if not jobs:
                return None  # Safety guard

            token_load = sum(q.L for q in jobs)
            return Batch(jobs=jobs, mode="prefill", token_load=token_load)

        # 2. If no prefill work remains, decode up to max_decode_batch_size queries
        if queues.decode_queue:
            jobs = list(queues.decode_queue[:self.max_decode_batch_size])
            token_load = len(jobs)  # one token per query
            return Batch(jobs=jobs, mode="decode", token_load=token_load)

        # 3. Nothing to schedule
        return None
