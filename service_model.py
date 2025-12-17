# Batch+Single GPU
import random
from dataclasses import dataclass
from typing import List
from basic_types import Query

@dataclass
class Batch:
    """
    Batch(jobs=[q1, q2], mode='prefill', token_load=800)
    """
    jobs: List[Query]
    mode: str  # "prefill" or "decode"
    token_load: int

class GPUWorker:
    """
    Single GPU
    """
    def __init__(self, c: float, a: float, b0: int):
        """
        c: setup cost (ms)
        a: per-token cost beyond b0 (ms/token)
        b0: threshold
        """
        self.c = c
        self.a = a
        self.b0 = b0

        self.busy: bool = False
        self.current_batch: Batch | None = None
        self.busy_until: float = 0.0

    def service_time_deterministic(self, b: int) -> float:
        """
        deterministic loading model
        S(b) = c+a*max(0, b-b0)
        :input: token_load(b)
        :output: the time GPU needs
        """
        return self.c + self.a * max(0, b - self.b0)

    def assign_batch(self, batch: Batch, current_time: float) -> float:
        """
        GPU execute one GPU
        """
        assert not self.busy, "GPU should be idle when assigning new batch."
        self.busy = True
        self.current_batch = batch

        b = batch.token_load
        s = self.service_time_deterministic(b)  # 后面你可以改成随机 Exp 分布

        self.busy_until = current_time + s
        return self.busy_until

    def finish_batch(self):
        finished = self.current_batch
        self.busy = False
        self.current_batch = None
        return finished
