
from dataclasses import dataclass, field
import heapq
from enum import Enum, auto

class EventType(Enum):
    ARRIVAL = auto() # A new query arrives into the simulation system
    BATCH_DONE = auto() # a gpu batch finishes execution (either prefill or decode)
    SIM_END = auto() # a special event marking the simulation termination

@dataclass(order=True)
class Event:
    """
    event represents a scheduled simulation event with:
    - time: the timestamp when the event occurs
    - priority: resolves ties when two events occur at the same time
    - event_type: type of event
    - payload: a dictionary containing additional context
    """
    time: float
    priority: int
    event_type: EventType = field(compare=False)
    payload: dict = field(compare=False, default_factory=dict)

class QueryPhase(Enum):
    """
    A query moves through three phases:
    - wait_prefill: waiting for prefill stage
    - decoding: generating tokens
    - done: finished
    """
    WAIT_PREFILL = auto() 
    DECODING = auto()
    DONE = auto()

@dataclass
class Query:
    """
    Query models a single LLM inference request
    - id: Unique identifier
    - arrival_time: when the query enters the system
    - L: number of prefill tokens
    - B: total tokens to decode
    - decoded: how many decode tokens have been generated so far
    - phase: current phase of processing
    - ttft: time to first token
    - finish_time: completion time of the query
    
    """
    id: int 
    arrival_time: float 
    L: int          # prompt length (prefill tokens)
    B: int          # total decode tokens needed
    decoded: int = 0
    phase: QueryPhase = QueryPhase.WAIT_PREFILL # wait_prefill/decoding/done
    ttft: float | None = None   # time to first token
    finish_time: float | None = None
