"""One day of sales conversations, with hand-over to a shared queue of salespeople.

A chat bot answers every conversation. When a conversation arrives, a hand-over rule
(a policy) decides whether the bot keeps it or passes it to the salespeople, who serve
one first-come-first-served queue. A customer who is passed on may leave while waiting.

The model is SYNTHETIC. Every number in `Config` is chosen for illustration and none is
measured.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple, Protocol

import numpy as np


class Kind(IntEnum):
    """What the customer wants."""

    ROUTINE = 0
    OFF_CATALOGUE = 1  # a question about something outside the catalogue
    DISCOUNT = 2  # a request for a discount


class Outcome(IntEnum):
    """How a conversation ends. Each conversation ends in exactly one of these."""

    SOLD_BY_BOT = 0
    LOST_BY_BOT = 1
    SOLD_BY_PERSON = 2
    LOST_BY_PERSON = 3
    ABANDONED = 4  # handed over, but the customer left before being served


@dataclass(frozen=True)
class Config:
    """Model parameters. All are assumptions, not estimates."""

    day_minutes: float = 480.0  # arrivals stop after this; the queue is then emptied
    arrivals_per_minute: float = 1.0  # mean arrival rate on an average day
    demand_sd: float = 0.25  # day-to-day spread of demand (sd of the log of a day's rate)
    kind_shares: tuple[float, float, float] = (0.55, 0.25, 0.20)  # indexed by Kind
    median_order_value: float = 100.0
    order_value_sigma: float = 0.8  # order values are lognormal
    large_order_value: float = 250.0
    p_sale_bot: tuple[float, float, float] = (0.60, 0.30, 0.35)  # indexed by Kind
    large_order_bot_penalty: float = 0.10  # the bot closes large orders less often
    p_sale_person: tuple[float, float, float] = (0.70, 0.65, 0.70)  # indexed by Kind
    n_agents: int = 5  # salespeople serving the shared queue
    mean_service_minutes: float = 8.0  # service times are exponential
    mean_patience_minutes: float = 10.0  # time a customer is willing to wait, exponential

    @property
    def conversations_per_day(self) -> float:
        """Expected number of conversations in a day."""
        return self.arrivals_per_minute * self.day_minutes

    def p_bot(self, kind: Kind, order_value: float) -> float:
        """Probability of a sale if the bot keeps the conversation."""
        is_large = order_value > self.large_order_value
        return self.p_sale_bot[kind] - (self.large_order_bot_penalty if is_large else 0.0)

    def p_person(self, kind: Kind) -> float:
        """Probability of a sale if a salesperson serves the customer."""
        return self.p_sale_person[kind]


@dataclass(frozen=True)
class Day:
    """Everything random about one day, drawn before any rule is applied.

    Because the draws are fixed first, two rules can be run on the same day and any
    difference in the result is due to the rules alone.
    """

    arrival: np.ndarray  # minutes since opening, sorted
    kind: np.ndarray  # Kind codes
    order_value: np.ndarray
    service: np.ndarray  # minutes a salesperson would spend on the conversation
    patience: np.ndarray  # minutes the customer would wait in the queue before leaving
    sale_draw: np.ndarray  # uniform on [0, 1); a sale happens if it is below the sale probability


class Conversation(NamedTuple):
    """What a rule knows about a conversation when it decides."""

    index: int
    kind: Kind
    order_value: float


class QueueState(NamedTuple):
    """What a rule knows about the salespeople when it decides."""

    waiting: int  # customers in the queue, not yet served
    busy: int  # salespeople currently serving a customer
    n_agents: int


class Policy(Protocol):
    """A hand-over rule."""

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        """Return True to hand the conversation over, False to let the bot keep it."""

    def observe(self, conversation: Conversation, handed_over: bool, sold: bool) -> None:
        """Receive the outcome of the action taken, at the time it becomes known."""


@dataclass(frozen=True)
class DayResult:
    """What happened to each conversation of a day (arrays are indexed like `Day`)."""

    handed_over: np.ndarray  # bool
    outcome: np.ndarray  # Outcome codes
    wait: np.ndarray  # minutes spent in the queue; 0 if the bot kept the conversation
    service_start: np.ndarray  # NaN if never served by a salesperson
    service_end: np.ndarray  # NaN if never served by a salesperson

    @property
    def sold(self) -> np.ndarray:
        """True for each conversation that ended in a sale."""
        return (self.outcome == Outcome.SOLD_BY_BOT) | (self.outcome == Outcome.SOLD_BY_PERSON)

    @property
    def sales(self) -> int:
        """Number of sales in the day."""
        return int(self.sold.sum())


def draw_day(config: Config, rng: np.random.Generator) -> Day:
    """Draw one day's conversations and all the chance that will act on them."""
    busy_factor = rng.lognormal(-(config.demand_sd**2) / 2, config.demand_sd)  # mean 1
    n = rng.poisson(config.conversations_per_day * busy_factor)
    return Day(
        arrival=np.sort(rng.uniform(0.0, config.day_minutes, n)),
        kind=rng.choice(len(Kind), size=n, p=config.kind_shares),
        order_value=rng.lognormal(np.log(config.median_order_value), config.order_value_sigma, n),
        service=rng.exponential(config.mean_service_minutes, n),
        patience=rng.exponential(config.mean_patience_minutes, n),
        sale_draw=rng.uniform(size=n),
    )


def simulate_day(day: Day, config: Config, policy: Policy) -> DayResult:
    """Run one day under a hand-over rule and return what happened to each conversation."""
    return _Simulation(day, config, policy).run()


_ARRIVAL, _ABANDON, _SERVICE_END = 0, 1, 2
_OPEN = -1  # outcome code of a conversation that has not ended yet


class _Simulation:
    """Event loop for one day: arrivals, abandonments and ends of service, in time order."""

    def __init__(self, day: Day, config: Config, policy: Policy) -> None:
        n = len(day.arrival)
        self.day, self.config, self.policy = day, config, policy
        self.conversations = [
            Conversation(i, Kind(kind), value)
            for i, (kind, value) in enumerate(
                zip(day.kind.tolist(), day.order_value.tolist(), strict=True)
            )
        ]
        self.events = [(time, _ARRIVAL, i) for i, time in enumerate(day.arrival.tolist())]
        heapq.heapify(self.events)
        self.waiting: deque[int] = deque()
        self.busy = 0
        self.handed_over = np.zeros(n, dtype=bool)
        self.outcome = np.full(n, _OPEN)
        self.wait = np.zeros(n)
        self.service_start = np.full(n, np.nan)
        self.service_end = np.full(n, np.nan)

    def run(self) -> DayResult:
        """Process events until none are left, so every conversation has ended."""
        handlers = {_ARRIVAL: self._arrive, _ABANDON: self._abandon, _SERVICE_END: self._finish}
        while self.events:
            time, event, i = heapq.heappop(self.events)
            handlers[event](i, time)
        return DayResult(
            self.handed_over, self.outcome, self.wait, self.service_start, self.service_end
        )

    def _arrive(self, i: int, now: float) -> None:
        conversation = self.conversations[i]
        queue = QueueState(len(self.waiting), self.busy, self.config.n_agents)
        if not self.policy.decide(conversation, queue):
            p_sale = self.config.p_bot(conversation.kind, conversation.order_value)
            sold = self.day.sale_draw[i] < p_sale
            self._close(i, Outcome.SOLD_BY_BOT if sold else Outcome.LOST_BY_BOT)
            return
        self.handed_over[i] = True
        if self.busy < self.config.n_agents:
            self._start_service(i, now)
        else:
            self.waiting.append(i)
            heapq.heappush(self.events, (now + self.day.patience[i], _ABANDON, i))

    def _abandon(self, i: int, now: float) -> None:
        if i not in self.waiting:  # service began before the customer's patience ran out
            return
        self.waiting.remove(i)
        self.wait[i] = now - self.day.arrival[i]
        self._close(i, Outcome.ABANDONED)

    def _start_service(self, i: int, now: float) -> None:
        self.busy += 1
        self.wait[i] = now - self.day.arrival[i]
        self.service_start[i] = now
        self.service_end[i] = now + self.day.service[i]
        heapq.heappush(self.events, (self.service_end[i], _SERVICE_END, i))

    def _finish(self, i: int, now: float) -> None:
        self.busy -= 1
        sold = self.day.sale_draw[i] < self.config.p_person(self.conversations[i].kind)
        self._close(i, Outcome.SOLD_BY_PERSON if sold else Outcome.LOST_BY_PERSON)
        if self.waiting:
            self._start_service(self.waiting.popleft(), now)

    def _close(self, i: int, outcome: Outcome) -> None:
        """Record the final outcome and tell the rule what its action led to."""
        self.outcome[i] = outcome
        sold = outcome in (Outcome.SOLD_BY_BOT, Outcome.SOLD_BY_PERSON)
        self.policy.observe(self.conversations[i], bool(self.handed_over[i]), sold)
