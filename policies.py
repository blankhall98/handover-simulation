"""Hand-over rules. Each one decides, per conversation, whether a salesperson takes over.

All rules share the `Policy` interface from `simulator`: `decide` is called when a
conversation arrives, and `observe` is called once, later, with the outcome of the
action that was taken. The outcome of the other action is never shown.
"""

from __future__ import annotations

import math

import numpy as np

from simulator import Config, Conversation, Kind, Policy, QueueState


class StaticRule:
    """Base class for rules that do not learn from outcomes."""

    def observe(self, conversation: Conversation, handed_over: bool, sold: bool) -> None:
        """Ignore the outcome."""


class Never(StaticRule):
    """The bot keeps every conversation."""

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        return False


class Always(StaticRule):
    """Every conversation is handed over."""

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        return True


class FixedRule(StaticRule):
    """Hand over by kind of conversation, whatever the state of the queue."""

    def __init__(self, kinds: tuple[Kind, ...] = (Kind.OFF_CATALOGUE, Kind.DISCOUNT)) -> None:
        self.kinds = frozenset(kinds)

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        return conversation.kind in self.kinds


class LoadAware(StaticRule):
    """Hand over when the customer's own expected gain is positive.

    The gain is the salesperson's sale probability, times an approximate chance that
    the customer is still there when service starts, minus the bot's sale probability.
    The chance is exp(-expected wait / mean patience), which treats the wait as fixed at
    its mean, so the gain falls as the queue grows. This rule is given the true model
    parameters, which a real rule would have to estimate. It counts only the customer's
    own wait, not the extra wait it causes for customers who arrive later.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def expected_wait(self, queue: QueueState) -> float:
        """Expected minutes until service starts for a customer who joins the queue now."""
        if queue.busy < queue.n_agents:
            return 0.0
        return (queue.waiting + 1) * self.config.mean_service_minutes / queue.n_agents

    def own_gain(self, conversation: Conversation, queue: QueueState) -> float:
        """Expected gain in this customer's sale probability from a hand-over now."""
        p_stay = math.exp(-self.expected_wait(queue) / self.config.mean_patience_minutes)
        p_bot = self.config.p_bot(conversation.kind, conversation.order_value)
        return self.config.p_person(conversation.kind) * p_stay - p_bot

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        return self.own_gain(conversation, queue) > 0.0


class CongestionPriced(LoadAware):
    """`LoadAware` with a charge for the delay a hand-over causes to later customers.

    A conversation is handed over only if the customer's own expected gain exceeds
    `price` x (customers already with the salespeople, served or waiting) / n_agents.
    The charge stands for the sales that later customers lose because this one takes up
    a salesperson; it is small when most salespeople are free and grows as they fill up.
    `price` is a single number, to be chosen on days kept apart from any comparison.
    With a price of zero the rule is `LoadAware`.
    """

    def __init__(self, config: Config, price: float) -> None:
        super().__init__(config)
        self.price = price

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        load = (queue.busy + queue.waiting) / queue.n_agents
        return self.own_gain(conversation, queue) > self.price * load


class ThompsonBandit:
    """Contextual bandit: Thompson sampling with a Beta model per context and action.

    The context is (kind, large order or not, load on the salespeople). For each context
    and each action the rule keeps counts of sales and non-sales, starting from a
    uniform Beta(1, 1) prior. It learns only from the outcome of the action it took.
    Each sale is credited to its own conversation, so the rule does not see the delay
    that a hand-over causes for later customers.
    """

    def __init__(
        self, rng: np.random.Generator, large_order_value: float, long_queue: int = 3
    ) -> None:
        self.rng = rng
        self.large_order_value = large_order_value
        self.long_queue = long_queue
        shape = (len(Kind), 2, 3, 2)  # kind, large order, load level, action
        self.sales = np.zeros(shape)
        self.losses = np.zeros(shape)
        self._context_of_open: dict[int, tuple[int, int, int]] = {}

    def context(self, conversation: Conversation, queue: QueueState) -> tuple[int, int, int]:
        """Index of the context cell for a conversation and a queue state."""
        if queue.busy < queue.n_agents:
            load = 0  # a salesperson is free
        elif queue.waiting < self.long_queue:
            load = 1  # all busy, short queue
        else:
            load = 2  # all busy, long queue
        is_large = int(conversation.order_value > self.large_order_value)
        return int(conversation.kind), is_large, load

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        cell = self.context(conversation, queue)
        keep, hand_over = self.rng.beta(1.0 + self.sales[cell], 1.0 + self.losses[cell])
        self._context_of_open[conversation.index] = cell
        return bool(hand_over > keep)

    def observe(self, conversation: Conversation, handed_over: bool, sold: bool) -> None:
        cell = self._context_of_open.pop(conversation.index)
        counts = self.sales if sold else self.losses
        counts[(*cell, int(handed_over))] += 1


class Split:
    """Apply rule B to the flagged conversations of a day and rule A to the others.

    This is how a randomized experiment is run inside the simulator: the experiment's
    design chooses the flags, and both groups share the same salespeople.
    """

    def __init__(self, rule_a: Policy, rule_b: Policy, use_b: np.ndarray) -> None:
        self.rule_a, self.rule_b, self.use_b = rule_a, rule_b, use_b

    def decide(self, conversation: Conversation, queue: QueueState) -> bool:
        rule = self.rule_b if self.use_b[conversation.index] else self.rule_a
        return rule.decide(conversation, queue)

    def observe(self, conversation: Conversation, handed_over: bool, sold: bool) -> None:
        rule = self.rule_b if self.use_b[conversation.index] else self.rule_a
        rule.observe(conversation, handed_over, sold)
