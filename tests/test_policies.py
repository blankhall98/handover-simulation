"""Properties of the hand-over rules."""

from dataclasses import replace

import numpy as np
import pytest

from policies import (
    Always,
    CongestionPriced,
    FixedRule,
    LoadAware,
    Never,
    Split,
    ThompsonBandit,
)
from simulator import Config, Conversation, Kind, QueueState, draw_day, simulate_day

CONFIG = Config()
FREE = QueueState(waiting=0, busy=2, n_agents=5)


def all_busy(waiting: int) -> QueueState:
    return QueueState(waiting=waiting, busy=5, n_agents=5)


def make_bandit(seed: int = 0) -> ThompsonBandit:
    return ThompsonBandit(np.random.default_rng(seed), CONFIG.large_order_value)


def test_fixed_rule_hands_over_exactly_the_listed_kinds():
    day = draw_day(CONFIG, np.random.default_rng(1))
    result = simulate_day(day, CONFIG, FixedRule((Kind.DISCOUNT,)))
    assert np.array_equal(result.handed_over, day.kind == Kind.DISCOUNT)
    assert result.handed_over.any() and not result.handed_over.all()


@pytest.mark.parametrize("kind", list(Kind))
def test_load_aware_hands_over_less_as_the_queue_grows(kind):
    rule = LoadAware(CONFIG)
    conversation = Conversation(0, kind, 100.0)
    decisions = [rule.decide(conversation, all_busy(waiting)) for waiting in range(40)]
    assert rule.decide(conversation, FREE)  # a salesperson sells more often, and one is free
    assert not decisions[-1]  # a very long queue is never worth joining
    assert decisions == sorted(decisions, reverse=True)  # once it stops, it stays stopped


def test_load_aware_tolerates_a_longer_queue_when_the_gain_is_larger():
    rule = LoadAware(CONFIG)

    def queue_lengths_joined(kind: Kind) -> int:
        conversation = Conversation(0, kind, 100.0)
        return sum(rule.decide(conversation, all_busy(waiting)) for waiting in range(40))

    assert queue_lengths_joined(Kind.DISCOUNT) > queue_lengths_joined(Kind.ROUTINE)


def test_congestion_price_of_zero_is_the_load_aware_rule():
    day = draw_day(CONFIG, np.random.default_rng(4))
    load_aware = simulate_day(day, CONFIG, LoadAware(CONFIG))
    free_of_charge = simulate_day(day, CONFIG, CongestionPriced(CONFIG, price=0.0))
    priced = simulate_day(day, CONFIG, CongestionPriced(CONFIG, price=0.2))
    assert np.array_equal(load_aware.handed_over, free_of_charge.handed_over)
    assert not np.array_equal(load_aware.handed_over, priced.handed_over)


def test_congestion_charge_grows_with_the_price_and_with_the_load():
    conversation = Conversation(0, Kind.ROUTINE, 100.0)
    states = [QueueState(waiting=0, busy=busy, n_agents=5) for busy in range(6)]
    states += [all_busy(waiting) for waiting in range(1, 10)]  # ordered from idle to crowded
    handed_over_states = []
    for price in (0.0, 0.1, 0.2, 0.4, 0.8):
        decisions = [CongestionPriced(CONFIG, price).decide(conversation, s) for s in states]
        assert decisions[0]  # nobody is with the salespeople, so there is nothing to charge
        assert decisions == sorted(decisions, reverse=True)  # stops as the load grows
        handed_over_states.append(sum(decisions))
    assert handed_over_states == sorted(handed_over_states, reverse=True)  # and as price grows
    assert handed_over_states[0] > handed_over_states[-1]


def test_congestion_price_keeps_salespeople_free_for_the_larger_gain():
    rule = CongestionPriced(CONFIG, price=0.2)
    four_busy = QueueState(waiting=0, busy=4, n_agents=5)
    assert LoadAware(CONFIG).decide(Conversation(0, Kind.ROUTINE, 100.0), four_busy)
    assert not rule.decide(Conversation(0, Kind.ROUTINE, 100.0), four_busy)
    assert rule.decide(Conversation(0, Kind.DISCOUNT, 100.0), four_busy)


def test_congestion_charge_counts_customers_who_are_waiting():
    # With endless patience the customer's own gain (0.35) ignores the queue, so only the
    # charge, 0.2 x (5 served + waiting) / 5, can stop a hand-over: it does from 4 waiting.
    patient = replace(CONFIG, mean_patience_minutes=1e12)
    rule = CongestionPriced(patient, price=0.2)
    conversation = Conversation(0, Kind.DISCOUNT, 100.0)
    assert rule.decide(conversation, all_busy(3))
    assert not rule.decide(conversation, all_busy(4))


def test_bandit_updates_only_the_action_it_took():
    bandit = make_bandit()
    conversation = Conversation(0, Kind.DISCOUNT, 100.0)
    handed_over = bandit.decide(conversation, FREE)
    assert bandit.sales.sum() == 0 and bandit.losses.sum() == 0  # deciding teaches nothing

    bandit.observe(conversation, handed_over, sold=True)
    cell = bandit.context(conversation, FREE)
    assert bandit.sales[(*cell, int(handed_over))] == 1
    assert bandit.sales.sum() == 1 and bandit.losses.sum() == 0


def test_bandit_counts_match_what_happened_in_a_day():
    day = draw_day(CONFIG, np.random.default_rng(2))
    bandit = make_bandit()
    result = simulate_day(day, CONFIG, bandit)
    total = bandit.sales + bandit.losses
    for action, taken in ((0, ~result.handed_over), (1, result.handed_over)):
        assert total[..., action].sum() == taken.sum()
        assert bandit.sales[..., action].sum() == result.sold[taken].sum()
    assert 0 < result.handed_over.sum() < len(day.arrival)  # it tried both actions


def test_bandit_learns_an_easy_problem():
    # Without a queue, a person is much better for discounts and much worse for routine.
    config = replace(
        CONFIG, n_agents=10_000, p_sale_bot=(0.9, 0.5, 0.1), p_sale_person=(0.2, 0.5, 0.9)
    )
    bandit = make_bandit()
    for seed in range(5):
        simulate_day(draw_day(config, np.random.default_rng(seed)), config, bandit)
    day = draw_day(config, np.random.default_rng(99))
    result = simulate_day(day, config, bandit)
    assert result.handed_over[day.kind == Kind.DISCOUNT].mean() > 0.95
    assert result.handed_over[day.kind == Kind.ROUTINE].mean() < 0.05


def test_split_uses_and_informs_only_the_assigned_rule():
    day = draw_day(CONFIG, np.random.default_rng(3))
    use_b = np.arange(len(day.arrival)) % 3 == 0
    bandit_a, bandit_b = make_bandit(1), make_bandit(2)
    simulate_day(day, CONFIG, Split(bandit_a, bandit_b, use_b))
    assert (bandit_a.sales + bandit_a.losses).sum() == (~use_b).sum()
    assert (bandit_b.sales + bandit_b.losses).sum() == use_b.sum()

    result = simulate_day(day, CONFIG, Split(Never(), Always(), use_b))
    assert np.array_equal(result.handed_over, use_b)
