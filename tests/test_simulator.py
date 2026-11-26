"""Properties of the simulator that must hold for any hand-over rule."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from policies import Always, CongestionPriced, FixedRule, LoadAware, Never, ThompsonBandit
from simulator import Config, Day, DayResult, Outcome, Policy, draw_day, simulate_day

CONFIG = Config()
RULES = ("never", "always", "fixed_rule", "load_aware", "congestion_priced", "bandit")
BY_BOT = (Outcome.SOLD_BY_BOT, Outcome.LOST_BY_BOT)
BY_PERSON = (Outcome.SOLD_BY_PERSON, Outcome.LOST_BY_PERSON)


def make_day(seed: int, config: Config = CONFIG) -> Day:
    return draw_day(config, np.random.default_rng(seed))


def make_rule(name: str) -> Policy:
    rules = {
        "never": Never(),
        "always": Always(),
        "fixed_rule": FixedRule(),
        "load_aware": LoadAware(CONFIG),
        "congestion_priced": CongestionPriced(CONFIG, price=0.2),
        "bandit": ThompsonBandit(np.random.default_rng(0), CONFIG.large_order_value),
    }
    return rules[name]


class Recorder:
    """Wraps a rule and records every call the simulator makes to it."""

    def __init__(self, rule: Policy) -> None:
        self.rule = rule
        self.decided: list[int] = []
        self.observed: list[tuple[int, bool, bool]] = []

    def decide(self, conversation, queue) -> bool:
        self.decided.append(conversation.index)
        return self.rule.decide(conversation, queue)

    def observe(self, conversation, handed_over, sold) -> None:
        self.observed.append((conversation.index, handed_over, sold))
        self.rule.observe(conversation, handed_over, sold)


def most_in_service_at_once(result: DayResult) -> int:
    served = ~np.isnan(result.service_start)
    times = np.concatenate([result.service_start[served], result.service_end[served]])
    change = np.repeat([1, -1], served.sum())
    order = np.lexsort((change, times))  # at equal times, count the end before the start
    return int(np.cumsum(change[order]).max())


@pytest.mark.parametrize("name", RULES)
def test_every_conversation_ends_in_exactly_one_outcome(name):
    day = make_day(1)
    recorder = Recorder(make_rule(name))
    result = simulate_day(day, CONFIG, recorder)
    n = len(day.arrival)

    assert recorder.decided == list(range(n))
    assert sorted(index for index, _, _ in recorder.observed) == list(range(n))
    for index, handed_over, sold in recorder.observed:
        assert handed_over == result.handed_over[index]
        assert sold == result.sold[index]

    assert np.bincount(result.outcome, minlength=len(Outcome)).sum() == n
    assert np.isin(result.outcome[~result.handed_over], BY_BOT).all()
    assert np.isin(result.outcome[result.handed_over], BY_PERSON + (Outcome.ABANDONED,)).all()
    served = ~np.isnan(result.service_start)
    assert np.array_equal(served, np.isin(result.outcome, BY_PERSON))


@pytest.mark.parametrize("name", RULES)
def test_same_seed_gives_the_same_day(name):
    first = simulate_day(make_day(3), CONFIG, make_rule(name))
    second = simulate_day(make_day(3), CONFIG, make_rule(name))
    other = simulate_day(make_day(4), CONFIG, make_rule(name))
    assert np.array_equal(first.outcome, second.outcome)
    assert np.array_equal(first.wait, second.wait)
    assert not np.array_equal(first.outcome, other.outcome)


@pytest.mark.parametrize("n_agents", [1, 3, 5])
def test_never_more_than_n_agents_in_service(n_agents):
    config = replace(CONFIG, n_agents=n_agents)
    for seed in range(5):
        day = make_day(seed, config)
        assert most_in_service_at_once(simulate_day(day, config, FixedRule())) <= n_agents
        # Handing everything over overloads the salespeople, so the limit is reached.
        assert most_in_service_at_once(simulate_day(day, config, Always())) == n_agents


def test_waits_are_non_negative_and_service_is_first_come_first_served():
    day = make_day(5)
    result = simulate_day(day, CONFIG, Always())
    served = ~np.isnan(result.service_start)
    assert (result.wait >= 0).all()
    assert (result.wait > 0).any()
    assert np.allclose(result.wait[served], (result.service_start - day.arrival)[served])
    assert (np.diff(result.service_start[served]) >= 0).all()  # indices are in arrival order


def test_nobody_waits_while_a_salesperson_is_free():
    day = make_day(6)
    result = simulate_day(day, CONFIG, FixedRule())
    waited = np.flatnonzero(result.wait > 0)
    assert len(waited) > 0
    assert not np.isnan(result.service_start[waited]).all()  # some who waited were served
    for i in waited:
        for moment in (day.arrival[i], day.arrival[i] + result.wait[i] / 2):
            in_service = (result.service_start <= moment) & (moment < result.service_end)
            assert in_service.sum() == CONFIG.n_agents


def test_customers_abandon_exactly_when_their_patience_runs_out():
    day = make_day(7)
    result = simulate_day(day, CONFIG, Always())
    abandoned = result.outcome == Outcome.ABANDONED
    served = ~np.isnan(result.service_start)
    assert abandoned.any()
    assert np.allclose(result.wait[abandoned], day.patience[abandoned])
    assert (result.wait[served] < day.patience[served]).all()


def test_never_hands_nothing_over_and_nobody_waits():
    day = make_day(8)
    result = simulate_day(day, CONFIG, Never())
    is_large = day.order_value > CONFIG.large_order_value
    p_sale = np.array(CONFIG.p_sale_bot)[day.kind] - CONFIG.large_order_bot_penalty * is_large
    assert not result.handed_over.any()
    assert (result.wait == 0).all()
    assert result.sales == (day.sale_draw < p_sale).sum()


def test_more_salespeople_shorten_the_mean_wait_on_average():
    def mean_wait(n_agents: int) -> float:
        config = replace(CONFIG, n_agents=n_agents)
        results = [simulate_day(make_day(seed, config), config, Always()) for seed in range(20)]
        return float(np.mean([result.wait.mean() for result in results]))

    waits = [mean_wait(n_agents) for n_agents in (2, 5, 8, 12)]
    assert all(later < earlier for earlier, later in pairwise(waits))


def test_unlimited_salespeople_means_no_queue():
    config = replace(CONFIG, n_agents=10_000)
    day = make_day(9, config)
    result = simulate_day(day, config, Always())
    assert (result.wait == 0).all()
    assert not (result.outcome == Outcome.ABANDONED).any()
    assert result.sales == (day.sale_draw < np.array(config.p_sale_person)[day.kind]).sum()


def test_abandonment_matches_the_queueing_formula():
    # With every conversation handed over and a constant arrival rate, the model is the
    # M/M/c+M ("Erlang A") queue, whose long-run share of abandonments is known exactly.
    config = replace(CONFIG, day_minutes=200_000.0, demand_sd=0.0)
    result = simulate_day(make_day(10, config), config, Always())
    simulated = (result.outcome == Outcome.ABANDONED).mean()

    arrival_rate = config.arrivals_per_minute
    in_system = np.arange(1, 300)
    waiting = np.maximum(in_system - config.n_agents, 0)
    leaving_rate = waiting / config.mean_patience_minutes
    service_rate = np.minimum(in_system, config.n_agents) / config.mean_service_minutes
    weight = np.cumprod(arrival_rate / (service_rate + leaving_rate))  # relative to empty
    probability = weight / (1 + weight.sum())
    expected = (leaving_rate * probability).sum() / arrival_rate

    assert 0.3 < expected < 0.5
    assert abs(simulated - expected) < 0.01
