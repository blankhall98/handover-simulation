"""Properties of the experimental designs, the estimators and the tables."""

from dataclasses import replace
from itertools import combinations

import numpy as np

from experiments import (
    BY_CONVERSATION,
    BY_DAY_MEANS,
    PRICES,
    assign_by_block,
    assign_by_conversation,
    assign_by_day,
    compare_designs,
    compare_rules,
    daily_means_estimate,
    daily_sales,
    designs_table,
    error_summary,
    make_days,
    mean_ci,
    ratio_estimate,
    rules_table,
    run_days,
    run_experiment,
    sensitivity_settings,
    true_effect,
    tune_price,
    whole_day_experiment,
)
from policies import Always, CongestionPriced, FixedRule, Never, Split
from simulator import Config, Kind, simulate_day

CONFIG = Config()
NO_QUEUE = replace(CONFIG, n_agents=10_000)  # so many salespeople that nobody ever waits


def sold_under(days, config, rule) -> list[np.ndarray]:
    return [result.sold for result in run_days(days, config, rule)]


def outcomes_under_own_rule(days, config, use_b) -> np.ndarray:
    """Outcome of each conversation if its assigned rule were applied to everyone."""
    all_a = np.concatenate([result.outcome for result in run_days(days, config, FixedRule())])
    all_b = np.concatenate([result.outcome for result in run_days(days, config, Always())])
    return np.where(np.concatenate(use_b), all_b, all_a)


def outcomes_in_experiment(days, config, use_b) -> np.ndarray:
    """Outcome of each conversation when the two rules share the salespeople."""
    return np.concatenate(
        [
            simulate_day(day, config, Split(FixedRule(), Always(), flags)).outcome
            for day, flags in zip(days, use_b, strict=True)
        ]
    )


def test_mean_ci_on_a_known_sample():
    mean, half_width = mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert mean == 3.0
    assert np.isclose(half_width, 1.96 * np.sqrt(2.5 / 5))


def test_block_design_gives_whole_blocks_to_one_rule():
    days = make_days(CONFIG, 6, [0])
    use_b = assign_by_block(days, CONFIG, 60.0, np.random.default_rng(0))
    block_means = [
        flags[(day.arrival // 60.0) == block].mean()
        for day, flags in zip(days, use_b, strict=True)
        for block in range(8)
    ]
    assert set(block_means) == {0.0, 1.0}
    assert sum(block_means) == len(block_means) / 2  # half of the 48 blocks use rule B


def test_day_design_gives_whole_days_to_one_rule():
    days = make_days(CONFIG, 6, [0])
    use_b = assign_by_day(days, np.random.default_rng(0))
    assert [len(flags) for flags in use_b] == [len(day.arrival) for day in days]
    assert sorted(flags.mean() for flags in use_b) == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_without_a_queue_no_conversation_affects_another():
    days = make_days(NO_QUEUE, 3, [1])
    use_b = assign_by_conversation(days, np.random.default_rng(1))
    assert np.array_equal(
        outcomes_in_experiment(days, NO_QUEUE, use_b),
        outcomes_under_own_rule(days, NO_QUEUE, use_b),
    )


def test_with_a_shared_queue_conversations_affect_each_other():
    days = make_days(CONFIG, 3, [1])
    use_b = assign_by_conversation(days, np.random.default_rng(1))
    in_experiment = outcomes_in_experiment(days, CONFIG, use_b)
    under_own_rule = outcomes_under_own_rule(days, CONFIG, use_b)
    assert (in_experiment != under_own_rule).mean() > 0.02


def test_a_by_day_experiment_matches_each_rule_run_alone():
    days = make_days(CONFIG, 4, [2])
    use_b = assign_by_day(days, np.random.default_rng(2))
    simulated = run_experiment(days, CONFIG, FixedRule(), Always(), use_b)
    sold_a = sold_under(days, CONFIG, FixedRule())
    sold_b = sold_under(days, CONFIG, Always())
    shortcut = whole_day_experiment(sold_a, sold_b, use_b)
    assert all(np.array_equal(x, y) for x, y in zip(simulated, shortcut, strict=True))
    assert not all(np.array_equal(x, y) for x, y in zip(sold_a, sold_b, strict=True))


def test_estimators_and_true_effect_agree_with_a_direct_count():
    days = make_days(NO_QUEUE, 2, [3])
    use_b = assign_by_conversation(days, np.random.default_rng(3))
    sold_a = sold_under(days, NO_QUEUE, Never())
    sold_b = sold_under(days, NO_QUEUE, Always())
    flags = np.concatenate(use_b)
    all_a, all_b = np.concatenate(sold_a), np.concatenate(sold_b)

    sold = run_experiment(days, NO_QUEUE, Never(), Always(), use_b)
    expected = (all_b[flags].mean() - all_a[~flags].mean()) * len(flags) / 2
    assert np.isclose(ratio_estimate(sold, use_b), expected)
    assert np.isclose(true_effect(sold_a, sold_b), (all_b.sum() - all_a.sum()) / 2)
    assert true_effect(sold_a, sold_b) > 0  # without a queue, a salesperson sells more often

    by_day = [np.full(len(sold_a[0]), True), np.full(len(sold_a[1]), False)]
    one_day_each = whole_day_experiment(sold_a, sold_b, by_day)
    assert daily_means_estimate(one_day_each, by_day) == sold_b[0].sum() - sold_a[1].sum()


def test_mean_daily_sales_is_exactly_unbiased_over_all_day_assignments():
    days = make_days(CONFIG, 4, [6])
    sold_a = sold_under(days, CONFIG, FixedRule())
    sold_b = sold_under(days, CONFIG, Always())
    means, ratios = [], []
    for days_with_b in combinations(range(4), 2):  # all six ways to give two days to B
        use_b = [np.full(len(day.arrival), d in days_with_b) for d, day in enumerate(days)]
        sold = whole_day_experiment(sold_a, sold_b, use_b)
        means.append(daily_means_estimate(sold, use_b))
        ratios.append(ratio_estimate(sold, use_b))
    truth = true_effect(sold_a, sold_b)
    assert np.isclose(np.mean(means), truth)
    assert not np.isclose(np.mean(ratios), truth)  # the ratio of sums is not exactly unbiased


def test_all_designs_show_no_bias_without_a_queue():
    truth, errors = compare_designs(
        NO_QUEUE,
        FixedRule(),
        Always(),
        n_experiments=80,
        days_per_experiment=4,
        seed=4,
        n_day_assignments=6,
    )
    assert truth.mean() > 20  # the effect is far from zero, so the check below has teeth
    assert len(errors) == 4
    for name, values in errors.items():
        bias, half_width = mean_ci(values.mean(axis=1))
        assert abs(bias) < half_width * 4 / 1.96, name  # within four standard errors
        if name != BY_DAY_MEANS:  # that estimator is noisy; another test checks it exactly
            assert half_width < 0.15 * truth.mean(), name  # and the standard error is small


def test_randomizing_conversations_is_biased_with_a_shared_queue():
    truth, errors = compare_designs(
        CONFIG,
        FixedRule(),
        Always(),
        n_experiments=30,
        days_per_experiment=2,
        seed=5,
        n_day_assignments=1,
    )
    bias, half_width = mean_ci(errors[BY_CONVERSATION][:, 0])
    assert bias > 3 * half_width  # the same check as above detects the bias here


def test_error_summary_is_consistent():
    errors = np.array([[1.0, 3.0], [2.0, 6.0]])
    bias, sd, rmse = error_summary(errors)
    assert bias == 3.0
    assert np.isclose(sd, np.sqrt(3.5))
    assert np.isclose(rmse**2, bias**2 + sd**2)


def test_price_is_tuned_on_days_that_the_comparison_does_not_use():
    price, mean_sales = tune_price(CONFIG, n_days=5, seed=7)
    assert tuple(mean_sales) == PRICES
    assert mean_sales[price] == max(mean_sales.values())

    tuning_days = make_days(CONFIG, 5, [7, 4])
    direct = daily_sales(run_days(tuning_days, CONFIG, CongestionPriced(CONFIG, PRICES[2])))
    assert np.isclose(mean_sales[PRICES[2]], direct.mean())
    comparison_days = make_days(CONFIG, 5, [7, 1])
    for tuning_day in tuning_days:
        assert not any(
            np.array_equal(tuning_day.sale_draw, day.sale_draw) for day in comparison_days
        )


def test_sensitivity_settings_change_one_thing_at_a_time():
    settings = sensitivity_settings(CONFIG)
    assert next(iter(settings.values())) == CONFIG
    for setting in settings.values():
        only_routine_changed = replace(
            setting,
            n_agents=CONFIG.n_agents,
            p_sale_person=(CONFIG.p_sale_person[Kind.ROUTINE], *setting.p_sale_person[1:]),
        )
        assert only_routine_changed == CONFIG
        changed_people = setting.n_agents != CONFIG.n_agents
        changed_advantage = setting.p_sale_person != CONFIG.p_sale_person
        assert not (changed_people and changed_advantage)
        assert all(0.0 <= p <= 1.0 for p in setting.p_sale_person)
    advantages = {
        round(s.p_sale_person[Kind.ROUTINE] - s.p_sale_bot[Kind.ROUTINE], 2)
        for s in settings.values()
    }
    assert advantages == {0.0, 0.1, 0.2, 0.35}
    assert {s.n_agents for s in settings.values()} == {3, 5, 8, 12}


def test_tables_are_plain_ascii():
    results = compare_rules(CONFIG, n_days=2, seed=8, price=0.2)
    truth, errors = compare_designs(
        CONFIG,
        FixedRule(),
        Always(),
        n_experiments=2,
        days_per_experiment=2,
        seed=8,
        n_day_assignments=2,
    )
    for table in (rules_table(results), designs_table(truth, errors)):
        assert table.isascii()
        assert "+/-" in table
