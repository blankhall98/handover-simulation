"""Three experiments on the hand-over simulation.

(a) Compare the hand-over rules by sales per day over many simulated days.
(b) Estimate the effect of replacing rule A with rule B under randomized designs (by
    conversation, by time block, by day) and compare each estimate with the true
    effect, which the simulator can compute by running each rule on every conversation.
(c) Repeat both comparisons under other parameter values.

Run with:  python experiments.py [--figures figures]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from policies import (
    Always,
    CongestionPriced,
    FixedRule,
    LoadAware,
    Never,
    Split,
    ThompsonBandit,
)
from simulator import Config, Day, DayResult, Kind, Outcome, Policy, draw_day, simulate_day

SEED = 2026
N_DAYS = 200  # days in the comparison of rules
N_TUNING_DAYS = 100  # separate days, used only to choose the congestion price
PRICES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)  # candidate congestion prices
N_EXPERIMENTS = 150  # simulated experiments per pair of rules
DAYS_PER_EXPERIMENT = 14
BLOCK_MINUTES = 60.0
N_DAY_ASSIGNMENTS = 200  # random assignments of whole days tried in each experiment

BY_CONVERSATION = "by conversation"
BY_BLOCK = f"by {BLOCK_MINUTES:.0f}-minute block"
BY_DAY_RATIO = "by day, ratio of sums"
BY_DAY_MEANS = "by day, mean daily sales"


def make_days(config: Config, n_days: int, seed: Sequence[int]) -> list[Day]:
    """Draw `n_days` independent days; the same seed always gives the same days."""
    return [draw_day(config, np.random.default_rng([*seed, d])) for d in range(n_days)]


def run_days(days: Sequence[Day], config: Config, policy: Policy) -> list[DayResult]:
    """Run a rule on each day in turn. A rule that learns keeps what it has learned."""
    return [simulate_day(day, config, policy) for day in days]


def mean_ci(values: Sequence[float]) -> tuple[float, float]:
    """Mean and half-width of a 95% confidence interval (normal approximation)."""
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(1.96 * array.std(ddof=1) / np.sqrt(len(array)))


def plus_minus(values: Sequence[float]) -> str:
    """Format a mean and its confidence interval, in ASCII so that any console shows it."""
    mean, half_width = mean_ci(values)
    return f"{round(mean, 1) + 0.0:+.1f} +/- {half_width:.1f}"  # adding 0.0 turns -0.0 into 0.0


# ---------------------------------------------------------------- (a) compare the rules


def daily_sales(results: Sequence[DayResult]) -> np.ndarray:
    """Number of sales on each day."""
    return np.array([result.sales for result in results])


def tune_price(config: Config, n_days: int, seed: int) -> tuple[float, dict[float, float]]:
    """Choose the congestion price that sells most on tuning days.

    The tuning days have their own seed and are used for nothing else. Returns the
    chosen price and the mean sales per day of every candidate.
    """
    days = make_days(config, n_days, [seed, 4])
    mean_sales = {
        price: float(daily_sales(run_days(days, config, CongestionPriced(config, price))).mean())
        for price in PRICES
    }
    return max(mean_sales, key=mean_sales.__getitem__), mean_sales


def standard_rules(config: Config, seed: int, price: float) -> dict[str, Policy]:
    """The six rules that are compared."""
    return {
        "never": Never(),
        "always": Always(),
        "fixed_rule": FixedRule(),
        "load_aware": LoadAware(config),
        "congestion_priced": CongestionPriced(config, price),
        "bandit": ThompsonBandit(np.random.default_rng([seed, 0]), config.large_order_value),
    }


def compare_rules(
    config: Config, n_days: int, seed: int, price: float
) -> dict[str, list[DayResult]]:
    """Run every rule on the same days. The bandit starts with no data on day 1."""
    days = make_days(config, n_days, [seed, 1])
    rules = standard_rules(config, seed, price)
    return {name: run_days(days, config, rule) for name, rule in rules.items()}


def rule_row(name: str, days: Sequence[DayResult], baseline_sales: np.ndarray) -> str:
    """One line of the table: sales, difference from the baseline, and queue figures."""
    sales = daily_sales(days)
    handed = np.concatenate([day.handed_over for day in days])
    row = (
        f"{name:<18}{plus_minus(sales).lstrip('+'):>15}"
        f"{plus_minus(sales - baseline_sales):>16}{handed.mean():>13.0%}"
    )
    if not handed.any():
        return row + f"{'-':>11}{'-':>11}"
    wait = np.concatenate([day.wait for day in days])[handed]
    abandoned = np.concatenate([day.outcome for day in days])[handed] == Outcome.ABANDONED
    return row + f"{wait.mean():>7.1f} min{abandoned.mean():>11.0%}"


def rules_table(results: dict[str, list[DayResult]], baseline: str = "fixed_rule") -> str:
    """Sales per day for each rule, with the paired difference from the baseline rule.

    The last three columns are the share of conversations handed over, and the mean
    wait and the share who abandoned among those handed over.
    """
    header = (
        f"{'rule':<18}{'sales/day':>15}{'vs ' + baseline:>16}"
        f"{'handed over':>13}{'mean wait':>11}{'abandoned':>11}"
    )
    baseline_sales = daily_sales(results[baseline])
    rows = [rule_row(name, days, baseline_sales) for name, days in results.items()]
    return "\n".join([header, *rows])


# ------------------------------------------------------- (b) compare experimental designs


def assign_by_conversation(days: Sequence[Day], rng: np.random.Generator) -> list[np.ndarray]:
    """Give each conversation to rule B with probability one half, independently."""
    return [rng.random(len(day.arrival)) < 0.5 for day in days]


def assign_by_block(
    days: Sequence[Day], config: Config, block_minutes: float, rng: np.random.Generator
) -> list[np.ndarray]:
    """Give whole time blocks to rule B: half of all blocks, chosen at random."""
    blocks_per_day = int(np.ceil(config.day_minutes / block_minutes))
    n_blocks = blocks_per_day * len(days)
    block_uses_b = (rng.permutation(n_blocks) < n_blocks // 2).reshape(len(days), blocks_per_day)
    return [
        block_uses_b[d, (day.arrival // block_minutes).astype(int)] for d, day in enumerate(days)
    ]


def assign_by_day(days: Sequence[Day], rng: np.random.Generator) -> list[np.ndarray]:
    """Give whole days to rule B: half of the days, chosen at random."""
    day_uses_b = rng.permutation(len(days)) < len(days) // 2
    return [np.full(len(day.arrival), uses_b) for day, uses_b in zip(days, day_uses_b, strict=True)]


def run_experiment(
    days: Sequence[Day],
    config: Config,
    rule_a: Policy,
    rule_b: Policy,
    use_b: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Simulate an experiment. Return, for each day, which conversations ended in a sale."""
    return [
        simulate_day(day, config, Split(rule_a, rule_b, flags)).sold
        for day, flags in zip(days, use_b, strict=True)
    ]


def whole_day_experiment(
    sold_a: Sequence[np.ndarray], sold_b: Sequence[np.ndarray], use_b: Sequence[np.ndarray]
) -> list[np.ndarray]:
    """The result of a by-day experiment, taken from each rule's own run of the days.

    A day given wholly to one rule is identical to that rule's run of the day (a test
    checks this), so a by-day experiment needs no new simulation.
    """
    return [b if flags.all() else a for a, b, flags in zip(sold_a, sold_b, use_b, strict=True)]


def true_effect(sold_a: Sequence[np.ndarray], sold_b: Sequence[np.ndarray]) -> float:
    """Mean daily sales with rule B on every conversation, minus the same with rule A."""
    return float(sum(day.sum() for day in sold_b) - sum(day.sum() for day in sold_a)) / len(sold_a)


def ratio_estimate(sold: Sequence[np.ndarray], use_b: Sequence[np.ndarray]) -> float:
    """Share of conversations sold under B minus the share under A, in sales per day.

    Each share is a ratio of sums over the whole experiment. The difference is
    multiplied by the mean number of conversations per day in the experiment.
    """
    all_sold, flags = np.concatenate(sold), np.concatenate(use_b)
    per_day = len(all_sold) / len(sold)
    return float(all_sold[flags].mean() - all_sold[~flags].mean()) * per_day


def daily_means_estimate(sold: Sequence[np.ndarray], use_b: Sequence[np.ndarray]) -> float:
    """Mean daily sales on rule-B days minus the mean on rule-A days (by-day design only)."""
    sales = np.array([day.sum() for day in sold])
    day_uses_b = np.array([flags.all() for flags in use_b])
    return float(sales[day_uses_b].mean() - sales[~day_uses_b].mean())


def by_day_errors(
    days: Sequence[Day],
    sold_a: Sequence[np.ndarray],
    sold_b: Sequence[np.ndarray],
    n_assignments: int,
    rng: np.random.Generator,
) -> tuple[list[float], list[float]]:
    """Errors of the two by-day estimators over many random assignments of the days."""
    truth = true_effect(sold_a, sold_b)
    ratio_errors, means_errors = [], []
    for _ in range(n_assignments):
        use_b = assign_by_day(days, rng)
        sold = whole_day_experiment(sold_a, sold_b, use_b)
        ratio_errors.append(ratio_estimate(sold, use_b) - truth)
        means_errors.append(daily_means_estimate(sold, use_b) - truth)
    return ratio_errors, means_errors


def compare_designs(
    config: Config,
    rule_a: Policy,
    rule_b: Policy,
    n_experiments: int,
    days_per_experiment: int,
    seed: int,
    n_day_assignments: int = N_DAY_ASSIGNMENTS,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Simulate many experiments. Return the true effects and each design's errors.

    Every experiment gets fresh days. An error is an estimate minus the true effect on
    the days of its own experiment. Each array of errors has one row per experiment
    and one column per random assignment: one for the designs that need a simulation,
    `n_day_assignments` for the by-day designs, which do not.
    """
    truth = np.empty(n_experiments)
    errors: dict[str, list[list[float]]] = {
        name: [] for name in (BY_CONVERSATION, BY_BLOCK, BY_DAY_RATIO, BY_DAY_MEANS)
    }
    for r in range(n_experiments):
        days = make_days(config, days_per_experiment, [seed, 2, r])
        rng = np.random.default_rng([seed, 3, r])
        sold_a = [result.sold for result in run_days(days, config, rule_a)]
        sold_b = [result.sold for result in run_days(days, config, rule_b)]
        truth[r] = true_effect(sold_a, sold_b)
        shared_queue_designs = {
            BY_CONVERSATION: assign_by_conversation(days, rng),
            BY_BLOCK: assign_by_block(days, config, BLOCK_MINUTES, rng),
        }
        for name, use_b in shared_queue_designs.items():
            sold = run_experiment(days, config, rule_a, rule_b, use_b)
            errors[name].append([ratio_estimate(sold, use_b) - truth[r]])
        ratio_errors, means_errors = by_day_errors(days, sold_a, sold_b, n_day_assignments, rng)
        errors[BY_DAY_RATIO].append(ratio_errors)
        errors[BY_DAY_MEANS].append(means_errors)
    return truth, {name: np.array(values) for name, values in errors.items()}


def error_summary(errors: np.ndarray) -> tuple[float, float, float]:
    """Bias, standard deviation and root-mean-square error of an array of errors.

    All three describe the same errors (estimate minus the true effect of the same
    experiment), so rmse squared equals bias squared plus sd squared.
    """
    return float(errors.mean()), float(errors.std()), float(np.sqrt(np.mean(errors**2)))


def designs_table(truth: np.ndarray, errors: dict[str, np.ndarray]) -> str:
    """Bias, spread and root-mean-square error of each design's estimates.

    The interval of the bias treats experiments, not assignments, as the independent
    units: it is computed from the mean error of each experiment.
    """
    lines = [
        f"true effect: {plus_minus(truth)} sales/day",
        f"{'design':<26}{'bias':>16}{'sd':>7}{'rmse':>7}",
    ]
    for name, values in errors.items():
        _, sd, rmse = error_summary(values)
        lines.append(f"{name:<26}{plus_minus(values.mean(axis=1)):>16}{sd:>7.1f}{rmse:>7.1f}")
    return "\n".join(lines)


# ----------------------------------------------------------------- (c) other parameters

SENSITIVITY_DAYS = 100
SENSITIVITY_TUNING_DAYS = 60
SENSITIVITY_EXPERIMENTS = 30
SENSITIVITY_DAYS_PER_EXPERIMENT = 7


def sensitivity_settings(config: Config) -> dict[str, Config]:
    """The baseline, and settings that change the person's advantage or the team size.

    The advantage is the salesperson's sale probability minus the bot's. In the baseline
    it is 0.10 for routine conversations and 0.35 for the two kinds the fixed rule hands
    over, so the fixed rule starts well placed. At 0.35 for routine, no kind stands out.
    """
    settings = {"baseline": config}
    for advantage in (0.0, 0.2, 0.35):
        p_routine = config.p_sale_bot[Kind.ROUTINE] + advantage
        p_person = (p_routine, *config.p_sale_person[1:])
        name = f"routine advantage {advantage:.2f}"
        settings[name] = replace(config, p_sale_person=p_person)
    for n_agents in (3, 8, 12):
        settings[f"{n_agents} salespeople"] = replace(config, n_agents=n_agents)
    return settings


def sensitivity_row(name: str, config: Config, seed: int) -> str:
    """One setting: each rule against the fixed rule, and the by-conversation bias."""
    price, _ = tune_price(config, SENSITIVITY_TUNING_DAYS, seed)
    results = compare_rules(config, SENSITIVITY_DAYS, seed, price)
    sales = {rule: daily_sales(days) for rule, days in results.items()}
    best = max(sales, key=lambda rule: sales[rule].mean())
    _, errors = compare_designs(
        config,
        FixedRule(),
        LoadAware(config),
        SENSITIVITY_EXPERIMENTS,
        SENSITIVITY_DAYS_PER_EXPERIMENT,
        seed,
        n_day_assignments=1,
    )
    cells = [
        plus_minus(sales[rule] - sales["fixed_rule"]) + ("*" if rule == best else " ")
        for rule in ("load_aware", "congestion_priced", "bandit")
    ]
    return (
        f"{name:<24}{sales['fixed_rule'].mean():>7.1f}{cells[0]:>16}{cells[1]:>18}"
        f"{price:>6.2f}{cells[2]:>16}{plus_minus(errors[BY_CONVERSATION][:, 0]):>15}"
    )


def sensitivity_table(config: Config, seed: int) -> str:
    """Rules against the fixed rule, and the by-conversation bias, in each setting.

    The price of `congestion_priced` is chosen again in each setting, on that setting's
    tuning days. A star marks the rule with the most sales of all six. The last column
    is the bias of the by-conversation design for A = fixed_rule, B = load_aware.
    """
    header = (
        f"{'setting':<24}{'fixed':>7}{'load_aware':>15} {'congestion_priced':>17} "
        f"{'price':>6}{'bandit':>15} {'by-conv. bias':>15}"
    )
    rows = [
        sensitivity_row(name, setting, seed)
        for name, setting in sensitivity_settings(config).items()
    ]
    return "\n".join([header, *rows])


# ------------------------------------------------------------------------------ figure


def save_figure(
    comparisons: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]], path: Path
) -> None:
    """Save one panel per pair of rules: where the errors of each design fall.

    For each design the dot is the mean error (the bias) and the line runs from the
    5th to the 95th percentile of the errors.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = (BY_CONVERSATION, BY_BLOCK, BY_DAY_RATIO)
    blue, ink, grid = "#2a78d6", "#52514e", "#e6e5e0"
    figure, axes = plt.subplots(1, len(comparisons), figsize=(10.5, 2.7), sharey=True)
    for axis, (title, (_, errors)) in zip(np.atleast_1d(axes), comparisons.items(), strict=True):
        axis.grid(axis="x", color=grid, linewidth=0.8)
        axis.axvline(0.0, color=ink, linewidth=1.0)
        for row, name in enumerate(shown):
            low, high = np.percentile(errors[name], [5, 95])
            mean = errors[name].mean()
            axis.plot([low, high], [row, row], color=blue, linewidth=2, solid_capstyle="round")
            axis.plot(mean, row, "o", color=blue, markersize=9, markeredgecolor="white")
            axis.annotate(
                f"{round(mean, 1) + 0.0:+.1f}",
                (mean, row),
                (0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=ink,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
            )
        axis.set_yticks(range(len(shown)), shown)
        axis.set_ylim(len(shown) - 0.5, -0.6)
        axis.set_title(title, fontsize=9, loc="left", color=ink)
        axis.set_xlabel("estimate minus true effect (sales per day)", fontsize=8, color=ink)
        axis.tick_params(length=0, labelsize=8, labelcolor=ink)
        axis.spines[:].set_visible(False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor="white")


def main() -> None:
    """Run the three experiments and print their tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figures", type=Path, help="folder in which to save the figure")
    args = parser.parse_args()
    config = Config()
    started = time.perf_counter()

    price, tuning = tune_price(config, N_TUNING_DAYS, SEED)
    print(f"Congestion price chosen on {N_TUNING_DAYS} tuning days: {price}")
    print("  " + "  ".join(f"{p}: {sales:.1f}" for p, sales in tuning.items()))

    print(f"\n(a) Sales per day over {N_DAYS} simulated days, seed {SEED} (mean +/- 95% CI)\n")
    results = compare_rules(config, N_DAYS, SEED, price)
    print(rules_table(results))
    half = N_DAYS // 2
    late = daily_sales(results["bandit"][half:]) - daily_sales(results["fixed_rule"][half:])
    print(f"\nbandit vs fixed_rule over the last {half} days: {plus_minus(late)}")

    print(
        f"\n(b) {N_EXPERIMENTS} simulated experiments of {DAYS_PER_EXPERIMENT} days each; "
        "error = estimate minus true effect (bias: mean +/- 95% CI)"
    )
    rules_b = {
        "load_aware": LoadAware(config),
        "congestion_priced": CongestionPriced(config, price),
        "always": Always(),
    }
    comparisons = {}
    for name_b, rule_b in rules_b.items():
        title = f"A = fixed_rule, B = {name_b}"
        comparisons[title] = compare_designs(
            config, FixedRule(), rule_b, N_EXPERIMENTS, DAYS_PER_EXPERIMENT, SEED
        )
        print(f"\n{title}; {designs_table(*comparisons[title])}")

    print("\n(c) Other parameter values (differences from fixed_rule in sales/day)\n")
    print(sensitivity_table(config, SEED))
    if args.figures:
        save_figure(comparisons, args.figures / "designs.png")
    print(f"\nrun time: {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
