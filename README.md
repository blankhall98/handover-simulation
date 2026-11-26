# Hand-over simulation

[![tests](https://github.com/blankhall98/handover-simulation/actions/workflows/tests.yml/badge.svg)](https://github.com/blankhall98/handover-simulation/actions/workflows/tests.yml)

A small simulation of an automated sales agent that hands some conversations to a team of
salespeople who share one queue. With the baseline parameters, an A/B test that randomizes
single conversations overstated a new hand-over rule by 16 sales a day on average, enough
to turn a true loss of 2 into an apparent gain of 14. For that rule, randomizing whole hours or whole days had little or no bias, but in 14 days it was too noisy to detect an effect that
small. A rule that reacts to the queue beat a simple fixed rule only once it was charged
for the delay it causes to later customers; in four of the six other settings of part (c), it was clearly ahead without the charge.

![Error of three experimental designs for three pairs of rules](figures/designs.png)

*Each panel compares the fixed rule (A) with another rule (B) in 150 simulated experiments
of 14 days. The dot is the mean error of a design, and the line runs from the 5th to the
95th percentile of its errors. At zero, a design recovers the true effect.*

Everything here is synthetic. No data from any real system is used, and the numbers in
`Config` are chosen for illustration.

## The question

My work on an AI sales agent raised two questions. The agent answers customers and passes
some conversations to a small team of salespeople. A hand-over can save a sale that the
agent would lose. It also makes the customer wait, and it takes up a salesperson whom a
later customer may need more.

1. **Which conversations should be handed over?** Learning to defer [1] studies when a
   model should pass a case to an expert. Here the experts share one queue, so each
   hand-over changes what the next one is worth.
2. **How should a new hand-over rule be tested against the current one?** The usual A/B
   test assigns each conversation to a rule at random. That is valid only if one
   conversation's rule does not affect another conversation's outcome, and a shared queue
   breaks this.

A simulation cannot answer either question for a real business. It can show which
mistakes are possible under stated assumptions and how large they can be, and it is a
place to try a rule or an experimental design before using it.

## The model

`simulator.py` is a discrete-event simulation of one working day. Conversations arrive;
a rule decides on arrival whether the bot (the automated agent) keeps each one or hands it
over; a conversation that is handed over joins one first-come-first-served queue.

| Assumption | Value in `Config` |
|---|---|
| Working day | 480 minutes. Arrivals then stop and the queue is served until it is empty, so each day starts with an empty queue. |
| Arrivals | Poisson, one a minute on an average day. Each day's rate is multiplied by a lognormal factor with mean 1 (sd of its log 0.25), so there are busy and quiet days. The rate is constant within a day. |
| Kind of conversation | Routine 55%, question outside the catalogue 25%, discount request 20%. |
| Order value | Lognormal, median 100, sigma 0.8. An order above 250 is "large". |
| Sale if the bot keeps it | Probability 0.60 (routine), 0.30 (off-catalogue), 0.35 (discount), minus 0.10 for a large order. The result is known at once. |
| Sale if a salesperson serves it | Probability 0.70, 0.65, 0.70 for the same kinds. The result is known when service ends. |
| Salespeople | Five (`n_agents`), identical. They do not tire. |
| Service time | Exponential, mean 8 minutes. |
| Patience | Exponential, mean 10 minutes. A customer whose patience runs out before service starts leaves, and that sale is lost. |

All the chance of a day (arrival times, kinds, service times, patience, and one uniform
draw per conversation that decides the sale) is drawn before any rule is applied. Two
rules can therefore be run on exactly the same day, and the simulator can compute what an
experiment cannot observe: the difference between using rule B on every conversation and
using rule A on every conversation. I call this the true effect. Because one draw decides
the sale under either action, a customer who would buy from the bot would also buy from a
salesperson who serves them.

## The rules

`policies.py` has six rules with one interface: `decide` when a conversation arrives, and
`observe` when the outcome of the action taken becomes known.

| Rule | What it does |
|---|---|
| `never` | The bot keeps every conversation. |
| `always` | Every conversation is handed over. |
| `fixed_rule` | Hands over off-catalogue questions and discount requests, whatever the queue. |
| `load_aware` | Hands over when the customer's own expected gain is positive. The gain is the salesperson's sale probability, times an approximate chance that the customer is still there when service starts, minus the bot's sale probability. It ignores the delay that the hand-over causes to later customers. |
| `congestion_priced` | `load_aware` with a charge for that delay, an idea that goes back to Naor [2]. It hands over only if the customer's own gain exceeds `price` x (customers already with the salespeople) / number of salespeople. The price is one number, chosen on 100 tuning days that no comparison uses. |
| `bandit` | Thompson sampling with a Beta model for each context (kind, large order or not, load on the team) and action. It starts with no data and learns only from the outcome of the action it took. |

`load_aware` and `congestion_priced` are given the true sale probabilities, service time
and patience. A real rule would have to estimate them.

## Results

All numbers below come from one run of `python experiments.py --figures figures` with seed
2026 on Python 3.13.5, which took about 90 seconds on a laptop. "+/-" is a 95%
confidence interval (normal approximation).

### (a) Which rule sells more

All rules run on the same 200 days. The column to read is the paired difference from the
fixed rule; the interval on sales per day is wide only because days differ in demand.

```
Congestion price chosen on 100 tuning days: 0.2
  0.0: 289.7  0.05: 291.3  0.1: 292.9  0.15: 295.2  0.2: 296.4  0.3: 294.3  0.4: 292.9  0.6: 275.4

rule                    sales/day   vs fixed_rule  handed over  mean wait  abandoned
never               222.0 +/- 8.3   -66.9 +/- 1.6           0%          -          -
always              201.0 +/- 2.5   -87.9 +/- 7.9         100%    3.9 min        39%
fixed_rule          288.9 +/- 9.4    +0.0 +/- 0.0          45%    0.8 min         9%
load_aware          287.0 +/- 8.9    -2.0 +/- 0.9          63%    1.2 min        12%
congestion_priced   293.1 +/- 9.5    +4.1 +/- 0.7          49%    0.3 min         3%
bandit              284.5 +/- 8.6    -4.5 +/- 1.1          65%    1.4 min        14%

bandit vs fixed_rule over the last 100 days: -4.5 +/- 1.5
```

- **`load_aware` and the bandit lost to the fixed rule.** Both judge a hand-over by that
  customer's own chances. Only 45% of conversations are not routine, and these two rules
  handed over 63% and 65%, so they also passed on routine conversations, where a person
  adds little. More of the customers who were handed over then gave up waiting (12% and
  14%, against 9%). The bandit's gap is not a cost of early exploration: it is the same
  over the last 100 days.
- **`congestion_priced` won, by a little.** It sold 4.1 +/- 0.7 more a day than the fixed
  rule, about 1.4%. It handed over 49% of conversations, and the customers it handed over
  waited 0.3 minutes on average and 3% of them left. The gain is small, and the rule knows
  the true parameters of the model, which the fixed rule does not need.

### (b) How to test a rule

Each simulated experiment lasts 14 days and compares the fixed rule (A) with a rule B.
Three designs decide which conversations follow B:

- **by conversation**: each conversation, with probability one half;
- **by 60-minute block**: whole hours, half of them chosen at random (a switchback
  experiment [4]);
- **by day**: whole days, seven of the fourteen chosen at random.

The estimate is the share of conversations sold under B minus the share sold under A,
times the number of conversations per day ("ratio of sums"). For the by-day design I also
report the plain difference in mean daily sales. An error is an estimate minus the true
effect on the days of the same experiment; bias, sd and rmse all describe these errors.
The by-day rows use 200 random assignments of days in each experiment, because a day
given wholly to one rule is that rule's own run of the day and needs no new simulation.

```
A = fixed_rule, B = load_aware; true effect: -2.1 +/- 0.3 sales/day
design                                bias     sd   rmse
by conversation              +16.2 +/- 0.9    5.8   17.1
by 60-minute block            +1.5 +/- 1.0    6.1    6.3
by day, ratio of sums         +0.0 +/- 0.1    8.3    8.3
by day, mean daily sales      +0.0 +/- 0.3   33.8   33.8

A = fixed_rule, B = congestion_priced; true effect: +4.0 +/- 0.3 sales/day
design                                bias     sd   rmse
by conversation               -1.2 +/- 0.9    5.8    5.9
by 60-minute block            -0.1 +/- 1.0    6.1    6.1
by day, ratio of sums         +0.0 +/- 0.1    7.8    7.8
by day, mean daily sales      +0.0 +/- 0.4   35.0   35.0

A = fixed_rule, B = always; true effect: -88.1 +/- 2.4 sales/day
design                                bias     sd   rmse
by conversation              +72.9 +/- 1.6   10.0   73.5
by 60-minute block           +10.2 +/- 1.3    7.8   12.8
by day, ratio of sums         +0.6 +/- 0.2   15.0   15.1
by day, mean daily sales      +0.0 +/- 0.2   20.6   20.6
```

**Why randomizing conversations can fail.** Suppose half of today's conversations follow
rule B, and B hands over more of them. The extra hand-overs lengthen the queue for
everyone, including the customers who follow rule A. Both groups wait in the same queue,
so the cost of B's extra hand-overs is shared between them and drops out of the
comparison, while the benefit stays with B's customers. The test credits B with the gain
and charges it only part of the cost. For `load_aware` this error was +16.2 sales a day,
which turned a true loss of 2.1 into an apparent gain of about 14. Giving a whole hour or
a whole day to one rule keeps most of the cost with the rule that caused it.

Four further points:

- **In the first two pairs, no design could detect the effect in one 14-day experiment.**
  The designs with little bias (by block, and by day with the ratio of sums) had an sd of
  6 to 8 sales a day, against true effects of -2.1 and +4.0.
- **The by-conversation design is not always far off.** For `congestion_priced`, which
  hands over about as many conversations as the fixed rule (49% against 45%), its bias
  was -1.2 +/- 0.9 and its rmse was the smallest of the four. The difficulty is that one
  cannot know in advance how much a new rule changes the load.
- **Blocks leave some bias.** Customers who are queueing when an hour ends are still there
  when the next begins. For `always` the by-block bias was +10.2 +/- 1.3.
- **By day there is no interference, and the choice of estimator matters.** Days cannot
  affect each other here, because the queue empties overnight. The difference in mean
  daily sales is exactly unbiased over the random choice of days (a test checks this by
  listing every assignment), but in the first two pairs it is about four times noisier
  than the ratio of sums, because days differ in demand and it does not use the number of
  conversations. The ratio of sums has a small bias, visible only for `always`
  (+0.6 +/- 0.2). Under `always` the team is saturated, so a day with more conversations
  has hardly more sales (in table (a) the interval on its sales per day is +/- 2.5,
  against +/- 9.4 for the fixed rule). The ratio of two sums taken over seven days is then
  a biased estimate of the ratio of their expectations. This is the usual small-sample
  bias of a ratio estimator. Sampling theory says it shrinks as the number of days grows;
  this run does not vary the number of days.

### (c) Other parameter values

The fixed rule hands over exactly the two kinds for which the salesperson's advantage
(the salesperson's sale probability minus the bot's) is set to be large: 0.35, against
0.10 for routine conversations. The comparison in (a) therefore starts tilted toward it.
This table repeats the comparison with other advantages for routine conversations, up to
0.35, where no kind stands out, and with other team sizes. Each setting has 100 comparison
days and its own 60 tuning days for the price. The differences are from the fixed rule, in
sales per day. A star marks the rule with the most sales of all six. The last column is
the by-conversation bias for A = fixed_rule, B = load_aware (30 experiments of 7 days).

The days are not new. In every setting the comparison days are the first 100 of the 200
days of (a), the tuning days are the first 60 of the 100 tuning days, and the experiments
are the first 7 days of the first 30 experiments of (b). The baseline row is therefore
not an independent replication of (a) and (b).

```
setting                   fixed     load_aware congestion_priced  price         bandit   by-conv. bias
baseline                  292.5   -1.8 +/- 1.4      +4.8 +/- 1.0*  0.20   -4.4 +/- 1.7   +16.0 +/- 2.8
routine advantage 0.00    292.5   -0.5 +/- 0.6      +2.4 +/- 1.0*  0.20   -6.8 +/- 1.2    +2.8 +/- 2.4
routine advantage 0.20    292.5   +2.0 +/- 2.1     +10.0 +/- 1.7*  0.20  -13.1 +/- 3.4   +25.3 +/- 2.5
routine advantage 0.35    292.5  +12.7 +/- 3.0     +25.8 +/- 2.0*  0.30   +2.1 +/- 4.0   +38.6 +/- 2.4
3 salespeople             261.6   +4.4 +/- 2.2     +10.7 +/- 2.7*  0.30   -0.3 +/- 1.9    +1.7 +/- 3.0
8 salespeople             304.5   +8.2 +/- 2.2     +12.8 +/- 1.5*  0.10   +3.9 +/- 3.0   +14.4 +/- 2.8
12 salespeople            306.1  +22.8 +/- 1.6     +24.7 +/- 1.3*  0.10  +23.6 +/- 1.5    +5.4 +/- 2.9
```

- **The fixed rule's lead depends on the tilt.** `load_aware` goes from level with the
  fixed rule when a person adds nothing to routine conversations (-0.5 +/- 0.6) to well
  ahead of it when the advantage is the same for every kind (+12.7 +/- 3.0). The fixed
  rule does not change, because it never hands over a routine conversation.
- **It also depends on the size of the team.** With three salespeople the fixed rule
  alone sends more work than the team can do (0.45 conversations a minute at 8 minutes
  each is the work of 3.6 people), and `load_aware` is ahead (+4.4 +/- 2.2). With twelve
  the team can serve every conversation on an average day, and `load_aware`,
  `congestion_priced` and the bandit all gain more than 22 sales a day.
- **`congestion_priced` sold the most in all seven settings**, with its price chosen again
  in each one. A price of zero is `load_aware`, so `congestion_priced` can lose to it only
  through noise in the tuning. The chosen price fell as the team grew: 0.30 with three
  salespeople, 0.20 with five, 0.10 with eight or twelve.
- **The by-conversation bias ranged from about 2 to about 39 sales a day.** My reading is
  that it follows how much rule B changes the load on a team that is near its capacity: it
  was small where a person adds nothing to routine conversations and with three
  salespeople, and largest where the routine advantage was largest.

## Limits

- **Synthetic parameters.** Nothing is calibrated to data. The ranking of the rules and
  the size of each bias follow from the numbers in `Config`, as (c) shows.
- **The fixed rule starts well placed.** It hands over exactly the kinds where the model
  makes a person most useful. Part (c) varies this; it does not remove it.
- **A customer who leaves the queue is lost.** In practice some would return to the bot
  or come back later. This makes every hand-over riskier here than it may be.
- **Simple customers and staff.** Exponential service times and patience, fixed sale
  probabilities, a constant arrival rate within a day, and identical salespeople.
- **The queue-aware rules know the model.** `load_aware` and `congestion_priced` are given
  the true parameters, and the price is found by a search over eight values. No rule
  learns how good each salesperson is. The bandit has a small table of contexts and
  credits each sale to its own conversation.
- **One seed, simple intervals.** The intervals are normal approximations across
  simulated days or experiments, and the days are treated as independent, which is not
  exactly true for the bandit. I did not study how to choose the block length, or how to
  get a valid confidence interval from a single experiment.

## What I would do next

These steps are about a field test of a hand-over rule.

1. **Calibrate before testing.** Estimate the arrival pattern by hour, the service times
   and the time customers wait before leaving from logs, put them in `Config`, and use the
   simulator to choose the block length and the number of weeks. A block should be long
   next to the time a queue takes to clear, and short enough to give many blocks.
2. **Randomize blocks or days, not conversations, and analyse by the design.** A
   randomization test over the blocks can test for no effect without a model of the queue.
3. **Use the daily number of conversations better.** The ratio of sums is far less noisy
   than the difference in mean daily sales but slightly biased. I would try a regression
   adjustment for demand and check it in the simulator first.
4. **Make the learned rule count its effect on others.** I would have the bandit learn the
   congestion price from whole-day results, and estimate the sale probabilities from
   outcomes that are seen only for the action taken.

## Reproduce

Needs Python 3.12 or later.

Windows, from the repository folder. These commands were run with Python 3.13.5; the tests
also with Python 3.12.7.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe experiments.py --figures figures
```

Linux or macOS. These commands were not run locally; the workflow in
`.github/workflows/tests.yml` runs the install, format check, lint and tests on Ubuntu and
Windows with Python 3.12 and 3.13.

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python experiments.py --figures figures
```

The tests take about 5 seconds and the experiments about 90 seconds on a laptop. The
same seed gives the same tables and the same figure.
`.venv\Scripts\python.exe -m ruff format --check .` and
`.venv\Scripts\python.exe -m ruff check .` pass.

## What the tests check

The 49 tests in `tests/` check properties, not fixed outputs:

- **The simulator.** Every conversation is decided once and ends in exactly one outcome.
  The same seed gives the same day. No more than `n_agents` customers are served at once,
  service is first come, first served, and nobody waits while a salesperson is free. A
  customer leaves exactly when their patience runs out. More salespeople shorten the mean
  wait on average. With every conversation handed over and a constant arrival rate, the
  share of customers who leave matches the exact value for the M/M/c+M ("Erlang A")
  queue [3] to within 0.01.
- **The rules.** The fixed rule hands over exactly the listed kinds. `load_aware` hands
  over less as the queue grows. `congestion_priced` with a price of zero is `load_aware`;
  its charge grows with the price and with the load and counts customers who are waiting.
  The bandit updates only the action it took, and learns an easy problem.
- **The experiments.** Without a queue, no conversation affects another, and all four
  estimators show no bias; with the shared queue the same check detects the
  by-conversation bias. A by-day experiment equals each rule's own run of the days. The
  difference in mean daily sales is exactly unbiased over all assignments of days. The
  price is tuned on days that no comparison uses. The tables of (a) and (b) are plain ASCII.

## References

1. Mozannar, H. and Sontag, D. (2020). Consistent Estimators for Learning to Defer to an
   Expert. *International Conference on Machine Learning*, PMLR 119, 7076-7087.
   <https://proceedings.mlr.press/v119/mozannar20b.html>
2. Naor, P. (1969). The Regulation of Queue Size by Levying Tolls. *Econometrica*, 37(1),
   15-24. <https://doi.org/10.2307/1909200>
3. Garnett, O., Mandelbaum, A. and Reiman, M. (2002). Designing a Call Center with
   Impatient Customers. *Manufacturing & Service Operations Management*, 4(3), 208-227.
   <https://doi.org/10.1287/msom.4.3.208.7753>
4. Bojinov, I., Simchi-Levi, D. and Zhao, J. (2023). Design and Analysis of Switchback
   Experiments. *Management Science*, 69(7), 3759-3777.
   <https://doi.org/10.1287/mnsc.2022.4583>

## License

MIT. See `LICENSE`.
