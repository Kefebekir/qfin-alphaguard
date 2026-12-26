# KUTBIT

Efe's own intraday model with leverage (decisions [0023](../../docs/decisions/0023-kutbit.md),
[0024](../../docs/decisions/0024-kutbit-architecture.md),
[0025](../../docs/decisions/0025-kutbit-hedge.md),
[0026](../../docs/decisions/0026-kutbit-first-agent.md),
[0027](../../docs/decisions/0027-kutbit-network.md) and
[0028](../../docs/decisions/0028-kutbit-sector.md)).
It is separate from the QQQ rule: its own code, its own Guard file and its own accounts.

| Part | Where | State |
|---|---|---|
| What it sees at each minute: 120 minutes of chart and a few numbers, the same in training and live | `src/qfin_alphaguard/kutbit/features.py` | done |
| What happened after each minute: the return 1, 5, 15, 30 and 60 minutes on, and the best and worst moments along the way | `labels.py` | done |
| What the forecaster learns: that return with QQQ's part taken out, in the usual moves of the minutes held | `labels.py` (`targets`), `target_report.py`, `results_target.txt` | done |
| The data set: every instrument's sessions of 2016-2026, minute by minute, with what was known before each | `dataset.py` → `data/kutbit/`, `results_dataset.txt` | done |
| The skill test: how much of the target a linear model of the same inputs forecasts; the ruler Efe's network must beat | `skill.py` → `data/kutbit/skill/skill.html` | run on 22 November: the placebo passed; on 2020-2021 a small real forecast at every horizon, above both known patterns; its strongest 1% are 0.11 bps short of 2 bps a round trip (0024's result) |
| The hedge study: how much of a book's market part to hedge with QQQ, under a gross cap | `hedge_study.py`, `results_hedge.txt` | done |
| What follows an extreme minute, on 2016-2018: the ground for Efe's first agent | `events.py`, `results_events.txt` | done |
| The event gym: every extreme minute's 16 numbers, the outcome of all 91 actions, the bars, the placebo's random walks and the shuffled outcomes | `gym.py`, `results_gym.txt` | done |
| The harness: feeds the agent minute by minute in time order, never an outcome before it is known; chooses its setting on 2019; runs the placebo; measures it once on 2020-2021 against the bars; writes the page of what it did | `harness.py` | done |
| Efe's first agent: at an extreme minute, follow, bet against or let it be, and how much to hedge | rules: decision 0026; design A in `AGENT_GUIDE.md`; `agent.py`, Efe's, checked by `tests/test_kutbit_agent.py` | written by Efe; its trust and each stock's correction count only beyond two standard errors (0026's amendment of 22 November); its placebo passed with no trade; measured once on 2020-2021 it failed, below betting against events without a headline at the open (0026's result); the next variant starts from its page |
| What a round trip costs: the spread of the consolidated tape's quotes at drawn moments of 2016-2021 and at the first agent's extreme minutes, and whether an order fits within the size shown | `costs.py` → `data/kutbit/costs/costs.html` | run on 22-23 November: the median stock's round trip 2.80 bps, the median ETF's 1.17, QQQ's 0.62; at the first agent's extreme minutes 4.98, 7.82 at the open and 4.65 later, against the gym's 5 (0024's result) |
| Efe's network, the ladder's third rung and variant 2: the skill test's target from the same inputs, against the ridge | rules: decision 0027; `net.py`, step by step in `NETWORK_GUIDE.md`, checked by `tests/test_kutbit_net.py` | run on 23 November: the placebo passed; on 2020-2021 a real forecast at every horizon, but below the ridge's (a margin of −0.0025, t −0.85), so it failed gate 2, and its strongest 1% did not pay their own cost (0027's result) |
| The network's rows: the skill test's, each minute's channels stored once and each window gathered on the GPU, every row checked against the ridge's input | `net_data.py` → `data/kutbit/net/` | built; Efe builds them once |
| Variant 3: the skill test's ridge with one more channel, the move apart from QQQ of the instrument's sector ETF a minute before, matched on 2016-2018 | rules: decision 0028; the match and the channel: `sector_data.py` → `data/kutbit/sector/` | run on 27 November with `sector_harness.py` → `data/kutbit/sector/sector.html`: the placebo passed; on 2020-2021 the sector helps at 1-15 minutes but not at 15-60 (a margin of −0.00008, t −0.07), so it failed gate 2, and its strongest 1% did not pay their own cost (0028's result) |
| The curve's targets: every row's move, and the path to it, to any minute ahead, for the KUTBIT tree | `curve_data.py` → `data/kutbit/curve/` | built and checked; Efe builds it once; the tree's feed reads it |
| The tree's feed: each row's inputs and round trip, and at every horizon the targets of the specialists and the market expert, a rise and a fall beyond the round trip included, gathered on the GPU | `tree_data.py` | built and checked; the tree learns from it |
| The tree: a horizon KUTBIT for every minute ahead to the close, each with six specialists, a rise and a fall specialist who talk and a judge above them, two heads taught the direction by the move's size, one of which, `sized`, is the tree's direction since the fifth screen, and a market expert for QQQ, in one network | `tree.py`, step by step in `TREE_GUIDE.md`, checked by `tests/test_kutbit_tree.py` | written; on planted rows it learns each horizon's own edge, calibrated chances and a range that holds 80%, and its judge's lean follows a planted edge |
| The screen: every horizon KUTBIT's karne on 2018, each specialist against a ridge for its own horizon and target, after a placebo on random walks | `screen.py` → `data/kutbit/screen/` | run five times, on 1-3 and 25 December. The third, an ensemble of five seeds with its chances scaled: the size, the worst and best moments and the range beat their ridges at 366-383 of 389 horizons, the direction at 176 and the return at 192; its chances were no longer too sure. The fourth judged the rise and fall specialists' judge: its lean was behind the old direction at 28 horizons and ahead at none, though learning them raised the return's correlation in every band. The fifth judged the direction taught by the move's size: both heads were ahead of the old direction, `sized` at 26 horizons and `soft` at 16, and behind it at none, on weak evidence. Nothing has paid its own cost |
| The learning techniques: which the tree uses now, which come at step 3, which are in the second line or separate variants, and which not yet, each with its paper and its reason | `TECHNIQUES.md` | gathered on 1 December; updated at the end of each step |
| The members: each member of the screen's ensemble judged alone on 2018 beside it, a diagnostic | `members.py` → `data/kutbit/screen/members.html` | run on 2 December: the first seed was the best of the five in the return's correlation in every band, and the ensemble beat the members' mean in every band; the first seed was lucky, and the ensemble is the fairer picture |
| The direction's view experts, step 2 of the direction study: five small experts, each with an eye of its own on a part of the inputs, and a router that shares the forecast out among them, beside the tree | `experts.py`, step by step in `EXPERTS_GUIDE.md`, checked by `tests/test_kutbit_experts.py` | run on 26 December and not used: `sized` alone forecasts better |
| Their screen: is half `sized` and half the experts' ahead of `sized` alone at 16-60 minutes? One question, set before the run, after a placebo of its own | `experts_screen.py` → `data/kutbit/screen/experts.html` | run on 26 December, after its placebo passed. The answer is no: +0.0118 against `sized`'s +0.0134, a margin with a t of −1.5. `sized` stays, and the next step is the initiative |
| What the direction's eye is given: how many of the 971 inputs go with the direction at all, each taken alone, on 2016-2017 beside the random walks | `input_count.py`, `results_inputs.txt` | done: 118 beyond a \|t\| of 2, 82 of them in the window's last 30 minutes |
| A filter before that eye, Efe's question: does a ridge forecast the direction better when it learns which inputs to open? One question, set before the run, after a placebo of its own | `filter_study.py` → `data/kutbit/filter/filter.html` | run on 26 December, after its placebo passed. The answer is no: on 2017, +0.0118 behind the learned filter against +0.0123 on every input, a margin with a t of −0.4. The experts keep every input |
| The initiative, enter or wait, step 4 of the direction study: for each stock, minute and horizon, how much of the tree's promise to believe, less the cost of the day, over the risk; by a simple rule, and by Efe's arbiter, who trusts by the situation | `initiative.py`, step by step in `INITIATIVE_GUIDE.md`; the day's cost in `day_costs.py`, the trees for days they never learned in `crossfit.py` | written |
| Its screen: do the trades the arbiter values most bring more after cost than the simple rule's, at 16-60 minutes? One question, set before the run, after a first exam on 2016-2017 and a placebo of its own | `initiative_screen.py` → `data/kutbit/screen/initiative.html` | written; Efe runs its placebo, then the screen |
| The bank of real paths: the shapes of what may follow, in the target's units, with QQQ's path beside each | | once a forecast pays its own costs; variants 2 and 3 did not (decisions 0027 and 0028) |
| The simulator: fills, costs, margin and stops | | to come; its broker rules are Efe's |
| The decision layer | | to come; its rule is Efe's |
| The training harness and its placebos | `net_harness.py` → `data/kutbit/net/net.html` | the network's: built, tested on a stand-in network, and run on variant 2 on 23 November; Efe designs and trains the networks |

```bash
uv run python research/kutbit/dataset.py
```

## The data set

- **Instruments:** each year's trading universe, the 50 most liquid S&P 500 members chosen the
  evening before the year, and the 16 ETFs of G1's gym.
- **A session**, on a grid of one bar a minute, as traded. A minute without a trade carries the
  last close with no volume and is marked unseen. Each session also keeps:
  - the previous close, the volatility and the volume usual at each minute, from the 20
    sessions before it, on its own basis, splits taken into account;
  - the usual size of a move at each minute (`swing`) and its beta to QQQ, from the same 20
    sessions;
  - what it did apart from QQQ over the 30 minutes after each minute, in the 5 sessions before
    (`habit`);
  - the headlines naming it, by the minute they were first published, and those since the
    previous close;
  - the VIX's last close.
- **No look-ahead.** The inputs at a minute come only from bars up to it and from what was known
  before the open. `features.py`'s tests change every later bar and find the inputs unchanged.
  `dataset.py` checks the same on real sessions.

`days.parquet` has one row for each instrument's session. Its `year` and `row` point into that
year's `<year>.npz`.

**What it holds** (`results_dataset.txt`):
- About 16,500 sessions a year of 66 instruments; 12,819 in 2026, to 9 October. 1.3 GB in all.
- About 99% of sessions are usable, but 91.7% in 2016, whose first weeks have no minutes before
  them.
- 98.7-99.98% of minutes had a trade, year by year.
- A 30-minute position moved 24.8 bps on average, up or down, and its worst moment along the way
  was 24.9 bps against it.
- **A move is read against its own minute.** Against the day's volatility alone, a move of the
  first five minutes was about four times a midday one. Against `swing` the two are alike: 0.77
  and 0.76.
- **The market's part.** A stock's beta to QQQ has a median of 0.69. On 2016-2021, taking
  QQQ out at that beta removes 29% of the variance of a stock's 30-minute moves, and the mean
  correlation between two stocks falls from 0.28 to 0.06.
- **`habit` says little, but something.** On 2016-2021 its correlation across stocks with the
  next 30 minutes' move apart from QQQ is +0.005 (t 2.9), the pattern of Heston, Korajczyk and
  Sadka (2010). A trade needs far more than that; it is one input among the others.
- **Splits.** Five sector ETFs split 2-for-1 on 5 December 2025: XLB, XLE, XLK, XLU and XLY.
  `dataset.py` found them from the overnight jump, and Alpaca's corporate actions list the same
  five on the same day.
- **A gap.** AVGO was in 2017's universe, but the minute store has nothing of it before 2018.

## The target

`targets` turns the labels into what the forecaster learns: the return of a long position hedged
with QQQ at the beta known before the open (`apart`), over the usual size of a move in the minutes
held (`scale`), which is `z`.

On 3,000 sessions of stocks from 2016-2021 (`results_target.txt`):

| Held | Hedged move | Share of it a forecast must capture to pay 2 bps |
|---|---|---|
| 1 minute | 7.3 bps | 27% |
| 5 minutes | 15.3 bps | 13% |
| 15 minutes | 24.6 bps | 8% |
| 30 minutes | 32.9 bps | 6% |
| 60 minutes | 43.5 bps | 5% |

- **The cost is the same however long a position is held, and the move grows.** A one-minute
  trade has to be right about a quarter of the move to pay for itself; an hour's, a twentieth.
  The hedge's own cost is not in the 2 bps.
- **`z` is in nearly the same units through the day:** 0.90 in the first half hour, 0.83 at
  midday and 0.76 after 15:00 at 30 minutes, where the raw moves differed about fourfold.
- **Its tails are fat:** a kurtosis of 7 at 30 minutes and 20 at one minute, against 3 for a
  normal distribution. The shape of what follows has to come from real past moves.

## The skill test

The first rung of decision 0024's ladder, with its rules written there before it runs. A ridge
regression of each horizon's `z` on the 971 inputs the network will see, fitted on 2016-2019 and
measured once on 2020-2021, beside two known patterns. It is a ruler, not a variant.

Efe runs it, in this order: a check of speed that shows no score (about 12 seconds), the
random-walk placebo, then the real run, which waits until the placebo passes. The placebo's
full run took about 7 minutes on 17 November.

```bash
OMP_NUM_THREADS=8 uv run python research/kutbit/skill.py smoke
OMP_NUM_THREADS=8 uv run python research/kutbit/skill.py random
OMP_NUM_THREADS=8 uv run python research/kutbit/skill.py real
```

The page is `data/kutbit/skill/skill.html`.

## The costs

What a round trip at market costs: the bid-ask spread of the consolidated tape's quotes (the
NBBO of Alpaca's SIP feed, free back to 2016), in bps of the mid. The skill test charges 2 bps a
round trip and the first agent's gym 5 bps; neither was measured before. Two samples, of
2016-2021 only:
- two sessions drawn from every month, each measured every 10 minutes from 09:31 and at 15:59,
  for every instrument of that day;
- up to 400 of the first agent's extreme minutes of each kind, where it would enter and where a
  30-minute hold would leave.

The page weighs each kind of extreme minute by its events in the gym, and shows what they cost
when only those with a narrow spread at entry are kept. It also shows how often an order of
30,000 or 120,000 USD fits within the size shown at the best price, by part of the day and at
the extreme minutes' entries. A trial of January 2016's two sessions took about a minute; the
whole download took 102 minutes on 22-23 November. Since the live engine shares Alpaca's
limit, the download does not start, and stops, from 45 minutes before a session's open to 45
minutes after its close; run again, it goes on where it stopped.

```bash
uv run --env-file .env python research/kutbit/costs.py moments && uv run --env-file .env python research/kutbit/costs.py events && uv run python research/kutbit/costs.py page
```

The page is `data/kutbit/costs/costs.html`. Once downloaded, it is drawn again in seconds, with
no request, by `uv run python research/kutbit/costs.py page`.

## The network's rows

Efe's network (decision 0027) is given exactly what the skill test's ridge was given, so that
only the model differs. `net_data.py` takes every day's rows of 2016-2021 from the skill test's
own code, on the real prices and on its random walks with the same seeds. It stores each
minute's 8 channels once rather than in 120 windows, and a row's window is gathered when a batch
is made, with zeros before the session's open. While it builds, it gathers every row's window
back and checks that it equals the ridge's input bit for bit; a day that differs stops the
build. Each year is written once, with the SHA-256 of the code that built it, and is built again
only when that code changes. On the real prices it took 4.5 minutes and 6 GB: 24,458,227 rows of
2016-2019 and 12,627,628 of 2020-2021, as many as the skill test fitted and measured. With the
random walks the build takes about ten minutes and 12 GB.

```bash
uv run python research/kutbit/net_data.py build
PYTHONPATH=src data/llmenv/bin/python research/kutbit/net_data.py speed
```

`speed` runs on the GPU. It times how fast batches of 4,096 windows of 2016-2018 are gathered
and run forward and back through a stand-in network of each width decision 0027 allows, on
random weights, and from that how long its runs take at the most. It learns nothing and shows
no score. On Efe's laptop GPU (an RTX 5070 with 8 GB) an epoch of 2016-2018 took 10 seconds at
a width of 128 and 19 at 512, in 2.8 GB; 0027's choice then takes 2 hours at the most and its
measurement 1.5, and the placebo as much again. The tests that need PyTorch run in
`data/llmenv`:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_net_data.py
```

## The network's harness

`net_harness.py` feeds Efe's network its rows and judges it as decision 0027 wrote before it
ran. Efe's `net.py` gives two things. `learn(rows, width, decay, seed, epochs, after_epoch)`
learns from `rows.batch(index)`, the standardised inputs and `z` of the rows asked for, on the
GPU, and calls `after_epoch(epoch, params)` after each epoch. `forecast(params, x)` gives the
forecasts of `x`. The harness:
- chooses the setting and the epoch on 2019, each setting's five seeds learning on 2016-2018
  for 20 epochs;
- fits the ridge again from the same rows in the same order, and stops unless it gives the
  skill test's own numbers; on Efe's data it gave them bit for bit, on the real prices and on
  the random walks, in about 7 minutes each;
- teaches the network again on 2016-2019 with the setting kept, and the same network on `z`
  dealt again at random between the instruments of each minute;
- measures every forecaster as the skill test did, and its strongest forecasts after each
  signal's own cost from the cost study, and after twice that;
- keeps each run's record with the SHA-256 of the code it ran on, waits for a placebo that
  passed on today's code, and measures only once.

Efe runs it in `data/llmenv`, in this order. Eight threads keep its small solves fast; on many
more they ran a hundred times slower here.

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/net_harness.py smoke
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/net_harness.py placebo
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/net_harness.py choose
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/net_harness.py measure
```

The page is `data/kutbit/net/net.html`. On 23 November, on Efe's laptop GPU, variant 2's
placebo took 2 h 29 min, its choice 1 h 41 min and its measurement 30 minutes. That is longer
than the check of speed said, since its stand-in network has no Adam step to take. The tests
that learn need PyTorch and run in `data/llmenv`, with a stand-in network:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_net_harness.py
```

## The sector's channel

Variant 3 (decision 0028) gives the skill test's ridge one more channel, `sector`: the move
apart from QQQ, a minute old, of the instrument's sector ETF. `sector_data.py`:
- **matches** each instrument but QQQ and the nine sector ETFs with the sector ETF whose `apart`
  correlates most with its own, minute by minute, over the minutes of 2016-2018 when both
  traded, on the real prices only. `r` is that correlation, and an instrument needs 100
  sessions there for a match.
- **reckons** each row's channel from the minute before: r times its sector ETF's `apart`; for a
  sector ETF, the mean of that over its matched instruments that traded; zero in a session's
  first minute, without a trade or without a match. Beside it, `wrong` is the same from each
  instrument's least related sector, for the control shown beside the gates.
- **builds** 2016-2021 from the network's stored rows, on the real prices and on the random
  walks, which keep the real match. It checks five days of each year again one row at a time,
  bit for bit, and records each year with the code, the network's rows and the match it was
  made from.

```bash
uv run python research/kutbit/sector_data.py build
```

On Efe's data it matched the 69 instruments decision 0028 lists. It builds both sources in
about 80 seconds, in 6.3 GB of memory and 567 MB of files. A row's 1,091 inputs are the skill
test's 971 and then the channel's 120-minute window (`inputs_of`).

## The sector's harness

`sector_harness.py` judges variant 3 as decision 0028 wrote before it ran. A run:
- fits the skill test's ridge again (`net_harness.py`), and stops unless it gives the skill
  test's own numbers;
- sums, in one pass over 2016-2019, every product the new ridges need: the 971 inputs and the
  windows of `sector` and `wrong`, with `z` and with `z` shuffled between the instruments of
  each minute;
- chooses each horizon's penalty on 2019 as the skill test did, from the fit on 2016-2018;
  then fits the ridge with its sector, the ridge with the wrong sector and the ridge with its
  sector on shuffled labels on 2016-2019 with the penalties kept, each with its thresholds set
  on its forecasts of 2019;
- measures every forecaster on 2020-2021 as variant 2's harness did, and applies the gates:
  the margins over the skill test's ridge and over shuffled labels, day by day at a t of 2,
  and the strongest 1% after their own cost. The margin over the wrong sector is shown.

`placebo` runs it on the random walks; `measure` runs it once on the real prices, after a
placebo that passed on the same code. Each takes about 20 minutes and about 10 GB of memory.
The page is `data/kutbit/sector/sector.html`.

```bash
OMP_NUM_THREADS=8 uv run python research/kutbit/sector_harness.py placebo
OMP_NUM_THREADS=8 uv run python research/kutbit/sector_harness.py measure
```

## The curve's targets

The KUTBIT tree (Efe's architecture of 29-30 November 2026) has a horizon KUTBIT for every
minute ahead: KUTBIT-h forecasts the move from now to minute h, up to the session's last bar,
389 of them at the open. `curve_data.py` gives every row of the network its targets at any
horizon without storing 389 tables. It keeps twelve numbers a row: the next bar's open, close,
low and high, QQQ's, two running sums of the squared usual moves, the beta and the rows left in
the session. From them it reckons, when asked:
- a horizon's `ret`, `apart`, `scale`, `z` and `cut`, exactly as labels.targets does
  (`curve_targets`);
- the path to the exit (`curve_paths`): the worst and best moments of a long position and of
  QQQ, exactly as labels.labels reckons them, and of the hedged position at the bars' closes.

A KUTBIT whose minute is past the close is asleep (`awake`).

```bash
uv run python research/kutbit/curve_data.py build
```

The build checks every row's targets at the five old horizons against the network's stored `z`
and `apart`, bit for bit, and five sessions a year at every horizon from 1 to 390 minutes,
targets and paths alike, against labels.py itself. On Efe's data it builds both sources in about
a minute and 6.3 GB. On 2017:
- `z` spreads alike at every horizon, with a standard deviation of 0.83-0.89;
- KUTBIT-60 is awake on 85% of the rows, KUTBIT-275 on 29% and KUTBIT-389 only at the open;
- a stock's worst moment on the way to 60 minutes is −151 bps once in a hundred, −135 hedged:
  at 4x, some 5-6% of the account for one full position.

## The tree's feed

At a row and a horizon h, the KUTBIT tree's specialists learn in usual moves, so that a minute
and a whole afternoon are alike (`tree_data.py`):
- direction: `up`, 1 where the hedged move to minute h is above zero;
- return: `z`, the skill test's target; the range specialist learns `z` at its 10% and 90%
  quantiles;
- size: `size`, |z|;
- the worst and best moments: `worst` and `best`, the hedged position's lowest and highest value
  on the way;
- the market expert: QQQ's move over its usual move for the minutes held (`market_move`), its
  direction and size, and QQQ's worst moment on the way. Its direction is for information only:
  KUTBIT never bets on QQQ.

`awake` marks where the KUTBIT has a minute h before the close; elsewhere it learns nothing. The
hedged move itself (`apart`) and each row's own round trip in bps ride along, unlearned, so the
screen and the layers above can trade a forecast in bps. `TreeRows` keeps the rows on the
GPU and gathers a batch's inputs and targets there, at any horizons, equal to `tree_targets`'
numpy reckoning bit for bit. PyTorch's square root on the CPU misses the last bit on about one
value in a hundred, so there numpy takes it; CUDA's is exact.

On Efe's data the 12 million rows of 2016-2017 take 2.45 GB of the GPU, and a batch of 4,096 rows
at all 389 horizons takes 5 ms. 512 rows at every horizon equal numpy's, and 52% of the
row-horizons are awake. The tests that use PyTorch run in `data/llmenv`:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_tree_data.py
```

## The tree

`tree.py` is the tree's network, step 2b; `TREE_GUIDE.md` explains it step by step. At each row
and each horizon of 1 to 389 minutes, a horizon KUTBIT forecasts the feed's targets with six
specialists, each with its own hidden layer: direction, return, size, the worst and the best
moment, and the range. One eye reads the 971 inputs once a row, and each horizon reads what it
saw through its own identity, a small network of log h, √h and h, which sets a gain and a shift
on each unit (FiLM); so KUTBIT-274 and KUTBIT-275 think alike and KUTBIT-5 may not. Beside the
eye runs a straight path, as the ridge sees, which each horizon reads with its own weights. The
market expert is a smaller KUTBIT of the same build on QQQ's 123 columns only, for information:
KUTBIT never bets on QQQ.

The direction study's first step (2 December 2026, Efe's design; `TECHNIQUES.md`) gives the
direction two more specialists, with the old direction specialist beside them as their ruler:
- the rise specialist forecasts whether the hedged move to minute h, in bps, will be above the
  row's own round trip, and the fall specialist whether it will be below minus it. A move that
  pays neither way is flat, so the coin flips leave the labels;
- a moderator reads the state and sets, at each row and horizon, how much each of the two hears
  the other's hidden layer, about 12% at first;
- a judge reads both and the row's round trip and gives the chances of up, flat and down beyond
  it. The specialists never see the round trip; the judge does.

Its step 1b (6 December 2026; `TECHNIQUES.md`) teaches the old label, up, by the move's size, in
two heads of one output each beside the old direction specialist, built as the six are:
- `sized` counts each pair's cross-entropy as much as its move, |z|, so its lean, 2·P − 1, tends
  to the mean move over the mean size, E[z] / E|z|;
- `soft` learns the soft label Φ(z), the chance that the drift was up given the move: 54% after
  a move of 0.1, 84% after a move of 1.

Neither sees the round trip. GCE, the noise-robust loss first offered, would be a scaled
cross-entropy with the chances between 0.45 and 0.55, so it waits in step 3. Since the fifth
screen (25 December 2026) `sized` is the tree's direction, and the old direction its ruler.

A new tree forecasts nothing. It learns only where a KUTBIT is awake, by the cross-entropy for
the chances, a three-way cross-entropy for the judge, the square error for the values and the
pinball loss for the range, with Adam written by hand, from batches of 4,096 rows at 64
horizons drawn evenly in log h. It has 351,043 numbers. On planted rows, a small tree learns
each horizon's own edge as its sign turns between one minute and the afternoon, chances that
come true as often as they say, a range that holds 80% and widens on wild rows, and bends no
straight line sees; rise − fall and the judge's lean follow a planted edge; and step 1b's heads
lean as their losses say, `sized` surer than up's true chance and `soft` less sure. On the
laptop's GPU an epoch of 2016-2017 takes about 3.6 minutes a tree: 3.1 before step 1b's heads,
2.3 before the judge. The tests run in `data/llmenv`:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_tree.py
```

## The screen

`screen.py` is the tree's screen, step 2c. The tree is an ensemble of five: a member for each of
the seeds 1 to 5, each learned as `tree.learning` learns it, with a decay of 0.1. Its forecast
is the members' mean, the chances' logits averaged. They learn side by side for as many epochs,
at most 10, as did best on the learning years' last quarter:
- they first learn on the rows before 1 October 2017;
- after each epoch the ensemble's loss on the quarter from then on is taken twice: with the
  members' weights as they stand, and with their averages over every step so far, mostly the
  last 1,000 (`TREE_GUIDE.md`, step 6);
- they stop once two epochs in a row bring no new least;
- the epoch and the weights, as they stand or averaged, whose horizon KUTBITs' losses add up to
  the least are kept, rise's, fall's and the judge's among them (the market expert's do not
  choose);
- then each member learns again on all of 2016-2017 for that many epochs and keeps the same
  weights.

Beside the ensemble the karne judges one tree, the first member alone, with scales chosen for
it alone. The gap between the two is what the seeds add: what one tree learns by heart differs
from seed to seed, and the mean keeps less of it (Lakshminarayanan et al., NeurIPS 2017; Gu,
Kelly and Xiu 2020 average their networks over seeds the same way).

The ensemble's chances are then scaled (temperature scaling; Guo et al., ICML 2017). A chance's
logit l becomes b + s·(l − b), where b is the logit of the learning rows' rate of up at its
horizon:
- a scale s below 1 pulls the tree's chances toward that rate, and above 1 pushes them away;
- at each horizon their order is kept, so the correlations and the strongest 1% are unchanged;
  only the Brier score and the calibration move;
- for each chance and band, the scale kept is the one from 0.01 to 2, in steps of 0.01, whose
  cross-entropy on the quarter is least. The tree that chooses it is the one as it stood after
  the epochs kept, before it had seen the quarter;
- the chances are pulled toward the rate of up, not toward one half, because that rate is 0.495
  for a stock at 1-5 minutes and 0.48 to 0.56 for QQQ;
- only the chances of up and of QQQ's up are scaled; rise's, fall's and the judge's are the
  tree's own.

Every horizon KUTBIT is judged on 2018, days it never saw, against a ruler of its own: at each
horizon and for each target, a ridge fitted the skill test's way on the same rows and inputs,
at the pairs where the KUTBIT is awake. One pass over the learning
rows, taken in order of the minutes they have left, gives every horizon its own rows' moments.
A ridge's penalty is chosen for each band and target by fitting on 2016 and judging on 2017, so
2018 is looked at once. The direction's ruler is the ridge's chance, beside the learning rows'
rate of up; the range's ruler is the ridge's return plus the ridge's size times where 10% and
90% of the learning rows fell from it.

The karne, for each of the 389 KUTBITs and each band of the six commanders:
- return: each day's correlation with z, and its margin over the ruler day by day, with a t;
- direction: each day's correlation of its chance with up, and its margin over the ruler's; the
  Brier score against the ruler's and the rate of up's; and in each tenth of its chances how
  often up came;
- size, the worst and the best moment: each day's correlation and the square error against the
  ruler's;
- range: the share of z below its 10% and above its 90%, and the pinball loss against the
  ruler's;
- the strongest 1% of the return's forecasts at each horizon, traded in their direction: the
  hedged return in bps after each signal's own round trip, with a t clustered by day;
- the direction study: five views of the tree's direction, each judged as a return forecast,
  by each day's correlation with z and by its strongest 1% after their own cost:
  - the judge's lean, P(up) − P(down) beyond the round trip;
  - the rise and fall specialists' P(rise) − P(fall), before the judge;
  - the old direction specialist's 2·P(up) − 1;
  - step 1b's two leans, 2·P − 1 of the head weighed by |z| and of the soft label's.

  The judge's lean has a margin, day by day, over the old direction, over rise − fall and over
  the ridge's return; rise − fall has one over the old direction; each of step 1b's leans has
  one over the old direction and over the ridge's return. Each row's round trip goes to the
  judge, and the five views come from one forecast of the tree a chunk.

A specialist is ahead of its ruler at a horizon where its margin reaches a t of 2: in each day's
correlation for the return and the direction, whose edge is so small that a forecast's own noise
would decide a loss; in its loss for the others. The market expert is judged the same way, for
information only. The runs, each in `data/llmenv`:

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/screen.py smoke
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/screen.py placebo
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/screen.py screen
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/screen.py without-qqq
```

- `smoke`: the first 30 random-walk days of each year and of the check quarter through every
  step, timed; it shows no score. On the laptop it takes about 16 minutes.
  - With step 1b's two heads, it puts a full screen at about 108 minutes if the first epoch is
    kept, so that two more are learned, and at 415 if all ten are learned and kept; before
    them, 96 and 365, and before the rise and fall specialists and the judge, 70 and 270.
  - Each epoch of the five members on the rows before the quarter takes about 15.5 minutes, and
    reading the quarter after it, in both ways, 5.5. Learning again on all the rows takes 18 an
    epoch. Step 1b's two heads add about a sixth to an epoch; the rise and fall specialists
    had added a third, as two more of the six would.
  - The ruler takes 5, the scales of the ensemble and of one tree 6, and the karne 14.5, with
    its two more views. The GPU's peak is 2.7 GB.
  - Before the judge, one tree took about a fifth of each of those: a screen of one tree was
    about 20 minutes. `SEEDS` sets how many members there are.
  - On the walks, before the judge, the ensemble's loss on the quarter, 3.6022, was below one
    tree's, 3.6117: a mean keeps less noise.
  - Its chances' scales there were 0.01 in most bands. Where nothing can be known, the chances
    stay at the rate of up.
- `placebo`: the screen on random walks. No direction measure (each day's correlation of the
  return, the direction, QQQ's move and its direction, the tree's margins over the ruler in
  them, and the strongest 1%; for each lean, the judge's and step 1b's two, its correlation, its
  strongest 1% and its margin over the old direction: 126 checks) may reach |t| 3 in any band.
  Losses are shown, not gated: a
  forecast's own noise adds to its loss every day, so on walks the ridge's Brier score is worse
  than the rate of up's by a steady margin. A walk keeps each minute's usual move and the beta,
  so how wild a row is can be known: size, worst, best and range are shown too.
- `screen`: on real prices, after a placebo that passed on today's code. Every run is kept, so
  each look at 2018 stays on the record, and the tree and ruler it learned are kept for:
- `without-qqq`: the tree learned again with QQQ's moves taken out of what it sees, judged on
  the same days beside the screen's tree and ruler.

The records and the page, `screen.html`, are in `data/kutbit/screen/`. On made-up sessions the
tests check every horizon's moments, fits, penalty, range points, sums and measures against
numpy and the skill test's own functions; that the epochs are chosen on the quarter's own rows,
each epoch's loss from the tree as it then stood; that each scale's cross-entropy on the quarter
is every pair's own, that each band keeps the scale whose loss over its pairs is least, and that
the scales come from the tree of the epoch kept; that learning stops once two epochs in a row
bring no new least, in either way; that each member it keeps is `tree.learning`'s with its own
seed, bit for bit, in the way kept; that the ensemble forecasts its members' mean; that each
tree's Brier score in the karne, the ensemble's and one tree's, is its own, pair by pair; that
the screen's forecaster gives the judge's and step 1b's chances as `tree.forecast` does; and that
the five views of the direction come from one forecast of the tree a chunk and are judged beside
it as they would be alone. The tests learn ensembles of two, so that they run in seconds. Each
change came with planted bugs, each caught: 103 with the scales (36 new and the 67 before them),
28 with the average and the patience in `tree.py` and `screen.py`, 19 with the ensemble, 38
with the judge's screen, and 29 with step 1b: 14 in its heads and 15 in their screen. The tests that need PyTorch run in `data/llmenv`:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_screen.py
```

The first screen, on 1 December 2026, kept all ten epochs and had no check quarter. The placebo
passed. Against their rulers on 2018, the size was ahead at 350 of the 389 horizons, the range
at 1-30 minutes, and the return at 93 horizons, 89 of them between 16 and 120 minutes, and
behind at 1 and 2 minutes. The direction was ahead nowhere, and its chances were too sure of
themselves: its Brier score was worse than the rate of up's in every band. The strongest 1% paid
their own cost nowhere. Every part's loss on the judged days was lowest after the first epoch:
from the second, the tree learned 2016-2017 by heart. Hence the check quarter, which chooses the
epochs without looking at 2018.

The second screen, on 1 December 2026, chose the epochs on the check quarter: every KUTBIT part's
loss there was lowest after the first epoch, so one was kept. The placebo passed. Against their
rulers on 2018:
- the return was ahead at 246 of the 389 horizons and behind at one. Its margin was 0.0005 at
  1-5 minutes (t 0.4) and 0.0086 to 0.0252 at 6-389 minutes (t 2.3 to 4.4). Its own correlation
  was 0.0148 to 0.0181 at 1-60 minutes;
- the size was ahead at 371 horizons, the worst moment at 383, the best at 359 and the range at
  377. 9.8-11.5% of the moves fell below the range's 10% and 8.8-9.6% above its 90%, against 10%
  each when right;
- the direction was ahead at 128 horizons, but behind the ridge at 1-5 minutes (t −2.8). Its
  chances were still too sure: in each band its Brier score was worse than the rate of up's
  (t −2.7 to −4.2). At 16-30 minutes they ran from 0.46 to 0.55, while up came 0.48 to 0.51;
- the strongest 1% paid their own cost nowhere: the tree's lost 0.74 to 2.51 bps a signal after
  it, the ridge's 1.69 to 14.2;
- the market expert's direction was behind its ridge at 1-5 minutes (t −6.7).

The tree kept is the first screen's tree after its first epoch: the rule was new, its choice the
same. Next come temperature scaling for the chances, an average of the weights with patience,
and a seed ensemble, each chosen on the check quarter (`TECHNIQUES.md`).

The third screen, on 1-2 December 2026, judged the ensemble of five seeds, scaled, its weights
averaged. The placebo passed. The quarter kept the first epoch and the averaged weights; the
patience stopped learning after three epochs, and the screen took 71 minutes. Against their
rulers on 2018:
- the direction's chances were no longer too sure: its Brier score was nowhere worse than the
  rate of up's (t +2.6, +0.6, −0.2, −0.8, −0.8 and −1.8), and the largest gap between what its
  chances said and how often up came was 0.013-0.043 (0.021-0.067 before);
- the direction was ahead at 176 horizons and behind at none; at 1-5 minutes it was no longer
  behind the ridge;
- the size was ahead at 383 horizons, the best moment at 374, the range at 383 and the worst
  moment at 366;
- the return was ahead at 192 horizons, against 246 before. It gained at 1-5 minutes, now ahead
  of the ridge (t 3.4), and lost from 16 minutes on: its correlation was 0.0141, 0.0124, 0.0099
  and 0.0032 in the four long bands, against 0.0181, 0.0173, 0.0129 and 0.0074;
- the strongest 1% lost more after their cost: about 2.2 bps a signal at 16-60 minutes, against
  about 0.9.

Against its first member alone, the ensemble helped the direction (t 2.0 to 7.4 at 1-120
minutes), the risk specialists and QQQ's direction, but forecast the return less well at 31
minutes and beyond (t −2.0, −1.5 and −2.1). The first seed's averaged weights also forecast the
return less well at 16-60 minutes than its weights as they stood on the second screen. Averaging
members seldom lowers a correlation, so `members.py` takes the ensemble apart.

The fourth screen, on 2-3 December 2026, judged step 1 of the direction study. The placebo
passed all 90 of its checks. The quarter kept the first epoch and the averaged weights, as
before, and the screen took 97 minutes. On 2018:
- the judge's lean was behind the old direction at 28 horizons and ahead at none. Its margin was
  −0.0031 at 1-5 minutes (t −5.0), −0.0022 at 6-15 (t −3.8) and −0.0015 at 16-30 (t −2.3), and
  below zero in the longer bands too (t −1.1 to −1.8);
- it was behind rise − fall, the two numbers it reads, at 27 horizons, every one from 1 to 27
  minutes; and rise − fall was behind the old direction at 218 horizons and ahead at none;
- each day's correlation with the return, in the six bands: the old direction's 0.0158, 0.0149,
  0.0127, 0.0108, 0.0072 and −0.0053; rise − fall's 0.0152 to −0.0072; the judge's 0.0127,
  0.0127, 0.0112, 0.0093, 0.0054 and −0.0068; the return specialist's 0.0181, 0.0181, 0.0161,
  0.0141, 0.0117 and 0.0037;
- nothing paid its own cost. The judge's strongest 1% lost less than the old direction's at 1-15
  minutes (2.15 against 3.20 bps a signal at 1-5 minutes) and more from 16 minutes on. The old
  direction's came nearest, losing 0.01 bps a signal at 61-120 minutes (t 0.0); it is the best
  of 36 such numbers, six forecasters in six bands, so chance alone could bring one this close;
- from 6 minutes on, each view of the direction lost less after its cost than the return
  specialist's strongest 1% did.

Learning rise, fall and the judge changed the eye they share. Against the third screen:
- the return's correlation rose in every band: 0.0176 to 0.0181 at 1-5 minutes, 0.0141 to 0.0161
  at 16-30, 0.0099 to 0.0117 at 61-120. From 16 minutes on it stayed below the second screen's;
- its margin over the ridge grew in every band, and the direction's a little, to 120 minutes;
- at 121-389 minutes, where each horizon's t lies near 2, fewer horizons were ahead (the return
  41 against 85, the direction 1 against 64), while the band's mean margin barely moved (0.0087
  to 0.0091 for the return, 0.0045 to 0.0043 for the direction);
- in the return's correlation, the ensemble beat its first member at 41 horizons and was behind
  at none (2 and 53 on the third screen).

These are two runs' numbers side by side, not a paired test of one tree against the other, so
how much of the change is noise is not known.

Splitting the label at the round trip threw away the sign of every move smaller than the cost,
and counted a move just beyond the cost like one fifty times beyond it; the old direction, which
keeps every sign, was ahead. Hence step 1b of the direction study (`TECHNIQUES.md`): the old
label, taught by the move's size.

The fifth screen, on 25 December 2026, judged step 1b of the direction study. The placebo passed
all 126 of its checks. The quarter kept the first epoch and the averaged weights, as before, and
the screen took 110 minutes. On 2018:
- both heads were ahead of the old direction and behind it nowhere: `sized` at 26 horizons (1-7,
  11-16 and 371-383 minutes) and `soft` at 16 (4-12 and 373-379). In the six bands, `sized`'s
  margin was 0.0010 (t 2.7), 0.0017 (t 2.1), 0.0019 (t 1.6), 0.0022 (t 1.3), 0.0021 (t 0.9) and
  0.0061 (t 1.6); `soft`'s 0.0007 (t 2.0), 0.0013 (t 2.2), 0.0010 (t 1.3), 0.0009 (t 0.8),
  0.0012 (t 0.8) and 0.0029 (t 1.3);
- each day's correlation with the return, in the six bands: `sized`'s 0.0169, 0.0162, 0.0145,
  0.0129, 0.0094 and 0.0013; `soft`'s 0.0166, 0.0158, 0.0136, 0.0115, 0.0085 and −0.0018; the
  old direction's 0.0158, 0.0145, 0.0125, 0.0106, 0.0073 and −0.0047; and the return
  specialist's, still the highest in every band, 0.0173, 0.0170, 0.0151, 0.0133, 0.0106 and
  0.0037;
- against the ridge's return, `sized` was ahead at 94 horizons (2-95) and `soft` at 91 (3-93),
  each behind at one minute only;
- the judge's lean was behind the old direction again, now at 114 horizons, and rise − fall at
  229; neither was ahead at any;
- nothing paid its own cost: at no horizon did a forecaster's strongest 1% earn with a t of 2.
  `sized`'s lost 2.53, 1.51, 0.95 and 0.71 bps a signal in the four bands to 60 minutes. Beyond
  them it earned 0.66 at 61-120 minutes and 1.27 at 121-389 (t 0.3 each), and the old
  direction's 0.43 at 61-120 (t 0.2). These are the first bands above zero on any screen, but
  they are three of 48 such numbers, and none can be told apart from zero.

The evidence that the two heads are better is weak:
- on the placebo's random walks, where nothing can be known, `sized` led the old direction too,
  by 0.0008 to 0.0014 in the first three bands (t 1.5, 1.9 and 1.7). At 6-30 minutes its lead on
  2018 is not much larger;
- its best margin, a t of 2.7 at 1-5 minutes, is one of twelve looks, two heads in six bands.
  Counting them, chance alone would bring one as large up to one time in ten;
- this was the fifth screen on 2018, and `members.py` has read that year too.

From here on `sized` is the tree's direction, with the old direction beside it as its ruler. Its
correlation is above both `soft`'s and the old direction's in every band, it is behind the old
direction nowhere, and it needs no new part. The choice was made on 2018 itself, so 2018 can no
longer prove it: only years the tree has not read can.

Against the fourth screen, two runs side by side and not a paired test:
- the return's correlation fell a little in every band to 120 minutes (0.0181 to 0.0173 at 1-5
  minutes, 0.0161 to 0.0151 at 16-30, 0.0117 to 0.0106 at 61-120), and it was ahead of its ridge
  at 136 horizons instead of 148;
- the direction was ahead of its ridge at 125 horizons instead of 115, and the size, the worst
  and best moments and the range at 365-382, as before (361-382).

Changing how the direction is taught moved it a little and did not close the gap to its cost.
Next is step 2 of the direction study: small experts that each see a part of the same inputs,
with a router (The view experts, below).

## The members

`members.py` judges each member the screen kept alone on 2018, beside the ensemble, and learns
nothing:
- for each band it names the best member, where the first seed ranks among the five, and how
  many members are above the ensemble, day by day;
- if the first seed is the best of the five at the long horizons, it was luck, and the ensemble
  is the fairer picture;
- if most members beat the ensemble there, the averaging is at fault.

A member's chances are its own, not scaled: what is read is its correlations, its margins over
the ensemble and its strongest 1%. It runs after a screen on today's code, from the tree and the
ruler that screen kept, in about 20 minutes. It looks at 2018 once more, so every run is kept
in `data/kutbit/screen/`, beside its page, `members.html`. It is not one of the screen's code
files, so adding it leaves the screen's records valid.

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/members.py
```

The tests check, on made-up sessions:
- that the ensemble is judged as the screen judged it;
- that the first seed alone is the screen's one tree, in all but its chances;
- that each member's chances are `tree.forecast`'s own, pair by pair;
- the reading, by hand.

14 planted bugs are each caught.

## The view experts

Step 2 of the direction study (26 December 2026; `TECHNIQUES.md`) gives the direction eyes of its
own. In the tree every specialist reads one shared eye, and on the fifth screen's trees only
about 3% of the steady pull that shapes it came from the direction. `experts.py` puts five small
experts beside the tree, each with its own part of the same inputs: the last 5 minutes, the last
30, the shape of the 120 minutes in blocks of 10, the stock against QQQ, and a straight line on
everything. Each forecasts the direction taught by the move's size, as `sized` does. A router
gives each a share at each row and horizon. It sees the situation, such as the time of day, the
VIX and how far the day has moved, but never which way, and it leaves every expert at least 10%.
88,810 numbers, a quarter of the tree's. `EXPERTS_GUIDE.md` explains them step by step.

They were planned inside the rise and fall specialists. Both screens that judged rise − fall put
it behind the old direction, so the experts go straight to the direction instead.

`experts_screen.py` judges them on 2018 beside the tree the fifth screen kept, which is not
learned again. The new direction is half `sized` and half the experts', each half first divided
by its usual size at the horizon. Set before the run:
- one question of 2018: at 16-60 minutes ahead, as one number, is the new direction ahead of
  `sized` in each day's correlation with the return, with a t of 2? If so it is the tree's
  direction and `sized` its ruler. If not, `sized` stays, the direction is polished no further,
  and the next step is the initiative;
- the router earns its place before that, on the last quarter of 2017, with experts that have
  not seen it. Unless the same number is higher through the router than by the experts' plain
  mean, the plain mean stands for them;
- the rest is for information: each expert alone, each band, the strongest 1% after its cost, and
  whom the router heard.

The experts learn as the tree does, five seeds, their epochs and weights chosen on the same
quarter, here by the loss of the two mixtures. The placebo runs the same screen on the random
walks, and the tree kept forecasts them too, so the question itself goes through the placebo.
The screen starts by asking the tree kept for the fifth screen's own losses and stops if they
differ. A run takes about 43 minutes if the first epoch is kept, and longer if the small experts
want more.

One year can prove only a large lead. On the fifth screen the margin between two leans at these
minutes had a standard error of 0.0007 to 0.0017, so a t of 2 takes 10-25% of `sized`'s
correlation. The published example of routed experts gained 11% (TRA, Lin et al. 2021).

The tests work the forecast pair by pair in numpy, check whose numbers each loss reaches, and
give the tree's own learning loop this network to find the same weights, bit for bit. On planted
rows each expert learns the edge only where it can see it, and the router learns whom to hear.
96 planted bugs, each caught: 37 in the network and 59 in its screen.

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_experts.py tests/test_kutbit_experts_screen.py
```

The screen, on 26 December 2026. The placebo passed all 122 of its checks: the largest |t| was
1.56, and the question itself came to 0.04. Both runs kept the first epoch and the averaged
weights and took 45 minutes. **The answer is no.** At 16-60 minutes the new direction's
correlation with the return was +0.0118 and `sized`'s +0.0134, a margin of −0.0015 with a t of
−1.5. So `sized` stays, the direction is polished no further, and the next step is the initiative.

For information:
- the experts' plain mean was behind `sized` by 0.0039 (t −2.1), and each of the five was below
  it in every band. At 16-60 minutes the shape of the two hours (0.0108) and the last 5 minutes
  (0.0104) did best, then the last 30 minutes (0.0089), the stock against QQQ (0.0047) and the
  straight line (−0.0027). At 1-5 minutes the last 5 came close, 0.0162 against 0.0169;
- the router was dropped before 2018 was read. On the last quarter of 2017 the same number was
  0.0236 through it and 0.0272 by the plain mean (t −2.0). On 2018 it was above the mean (t 1.4)
  and still below `sized` (t −1.5);
- nothing paid its own cost. The new direction's strongest 1% lost 2.43, 1.47, 0.59 and 0.19 bps
  a signal in the four bands to 60 minutes, and earned 1.57 and 2.32 beyond them, which cannot be
  told apart from zero (t 0.6 and 0.4).

The experts were built on the thought that the direction is held back by an eye made for others.
With eyes of its own it did no better, so that was not what held it back. Teaching it by the
move's size had moved it a little (the fifth screen), and a filter before its eye did not (The
input filter, below). What these 971 inputs say about the direction looks nearly used up. The
question left is when it is worth acting on.

## The input filter

Efe's question of 26 December 2026: would the direction do better if its eye were given less,
through a filter that learns which inputs to let in?

**Is there anything to filter?** `input_count.py` takes each input alone on the learning years,
2016-2017: each day's correlation with the move apart from QQQ, 16 to 60 minutes ahead, and its t
over the 482 days. It fits nothing and does not read 2018. Of the 971 inputs, 118 go with the
direction beyond a |t| of 2 (`results_inputs.txt`):

| Inputs | Of | Beyond \|t\| 2 | On the random walks |
|---|---|---|---|
| 0-9 minutes ago | 80 | 37 | 0 |
| 10-29 minutes ago | 160 | 45 | 0 |
| 30-59 minutes ago | 240 | 25 | 0 |
| 60-119 minutes ago | 480 | 8 | 2 |
| the scalars | 11 | 3 | 1 |

- They are the moves, the stock's own (42), QQQ's (25) and the one apart from it (18), the
  distance from the VWAP (22) and the volume (8). The range, the news and whether a bar was seen
  leave no trace.
- It lasts: the 20 strongest inputs of 2016 kept 79% of their correlation in 2017, on the same
  side. On the walks nothing was kept.
- It is a weak voice. The strongest input has a correlation of 0.0138. A filter can take noise
  away from it, not make it louder.
- An input that matters only together with another leaves no trace here.

**What is a filter worth?** `filter_study.py` asks the ridge before any network is taught one.
Three ridges learn from the same rows of 2016 and are judged on 2017:
- `all` sees every input, as the tree's ruler does;
- `last30` sees the last 30 minutes and the scalars, a filter set by hand;
- `knobs` sees every input through 107 knobs that it learns, one for each channel in each ten
  minutes of the window and one for each scalar.

**Why some knobs close.** A knob multiplies its inputs, and the knob and the weights behind it
each pay a price on their squares. Once the two share that price in the cheapest way, what is left
is a price on the size of their product, not on its square: the group lasso (Yuan and Lin 2006). A
price on the square, the ridge's, is next to nothing for a small weight, so a ridge keeps a little
of every input. A price on the size is as steep at zero as anywhere, so a knob that explains less
than it costs stays at exactly zero. In a network, weight decay on a gate and on the weights
behind it does the same (Hoff 2017).

Set before the run:
- one question: on 2017, at 16-60 minutes ahead, as one number, is `knobs` ahead of `all` in each
  day's correlation with the return, with a t of 2?
- if so, the direction's experts get a filter when they are next taught: the knobs if those are
  ahead of `last30` too, the simple cut if not. If not, they keep every input. It does not reopen
  the rule set for the view experts, and the risk specialists keep every input either way;
- the rest is for information: the bands, the quarters of 2017, which knobs opened, and which open
  when 2017 is learned instead.

Each dial, the ridge's penalty or the knobs' price, is chosen on the last quarter of 2016. The
count had read 2017, so a yes is a reason to go on, not a proof.

The command runs the placebo first, the same study on the random walks, and reads the real prices
only if it passes. It takes about five minutes on the GPU:

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/filter_study.py
```

The tests hold the knobs to the group lasso's own conditions, to the case that can be worked by
hand, and to the form with a knob and the weights behind it. On planted rows the two knobs with an
edge open and the others stay closed. 85 planted bugs, each caught: 58 in the study and 27 in the
count.

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_filter_study.py tests/test_kutbit_input_count.py
```

The run, on 26 December 2026. The placebo passed all 18 of its checks; the largest |t| was 1.03.
**The answer is no.** On 2017, at 16-60 minutes, as one number:

| | Correlation with the return (t) | Its margin over `all` (t) |
|---|---|---|
| `all` | +0.0123 (3.5) | |
| `knobs` | +0.0118 (3.4) | −0.0005 (−0.4) |
| `last30` | +0.0154 (5.2) | +0.0031 (1.1) |

So the experts keep every input. The margin's standard error was 0.0012: a gain of a fifth of
`all`'s correlation would have shown, and a smaller one cannot be ruled out.

For information:
- the tighter the filter, the weaker the forecast. On the last quarter of 2016 it scored 0.0131 at
  the price kept, which leaves 56 of the 107 knobs open on all of 2016, and 0.0072 at the
  dearest. At no price did it reach the 0.0135 of `all`;
- 31 of those 56 knobs open again when 2017 is learned instead; chance would give 22.5;
- the cut by hand scored highest, but with a t of 1.1, and it was behind `all` on the last quarter
  of 2016 and of 2017. It was not the question, and on 2018 the view expert that sees the same
  last 30 minutes was behind `sized`.

Our reading: the ridge already turns the weak inputs down. Closing them loses the little each one
adds along with its noise.

## The initiative

Step 4 of the direction study (26 December 2026; `TECHNIQUES.md`): the tree forecasts, and this part
decides whether the forecast is worth a trade. For each stock, minute and horizon there is one
reckoning:

    value = (trust × promise − cost) / risk

The promise is the move the tree expects, `sized`'s lean times the size; the cost is the round trip
on that day; the risk is the worst moment expected on the way. Above zero it enters, long or short;
otherwise it waits. Every trade is sized to the same risk, so gains are counted in R, one R being
that worst moment. Three rules differ in their trust alone:
- `word` believes the tree fully;
- `simple` learns one number for each band, the share of its promise the tree keeps;
- `arbiter`, Efe's judge above the experts, raises or lowers simple's trust by the situation: the
  VIX, the day's pace, the hour, the news, the cost, whether it is an ETF, how large the promise is
  and how far the five trees and the other specialists agree. It never sees which way prices went.
  Where the days do not agree on something, it stays with the simple rule.

`INITIATIVE_GUIDE.md` explains it step by step, with an example.

Two things had to be put right before any of this could be judged:
- **The arbiter learns only from days its trees never learned.** The tree kept has learned all of
  2016-2017 and sounds too sure there. So each half-year of those two is forecast by trees learned on
  the other three (`crossfit.py`). 2017 alone would not do: no day of it came after a VIX of 20 or
  more, and 58 days of 2018 did.
- **The cost follows the day** (`day_costs.py`). On the cost study's quotes a stock's spread was 1.24
  times its mean after a VIX of 20 or more, and 0.86 times it after one below 13. At the mean price a
  rule that likes storms would look better than it is.

Set before the run, on the 1% each rule values most at each horizon:
- a first exam: on the half-years of 2016-2017, by rules that never learned them, the arbiter must be
  ahead of the simple rule, or it is dropped before 2018 is read;
- one question of 2018: at 16-60 minutes, do the arbiter's trades bring more after cost than the
  simple rule's, with a t of 2? If so the arbiter is the tree's initiative. If not, the simple rule
  is;
- whether it earns money is a claim of its own: what the initiative's trades bring after cost must
  be above zero with a t of 2.

**Days are counted, not trades.** The trades of one day move together, and a few days hold many of
them: half of the simple rule's best 1% stood on 27 of 482 days when they were counted on 2016-2017,
without reading what came of them. The fewer the days, the easier luck passes for proof. With half
the trades on four days the usual t, with days as clusters, passes 3 about two times in a hundred
by luck alone, where three in a thousand are expected; a thin slice of the random walks came to
4.46. `days_t` measures each day from what is asked about, zero or "both rules are alike", and is
not fooled.

What to expect: if the tree keeps its promise on new days as it did on the fifth screen, about a
quarter at 16-30 minutes and a fifth at 31-60, the simple rule's best 1% lose about 0.8 bps a trade
after cost, and the arbiter must find moments where the tree is nearly twice as good just to break
even.

The tests reckon every look one at a time and compare the sums. On planted worlds the arbiter finds
the storms in which the tree is right, and gains nothing where no situation is better. On eight
slices of the random walks nothing reached a t of 3. 144 planted bugs, each caught: 14 in the day's
cost, 18 in the trees, 47 in the rules and 65 in the screen.

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_day_costs.py tests/test_kutbit_crossfit.py tests/test_kutbit_initiative.py tests/test_kutbit_initiative_screen.py
```

The placebo comes first, then the screen; each takes about 70 minutes on the GPU, and a run that was
stopped goes on with the trees it has:

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/initiative_screen.py placebo
```

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/initiative_screen.py screen
```

## The hedge study

Decision 0025's evidence. On 876,570 stock windows of 30 minutes in 2016-2021, an edge is
planted in the move apart from QQQ, and QQQ is given none. For three books (one stock, ten long,
five long and five short), each gross cap and each risk appetite γ, it finds the share of the
cap and the share of the market part hedged that the account would value most, after costs.

```bash
PYTHONPATH=src uv run python research/kutbit/hedge_study.py
```

It takes about a minute and writes `results_hedge.txt`. In short:

- once an edge pays its cost, the cap fills, and at γ 1 or 2 the hedge's room under the cap is
  worth more than the risk it takes out;
- the book's own shorts are the best hedge: five long and five short leave a beta of 0.10;
- careful appetites (γ 4, 8) and jumpy markets hedge more;
- the price of leaving ten long unhedged at 10x is in the bad days: 15% of days below −5%,
  against 2% hedged in full, with an edge of 0.1 in every window.

## Extreme minutes

Efe's idea for the first agent: when a stock makes an extreme move in one minute, follow it,
bet against it or let it be, and choose how much to hedge. `events.py` measures what followed
such minutes on 2016-2018, the years an agent learns on; 2019 and later are not read.

```bash
PYTHONPATH=src uv run python research/kutbit/events.py
```

It takes about 15 seconds and writes `results_events.txt`. On 16,343 fresh extreme minutes, at
least 4 usual moves apart from QQQ with none in the 30 minutes before:

- they reverse a little: −2.4 bps apart from QQQ over 15 minutes (t −5.8), and 55% reverse;
- more at the open (−7.9 bps) and when QQQ moved too (−5.1 bps over 30 minutes); with a
  headline, no clear reversal;
- the bounce to the next open, −1.0 bps, cannot be caught;
- betting against all of them earns about a round trip of 2 bps and no more; at the open and
  without a headline, +7.6 bps before costs;
- the hedge takes out 15% of the variance in general, but 42% when QQQ moved too: that is
  where it belongs.

## The event gym

Decision 0026's ground for Efe's first agent. At each fresh extreme minute it gives the 16
numbers the agent sees, the outcome of all 91 actions (a side, a size from a quarter to four
times equity, a hold of 5, 15 or 30 minutes, a hedge of none, half or all), which actions Efe's
limits allow, the account's utility at γ 2, and the bars: doing nothing, betting against every
event, against those without a headline, against those at the open, and the best simple
policy of each kind of event. It builds the same events on the skill test's random walks, for
the placebo, and deals outcomes between stocks, for the shuffled bar.

```bash
PYTHONPATH=src uv run python research/kutbit/gym.py learning   # 2016-2018 in memory, ~20 s
PYTHONPATH=src uv run python research/kutbit/gym.py build      # Efe: 2016-2021, both sources
```

`learning` writes `results_gym.txt`. On 2016-2018, after 5 bps a round trip, betting against
every event loses 3.1 bps an event; only the open pays, and the best simple policy, chosen on
the same years, earns 0.8 bps an event. Kinds with fewer than 100 events are let be, since the
best of 91 actions on a few events is chance.

## The harness

It runs Efe's agent, from `agent.py` (`make(settings)` and `SETTINGS`), over the event gym as
live. At each month's start the agent learns afresh on every event before the month; at each
minute's close it is given the events whose outcomes have just become known, then asked for its
action at that minute's extreme minutes. It is never given an outcome before it is known, and
an action Efe's limits forbid is refused.

```bash
PYTHONPATH=src uv run python research/kutbit/gym.py build        # once
PYTHONPATH=src uv run python research/kutbit/harness.py placebo   # random walks first
PYTHONPATH=src uv run python research/kutbit/harness.py choose    # the setting, on 2019
PYTHONPATH=src uv run python research/kutbit/harness.py measure   # once, on 2020-2021
```

Each run's record keeps the SHA-256 of `agent.py`, `gym.py`, `harness.py` and `skill.py`:
`choose` waits for a placebo that passed on today's code, `measure` for that placebo and a choice
made on today's code, and `measure` runs only once. The pages are
`data/kutbit/agent/choice.html` (2019) and `data/kutbit/agent/agent.html` (2020-2021). The
agent on dealt outcomes learns from outcomes dealt within each month, so it never learns from
beyond the month it trades in.
