# The KUTBIT tree, step by step

This is step 2b of the KUTBIT tree, Efe's architecture of 29-30 November 2026 (the page
[KUTBIT Ağacı](https://claude.ai/artifact/PXd9gHYhR8K4MjyCVr5o2b)): the horizon KUTBITs and
their specialists, and the market expert. The code is one file, `research/kutbit/tree.py`, in
eight steps, each with its tests in `tests/test_kutbit_tree.py`. Its rows and targets come from
`tree_data.py`. The screen that judges it, step 2c, is `screen.py` (README, "The screen").

PyTorch is a tool for tensors and derivatives only (decision 0024, section 7). The layers, the
losses, Adam and the learning loop are written in `tree.py`; there is no `torch.nn` and no
`torch.optim`, and a test checks it.

## The idea in six lines

1. At each row and each horizon h of 1 to 389 minutes ahead, a horizon KUTBIT forecasts what
   `tree_data.py` measures: whether the hedged move to minute h is up, that move in usual moves
   (`z`), its size, its worst and best moments on the way, and the range it falls in.
2. All horizons share one eye, which reads the 971 inputs once. Each horizon then reads what the
   eye saw in its own way: its identity puts a gain and a shift on every unit (FiLM).
3. A horizon's identity is a small network of log h, √h and h. KUTBIT-274 and KUTBIT-275 are
   alike; KUTBIT-5 is not.
4. Six specialists, each with its own hidden layer, give the forecasts. Beside them runs a
   straight path, as the ridge sees, which each horizon reads with its own weights.
5. The market expert is a smaller KUTBIT of the same build that sees only QQQ's columns. Its
   direction is for information only: KUTBIT never bets on QQQ.
6. A new tree forecasts nothing. It learns only where a KUTBIT is awake, with Adam written by
   hand, from batches of 4,096 rows at 64 horizons drawn evenly in log h.

## Where it runs

PyTorch lives in `data/llmenv`, beside the project's environment, with the GPU. Run every test
from the repository's root:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_tree.py -k step4
```

In the project's environment and in CI these tests are skipped, since PyTorch is not there.

## Step 1: the constants

| Name | Value | What it is |
| --- | --- | --- |
| `MOST` | 389 | the longest horizon: from the open's first entry to the close |
| `BATCH` | 4,096 | rows in each step of learning |
| `HORIZONS_A_BATCH` | 64 | horizons each batch learns, none twice |
| `RATE`, `BETAS`, `EPSILON` | 0.001; 0.9, 0.999; 1e-8 | Adam's, as in the network of variant 2 |
| `AVERAGE` | 0.999 | how much of the weights' running average each step keeps: about its last 1,000 steps |
| `QUANTILES` | 0.1, 0.9 | the range's two ends |
| `EYE`, `STATE`, `IDENTITY`, `LINE`, `SPECIAL` | 256, 64, 32, 32, 32 | a horizon KUTBIT's widths |
| `MARKET_EYE` … `MARKET_SPECIAL` | 64, 32, 16, 16, 16 | the market expert's |

`MARKET_COLUMNS` are the 123 inputs the market expert sees: QQQ's move in each of the window's
120 minutes (the `market` channel), then the time of day, the minutes left and the VIX. None of
them is a stock's own.

Tests: `-k step1`. They also build inputs with `net_data.inputs_of`, each value marking its
channel, and check that these columns are QQQ's and no other column of the window is.

## Step 2: the parameters (`init`)

Each kind of KUTBIT, `kutbit.` for the horizon KUTBITs and `market.` for the market expert, has
eleven tensors, and each of its specialists five more:

| Name | Shape (a horizon KUTBIT's) | Starts at |
| --- | --- | --- |
| `eye`, `eye_bias` | 971 × 256, 256 | He's scale, zero |
| `look`, `look_bias` | 256 × 64, 64 | He's scale, zero |
| `line` | 971 × 32 | √(1 / 971) |
| `identity1`, `identity1_bias` | 3 × 32, 32 | He's scale, zero |
| `identity2`, `identity2_bias` | 32 × 32, 32 | √(1 / 32), zero |
| `gain`, `shift` | 32 × 64 each | zero |
| `<specialist>.hidden`, `.hidden_bias` | 64 × 32, 32 | He's scale, zero |
| `<specialist>.out`, `.out_bias` | 32 × n, n | zero |
| `<specialist>.read` | 32 × 32n | zero |

n is the number of a specialist's outputs: one, or two for the range. In all, 72 tensors and
338,059 numbers: 321,511 for the horizon KUTBITs and 16,548 for the market expert.

- **He's scale** for a layer a ReLU follows, √(2 / its inputs); **√(1 / its inputs)** for a
  layer with no ReLU after it, so each output spreads like one input.
- **Why some start at zero.** With every `out`, `out_bias` and `read` at zero, a new tree
  forecasts nothing. With `gain` and `shift` at zero, every horizon starts by looking the same
  way. The gradient reaches `out` and `read` first, since the hidden layers and the straight
  path already give something; after that it flows back to the rest. `line` is drawn and not
  zero, or `line` and `read` would hold each other at zero forever.
- **The seed.** All the drawing comes from one generator, so a seed always gives the same tree.

Tests: `-k step2`. Every shape and count, how each tensor starts, and the seed.

## Step 3: each horizon's identity (`place`, `identity`)

```
place(h) = 2 · [log h / log 389,  √(h / 389),  h / 389] − 1      about −1 at 1 minute, 1 at 389
u_h      = ReLU(place(h) · identity1 + identity1_bias) · identity2 + identity2_bias
```

- **Three ways to stand.** log h tells the first minutes apart: 1, 2 and 5 are far from each
  other. h tells the afternoon apart. √h lies between them.
- **Near horizons, near identities.** u_h is a smooth function of where h stands. The tests
  check that KUTBIT-274 and KUTBIT-275 are a hundred times nearer each other than KUTBIT-5 is to
  KUTBIT-275, and that KUTBIT-1 and KUTBIT-2 are far apart.

Tests: `-k step3`. Where a horizon stands and its identity, by hand, and the nearness.

## Step 4: the forecast (`sight`, `specialist`, `forward`)

For each kind of KUTBIT, on its own columns of x:

```
eye    = ReLU(x · eye + eye_bias)                          [rows, 256], once for every horizon
seen   = eye · look + look_bias                            [rows, 64]
state  = ReLU(seen ⊙ (1 + u_h · gain) + u_h · shift)       [rows, horizons, 64]
line   = x · line                                          [rows, 32]
each specialist:
hidden = ReLU(state · hidden + hidden_bias)                [rows, horizons, 32]
raw    = hidden · out + out_bias + line · (u_h · read)     [rows, horizons, n]
```

Then:
- `up` and `market_up` stay as logits; the chance of up is σ(logit).
- `z`, `worst`, `best`, `market_move` and `market_worst` are the raw outputs.
- `size` and `market_size` pass a softplus, so they are never below zero.
- the range is a centre and a width: `low` = centre − softplus(width), `high` = centre +
  softplus(width). The 10% never lies above the 90%, and any low ≤ high can be reached.

Why each part:
- **The eye reads once.** The 971 inputs are the same for every horizon, so they pass the big
  first layer once a row, not 389 times.
- **FiLM: each horizon reads the eye its own way** (Perez and others, 2018). The identity sets a
  gain and a shift on each of the 64 units before their ReLU. One unit may matter to KUTBIT-3
  and be switched off for KUTBIT-275. Weight decay pulls `gain` and `shift` to zero, so
  horizons differ only where the data says they should.
- **The straight path is the ridge's view.** Each specialist reads the 32 straight features with
  weights that the horizon's identity sets (`u_h · read`). So each horizon can have its own
  straight line, as a ridge fitted per horizon has; all of them lie in the same 32 directions
  of the 971 inputs.
- **Each specialist has one job.** Its own hidden layer serves only its own outputs. A test
  moves each specialist's parameters in turn and checks that no other forecast changes by a bit.
- **The market expert sees only QQQ.** A test moves every other column and checks that its
  forecasts do not change by a bit.

Tests: `-k step4`. A new tree forecasts nothing: a chance of one half, a `z` of zero, a size of
log 2 and a range of ±log 2. A small tree matches the formulas worked by hand in numpy, a
horizon at a time. With `gain`, `shift` and `read` at zero, every horizon forecasts the same.

### Rise, fall, the moderator and the judge (`rise_and_fall`, `judged`)

Step 1 of the direction study (2 December 2026, Efe's design) splits the direction in two
specialists who talk, with a judge above them. The old direction specialist stays beside them as
their ruler.

- **The rise specialist** forecasts whether the hedged move to minute h, in bps, will be above
  the row's own round trip; **the fall specialist**, whether it will be below minus it. A move
  that pays neither way is flat. Each has its own hidden layer over the state, as a specialist
  does.
- **The moderator** reads the state and sets, at each row and horizon, how much each of the two
  hears the other's hidden layer: rise's layer becomes (1 − a)·rise + a·fall, and fall's
  (1 − b)·fall + b·rise, with a and b sigmoids. At first both are about 12% (a bias of −2), so
  each starts mostly on its own. This is a cross-stitch (Misra et al. 2016) whose mixing the
  situation decides.
- **The judge** reads the two specialists' logits and the row's round trip, as log(1 + bps), in
  a small layer of 8 that each horizon's identity shifts. It gives the log-odds of up and of
  down against flat, so the three chances add up to one.
- The specialists never see the round trip; the judge does, and it is what pays or not. Without
  the round trips (`cost`), `forward` gives no judge.
- The new parts are drawn after the rest of the tree, so a seed draws the old parts as before:
  6,710 numbers more, 344,769 in all.

### The direction taught by the move's size (`BY_SIZE`)

Step 1b of the direction study (6 December 2026). The rise and fall labels threw away the sign
of every move smaller than the round trip, and counted a move just beyond it like one fifty
times beyond. On the fourth screen the judge's lean was behind the old direction at 28 horizons
and ahead at none. Step 1b keeps the old label, up, and teaches it by the move's size, in two
heads of their own beside the old direction specialist:

- **`sized`** learns up with each pair's cross-entropy counted as much as its move, |z|: a move
  of 5 pulls fifty times as hard as one of 0.1. The chance that makes this loss smallest is
  E[z⁺] / E|z|, so its lean, twice the chance less one, is E[z] / E|z|: the mean move over the
  mean size.
- **`soft`** learns, in place of a hard 0 or 1, Φ(z) (`normal_chance`): the chance that the
  drift was up, given a move z that is a drift plus a usual move's noise, with nothing known
  of the drift before. A move of 0.1 says 54%, a move of 1 says 84%, and a move of 2 or more
  pulls nearly as a sure label does, never harder. Its chance is E[Φ(z)], nearer one half than
  the rate of up.
- Why these two: a label of 0 or 1 keeps 0.80 of a small drift's signal against its noise,
  measured against the move itself; the soft label keeps 0.98. On the fourth screen the return
  specialist, which learns the move itself, had a higher correlation with the return than the
  old direction's lean in every band.
- Each is a specialist of one output, built as the six are (`specialist`): its own hidden layer
  over the state, and the straight path read as the horizon's identity says. Neither sees the
  round trip, and neither hears the others.
- Why not GCE, the noise-robust loss first offered: its slope is the cross-entropy's times
  p^q, and with the chances between 0.45 and 0.55 and q = 0.7 that factor stays between 0.57
  and 0.66, so here GCE would be a scaled cross-entropy. It waits in step 3 (`TECHNIQUES.md`).
- They are drawn after the judge, so a seed draws the rest of the tree as before: two heads
  of 3,137 numbers, 351,043 in all.
- The fifth screen put both ahead of the old direction, and `sized` is the tree's direction
  since. Step 2 gives it view experts of its own, beside the tree (`EXPERTS_GUIDE.md`).

## Step 5: the loss (`softplus`, `cross_entropy`, `pinball`, `loss`)

Each target's loss is averaged over the pairs of a row and a horizon whose KUTBIT is awake:

| Part | Loss | The forecast that makes it smallest |
| --- | --- | --- |
| `up`, `market_up` | cross-entropy, softplus(l) − l·y | the true chance: it is calibrated |
| `z`, `size`, `worst`, `best`, `market_move`, `market_size`, `market_worst` | square error | the expected value |
| `low`, `high` | pinball at 0.1 and 0.9, against `z` | `z`'s 10% and 90% |
| `rise`, `fall` | cross-entropy, against the rise and the fall targets | the true chances |
| `beyond` (the judge) | three-way cross-entropy, log(1 + e^up + e^down) less the log-odds of what came | the true chances of up, flat and down |
| `sized` | cross-entropy of up, each pair's counted \|z\| times | E[z⁺] / E\|z\|: a lean of E[z] / E\|z\| |
| `soft` | cross-entropy against Φ(z) | E[Φ(z)] |

- **Pinball.** For a miss of the target less the forecast, the loss is q × miss when the target
  is above and (q − 1) × miss when it is below. At q = 0.1, a target below the forecast costs
  nine times one above, so the forecast settles where 10% of the targets lie below it.
- **Asleep pairs learn nothing.** Their targets are set to zero first and their losses left out.
  A test fills them with NaN, infinity and 10³⁰⁰: the loss and every gradient stay exactly the
  same.
- **The parts are added with equal weights.** Each specialist's own layers learn only from its
  own part. The eye, the identity and the straight path learn from all of them.
- **Softplus, written by hand: its slope at zero.** PyTorch takes the slopes of ReLU and of |x|
  at exactly zero as zero. Written as max(x, 0) + log(1 + e^−|x|), softplus would then have no
  slope at zero, and every size output, which starts at exactly zero, would never learn. Written
  as (x + |x|) / 2 + log(1 + e^−|x|), its slope at zero is one half, as it should be. The
  cross-entropy uses the same softplus, so its slope at a logit of zero is ½ − y. Tests check
  both, and a planted bug of that kind is caught.
- PyTorch's derivatives of the whole loss are checked against small differences, on a small tree
  in double precision, the judge and the moderator included.
- **A soft label's loss never reaches zero.** The cross-entropy against a y between 0 and 1 is
  smallest where σ(l) = y, and there it is y's own entropy. `normal_chance` writes Φ(z) as
  ½·erfc(−z/√2), which stays exact far below zero. A test draws drifts evenly and adds a usual
  move's noise: of the moves near z, the share whose drift was up is Φ(z). Another checks that
  each new loss's slope is zero at the chance it claims, and pulls back on either side.
- The rise, fall, judge, `sized` and `soft` parts are left out where their outputs are missing,
  as for the screen's ridge ruler, which forecasts none of them.

Tests: `-k step5`.

## Step 6: Adam, by hand (`adam`, `step`)

The same as the network's of variant 2 (NETWORK_GUIDE.md, step 5): running means of each
number's gradient and its square, corrected for starting at zero; a step of RATE × m̂ / (√v̂ +
1e-8); and decoupled weight decay. Decay pulls every weight in and never a bias. Here the
weights are exactly the matrices and the biases exactly the vectors, and a test checks it.

### The average of the weights (`averaging`, `averaged_step`, `mean_of`)

After each step of Adam, each weight's running sum takes in its new value:
sum = 0.999 · sum + 0.001 · w. The sum starts at zero, so it is corrected as Adam's m is: after
t steps the average is sum / (1 − 0.999^t).

- **How the steps are weighed.** The weights of k steps ago count 0.999^k as much as the last,
  and all the steps' weights add up to one.
- **Mostly the last 1,000 steps.** That is about a third of an epoch on 2016-2017.
- **Less noise.** One step's noise moves the weights but barely moves their average.
- **It never feeds back.** Adam goes on from the weights as they stand, not from the average.

Why: an average of the weights along the way keeps what was learned with less of each step's
noise. On noisy targets it is reported to generalise better and to be better calibrated
(Morales-Brotons et al. 2024, arXiv:2411.18704; SWA, Izmailov et al. 2018, arXiv:1803.05407).
The screen measures both on the check quarter and keeps the better.

Tests: `-k step6`.
- Adam: two steps by hand, the first step's size, and decay without a gradient.
- The average: three steps by hand, with 0.5 in place of 0.999; and after one step, the
  weights themselves.

## Step 7: learning (`drawn_horizons`, `learning`, `learn`)

```
learning(feed, decay, seed)  # yields (weights, None), then (weights, average) each epoch
learn(feed, decay, seed, epochs, after_epoch)
```

1. One generator, seeded by `seed`. It draws the tree (step 2), then each epoch's order of the
   rows, then each batch's horizons.
2. Each epoch, every row comes once, in a new random order, in batches of 4,096. Each batch
   draws its own 64 horizons, gets its inputs and targets from the feed
   (`tree_data.TreeRows.batch`), and takes one step of Adam on the sum of the losses.
3. `learning` yields the weights as they start, then, after each epoch, the weights as they
   stand and their average (step 6). It learns the next epoch only when asked for it, so the
   screen can stop once the check quarter stops getting better.
4. `learn` asks `learning` for `epochs` epochs and calls `after_epoch(epoch, params)` after
   each, as it always did, bit for bit.

**Horizons are drawn evenly in log h**, each with a chance in proportion to 1/h, none twice.
Out of 64 horizons a batch, the six commanders' bands get:

| Band | 1-5 | 6-15 | 16-30 | 31-60 | 61-120 | 121-389 |
| --- | --- | --- | --- | --- | --- | --- |
| Drawn evenly in log h | 5.0 | 8.3 | 8.4 | 10.3 | 11.4 | 20.6 |
| Drawn evenly in h | 0.8 | 1.6 | 2.5 | 4.9 | 9.9 | 44.3 |

Drawn evenly in h, the five KUTBITs of the first minutes would be in a batch less than once
together. A long horizon has many near neighbours to learn from; a short one has none. On the
planted rows below, over four seeds, drawing in log h gave the edge a correlation of
0.979-0.982, against 0.948-0.979 drawn evenly in h; chances within 0.010-0.023 of what came in
each tenth, against 0.026-0.048; and the moments' bends 0.94-0.97, against 0.80-0.96. One
measure went the other way: the size followed the edge's own bend less, 0.26-0.63 against
0.43-0.90. Its own draw is not why. Over six seeds, with size drawn evenly in h and the others
in log h, it followed the bend no better than with all in log h (0.42 against 0.45 on
average), at nearly twice the horizons a batch; with size in log h and the others evenly in h,
it followed it best of all (0.86). The size sees through the shared eye, and the other
specialists shape that eye. The bend is also the planted edge's own: with an edge as small as
a market's, 0.05 at one minute against noise of 0.6, the size followed E|z| at 0.96-0.97 on
average whichever way the horizons were drawn.

Tests: `-k step7`.
- Every row comes once an epoch, and each batch gets new horizons, drawn in proportion to 1/h.
- A seed gives the same tree twice.
- Weight decay pulls the weights in.
- The tree learns from `TreeRows`' own batches.
- `learning` yields `learn`'s weights bit for bit, and their average is every step's weights,
  weighed as step 6 says.
- `learning` reads no batch before it is asked for an epoch. Then a small tree learns planted rows: 16,384 rows, 10
epochs, about 5 seconds on the CPU. At horizon h a stock's `z` is slope(h) times its first input
plus noise, and the slope turns from +0.8 at one minute to −0.8 at 389. The noise is wilder on
some rows, as markets are: its spread grows with the fourth input. The worst and best moments
are bends no straight line sees, −|x1| and |x2|. On fresh rows, over four seeds:
- `z`: a correlation of 0.98 with the planted edge at 1, 5, 100 and 300 minutes, whose slopes
  are +0.80, +0.53, −0.60 and −0.79. Each KUTBIT learns its own horizon's edge, sign and all.
- the chances: in each tenth of its forecasts, up came as often as it said, within 0.023.
- the range: 10.1-12.2% of the outcomes fell below `low` and 9.3-11.6% above `high`, against
  10% each. Its width follows how wild the row is, with a correlation of 0.95-0.97.
- `worst` and `best`: the bends, with correlations of 0.93-0.97.
- `size`: it follows how wild the row is (0.65-0.96), but the bend |x0| of the edge only in part
  (0.26-0.63): the eye it sees through is shaped by the other specialists, as above.
- the market expert: 0.995-0.997.
- step 1b's heads, whose true chances follow from the planted normal moves: `soft` within
  0.026-0.042 of its own on average, and its lean follows the edge at 0.967-0.981; `sized`
  within 0.069-0.078, and 0.920-0.953; the old direction within 0.064-0.076, and 0.942-0.967.
  Weighing each pair by its move costs `sized` some of its rows' worth, as the soft label
  gains. Where the edge over the spread is between 0.25 and 1 in size, `sized` was surer than
  up's true chance by 0.040-0.083 and `soft` less sure by 0.076-0.097, as their losses say
  (0.085 and 0.094); the old direction, by −0.012 to +0.022. A test checks each, so a head
  that learned the plain label would fail.

## Step 8: the forecast, once learned (`forecast`)

The same as step 4, without keeping what a gradient would need, and the chances as chances,
σ(logit), from 0 to 1: of up, of QQQ's up, of a rise, of a fall, and step 1b's two of up. The
harness will forecast unseen days at every horizon with it.

Tests: `-k step8`.

## What it costs

On this laptop's GPU (an RTX 5070 Laptop, 8 GB), timed with made-up tensors of the real sizes:
- a step of 4,096 rows at 64 horizons takes about 42 ms: 11 to forecast and reckon the loss,
  20 for the derivatives and about 10 for Adam's step, written by hand over 72 tensors. The
  feed adds 5 ms;
- an epoch of the 12 million rows of 2016-2017 takes about 2.3 minutes;
- forecasting 4,096 rows at all 389 horizons takes 53 ms, so a year's six million rows take
  about 1.3 minutes;
- the tree's learning needs about 0.5 GB of the GPU, beside the 2.45 GB of the rows.

## What comes next

Step 2c, the screen, is written (`screen.py`), and Efe runs it. The tree learns on 2016-2017 and
is judged on 2018, days it has never seen. Each KUTBIT gets a report card: each specialist's
forecasts at its own horizon against a ridge fitted for that horizon and target alone, its
chances' calibration, its range's cover, and whether its strongest forecasts pay their own
costs. A placebo on random walks must find nothing first. Only then come the initiative, the
commanders and the top KUTBIT (step 3), and decision 0029's rules, before 2019 and 2020-2021 are
touched.

## In a minute

The tree gives every minute ahead to the close its own KUTBIT, without 389 separate networks. One
eye reads the inputs once, and each horizon reads it through its own identity, so near horizons
think alike and far ones may not. Six specialists each answer one question: up or down, how
much, how big, how bad on the way, how good on the way, and in what range. Two more ask whether
the move will pay its round trip upward or downward, hearing each other as a moderator decides,
and a judge above them weighs the two with the round trip. Two more learn the old up or down
by the move's size: one counts each move as much as it moved, the other learns how sure each
move makes it that the drift was up. A small market expert watches only
QQQ. Every part starts at zero, learns only where its KUTBIT is awake, and is
written by hand, down to Adam and to the slope of a softplus at zero.
