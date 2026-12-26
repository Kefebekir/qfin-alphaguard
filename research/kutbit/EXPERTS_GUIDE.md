# The direction's view experts, step by step

This is step 2 of the direction study (`TECHNIQUES.md`): five small experts that each look at a
part of the same inputs, and a router that shares the forecast out among them. The network is one
file, `research/kutbit/experts.py`, in seven steps, each with its tests in
`tests/test_kutbit_experts.py`. The screen that judges it is `experts_screen.py`, with its tests
in `tests/test_kutbit_experts_screen.py`. Both stand beside the tree and change nothing in it:
the tree's code, the tree the fifth screen kept and that screen's records stay as they are.

PyTorch is a tool for tensors and derivatives only (decision 0024, section 7): no `torch.nn`, no
`torch.optim`, and a test checks it.

## The idea in six lines

1. In the tree every specialist reads one shared eye. On the fifth screen's trees the steady pull
   that shapes that eye came to 55-60% from the risk specialists, 34-39% from rise, fall and the
   judge, and only about 3% from the direction. So the direction reads an eye made for others.
2. Here the direction gets eyes of its own: five small experts, each with its own part of the
   inputs. Each forecasts the same thing, the direction taught by the move's size (`sized`).
3. Four are bent: the last 5 minutes, the last 30, the shape of the 120 minutes, and the stock
   against QQQ. The fifth is a straight line on everything, as the ridge sees.
4. The router looks at the situation, never at the moves, and gives each expert a share. Every
   expert keeps at least 10%.
5. Each expert learns alone, and the router learns with the experts held still. So the experts
   are the same ones whether the router is kept or their plain mean is.
6. The new direction is half the tree's, `sized`, and half the experts'.

## Where it runs

PyTorch lives in `data/llmenv`, beside the project's environment, with the GPU:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_experts.py -k step4
```

In the project's environment and in CI the tests that need PyTorch are skipped.

## Step 1: the constants

| Name | Value | What it is |
| --- | --- | --- |
| `BENT` | `last5`, `last30`, `shape`, `qqq` | the experts with an eye of their own |
| `EXPERTS` | those four and `line` | all five, in the order of the router's shares |
| `FLOOR` | 0.1 | the least share of each: the five leave the router half to give out |
| `EYE`, `STATE`, `IDENTITY`, `SPECIAL` | 64, 32, 32, 16 | a bent expert's widths; the tree's are 256, 64, 32, 32 |
| `LINE`, `ROUTER` | 32, 16 | the straight line's path and the router's hidden layer |
| `MOVES` | `move`, `market`, `apart` | the channels that add up from minute to minute |
| `SIDED` | `gap`, `since_open`, `place`, `habit` | the scalars that say which way, not only how much |

Tests: `-k step1`.

## Step 2: what each expert sees (`blocks`, `seen`, `situation`)

A row's 971 inputs are 120 minutes of 8 channels, oldest first, then 11 scalars.

| Expert | Its part of the window | With the scalars |
| --- | --- | --- |
| `last5` | the last 5 minutes, all 8 channels | 51 numbers |
| `last30` | the last 30 minutes, all 8 channels | 251 |
| `shape` | all 120 minutes in 12 blocks of 10, all 8 channels | 107 |
| `qqq` | all 120 minutes in 24 blocks of 5: the move, QQQ's, and the move apart from it | 83 |
| `line` | everything as it is | 971 |

- **A block of moves is a total over the root of its minutes**, not a mean. Moves are nearly
  independent from minute to minute, so the mean of ten spreads about a third as widely as one.
  Measured on 400,000 learning rows, a ten-minute mean of the move spreads 0.30 and one of the
  VWAP's distance 0.98. An expert fed those would hear the VWAP three times as loudly as the
  moves. As a total over √10 the move spreads 0.94, like one minute's. The other channels keep
  their mean, since they hold much the same level from minute to minute.
- **The router's situation** is the 11 scalars and where the horizon stands. The four `SIDED`
  ones enter by their size alone: a day that rose 2% and a day that fell 2% are the same
  situation. So the router can say "today the last minutes matter", never "today is up".

Tests: `-k step2`. One feeds the identity matrix, so that each row asks which experts see one
input; another builds inputs with `net_data.inputs_of`, each value marking its row, and checks
that `last5`'s minutes are the row's own last five.

## Step 3: the parameters (`init`)

| Part | Numbers | What |
| --- | --- | --- |
| `last5`, `last30`, `shape`, `qqq` | 9,185; 21,985; 12,769; 11,233 | an eye, a look, an identity, a gain and a shift, a hidden layer and an output each |
| `line` | 33,313 | a path of 971 × 32, an identity, each horizon's reads and its level |
| `router` | 325 | a look of 14 × 16 and an output of 16 × 5, with their biases |

88,810 in all, a quarter of the tree's 351,043. A layer that a ReLU follows is drawn at He's
scale, √(2 / its inputs), and one with no ReLU after it at √(1 / its inputs), as in the tree.
Each expert has an identity of its own, so no expert leans on another's learning. The biases,
gains, shifts, reads, levels and outputs start at zero.

Tests: `-k step3`.

## Step 4: the forecast (`bent`, `straight`, `shares`, `forward`)

- **A bent expert** is a small horizon KUTBIT (`TREE_GUIDE.md`, steps 3 and 4): the eye reads its
  part once; a second layer follows, and each horizon puts its own gain and shift on it before
  the ReLU (FiLM); one hidden layer makes the logit of up.
- **The straight line** takes all 971 inputs down to 32 numbers and lets each horizon read them
  with its own weights, plus a level of its own. No ReLU stands on the way, so it is a line in the
  inputs at every horizon, as the ridge is.
- **The router's shares**: `FLOOR` for each expert, and a softmax gives out the other half. So a
  share is never below 0.1 nor above 0.6, and the five add up to one. With a floor, no expert can
  be silenced for good, and one that comes to matter on a new kind of day is still heard.
- **Two mixtures** come out: `mean`, the experts' plain mean, and `routed`, their mean by the
  shares. New experts say nothing and share alike, so at first the two are the same.

Tests: `-k step4`. The forecast is worked pair by pair in numpy, from this text, and compared to
nine digits.

## Step 5: the loss (`sized`, `loss`)

Each expert's loss is the tree's `sized` loss: the cross-entropy of up, each pair counted as much
as its move, |z|, over the pairs whose KUTBIT is awake. The chance that makes it smallest is
E[z⁺] / E|z|, whose lean, twice it less one, is E[z] / E|z|.

What is learned is the sum of six such losses: the five experts' and the routed forecast's. Each
teaches one part alone:

- an expert's loss reaches its own numbers and no others;
- the routed forecast's loss reaches the router only. `forward` hands it the experts' logits
  without a way back to them (`detach`).

**Why the experts are held still.** If the router's loss moved the experts too, they would be
shaped to suit the router, and dropping it would leave experts made for something that is gone.
Held still, the question "is the router better than the plain mean?" compares two ways to mix the
same five forecasts.

Tests: `-k step5`. One takes each part's derivative and checks whose numbers it reaches; others
compare the loss with `tree.loss`'s own `sized` part, and the derivatives with small differences.

## Step 6: learning (`packed`, `named`, `learning`)

The experts learn exactly as the tree does: batches of 4,096 rows in a new order each epoch, each
at 64 horizons drawn evenly in log h, Adam by hand at 0.001 with a weight decay of 0.1, and the
running average of the weights. A test gives the tree's own loop this network and gets the same
weights, bit for bit.

**Two long rows.** A step of Adam costs a visit to every tensor, however small. The 68 tensors
took 31 ms a step; packed end to end into two rows, the weights and the biases, they take 18, and
every number comes out the same. `named` gives them back by name, as views into the rows. Two
rows and not one, because weight decay pulls in the weights and never a bias.

Tests: `-k step6`. On planted rows the edge lies in the last five minutes when the VIX is above
its usual, and in the window's first ten when below. Each expert learns the edge where it can see
it (a correlation of 0.90 to 0.96) and says little where it cannot; the router gives `last5` a
share of 0.28 to 0.52 in the first situation and 0.11 to 0.14 in the second; and the routed
forecast beats the plain mean on rows it never saw.

## Step 7: the forecast, once learned (`forecast`, `lean`)

The mean of the five seeds' outputs, without what a gradient would need. `lean` turns a logit of
up into the chance of up less the chance of down.

Tests: `-k step7`.

## The screen (`experts_screen.py`)

**The new direction.** Half `sized`, from the tree the fifth screen kept, and half the experts'.
Each half's lean is first divided by its usual size at that horizon, measured on learning rows
without looking at what came. Otherwise the half that speaks louder would count for more than
half. The router never sees `sized`: the tree has seen every learning day, so on those days it
looks better than it is, and a router taught on them would trust it too much.

**What was set before the run:**

1. **One question of 2018.** At 16-60 minutes ahead, as one number (each day's correlation with
   the return, averaged over those 45 horizons), is the new direction ahead of `sized` with a t
   of 2? Those minutes are the nearest to paying: on the fifth screen `sized`'s strongest 1% lost
   0.95 and 0.71 bps a signal there. If the answer is yes, the new direction is the tree's and
   `sized` its ruler. If it is no, `sized` stays, the direction is polished no further, and the
   next step is the initiative.
2. **The router earns its place first**, on the last quarter of 2017, with experts that have not
   seen it: the same number, through the router and by the plain mean. Unless the router's is the
   higher, the plain mean stands for the experts. So 2018 is left one question.
3. Everything else on the page is for information and decides nothing.

**What to expect.** The published example of routed experts, TRA (Lin et al. 2021), gained 11%, a
correlation of 0.053 to 0.059. On the fifth screen the margin between two leans at these minutes
had a standard error of 0.0007 to 0.0017 over 251 days, so a t of 2 takes a lead of about 0.0013
to 0.0034: 10-25% of `sized`'s 0.0134. A gain as large as TRA's may well be missed. A "no" will
mean that nothing large was found, not that nothing is there.

**The placebo** is the same screen on the random walks, where nothing can be forecast. The tree
kept forecasts them too: it learned on real prices and never saw the walks, so it can know nothing
there either. That puts the whole question through the placebo, the two halves and the one number
included. Of its 122 checks, none may reach a t of 3.

**The first thing the screen does** is to ask the tree kept for the screen's own losses on the
judged sample. If they are not the record's, the tree, the rows or their scaling have changed, and
it stops before it learns anything. Tried on 26 December, they were the same to the last digit.

## How to run it

After a pull, from the repository's root. The smoke takes about three minutes and shows no score:

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/experts_screen.py smoke
```

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/experts_screen.py placebo
```

And once the placebo has passed:

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/experts_screen.py screen
```

The page is `data/kutbit/screen/experts.html`.

## What it costs

On this laptop's GPU (an RTX 5070 Laptop, 8 GB):
- a step of learning takes 22 ms, the feed's 3 included, so an epoch of the 12 million rows of
  2016-2017 takes about 67 seconds a seed;
- the smoke puts a full run at about 43 minutes if the first epoch is kept, and at 140 if all ten
  are. Small experts may want more epochs than the tree's one: each epoch more adds about 12
  minutes;
- the rows take 3.5 GB of the GPU, and the most taken at once is 4.6.

## What the screen said

On 26 December 2026 the placebo passed and the screen said no: at 16-60 minutes, as one number, the
new direction's correlation with the return was +0.0118 against `sized`'s +0.0134, a margin with
a t of −1.5. The tree keeps `sized`, and the next step is the initiative. The README's section on
the view experts has the rest.

## In a minute

The tree's direction reads an eye that was shaped by the risk specialists. So five small experts
get eyes of their own, each on a part of the same inputs: the last minutes, the last half hour, the
shape of two hours, the stock against QQQ, and a straight line on everything. A router looks at
what kind of moment it is, never at which way prices went, and says how much to hear each one;
none falls below a tenth. The experts learn alone, and the router learns with them held still, so
it can be dropped without touching them. Half of the new direction is theirs and half the tree's,
each first brought to its usual size. One question, asked once and written down beforehand,
decided whether it stays, and it does not.
