# The initiative, enter or wait, step by step

This is step 4 of the direction study (`TECHNIQUES.md`): the part that decides, for each stock,
minute and horizon, whether the tree's forecast is worth a trade. The rules are one file,
`research/kutbit/initiative.py`, in six steps. Two smaller files feed them: `day_costs.py`, what a
round trip costs on its own day, and `crossfit.py`, trees for days they never learned. The screen
that judges them is `initiative_screen.py`. Each file has its tests under the same name in
`tests/`. The tree itself is not changed and not learned again.

## The idea in six lines

1. The tree says which way a stock will go, how far, and how bad the way there may get. Nothing so
   far says whether that is worth a trade.
2. One reckoning does: **value = (trust × promise − cost) / risk**. Above zero it enters, on the
   promise's side, short as readily as long. Otherwise it waits.
3. Three rules make this reckoning and differ in their trust alone. `word` believes the tree fully.
   `simple` learns one number for each band: how much of its promise the tree keeps.
4. The third, `arbiter`, is Efe's judge above the experts. It raises or lowers simple's trust by
   the situation: a storm, the hour, how far the five trees agree. It never sees which way prices
   went, so it cannot forecast by itself.
5. It learns from days its trees never learned. On days a tree has learned, the tree sounds surer
   and is right more often than it will be again.
6. Where the days do not agree on a knob, the knob stays near zero. So without evidence the arbiter
   is the simple rule.

## An example

Numbers made up for the example. The tree expects 0.15 usual moves up over the next 30 minutes,
and the worst moment on the way at 0.8 usual moves down.

| | Quiet day | Storm | Storm, and the arbiter trusts it more |
| --- | --- | --- | --- |
| The usual move of these 30 minutes | 30 bps | 90 bps | 90 bps |
| Round trip | 3.0 bps | 4.5 bps | 4.5 bps |
| Trust | 0.25 | 0.25 | 0.50 |
| Trust × promise | 0.0375 | 0.0375 | 0.075 |
| Cost, in usual moves | 0.10 | 0.05 | 0.05 |
| Value, over the risk of 0.8 | −0.078: wait | −0.016: wait | +0.031: enter |

The same forecast comes nearer to paying in a storm: the move grows three times and the cost only
half as much again. That much the simple rule knows too. What the arbiter may add is the last
column: that the tree keeps twice as much of its promise there.

## Where it runs

The parts with tensors run in `data/llmenv`, beside the project's environment, with the GPU. In the
project's environment and in CI the tests that need PyTorch are skipped:

```bash
PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_initiative.py tests/test_kutbit_day_costs.py
```

## Step 1: the constants

| Name | Value | What it is |
| --- | --- | --- |
| `RULES` | `word`, `simple`, `arbiter` | the three rules |
| `HORIZONS` | 1 to 60 one by one, to 120 by 5, to 375 by 15 | the 89 horizons looked at; far ones are nearly the same as their neighbours |
| `ROW_KNOBS` | `storm`, `wild`, `clock`, `news`, `fund`, `dear` | what the arbiter sees of a row |
| `PAIR_KNOBS` | `strength`, `agree`, `chorus` | what it sees of a row at a horizon |
| `CLIP` | 3 | a situation further than three usual swings from the usual counts as three |
| `SWING` | 0.5 | how much one swing of a knob may change the trust before the days have spoken: half |
| `LEAST_RISK` | 0.2 usual moves | no trade is sized as if its way were calmer |
| `LEAST_DAYS` | 60 | with fewer days to learn from, the arbiter stays the simple rule |

## Step 2: what the arbiter sees of a row (`situation`)

| Knob | What it is |
| --- | --- |
| `storm` | the VIX's last close before the session |
| `wild` | how far the stock has moved in a typical minute today, against its usual |
| `clock` | the minutes since the open |
| `news` | the headlines since the previous close |
| `fund` | whether it is an ETF |
| `dear` | its round trip today |

All but `fund` are logs, so that a VIX of 20 against 10 counts as much as one of 40 against 20.
None of them has a side. That is the point: "today is up" is a forecast, and forecasting is the
tree's work.

## Step 3: what the tree says, and what came (`opinion`, `outcomes`)

- **The promise is lean × size.** The direction's lean comes from `sized`, which was taught with
  each pair weighed by its move. The chance that makes that loss smallest leans by E[z] / E|z|. The
  size specialist forecasts E|z|. Their product is E[z], the move to expect, in usual moves.
- **The risk is the worst moment expected on the way**, for the side taken: for a long position the
  `worst` specialist's forecast, for a short one the `best`'s.
- **Three knobs about the opinion itself.** `strength` is the size of the promise. `agree` is one
  where the five trees lean alike, and a half where they differ by as much as they lean. `chorus`
  asks whether the other three voices, the return, the old direction and rise − fall, take the
  same side.

`outcomes` gives what came: the move apart from QQQ, as the tree was taught it. A test compares it
with the tree's own targets.

## Step 4: the knobs, turned (`raw_knobs`, `turned`)

Each knob becomes its distance from its usual value, in its usual swings, at most three either way.
The usual ones are measured in each band on a sample of the learning rows, without reading a
return. A one stands in front of the nine, for the trust on a usual day.

## Step 5: the reckoning (`trust`, `value`, `gains`)

    trust = simple's trust + a weight × each turned knob, added up
    value = (trust × promise − cost) / risk

Dividing by the risk makes trades alike: each is sized so that the worst moment expected costs the
same. That cost is called **one R**, and every gain on the page is in R. A trade of 0.05 R earned a
twentieth of what it stood to lose at its worst expected moment. The page gives bps for equal
dollars beside it.

## Step 6: learning the trust (`lessons`, `days_t`, `kept_share`, `learned`)

**The simple rule.** Least squares of what came, z, on the promise. The slope is the share of its
promise the tree keeps. The tree promises far more than it delivers. Reckoned from the fifth
screen's correlations and the spread of the promises, it keeps about a half at 1-5 minutes, a
quarter at 16-30, a fifth at 31-60 and next to nothing beyond two hours. The run will measure it on
days no tree had learned.

**The arbiter** has ten weights in each band: the trust on a usual day and one for each knob.

1. Before the days have spoken, its weights are the simple rule's, give or take half of simple's
   trust (`SWING`).
2. Least squares gives the weights the days ask for.
3. How far those can be believed is in how the days pull away from the simple rule. Many days that
   pull alike are evidence. A few that pull hard are not.
4. What is kept lies between the two, each weighed by how sure it is.

This is Bayes with a normal prior, where the data's own say is measured from the spread of its days
(a posterior with the sandwich covariance; Müller 2013), not from a formula that takes every row
for a witness of its own. Rows of one day move together: the 25,000 of a single day are nearer to
one witness than to 25,000.

**A t that a few days cannot fool** (`days_t`). The usual t with days as clusters measures each
day's part from the mean found. If half the trades stand on four days, those days made that mean
themselves, so they agree with it, and the t comes out large. In trials of luck alone it passed 3
about two times in a hundred, where three in a thousand are expected. The first thin run on random
walks showed it: a t of 4.46 where there is nothing to find. `days_t` measures each day's part from
what is asked about instead, zero or "both rules are alike":

    t = the sum of the days' parts / the root of the sum of their squares

It is the same where many days count alike. Where a few hold everything, n days alone cannot take
it past √n, and in the same trials it reached 3 less than once in 10,000. Efron (1969) studied
Student's t, which is a function of this one, for parts that are only symmetric about zero and not
alike.

## The cost of the day (`day_costs.py`)

Every screen before charged a stock its mean spread. But a spread is not the same every day. On the
cost study's 144 days of quotes, stocks cost 1.24 times their mean after a VIX of 20 or more, and
0.86 times it after one below 13. An arbiter that learns to like storms would look better than it is
at the mean price. So the charge follows the day:

| VIX's last close | 10 | 13 | 16 | 20 | 28 | 40 |
| --- | --- | --- | --- | --- | --- | --- |
| A stock's round trip, times its mean | 0.81 | 0.91 | 0.99 | 1.09 | 1.25 | 1.45 |
| An ETF's | 0.97 | 0.99 | 1.00 | 1.01 | 1.03 | 1.05 |

```bash
PYTHONPATH=src data/llmenv/bin/python research/kutbit/day_costs.py
```

## Trees for days they never learned (`crossfit.py`)

The tree the screen kept has learned all of 2016-2017. An arbiter taught on its forecasts there
would trust it far too much. So those years are cut into four half-years, and each is forecast by
five trees learned on the other three (stacking; Wolpert 1992). They are the screen's own trees in
everything but the days.

Both years are needed. No day of 2017 came after a VIX of 20 or more; 24 days of 2016 did, and 58
of 2018. An arbiter taught on 2017 alone could learn nothing about storms.

The learning takes most of an hour, so each half-year's trees are kept as they come. A run that was
stopped goes on with those it lacks.

One thin thread is left. The trees whose forecasts teach the rules for one half-year have learned
that half-year. The rules see only how well those trees did on other days, so it is slight, and
2018 is free of it.

## The screen (`initiative_screen.py`)

Of each rule's looks, the 1% it values most at each horizon are traded.

**What was set before the run:**

1. **A first exam, before 2018 is read.** Each half-year is valued by rules learned on the other
   three. Unless the arbiter's trades bring more there than the simple rule's, by however little,
   it is dropped.
2. **One question of 2018.** At 16-60 minutes ahead, do the arbiter's trades bring more after cost
   than the simple rule's, with a t of 2? If yes, the arbiter is the tree's initiative. If no, the
   simple rule is.
3. **Money is a claim of its own.** The initiative pays only if what its trades bring after cost is
   above zero, with a t of 2.
4. Everything else on the page is for information and decides nothing.

**Why the simple rule is the ruler, and not the tree at its word.** An arbiter that beat only `word`
might have learned that the tree promises too much, one number, and nothing about when.

**The placebo** is the same screen on random walks, where no tree can keep a promise. Neither exam
may show a gain, a margin or a share kept with a t of 3: 118 checks. A loss after cost is no fault,
since every trade on the walks loses its cost.

**What to expect:**

- If the tree keeps its promise on new days as it did on the fifth screen, the simple rule enters
  about 12 of 10,000 looks at 16-60 minutes, and its best 1% lose about 0.8 bps a trade after cost.
  Taken at its word the tree would enter about 250, at a loss of about 1.4 bps a trade.
- The arbiter must find moments where the tree is nearly twice as good just to break even.
- One year can prove about 1.2 bps between the two rules, and about 2.4 to 2.9 bps a trade above
  zero. A smaller edge may be there and be missed.
- Half of the simple rule's best 1% stood on 27 of 482 days. Whatever 2018 says, it will say it with
  a few dozen days.

These were reckoned from the kept tree's promises and the costs of 2016-2017, on one session in
eight, without setting any promise beside what came of it.

## How to run it

After a pull, from the repository's root. The smoke takes about two minutes and shows no score:

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/initiative_screen.py smoke
```

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/initiative_screen.py placebo
```

And once the placebo has passed:

```bash
OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/initiative_screen.py screen
```

The smoke puts each of the two at about 70 minutes on this laptop's GPU, most of it the twenty trees
of the half-years. The page is `data/kutbit/screen/initiative.html`.

## In a minute

The tree forecasts; the initiative decides. For every stock, minute and horizon it takes the move
the tree promises, believes a part of it, takes off what the trade costs that day, and divides by
the worst moment expected on the way. Above zero it trades. The simple rule believes the same part
always, the part the tree has kept on days it never learned. The arbiter believes more or less by
the situation, never by which way prices went, and only as far as many days agree. It has to earn
its place twice: ahead of the simple rule on 2016-2017 before 2018 is opened, and then on 2018 with
a t of 2. Whether any of it makes money is asked separately, after cost.
