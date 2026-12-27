# Roadmap

Every phase ends with something that runs and an up-to-date README. A phase
starts only after the previous gate is passed. Dates assume about ten hours a
week alongside university.

## Where we are

**Phase 1 is done and Gate M1 is passed. Phase 2 is the intraday AI
(decision 0018).**
- **Efe's direction:** the project is intraday. Its machine learning has to
  work within the day, and its choices are shown day by day.
- **The research is done** (`docs/research/intraday-machine-learning.md`,
  `research/intraday_pilot/`). One intraday edge holds up: QQQ intraday
  momentum (decision 0011), 21.1% a year at a 2× cap with a Sharpe ratio of
  1.61 in 2018–2026, and 1.26 after its paper's data ended. Machine
  learning beat it in none of our walk-forward tests with costs, on QQQ or
  on single stocks; models will run beside it in shadow until one does.
- **The day book shows every decision:** `daily_choices.py` runs the
  engine and writes a page with each day's chart, and every decision with
  the reason the strategy logged for it, from May 2024.
- **Steps 2, 3 and 4 are done:** the QQQ strategy runs in our engine,
  trades on the same days as the research (#33), writes a decision log
  (#34), and trades behind Guard with its own account's limits,
  `guard_qqq.yaml` (decision 0019).
- **Step 5's research and platform are done.** The research found nothing
  that beats the rule out of sample (`research/step5/LEDGER.md`). The shadow
  record now judges challengers forward (decision 0020): each frozen on a
  card before its record starts, each in its own account, judged by a bet
  against the rule that stays valid however often it is read.
- **The news reader, the first challengers** (`research/news_reader`, its `LEDGER.md`).
  Prices tell how much the market will move, not which way (research/frontier, #38), so
  the first challengers read the news: 2.09 million Benzinga headlines, 2016 – October
  2026, each read by a language model that knows nothing after the year before it.
  - **N1 to N4 failed** their pre-registered holdouts on 2022 – 9 October 2026. N1 (the
    QQQ rule's day from the morning's headlines): −1.52 bps a day. N2 (a member's next day,
    ChronoBERT): −2.22. N3 (the same, read by PIT-4B, 4 billion parameters): +4.24, t
    +1.18. N4 (N3 with less noise): +6.53, t +1.86, resting on 2026 (+35.55 a day).
  - **N5 runs:** N4's variant 2, frozen, scored forward on each session from the
    headlines captured at 15:31 (`qfin news-capture` on AWS), from 23 October 2026. Its
    card is `challengers/news-n4-forward.yaml`; it is judged by the betting test against
    no trade (alpha 1.25%).
  - **N6 is pre-registered** (22 October 2026): a network Efe trains on PIT-4B's frozen
    eyes, with a learned projection, attention over each member-day's headlines and its
    context from the session before. Every year has been seen, so it is tested forward,
    like N5. Efe ran eight variants on 2018-2021: the context hurt and a larger projection
    did worse. He chose variant 3 by the rule (the news alone, 64 numbers), and its second
    look made +6.11 bps a day (t +1.99), level with N4 day by day. It was frozen on 29
    October, and its record runs from 30 October (`challengers/news-n6-forward.yaml`).
- **What companies write in their reports (B), set aside** (`research/filings`). Does a member
  whose 10-K or 10-Q changed much from last year's do worse ("lazy prices")? Model-free, on
  2016-2021 only, each rule fixed before its run:
  - the whole report: +14.2 bps a month after costs, t +0.61;
  - its risk factors and MD&A: +36.6, t +1.86, below the gate of 2.0.

  2022-2026 stay unread. Efe keeps them for a later model that reads what changed in the
  reports, rather than spending them on this simple measure.
- **The rule on other markets: F1 failed.** The QQQ rule, unchanged, on CME Nikkei 225
  futures over the Tokyo session (`research/futures`, pre-registered): −5.4% a year after
  one tick a fill (t −1.82), 0.0% at half a tick. Uncorrelated with the QQQ rule, but
  without an edge: together they have a Sharpe ratio of 0.62 against 1.44.
- **A network trained by evolution: G1 failed** (#42). A GPU simulator of the rule (6,500
  times the CPU's speed) and a gym of 16 ETFs trained Efe's network by evolution
  strategies, pre-registered: −7.88 bps a day against the rule on 2022 – October 2026
  (t −2.92).
- **Now: Phase 3, paper trading (decision 0021).** The rule decides as well on Alpaca's
  free IEX feed as on the consolidated tape (`research/phase3`: the same position at 98.4%
  of decisions, 17.3% a year against 16.4%, t +0.78). The live engine runs on a small AWS
  server with 30,000 USD on paper; Efe writes the order state machine's transitions.
  **Its record so far is thin:** of its 12 sessions from 19 October to 3 November 2026, it
  stopped before the open on 9, because IEX's minute bars from before the open reached the
  core. Nothing was held; only 20 and 26 October traded. The fix is `in_the_session` in
  `live/runner.py`.
- **KUTBIT, Efe's own intraday model with leverage, is decided** (decisions 0023 and 0024,
  15-17 November 2026). It is separate from the QQQ rule, which stays as it is.
  - It reads each stock's and ETF's minute chart, scaled by the usual move at each minute and
    with QQQ's part taken out.
  - It forecasts each position's return over the next 1-60 minutes, hedged with QQQ, and its
    size; the shape of what may follow comes from real past moves.
  - Every minute it computes, for new and open positions, which size adds most to the account
    at Efe's risk appetite after costs, and waits when none does.
  - Its leverage is spread over several positions, long and short: up to 4x on a second Alpaca
    paper account, and 10x in a virtual account. How much of the market part they leave is
    hedged with QQQ is chosen with the sizes, every minute, within Efe's limit (decision 0025).
  - It learns each instrument every minute, every night and every month (decision 0024).
  - Done (`research/kutbit`): the data set of 2016-2026, inputs v2 and the target (#106-#108),
    the skill test, a linear model of the same inputs, whose rules are in decision 0024
    (#110), the hedge study behind decision 0025, and the study of extreme minutes on
    2016-2018 that Efe's first agent starts from.
  - The skill test ran on 22 November. Its placebo passed once the measure that made a random
    walk look like it reverses was fixed (decision 0024's amendment). On 2020-2021 the ridge
    forecasts at every horizon, above both known patterns: each day's correlation is +0.006
    to +0.016 at a t of 3.6 to 7.7, and across instruments its t reaches 17.1. Its strongest
    1% earn 1.89 bps a signal at 15-60 minutes, 0.11 bps short of 2 bps a round trip (0024's
    result). Each instrument's real cost decides whether a forecast this size can pay; Efe
    decides whether the network is worth building.
  - Efe's first agent (decision 0026, variant 1 of 10): at an extreme minute of a stock,
    follow it, bet against it or let it be, how large, how long and how much to hedge;
    never a bet on QQQ. It learns every minute, each stock a part of its own, and its
    shared part each month. The event gym and the harness that feeds it minute by minute,
    chooses, runs the placebo and measures it are built (`research/kutbit/gym.py`,
    `harness.py`). Efe chose design A on 20 November: the network forecasts the edge and
    the spreads, every action is valued as Kelly would, and the agent trusts its edge only
    as far as it came true. Efe wrote it from `research/kutbit/AGENT_GUIDE.md` on 20
    November (`research/kutbit/agent.py`) and ran the gym's build and the placebo. The
    placebo passed, since the agent did not beat doing nothing on random walks, but it
    traded on noise, 658 times. Decision 0026's amendment of 22 November makes its trust and
    each stock's correction count only beyond two standard errors; on the random walks they
    are then nothing. The change is in `agent.py`. On it the placebo passed with no trade,
    and on 2019 the setting kept made no trade, a year when no bar made money after 5 bps.
    Measured once on 2020-2021, on 22 November, it failed: 665 trades and a certainty
    equivalent of +0.14 bps an event after 5 bps, above doing nothing but below betting
    against events without a headline at the open (+0.46), with a t of −0.40 over it. It
    bet least where that edge was and most later in the day; its best and worst trades, at
    up to 4x, were all in March 2020 (0026's result). The next variant starts from its page.
  - What a round trip really costs was measured on 23 November from the consolidated
    tape's quotes of 2016-2021 (`research/kutbit/costs.py`, 0024's result). The median
    stock's costs 2.80 bps, the median ETF's 1.17 and QQQ's 0.62; for stocks the first 30
    minutes cost about twice the rest of the day. At the first agent's extreme minutes a
    round trip costs 4.98 bps, near the gym's 5, but 7.82 at the open and 4.65 later. The
    skill test's strongest 1%, 1.89 bps before costs, are below the median stock's cost in
    every part of the day and above that of about a third of the instruments, mostly ETFs
    and the largest stocks. Efe decides whether the network is worth building.
  - Efe's network (decision 0027, variant 2 of 10, agreed on 23 November) forecasts the
    skill test's target from the same 971 inputs on the same rows and years, so that only
    the model differs from the ridge: a linear path with two hidden layers beside it,
    written from scratch, five seeds, its setting chosen on 2019 and measured once on
    2020-2021. Its rows (`research/kutbit/net_data.py`) are the skill test's, every window
    checked bit for bit against the ridge's input, and its harness (`net_harness.py`) fits
    the ridge again to the skill test's numbers bit for bit. Efe ran it on 23 November. The
    placebo passed, and on 2019 a width of 128 with the stronger decay was kept, after 10
    epochs. Measured once on 2020-2021, it failed. It forecasts at every horizon (+0.004 to
    +0.013 a day, at a t of 3.8 to 6.7) and beats the same network on shuffled labels
    (t 3.90), but falls short of the ridge, by −0.0025 at 15-60 minutes with a t of −0.85.
    Its strongest 1% earned more than the ridge's before costs at 30-60 minutes, but did not
    pay their own cost: +0.91 bps at 60 minutes, at a t of 0.7 (0027's result).
  - The sector's move, given to the ridge (decision 0028, variant 3 of 10, agreed on 25
    November). Each instrument saw only itself and QQQ. Variant 3 gives the skill test's ridge
    one more channel: the move apart from QQQ, a minute old, of the sector ETF that the
    instrument moved with most on 2016-2018, scaled by that correlation; a sector ETF is given
    its matched instruments' mean (`research/kutbit/sector_data.py`, `sector_harness.py`).
    Efe ran it on 27 November. The placebo passed. Measured once on 2020-2021, it failed: the
    sector helps at 1-15 minutes, by a fifth of the correlation at 5 minutes, where the wrong
    sector adds nothing; but the gain fades by 30 minutes and turns into a loss at 60, so the
    margin over the skill test's ridge at 15-60 minutes is −0.00008, with a t of −0.07. Where
    it helps, its strongest 1% earn 0.33-1.14 bps against a round trip of about 3.1 (0028's
    result).
  - **Next: the KUTBIT tree**, Efe's architecture of 29-30 November (the page
    [KUTBIT Ağacı](https://claude.ai/artifact/PXd9gHYhR8K4MjyCVr5o2b)). Every minute, a horizon
    KUTBIT for each minute ahead to the close forecasts the move to it, 389 at the open, and
    passes up a value, a confidence and an idea. Six commanders, which see each other, each
    listen to a band and make one offer, and a top KUTBIT weighs the offers as Efe would and
    trades or waits. The whole tree counts as one variant of the seven left. Its first step,
    every horizon's targets and the path to them, worst and best moments included
    (`research/kutbit/curve_data.py`), is built: at the five old horizons the targets are the
    network's, bit for bit, and every horizon matches labels.py. Efe has since split each
    horizon KUTBIT into six specialists and one that takes the initiative, and given QQQ a
    market expert whose report sets the hedge and the size, never a bet on QQQ's direction.
    Its feed (`tree_data.py`) gathers each batch's targets at
    every horizon on the GPU, for the six specialists and the market expert, equal to numpy's
    bit for bit. The tree's network (`tree.py`, step by step in `TREE_GUIDE.md`) is written:
    one eye that each horizon reads through its own identity, six specialists and the market
    expert, 338,059 numbers. On planted rows it learns each horizon's own edge, calibrated
    chances and a range that holds 80%. The screen (`research/kutbit/screen.py`) judges each
    KUTBIT's specialists on 2018 against a ridge for their own horizon and target, after a
    placebo on random walks. Efe ran it on 1 December: the placebo passed; the size beat its
    ridge at 350 of 389 horizons and the return at 93 (16-120 minutes), the direction nowhere,
    and nothing paid its own cost; the tree had learned 2016-2017 by heart after its first
    epoch. So the screen now chooses the tree's epochs on 2017's last quarter, never on 2018.
    Efe ran it again the same day: one epoch was kept and the placebo passed; the return beat
    its ridge at 246 horizons, the size, the worst and best moments and the range at 359-383,
    and the direction at 128, but its chances were still too sure, and the strongest 1% still
    paid their own cost nowhere (about −0.9 bps a signal at 16-60 minutes). Next, each chosen
    on the check quarter: temperature scaling for the chances, an average of the weights with
    patience, and a seed ensemble (#141-#143). The third screen, of an ensemble of five seeds,
    fixed the chances: the direction's Brier score was nowhere worse than the rate of up's,
    and the direction was ahead at 176 horizons. But the return fell back from 16 minutes on
    (ahead at 192 horizons), and the strongest 1% lost about 2.2 bps a signal after their cost
    at 16-60 minutes. The ensemble forecast the return less well there than its first member
    alone, so `research/kutbit/members.py` judged each member alone: the first seed was the
    best of the five in every band, so its lead was luck, and the ensemble is the fairer
    picture. The direction still does not pay: right 51.6% of the time in its surest fifth,
    where a round trip needs 57-64% at 30-120 minutes. Efe chose to mend it with learning
    alone, no new input, in four steps (the direction study in `TECHNIQUES.md`). The first, his
    design, is written (#145): a rise and a fall specialist that count only moves beyond the
    round trip, a moderator that sets how much they hear each other, and a judge above them
    that reads both and the round trip; 344,769 numbers. The fourth screen (2-3 December) said
    no: the judge's lean was behind the old direction at 28 horizons and ahead at none, rise −
    fall was behind it at 218, and nothing paid its own cost. Learning them did raise the
    return's correlation in every band. Splitting the label at the round trip had thrown away
    the sign of every move smaller than the cost and counted every move beyond it alike, so
    step 1b teaches the old label by the move's size: one head weighs each pair's cross-entropy
    by |z|, another learns a soft label, Φ(z), both judged beside the old direction; 351,043
    numbers. The fifth screen (25 December) put both ahead of the old direction, `sized`, the
    head weighed by |z|, at 26 horizons and `soft` at 16, and behind it at none. The evidence is
    weak: `sized` led on the placebo's random walks too. Nothing paid its own cost. `sized` is
    the tree's direction since, with the old one as its ruler. Step 2 gave the direction five
    small experts beside the tree, each with an eye of its own on a part of the same inputs, and
    a router. Its screen (26 December) said no: at 16-60 minutes the new direction's
    correlation was +0.0118 against `sized`'s +0.0134 (margin t −1.5). Nor did a learned filter
    before the eye, Efe's question of the same day, help a ridge on 2017 (`filter_study.py`,
    margin t −0.4). By the rule set before the run `sized` stays and the direction is polished
    no further. The initiative, step 4, is written (`initiative.py`, step by step in
    `INITIATIVE_GUIDE.md`): for each stock, minute and horizon it believes a part of the tree's
    promise, takes off the round trip on that day and divides by the worst moment expected,
    and enters above zero. A simple rule always believes the same part; Efe's arbiter believes
    more or less by the situation, never by which way prices went. It learns on 2016-2017 from
    forecasts by trees that never learned the day, and is asked one question of 2018: do the
    1% it values most bring more after cost, at 16-60 minutes, than the simple rule's, with a t
    of 2? Its placebo and its screen are Efe's to run. Then come the commanders and the top
    KUTBIT, before any rules are written.
    `research/kutbit/TECHNIQUES.md` keeps every learning technique surveyed, tried or not, and
    why. The bank of real paths and the simulator wait for a forecast that pays its
    own costs.
- **The nightly prices come from Alpaca since 11 November 2026 (decision 0022).** EODHD's
  subscription ended; its history to 10 November is kept as it is and continued each night
  with Alpaca's daily bars and corporate actions. Every stored return is unchanged, and on
  2025–2026 rebuilt this way 99.84% of member-days' returns agree with EODHD's within 1 bp.
- **Phase 1's result.** `qfin backtest` replays the nightly plan on the
  stored minutes since 2016 (decision 0015, #29). The minimum-variance plan
  loses to both baselines, at the same risk too:
  - the plan, 10.7–10.8% a year with 12.7% volatility;
  - SPY, 15.3% with 17.7%;
  - equal weight, 17.5% with 19.3%.

  Guard checks every order (decision 0014), and the trades go out in
  equal-spaced child orders (decision 0013).
- **Set aside:** decision 0017's monthly ranking of stocks for the nightly
  plan, with its pilot (about 8% a year over equal weight after costs, a
  deflated Sharpe ratio of 0.70 of the 0.95 needed).

Efe chose Alpaca to start real money with about 500 USD, and no leverage for
the nightly plan for now (decision 0009). QQQ's minutes are in the store
(#22).

| Phase 1 step | Core logic by | State |
| --- | --- | --- |
| 1. Daily OHLCV bars, split- and dividend-adjusted, with validation | Claude | done, #7 |
| 2a. Universe rule (decision 0005) and S&P 500 membership by date | Efe decided, Claude wrote | done, #8 |
| 2b. Daily bars from EODHD for every member since 2015, stocks that left included | Claude | done, #9 |
| 2c. Trading universe: the 50 most liquid members, chosen each 1 January | Claude; Efe set N = 50 | done, #10 |
| 3. Exchange calendar: sessions, holidays and half days, all in UTC | Claude | done, #11 |
| 4a. 1-minute bars since 2016 for each year's trading universe, cut to the regular session | Claude | done, #12 |
| 4b. The stored minutes as `Bar` events, in time order | Claude | done, #13 |
| 5. Event loop: time-ordered feed and `Strategy` interface; decide after bar t, fill no earlier than t+1 | Claude, reviewed by Efe | done, #14 |
| 5b. Splits and dividends: share counts follow splits, dividends paid in cash | Claude | done, #15 |
| 6. Simulated broker and cost model: next-bar fills, commission, FX, spread, slippage | Efe | done, #16 |
| 7a. Daily plan: `qfin plan` with Ledoit-Wolf and CVXPY, as many stocks as the capital can hold | Claude | done, #17 |
| 7b. The band: which gaps to trade at the open, in whole shares (decision 0006) | Efe | done, #18 |
| 7c. 1-minute bars for stocks that leave the universe, so they can be sold | Claude | done, #19 |
| 7d. The band trades a gap only as far as its edge (decision 0007) | Efe | done, #20 |
| 7e. Fractional shares and the broker's costs: event types, simulated broker, band (decisions 0008 and 0012) | Claude designs; Efe's rules | done, #24 and #25 |
| 7f. Fill each source's minute holes from the other: the stocks' EODHD minutes from Alpaca's SIP history (decision 0008), QQQ's Alpaca minutes from EODHD's | Claude | done, #23 |
| 8. Timing without ML: equal-spaced child orders (decision 0013) | Efe | done, #27 |
| 9. Guard rules in the backtest (decision 0014) | Claude; Efe's limits in `guard.yaml` | done, #28 |
| 10. Report against buy-and-hold and equal weight: `qfin backtest` (decision 0015) | Claude | done, #29 |

Phase 0 is done and Gate M0 is met (#1–#6): cleanup, README, event types,
`CLAUDE.md`, `guard.yaml` and its loader, docs, CLI subcommands.

Outside the code: the Alpaca paper account is open (9 October 2026); its keys
are in the git-ignored `.env`.

## Goal and evidence

The goal is net profit after costs and tax, beating an equal-weight
buy-and-hold of the same stocks and an S&P 500 UCITS ETF at similar risk.

Showing that a result is not luck needs a t-statistic of about 2. With an
annual Sharpe ratio SR over T years, t ≈ SR·√T, so T ≈ (2 / SR)²: about four
years of live trading for a Sharpe of 1. Evidence therefore comes in layers:

1. **Long out-of-sample walk-forward backtests**, costs included. This is the
   main evidence.
2. **Paper trading** shows the live system can earn what the backtest earns;
   wrong fills, delays and data errors quietly destroy backtest profits.
3. **Small real money** confirms live results stay inside the backtest's
   expected range (the 5–95% band of same-length backtest periods), and
   capital grows by rule:
   - start with a small part of the planned capital;
   - every three months, step up if the net result is inside the expected
     range and Guard reported no incidents;
   - stop and investigate if the drawdown exceeds 1.5 times the largest
     backtest drawdown, or results fall below the range.

The answer may be "no edge". The stop rules then end trading without a large
loss, and the project keeps its engineering value.

## Phases

### Phase 0: Scope and skeleton (8–18 October 2026)

Fix the decisions and build the skeleton (steps above).

- Time scale: a nightly plan plus intraday timing on 1-minute bars.
- Universe: 8–10 liquid US stocks (see `decisions/0004`).

**Gate M0:** CI green; README describes the new design; `events.py` and
`guard.yaml` tested.

### Phase 1: Event-driven backtester (19 October – 6 December 2026)

Run the nightly plan and intraday timing end to end on history, without ML.

- [x] Data: EODHD daily bars for every S&P 500 member since 2015, and 1-minute
      bars since 2016 for each year's trading universe (decision 0005).
- [x] Store OHLCV, not only closes: fills at the next bar's open need it.
- [x] Universe rule written down (decision 0005), and its survivorship bias
      stated in the report (step 10).
- [x] Exchange calendar with holidays and half days; all timestamps UTC.
- [x] Look-ahead rule: decide after bar t closes, fill no earlier than bar t+1
      (step 5: the engine stops a run that breaks it).
- [x] Split- and dividend-adjusted prices.
- [ ] → Set aside with the monthly ranking (decision 0018). Map renamed tickers (RE → EG, PEAK → DOC, IR → TT, BHGE → BKR,
      WYND → TNL, CDAY → DAY, ARNC → HWM) so their earlier index years have
      prices; with a few acquired companies EODHD lacks, about 0.67% of
      member-days have no prices today. The same map finds 1-minute bars for
      stocks whose earlier ticker the membership file does not show (BKNG was
      PCLN until 2018, AABA was YHOO until 2017).
- [ ] → Phase 3 (decision 0017). Speed up the nightly download, 17 minutes for 767 codes: parallel
      requests or EODHD's bulk end-of-day endpoint.
- [ ] → Phase 3 (decision 0017). Add each day's 1-minute bars in the nightly job once a backtest runs in
      the cloud. Until then `qfin intraday` refreshes them locally in about 3
      minutes; on S3 they should be one file per day, because versioning would
      otherwise keep a copy of every stock's whole-year file each night.
- [x] Backtests read the stored Parquet file, never a fresh download: two
      yfinance downloads of the same history can differ in the fifth decimal
      (`qfin backtest`, step 10).
- [x] Event loop: the same `Strategy` class runs on history and, in Phase 3, live.
- [x] Selling a stock that leaves the trading universe at the new year: its
      January minutes are downloaded too, 6–10 stocks a year (step 7c).
- [x] Stock-days without minutes. Step 7f filled EODHD's holes from Alpaca's
      SIP history (#23); neither provider has VIAC's minutes after 16
      February 2022, when it became PARA, nor DWDP's after 31 May 2019, when
      it became DD. The backtest trades a stock only on its own bars (decision
      0014), and the report counts the stock-days the plan held a stock
      without minutes: 72 of 54,912 over 2016–2026 (decision 0015).
- [x] A held stock whose bars stop: renamed (DWDP → DD in 2019, VIAC → PARA
      in 2022) or bought for cash (TWTR, 54.20 USD on 27 October 2022). On
      the first session without its minutes, a Delisting pays it out at its
      last price (decisions 0013 and 0015); over 2016–2026, 2 held stocks were.
- [x] Daily plan from the CVXPY optimiser with Ledoit-Wolf covariance, holding
      as many stocks as the capital can hold.
- [x] The band: trade a stock only when its gap is larger than its own
      volatility allows (decision 0006, step 7b), and then only as far as the
      band's edge (decision 0007, step 7d).
- [ ] → Set aside with the monthly ranking (decision 0018). Fewer swaps at small capital: at 30,000 USD the plan holds its top 10,
      and stocks entering and leaving it, 42 times in 2025, cost 16 of the 19
      bps a year whatever the band (decision 0006). A buffer (keep a held
      stock while it ranks within the top 12) halved the trades over
      2017–2026 without raising the Sharpe ratio (decision 0007); measure it
      again in the step 10 backtest.
- [x] Timing without ML: equal-spaced child orders, three from 10:30 to
      15:30; a day's trades wait until they are worth 20 USD together
      (decision 0013, step 8).
- [ ] → Set aside with the monthly ranking (decision 0018). Confirm decision 0013's schedule in the step 10 backtest, net of
      costs, with walk-forward tests, on the backtest of step 10. Its measurements: the number of
      orders hardly matters, the half spread at 09:35 is twice that of
      10:30, and at 500 USD days of at least 20 USD cut Alpaca's fees from
      0.80% to 0.29% a year. Guard's limits stay hand-set safety limits,
      not tuned for profit.
- [x] Cost model: the broker's commission and fees, plus spread and slippage;
      Alpaca's fees since step 7e (decision 0012). On 2025's real minutes a
      marketable ~2,000 USD order costs about 1.3 bps against the decision
      price; IBKR would have added 1.9 bps of commission.
- [x] Guard rules applied in the backtest too, `max_gross_exposure` included
      when each order is sent (decision 0014, step 9). Buys count at their
      limits and an open sale frees no cash, so the account never borrows;
      without Guard it closed a day of 2025 with −1.15 USD of cash at 30,000
      USD.
- [ ] → Set aside with the monthly ranking (decision 0018). The simulated broker fills a fractional buy under 1 USD, which Alpaca
      refuses. Only a buy Guard cuts can be that small: 4 in 2025, at 30,000
      and 5,000 USD (decision 0014).
- [x] Report: return, Sharpe, maximum drawdown, turnover, cost share, against
      buy-and-hold (SPY) and equal-weight baselines, and the days: the share
      of winning days, the worst day. Capital levels: 500, 5,000 and 30,000
      USD (`qfin backtest`, decision 0015).
- [ ] → Set aside with the monthly ranking (decision 0018). Report variants: volatility targeting and leverage, net of borrowing
      costs (decision 0009).
- [x] One broken bar stopped the nightly ingest. On 13 October 2026 EODHD's
      bar of LUMN for the 12th opened at 5.25, above its high of 5.05, and
      validation failed. Such a bar's high and low are now widened to its open
      and close, with a warning (decision 0016).

**Gate M1:** one command produces the same report from the same inputs every
time; results after costs compared with the baselines. Both hold with
`qfin backtest` (decision 0015). **Passed on 13 October 2026**; the items
still open above moved on (decisions 0017 and 0018).

### Phase 1b: Intraday momentum on the Nasdaq-100, now Phase 2

Its first step is done: QQQ's 1-minute bars from Alpaca's SIP history are
in the store, checked against EODHD's (`qfin etf-minutes QQQ`, #22). Its
other steps are now Phase 2's and Phase 3's (decision 0018).

### Phase 2: The intraday AI (13 October 2026 – 31 January 2027)

QQQ's decisions within the day, by the noise-area rules of decision 0011,
each one logged with its reason and shown day by day. Machine learning runs
beside the rules in shadow and trades only after beating them forward
(decision 0018; the research is in
[docs/research](research/intraday-machine-learning.md)). Slower during
January exams.

| Phase 2 step | Core logic by | State |
| --- | --- | --- |
| 1. Research: what ML can do within the day, and the day book | Claude | done, #32 |
| 2. The QQQ strategy as its own `Strategy` in our engine | Efe's rules; Claude's skeleton | done, #33 |
| 3. The decision log, and the day book reading it | Claude | done, #34 |
| 4. Guard's limits for an intraday strategy | Efe: the rules, and the limits in `guard_qqq.yaml` | done |
| 5. The shadow record for ML challengers | Claude; Efe's models | research and platform done |
| 6. The news reader: pre-registered tests N1 to N6 | Efe's model; Claude's data and harness | N1–N4 failed; N5's record from 23 October 2026; N6 pre-registered, in development |

2. [x] **The QQQ strategy in our engine** (`momentum.py`, #33): the noise
   band, VWAP, decisions at 10:00 and every half hour to 15:30, a size of
   min(2, 2% / 14-day volatility), flat a minute before the close. Efe
   wrote the four rules; Claude the skeleton, the spec and the tests.
   - Longs may be fractional (a 500 USD account); shorts are whole shares,
     and a turn from long to short closes first, as Alpaca requires.
   - It reproduces `research/intraday_pilot/qqq_momentum.py`: the same 1,580
     trading days in 2016–2026, and at no cost 19.5% a year with a Sharpe
     ratio of 1.57 against 19.6% and 1.56 (`engine_check.py`).
   - At QQQ's measured half spread, 0.3 bps, and Alpaca's fees: 16.2% and
     1.33. The simulated broker's default half spread, 1 bp, is the
     stocks'; it needs one per instrument, a change to the broker (Efe's,
     step 6 of Phase 1) before Phase 3.
3. [x] **The decision log** (#34): a `DecisionNote` event for every
   decision, with its time, what the strategy saw (price, band, VWAP,
   shares, volatility, the account), the choice and its reason in words.
   - The engine writes notes into the backtest's log before the orders they
     explain; Guard never sees one, and a note dated before its data stops
     the run, as an order would.
   - The QQQ strategy notes every half hour, a kept position included, and
     the close at the day's end; `decision_log.py` stores the notes and
     fills as Parquet tables, the format the live engine is to write too.
   - The day book now runs the engine and reads that log. Over 2016–2026,
     32,189 of the research's 32,190 half-hourly decisions are the same;
     the other fell in the market-wide halt of 18 March 2020, when the
     engine decided on the first minute after trading resumed.
4. [x] **Guard's limits for an intraday strategy** (decision 0019):
   - **A position can always be closed.** An order that only reduces one
     faces only the price collar and the orders a minute. Under the old
     rules, with the numbers loosened, Guard dropped the strategy's closing
     orders: 412 nights held, and the account at −705 USD in January 2018.
   - An order through zero is dropped (close first), and shorts count as
     exposure, with the open orders that add to it.
   - **The QQQ account has its own file, `guard_qqq.yaml`:** shorts and
     2.1×, 70,000 USD an order for a 30,000 USD account, 12 orders a day,
     reversals allowed, and no daily loss limit, by Efe's choice (`false`).
     `guard.yaml` stays the nightly plan's.
   - Over 2016–2026 the new limits change none of the strategy's fills once
     the order cap follows the account's growth. A daily loss limit of 3% or
     more would never have acted.
   - The strategy sends an order only when something calls for it, not
     again on every bar after Guard drops one.
   - The nightly plan's sales now go out after its 2% loss limit: the same
     10.8% a year, and its worst day −6.5% instead of −7.7%.
5. [ ] **The shadow record for ML challengers:**
   - [x] **Research first: can anything beat the rule?** 97 sources and every idea our data
     could test, each confirmatory test written down before it ran
     (`research/step5/LEDGER.md`): 26 learned policies, dealer gamma from prices and from
     real options open interest, calendar and news effects, regimes, breadth across stocks
     and ETFs, the overnight return. **Nothing beat the rule out of sample.** Dealer gamma
     works in the predicted direction every year but is too weak to trade on; the overnight
     return adds market risk, not an edge. Research document, section 6.
   - [x] **The platform** (decision 0020): `challengers.py`, `evidence.py`,
     `backtest/shadow.py`, and the cards in `challengers/`.
     - **A card, committed before the record starts:** the commit, the training
       dates and the hash of the weights.
     - **The record:** the challenger and the rule each run in their own account
       on the same minutes, with the same costs and `guard_qqq.yaml`.
     - **The evidence:** a daily bet on the difference at equal risk (testing by
       betting, e-values).
       - Its chance of a false promotion is at most the card's share of 2.5%,
         however often it is read. A t-test read every evening would promote
         26% of challengers with no edge.
       - Each card states its share in advance, and the shares of all cards
         add to at most 2.5%.
       - The scale and the clip come from the training days. A narrow fixed
         clip would promote an insurance seller with no edge in 56% of
         records.
     - **What it can prove:** an edge whose difference has a Sharpe ratio of
       2 is found in about two years; one of 1 takes eight or more.
     - **Equal risk decides, and the raw results are shown beside it** (Efe's
       choice).
     - **On real minutes,** replayed as if frozen at the end of 2022:
       - a variant that decides every 15 minutes lost 1.87 bps a day to the
         rule in 2023–2026 and was not promoted;
       - the rule at double size earned 37.3% a year against 18.7%. Compared
         raw, it would have been promoted on 9 April 2025; at equal risk it
         was level, as it should be.
   - [ ] **The first challengers:** Efe's own model, trained by him; then any idea that
     earns a place in the ledger.
6. [ ] **The news reader** (`research/news_reader`): does a language model reading the
   news help? Pre-registered before any result: N1, the morning's headlines size the QQQ
   rule's day (×1.5 / ×1 / ×0.5); N2, a member's headlines rank its next day. ChronoBERT
   of the year before each test year reads them; Efe trains the model on 2018-2021 (at
   most 10 variants each) and runs 2022 – October 2026 once (t ≥ 2.24). A pass goes to
   the shadow record. N2 turns over daily, so it must clear 20 bps a day of costs.
   - **N1 failed** (17 October 2026). Efe tried 1, 2, 4, 8, 16 and 64 components; none
     beat the count of headlines alone on 2018-2021, and the ridge penalty barely
     changes which days are sized (the components are independent and scaled alike).
     The variant with the best development mean (2 components, +0.98 bps a day, all of
     it 2018) lost 1.52 bps a day to the rule on the holdout (t −1.75); sizing by the
     count alone lost 3.35 (t −3.29).
   - **N2, N3 and N4 failed** (21 October 2026): a member's next day, read by ChronoBERT
     (−2.22 bps a day after costs), by PIT-4B (+4.24, t +1.18), and by PIT-4B with less
     noise (+6.53, t +1.86; +0.92 without 2026). The bar was t ≥ 2.50 after 1 bp a round
     trip each side (amendments 2 and 3).
   - **N5** (from 23 October 2026): N4's variant 2 frozen and scored forward each session,
     from the headlines as they stood at 15:31, in the shadow record.
   - **N6** (pre-registered 22 October 2026): Efe's own network on PIT-4B's frozen eyes,
     the checkpoints brought to one scale first (`eyes_check.py`, `align_check.py`). At most
     ten variants on 2018-2021, each beating two placebos; a second look at 2022-2026;
     then a forward record, alpha 0.625%.

**Gate M2:**
- the engine's backtest reproduces the research result for every day;
- the decision log and the day book work on backtests;
- every challenger is frozen, with its test written down, before its record
  starts.

### Set aside: the monthly ranking (decision 0017)

Decision 0017 planned Phase 2 as an ML that ranks every S&P 500 member by
its coming month's return for the nightly plan
([research](research/machine-learning-for-the-plan.md)). Decision 0018 sets
it aside; a later decision can bring it back. Its steps, kept here:

- data, point in time: renamed tickers, SEC EDGAR fundamentals from their
  `filed` dates (the contact e-mail is in `.env`), industries and earnings
  dates;
- a feature store with a test that no feature looks ahead;
- a test harness: purged walk-forward with an embargo, a registry of every
  variant, the deflated Sharpe ratio and the probability of backtest
  overfitting;
- ridge and LightGBM (needs `libgomp1`) averaged by rank, a small neural
  network ensemble as challenger, monthly retraining;
- the portfolio from the forecasts at 500, 5,000 and 30,000 USD, with the
  buffer (decision 0007), decision 0013's schedule and Alpaca's 1 USD
  minimum in the simulated broker;
- HAR risk forecasts, and volatility targeting and leverage as variants
  (decision 0009);
- a forward record of each night's predictions, committed before the open;
- and its gate: an information ratio over equal weight with a deflated
  Sharpe ratio of at least 0.95, positive after 10 bps in most years, and
  the plan beating SPY at similar risk.

### Phase 3: Paper trading (from 17 October 2026, decision 0021)

Prove the live system behaves like the backtest. Eight weeks cannot prove
profit; this phase asks whether the system works correctly.

- [ ] The QQQ strategy on Alpaca's paper account for two to three months,
      with the ML challengers in shadow, the day book every evening, and a
      replay of each day from the stored minutes.
- [ ] Always-on server for the engine, alerts, and the `live_trading` lock.
      A Fargate task each weekday at 09:15 New York (`infra/aws/LIVE.md`): the
      day's folder kept in S3, alerts e-mailed by SNS, `qfin live --check`.
- [x] Alpaca paper account and its API: orders by REST, fills by WebSocket
      (`live/alpaca_broker.py` #45, `live/streams.py`). A send or a cancel
      whose answer is lost is never repeated, only asked about. The paper
      account holds 30,000 USD since 17 October 2026.
- [ ] Live data: Alpaca's free IEX feed, its 1-minute bars by WebSocket, and
      compared with the consolidated tape every day (decision 0008). The rule
      decides as well on IEX's minutes (decision 0021, `research/phase3`).
      The stream is done (`live/streams.py`); the daily comparison is not.
- [x] Order state machine: new → submitted → accepted → partly filled →
      filled / cancelled / rejected / expired; a unique client order id per
      order. Efe wrote the transitions (decision 0021, #44).
- [x] Journal: every bar, order and order event on disk before the engine
      acts on it; a restart replays it through the same rules. One engine at
      a time holds a day's journal (`live/journal.py`).
- [ ] Guard live: every rule, halt and kill switch. The View's price times
      come from the feed and its last close value from the broker's equity;
      Efe decides whether the daily loss limit halts the engine until he
      restarts it (decision 0014).
- [ ] Reconciliation at open and close: broker positions equal engine positions.
      The check is done (`live/reconcile.py`): open orders both ways and
      positions, asked again for Alpaca's lag; the live loop will call it.
- [x] The live engine's core (`live/engine.py`): the backtest's loop for a
      broker that answers late. A replacement waits for its cancel (Efe's
      choice). On 2021 – October 2026 it makes the backtest's every decision,
      order and Guard event, and each day replays from its journal
      (`research/phase3/results/02_live_core_check.txt`).
- [x] The morning's warm-up (`live/warmup.py`): the strategy relearns the
      20 sessions before today from IEX's history; warmed afresh each
      morning of 2021 – October 2026 it decides exactly as the backtest's.
- [x] The runner (`live/runner.py`, `qfin live`): the streams, Alpaca, the
      journal and reconciliation around the core, one input at a time; a
      restart replays the day; the stop closes by Alpaca's positions (Efe's
      choice). Started on the paper account on 18 October 2026.
- [ ] Chaos tests: lost connection, stale data, rejected orders; the system
      stops safely.
- [ ] Daily report: PnL, slippage, deviation from backtest, share of winning days.
      Each session's is done (`live/report.py`, `qfin live-report`, at 16:30 New
      York on AWS, e-mailed): the replay, backtests on IEX's history and on SIP
      against the 95% gate, slippage, the stream's bars against Alpaca's. The
      share of winning days waits for the sessions.
- [ ] At least 8 weeks of uninterrupted running (April–May).

**Gate M3:** replaying the same days reproduces at least 95% of paper
decisions; the paper results stay inside the backtest's range; measured
slippage stays inside the cost model; no manual fix needed for 8 weeks.

### Phase 3b: Small real money and scaling (June 2027 onwards)

- [ ] Account type at Alpaca: cash or margin; leverage only through the gate
      of decision 0009.
- [ ] Starting capital: about 500 USD, an amount Efe can afford to lose.
- [ ] A broker and instrument for QQQ from the UK: QQQ at Alpaca if its UK
      accounts allow it, otherwise a Nasdaq-100 CFD or spread bet with an API
      and small sizes (decision 0011). Its 2× cap needs a margin account,
      with at least 2,000 USD.
- [ ] `live_trading: true` only in this phase, set by hand.
- [ ] Monthly report: net return, difference from benchmarks, expected range,
      slippage, Guard events.
- [ ] Scaling and stop rules (above).

**Gate M3b (end of November 2027):** six months of live results inside the
expected range, no stop rule triggered; capital steps up one level.

### Phase 4: C++ engine (June – September 2027)

Move the live path to C++ and measure it. Moves to September–December if a
summer internship takes priority.

- [ ] C++20, CMake, GoogleTest; a C++ client for the broker's REST and WebSocket API.
- [ ] C++ copies of the features and Guard, reading the same `guard.yaml`.
- [ ] ML inference through ONNX Runtime.
- [ ] Golden test: a recorded trading day gives identical decisions in Python and C++.
- [ ] Benchmark bar-to-decision latency: median, p99, p99.9.

**Gate M4:** the C++ engine replaces the Python engine on the paper account,
with identical decisions and a measured latency table.

### Phase 5: FPGA (foundations November 2026 – March 2027; main work October 2027 – March 2028)

- [ ] 5a Foundations, 1–2 hours a week: counter, FSM, UART, PC ↔ FPGA data.
- [ ] 5b Risk gate: order size and position checks, approve or reject over UART.
- [ ] 5c Streaming features: returns, EMA, variance; fixed-point error analysis.
- [ ] 5d Ethernet/UDP receive, ITCH parser, top of book.
- [ ] 5e Benchmark: the same ITCH file through C++ and the FPGA; latency,
      throughput, jitter, resource use.
- [ ] A cocotb testbench for every module, bit-exact against the C++ model.

**Gate M5:** measurement table, resource report, README with the design and results.

### Phase 6: Optional (April – June 2028)

- [ ] `research/quantum`: classical solver against QAOA on the same problem and time budget.
- [ ] Intraday tilt experiment, with separate, small capital.
- [ ] Custom PCB.

## Tests that prove the system works

| Test | Proves | Phase |
| --- | --- | --- |
| Point-in-time | no feature sees the future | 1 |
| Determinism | same data and settings give the same backtest output (hash) | 1 |
| Rule violation | every Guard rule fires on a case that breaks it | 1 |
| Feature parity | batch and incremental calculations agree | 2 |
| Walk-forward | ML is measured only on unseen data | 2 |
| Chaos | lost connection, stale data, rejects and partial fills stop the system safely | 3 |
| Cost calibration | backtest slippage matches what paper trading measures | 3 |
| Replay | a recorded live day gives the same decisions again | 3 |
| Golden model (C++) | the C++ engine decides like the Python engine | 4 |
| Golden model (FPGA) | FPGA output matches C++ bit for bit | 5 |

**Benchmark rules.** Same input file and order; no timing on the warm-up run;
at least 10⁶ messages; report median, p99, p99.9 and a histogram. On the CPU,
pin the process to one core, use a monotonic clock, and record compiler
settings and hardware. On the FPGA, count cycles on the board and report the
PC ↔ board transfer time separately.

## Risks

| Risk | Sign | Mitigation |
| --- | --- | --- |
| Scope creep | new layers before a phase ends | no phase starts before its gate; see Out of scope |
| No edge | after costs, results do not beat the benchmarks | no real money; stop rules |
| Overfitting | great backtest, poor paper results | purged walk-forward, simple models, no-ML baseline |
| Underestimated costs | gross profit, net loss | cost model from Phase 1; fills measured in paper trading; monthly fees counted against small capital |
| Account and regulatory rules | intraday and settlement limits | US stocks; no same-day reversals; check Alpaca's rules before Phase 3b |
| Broker API limits | rate limits; fractional orders are day orders | everything on Alpaca's paper account first |
| Data quality | missing bars, split errors | validation layer, stale-data rule |
| Optimistic paper fills | good on paper, worse live | conservative cost model; re-measure slippage in the first live month |
| Broker connection | API or feed outages | halt on stale data, reconciliation at open and close |
| University workload | pauses in January and May–June | passive work then: monitoring, reading, FPGA basics |
| FPGA learning curve | weeks stuck in simulation | small modules, testbench first, start 5a early |

## Out of scope

- High-frequency trading, co-location and direct market access.
- Leverage, short selling and options.
- Same-day opposite-direction trades (intraday tilt); possible as a Phase 6 experiment.
- An LLM layer.
- Quantum optimisation in the live path; only offline research.
- A custom PCB before Phase 6.
