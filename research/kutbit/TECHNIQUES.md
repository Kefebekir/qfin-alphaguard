# The tree's learning techniques

This file lists which learning techniques the KUTBIT tree uses, which come next and which are
not used yet, with the reason for each.

It gathers the two surveys of 1 December 2026:
- the techniques for each level of the tree, from papers on returns and time series;
- 49 techniques from machine learning at large, each read from its paper's abstract.

Nothing is dropped. A technique moves from one group to another only with its reason written
here. At the end of each step, this list says what comes next.

## What the papers teach first

- **A shallow network beats a deep one on noisy returns.** Gu, Kelly and Xiu's best network has
  three hidden layers (RFS 2020; NBER w25398). Their regularisers are an l1 penalty, Adam,
  early stopping, batch normalisation and an ensemble of random seeds.
- **A plain linear model is a strong rival.** DLinear beat the Transformers of long-range
  forecasting on all nine data sets (Zeng et al., AAAI 2023; arXiv:2205.13504). Hence the ridge
  as each specialist's ruler.
- **"Bigger is better" is disputed.** Kelly, Malamud and Zhou find returns better forecast as
  models grow (JF 2024; NBER w30217). Nagel finds much of that is momentum timed by volatility
  (NBER w34104).
- **A forecast too small to find out of sample may still be there** (Chen, Kelly and Malamud
  2025; arXiv:2512.12735). The burden of proof stays with us.
- **Averaging wins almost everywhere.** A network learns the pattern before the noise.
- **Plain, well-tuned training is hard to beat.** See DomainBed (arXiv:2007.01434) and Xin et
  al. 2022 (arXiv:2209.11379).

## The rules every technique follows

- **The quarter chooses.** The learning years' last quarter, 2017Q4, makes every choice. 2018
  only judges, and each look at it is kept.
- **An upper level learns on fresh days.** It learns from forecasts of days that the level
  below never learned.
- **Each level beats a simple rival of its own:**
  - the specialists, their ridge;
  - the commanders, the band's equal-weight mean;
  - the top KUTBIT, doing nothing.
- **Calibrate before deciding.** The initiative and the top KUTBIT work with chances.
- **Count the trials.** The best of many trials is lucky. Each result is judged by how many
  trials it took, with the deflated Sharpe ratio and the probability of backtest overfitting
  (Bailey et al., SSRN 2326253).

## Done

| Technique | Level | What it did | Source |
|---|---|---|---|
| Early stopping on the check quarter | specialists | The tree's epochs are chosen on 2017Q4 (#139). One was kept. The return then beat its ridge at 246 horizons instead of 93. | Gu, Kelly, Xiu 2020 |
| Temperature scaling, toward the learning rows' rate of up | calibration | #141. On the third screen the direction's Brier score was no longer worse than the rate of up's in any band (t +2.6 to −1.8, against −4.2 to −2.8 before), and its chances' largest gap from what came fell to 0.013-0.043. | Guo et al., ICML 2017 (arXiv:1706.04599) |
| An average of the weights (EMA), and patience | specialists | #142. The quarter chose the average, and the patience stopped learning after three epochs, so the smoke put a screen of one tree at 20 minutes, not 36. On 2018 the first seed's averaged weights forecast the return less well at 16-60 minutes than its weights as they stood (a correlation of about 0.015 against 0.018). | Morales-Brotons et al. 2024 (arXiv:2411.18704); Izmailov et al., UAI 2018 (arXiv:1803.05407) |
| A seed ensemble of five | specialists | #143. Against its first member alone, the ensemble raised the direction's correlation (t 2.0 to 7.4 at 1-120 minutes), the risk specialists and QQQ's direction. At 31 minutes and beyond it lowered the return's (t −2.0 to −2.1); `members.py` takes it apart to see why. A screen takes 71 minutes. | Lakshminarayanan et al., NeurIPS 2017 (arXiv:1612.01474); Gu, Kelly, Xiu 2020 |
| Each member of the ensemble judged alone on 2018 (`members.py`, a diagnostic, nothing learned) | specialists | #144. The first seed was the best of the five in the return's correlation in every band, and the ensemble beat the members' mean in every band. So the first seed was lucky, and the ensemble is the fairer picture. | Lakshminarayanan et al. 2017 |

## The direction study (2-26 December 2026)

The direction specialist is right 51.6% of the time in its surest fifth on 2018. Paying a round
trip needs 57-64% at 30-120 minutes. Efe asked to mend it with learning alone, no new input.
Four causes were found: a label that is mostly coin flips, a loss blind to money, an eye shaped by
easier tasks, and one head with one view.

| Step | What | Why | Source |
|---|---|---|---|
| 1, done | Rise and fall specialists, a moderator and a judge (Efe's design): the tree in #145, its screen in #146 | Rise: the move pays its round trip upward; fall: downward; flat: neither. The coin flips leave the labels. The moderator sets, at each row and horizon, how much the two hear each other (a cross-stitch). The judge reads both and the round trip and gives the chances of up, flat and down. The old direction specialist stays as their ruler. The screen judges the judge's lean, P(up) − P(down), as a return forecast against the old direction's 2·P(up) − 1, rise − fall and the ridge's return. The fourth screen (3 December): the judge's lean was behind the old direction at 28 horizons and ahead at none, rise − fall was behind it at 218, and nothing paid its own cost; learning them raised the return's correlation in every band. | FI-2010 (Ntakaris et al. 2018), DeepLOB (Zhang et al. 2019), LOBCAST (Prata et al. 2024); Rifkin and Klautau 2004; cross-stitch (Misra et al. 2016), sluice (Ruder et al. 2019); CORAL (Cao et al. 2020) |
| 1b, done | The old up label taught by the move's size, in two new heads beside the old direction: `sized`, its cross-entropy weighted by \|z\|; `soft`, a soft label Φ(z) | Step 1's labels threw away the sign of every move smaller than the cost, and counted every move beyond it alike; the old label counts a move of 0.1 like one of 5. Weighted by \|z\|, a pair counts as much as its move, and the lean tends to E[z]/E\|z\|. Φ(z) is the chance that the drift was up given the move, under a flat prior: 54% after a move of 0.1, 84% after 1.0; a move of 2 or more pulls nearly as a sure label does and none harder, where `sized` lets a move of 5 pull fifty times as hard as one of 0.1. Per pair, against the return itself, the hard label keeps 0.80 of a small drift's signal to noise and the soft label 0.98. The screen judges both leans, 2·P − 1, against the old direction, as return forecasts. The fifth screen (25 December): both were ahead of the old direction, `sized` at 26 horizons (t 2.7 at 1-5 minutes) and `soft` at 16, and behind it at none. The evidence is weak, since `sized` led on the random walks too, and nothing paid its own cost. `sized` is the tree's direction since; the old one stays as its ruler. | Elkan 2001 (cost-sensitive learning); Guo and Qiu 2025; soft targets (Hinton et al. 2015), label smoothing (Müller et al. 2019) |
| 2, done | Small view experts with a router, beside the tree and straight to the direction: `experts.py`, its screen `experts_screen.py` | Each sees a different part of the same inputs with an eye of its own: the last 5 minutes, the last 30, the 120-minute shape, against QQQ, linear. On the fifth screen's trees only about 3% of the steady pull on the shared eye came from the direction, so it reads an eye made for others. Moved here from "not now" with this reason: Efe asked for small experts with different analyses, and the evidence for routed experts on stocks is now in hand. They were planned inside rise and fall; both screens that judged rise − fall put it behind the old direction, so they go to the direction itself. The router sees the situation, never which way prices went; every expert keeps at least 10% (load balancing by a floor in place of a loss), and the router learns with the experts held still, so that it can be dropped without touching them. Set before the run: at 16-60 minutes, as one number, half `sized` and half the experts' must be ahead of `sized` with a t of 2, or `sized` stays, the direction is polished no further, and step 4 is next; and the router must beat the experts' plain mean on 2017's last quarter, or the mean stands for them. The screen (26 December): no. The new direction's correlation was +0.0118 against `sized`'s +0.0134 (margin t −1.5), each expert alone was below `sized` in every band, and the router lost to the plain mean on the quarter. | TRA (Lin et al. 2021: IC 0.053 to 0.059), AlphaMix 2022, MIGA 2024, Pathformer 2024, PLE (Tang et al. 2020); Shazeer et al. 2017 (load balancing); Ho 1998 (random subspaces) |
| Beside 2, done | A filter before the direction's eye that learns which inputs to let in (Efe's idea, 26 December), asked of the ridge first: `filter_study.py` | Each taken alone, 118 of the 971 inputs go with the direction beyond a \|t\| of 2, 82 of them in the last 30 minutes (`input_count.py`), so what a model learns from the others may be mostly noise. 107 knobs, one for each channel in each ten minutes and one for each scalar, multiply the inputs; the price on a knob and on the weights behind it is the group lasso, which closes a knob at exactly zero, and weight decay gives a network the same. Set before the run: on 2017, at 16-60 minutes, as one number, the knobs must be ahead of the ridge on every input with a t of 2, and ahead of the last 30 minutes cut by hand, or the simpler one is taken. The run (26 December): no. The knobs' correlation on 2017 was +0.0118 against +0.0123 on every input (margin t −0.4), and the tighter the filter, the weaker the forecast. Three others were to wait until a filter had earned its place, and none has. Gates that choose anew at each row (variable selection networks): the router already chooses by the situation. Gates learned open or shut (stochastic gates): for a network, where the group lasso has no exact answer. Stability selection, which keeps what is chosen again and again on halves of the rows: if the knobs of 2016 and of 2017 disagree. | Group lasso (Yuan and Lin 2006; Yang and Zou 2015), its product form (Hoff 2017, arXiv:1611.00040); variable selection networks (Lim et al. 2021, arXiv:1912.09363); stochastic gates (Yamada et al., ICML 2020, arXiv:1810.04247); stability selection (Meinshausen and Bühlmann 2010, arXiv:0809.2932) |
| 3, put off | Losses robust to noisy labels | Put off on 26 December by the rule set before step 2's screen: the direction is polished no further. They were to come on top of step 1 if it helped. Not in step 1b: GCE's gradient is cross-entropy's times p^q, and with the chances between 0.45 and 0.55 and q = 0.7 that factor stays between 0.57 and 0.66, so here GCE is a scaled cross-entropy; the symmetric and normalized losses alike. They wait for a label whose chances leave the coin flip. | GCE (Zhang and Sabuncu 2018), symmetric cross-entropy (Wang et al. 2019), normalized losses (Ma et al. 2020) |
| 4, written | The judge out of sample: the initiative, `initiative.py`, its screen `initiative_screen.py` | It learns how far to trust the tree on days the trees never learned, takes off the cost of that day, and trades or waits. The simple rule believes one share of the promise in each band; the judge (`arbiter`) moves that share by the situation and never sees which way prices went, so it cannot forecast on its own account. Changed from the plan: the judge was to learn on 2017 alone, but no day of 2017 came after a VIX of 20 or more and 58 days of 2018 did, so 2016 and 2017 are cut into four half-years, each forecast by trees learned on the other three. The cost follows the VIX, since a stock's spread is a quarter wider after a VIX of 20 or more. The simple rule learns its one number too: against the tree at its word, a judge that had learned only that the tree promises too much would have won. Set before the run: ahead of the simple rule on the half-years or it never sees 2018; there, at 16-60 minutes, the 1% it values most must bring more after cost than the simple rule's with a t of 2, or the simple rule is the initiative; earning money is a claim of its own, above zero with a t of 2. | MoE credit (Jacobs et al. 1991), Dempster-Shafer views (Han et al. 2021), evidential learning (Sensoy et al. 2018), learning to defer (Mozannar and Sontag 2020), extremizing (Baron et al. 2014), weather BMA (Raftery et al. 2005), competing accumulators (Usher and McClelland 2001), cue integration (Ernst and Banks 2002); stacking (Wolpert 1992); shrinkage by a normal prior, with the days' own spread as the evidence (the sandwich covariance: Müller 2013); Student's t under symmetry alone (Efron 1969) |
| In reserve | Learning to rank; a Sharpe loss | Ranking needs batches grouped by minute; the Sharpe loss belongs to the initiative. The loss weighted by the move's size, here before, is step 1b. | Poh et al. 2020; Lim, Zohren and Roberts 2019 |

The study closed on 26 December. The direction taught by the move's size, `sized`, is the best
found. Eyes of its own and a filter before the eye added nothing to it, so by the rule set before
step 2's screen it is polished no further. Step 4, the initiative, is written and waits for its
runs.

## The broad sweep (2 December 2026): for the commanders and beyond

Techniques from any field, not in the surveys before, each placed where it could live.

| Technique | Where | What it would do | Source |
|---|---|---|---|
| Shrinking learned weights toward equal | commanders | The forecast combination puzzle: estimated weights often lose to the plain average, from estimation error. | Smith and Wallis 2009; Claeskens et al. 2016 |
| Perceiver latents | commanders | Six commanders as six learned vectors: each listens to its band by cross-attention, then all see each other by self-attention. | Jaegle et al. 2021 |
| Routing by agreement | commanders | KUTBITs vote; the commander listens more to the votes that agree with the forming consensus, with nothing learned. | Sabour, Frosst and Hinton 2017 |
| Slot attention | commanders | Commanders compete for horizons instead of fixed bands. | Locatello et al. 2020 |
| Pooling by attention | commanders | A commander's one offer pooled from its band by attention. | Lee et al. 2019 (Set Transformer) |
| Targeted multi-agent communication | commanders, version B | Messages carry whom they are for; several rounds before acting; who said what to whom can be read. | Das et al. 2019 (TarMAC) |
| A learned Kalman gain | commanders | Keeps a commander's offer steady from minute to minute. | Revach et al. 2022 (KalmanNet) |
| Analog memory | commanders | Looks up the past moments most like now and what followed. | Delle Monache et al. 2013; Ramsauer et al. 2020 (modern Hopfield) |
| Online changepoints | commanders | Notices that the regime changed, to reset trust; with fixed share. | Adams and MacKay 2007 |
| An information bottleneck | specialists to commanders | Keeps each KUTBIT's idea vector narrow, so noise is not passed up. | Alemi et al. 2017 |
| Adaptive computation | specialists | Thinks longer on hard rows; how long is itself a confidence. | Graves 2016; Banino et al. 2021 |
| Monotonic value mixing | top KUTBIT | The top's choice never runs against the commanders' best offers. | Rashid et al. 2018 (QMIX) |
| Deep optimal stopping | top KUTBIT | When to leave an open trade. | Becker, Cheridito and Jentzen 2019 |
| Competing-risk survival | top KUTBIT | Which barrier comes first, target or stop, and when. | Lee et al. 2018 (DeepHit) |
| A threshold with a risk guarantee | top KUTBIT | The trade threshold chosen so the losing-trade rate stays under a bound. | Angelopoulos et al. 2021 (Learn then Test) |
| Gumbel-softmax; differentiable sorting | top KUTBIT | Trade-or-wait and the choice of the strongest signals learned end to end. | Jang et al. 2017; Blondel et al. 2020 |
| The model confidence set | process | The 2019 choice among variants without mistaking the lucky one for the best. | Hansen, Lunde and Nason 2011 |
| Concept bottlenecks; neural additive models; symbolic distillation | process | Ideas as named concepts, each input's part readable, a commander turned into a formula: explainable in an interview. | Koh et al. 2020; Agarwal et al. 2021; Cranmer 2023 (PySR) |
| Quality-diversity | process | A map of different good KUTBITs instead of one best; every trial counted. | Mouret and Clune 2015 (MAP-Elites) |
| Path signatures; topological data analysis; reservoir computing | views | Other analyses of the same window: lead and lag with QQQ, the shape of the return cloud, a cheap random recurrent expert. | Kidger et al. 2019; Gidea and Katz 2018; Pathak et al. 2018 |
| Quantization-aware training | FPGA | The trees trained at low precision for the FPGA, with nanosecond inference (hls4ml). | Nature Machine Intelligence 2021 (arXiv:2006.10159) |

All of this was read from the papers' abstracts. Each technique's full text is read before it is
tried, and each try is counted.

## Step 3: as each level is built

| Technique | Level | What it would do | Source |
|---|---|---|---|
| Meta-labeling | initiative | A second, small model learns whether a specialist's signal pays after its own cost. It adds no information; it filters. | López de Prado, *Advances in Financial Machine Learning* (2018), ch. 3 and 10 |
| Selective classification, SelectiveNet | initiative | It says "wait" where it is unsure. This sets, on purpose, how often to trade against how much risk to take. | Chalkidis, Savani, ICAIF 2021 (arXiv:2110.14914); Geifman, El-Yaniv, ICML 2019 (arXiv:1901.09192) |
| Online aggregation: exponential weights, BOA | commanders | It weighs each KUTBIT by its recent success and forgets old success slowly. Its regret has a bound. | Miao, Polak 2023 (arXiv:2304.09947); arXiv:2111.15365 |
| Forecast reconciliation, temporal hierarchies | commanders | It makes KUTBIT-10's forecast agree with KUTBIT-5's plus the move from minute 5 to minute 10. | Athanasopoulos et al., EJOR 2017 |
| Super learner (stacking) | commanders | It learns how to weigh the band's KUTBITs from forecasts of days they never learned. | van der Laan, Polley, Hubbard 2007 (SAGMB 6(1)) |
| Fractional Kelly under forecast uncertainty | top KUTBIT | It sizes by the expected gain, shrunk by the forecast's own doubt: the seeds' spread, a conformal range. | the half-Kelly study, gamma 2 |
| Adaptive conformal inference (ACI) | range, live | It sets the range's ends from recent misses, so the range keeps covering 80% as the market shifts. | Gibbs, Candès, NeurIPS 2021 (arXiv:2106.00170) |
| Conformalized quantile regression (CQR) | range | It widens or narrows the range by the misses on held-out days. | Romano, Patterson, Candès, NeurIPS 2019 (arXiv:1905.03222) |
| Adaptive input normalisation (DAIN) | inputs | A learned layer scales each row by its own recent past, to cope with a change of regime. | Passalis et al. 2019 (arXiv:1902.07892) |

## Second line, for the specialists

These are tried only if, after this series, the tree still learns its rows by heart or a gap
remains.

| Technique | What it would do | Source |
|---|---|---|
| TabM (BatchEnsemble) | The seed ensemble inside one network: shared weights, and each member's own small scaling. If the seeds help, TabM is the cheaper and often stronger form. | Gorishniy et al., ICLR 2025 (arXiv:2410.24210) |
| Stochastic weight averaging (SWA) | An even average of the weights along a steady rate; the EMA's cousin. | Izmailov et al., UAI 2018 (arXiv:1803.05407) |
| Label smoothing | It softens the chance's target, against overconfidence. | Müller, Kornblith, Hinton, NeurIPS 2019 (arXiv:1906.02629) |
| Sharpness-aware minimisation (SAM) | It seeks weights whose loss stays low nearby, which tends to generalise. | Foret et al., ICLR 2021 (arXiv:2010.01412) |
| Mixup | It learns on blends of two rows and of their targets. | Zhang et al., ICLR 2018 (arXiv:1710.09412) |
| Early-learning regularisation (ELR) | It keeps what was learned early, before the noise. | Liu et al., NeurIPS 2020 (arXiv:2007.00151) |
| Co-teaching | Two networks teach each other with the rows each finds easy. | Han et al., NeurIPS 2018 (arXiv:1804.06872) |
| A residual on the ridge | The forecast is the ridge's plus the tree's correction, so the tree learns only what the ridge misses. | Gu, Kelly, Xiu 2020; variant 2's record (#130) |
| Self-distillation, born-again networks | A student learns from a teacher's soft forecasts, which smooths noisy targets. Too much of it forgets the signal. | Das, Sanghavi 2023 (arXiv:2301.13304); Furlanello et al., ICML 2018 (arXiv:1805.04770) |
| Task grouping (Standley; TAG) | It finds which specialists should share the eye. This follows from the finding that a specialist sees through the eye the others shape. | Standley et al., ICML 2020 (arXiv:1905.07553); Fifty et al., NeurIPS 2021 (arXiv:2109.04617) |
| Muon | Another optimiser: momentum made orthogonal. | Kimi Team 2025 (arXiv:2502.16982) |
| Schedule-Free AdamW | Another optimiser, with no learning-rate schedule to tune. | Defazio et al., NeurIPS 2024 (arXiv:2405.15682) |

## Separate variants, each with its own rules

| Technique | What it would test | Source |
|---|---|---|
| A neighbouring horizon's label | Whether KUTBIT-h learns better from the target of a horizon near h. | Song, Liu, Chen 2026 (arXiv:2602.03395) |
| Sparse signals across stocks (LASSO) | Whether the other stocks' last minutes forecast one stock's next minutes, for 1-5 minutes ahead. | Chinco, Clark-Joseph, Ye, JF 2019 (NBER w23933) |
| Decision-focused learning | Learning the forecast through the gain of the decision it leads to. | Mandi et al., JAIR 2024 (arXiv:2307.13565) |
| Offline reinforcement learning: CQL, IQL | Managing an open trade minute by minute, once the simulator exists. | Kumar et al. 2020 (arXiv:2006.04779); Kostrikov et al., ICLR 2022 (arXiv:2110.06169) |

## Not now, and why

| Technique | Why not now | Source |
|---|---|---|
| New architectures: Mamba, PatchTST, KAN, hypernetworks, ResNet and FT-Transformer for tables, TabPFN, TimesFM and Chronos (routed experts moved to the direction study, step 2) | On noisy returns a shallow network wins, and the ridge is hard to beat. | arXiv:2312.00752, 2211.14730, 2404.19756, 1701.06538, 1609.09106, 2106.11959, 2310.10688; TabPFN, Nature 637 (2025) |
| Loss weighting: GradNorm, PCGrad, uncertainty weighting | Equal weights, well tuned, are usually as good. | Xin et al. 2022 (arXiv:2209.11379); Kendall et al. 2018 (arXiv:1705.07115) |
| Gradient-boosted trees (LightGBM) | Dropped with the "everything from scratch" decision of 16 November. Our own boosting would be a variant of its own. | Grinsztajn et al., NeurIPS 2022 (arXiv:2207.08815) |
| Mixtures of experts gated by regime | The evidence in finance is thin. | Vallarino 2025 (arXiv:2508.02686) |
| MC dropout, SWAG, the Laplace approximation, evidential regression | The seeds' spread already gives the doubt. | arXiv:1506.02142, 1902.02476, 2106.14806, 1910.02600 |
| Focal loss | Temperature scaling comes first, and focal loss changes what is learned. | Mukhoti et al., NeurIPS 2020 (arXiv:2002.09437) |
| IRM, Group DRO, test-time adaptation (TENT), EWC | Under a shift, plain training is usually as good (DomainBed). | arXiv:1907.02893, 1911.08731, 2006.10726, 1612.00796; Gulrajani, Lopez-Paz, ICLR 2021 (arXiv:2007.01434) |
| I-JEPA, VICReg | Learning a representation without targets is a large job. | arXiv:2301.08243, 2105.04906 |
| Knowledge distillation | There is no other network to distil from; distilling the tree into itself is in the second line. | Hinton, Vinyals, Dean 2015 (arXiv:1503.02531) |
| Model soups | A soup averages the weights of networks with one start, and our seeds start apart. | Wortsman et al., ICML 2022 (arXiv:2203.05482) |
| Snapshot ensembles | The EMA and the seeds already cover what the snapshots would add. | Huang et al., ICLR 2017 (arXiv:1704.00109) |
| Non-crossing quantiles, CRPS | The tree's range is a centre and a half-width, so it cannot cross. | Cannon 2018; arXiv:2111.06581 |
| Conditional diffusion (CSDI, TimeGrad) | A generator of paths, for the bank of real paths if it is ever built. | Tashiro et al., NeurIPS 2021 (arXiv:2107.03502) |
| Thompson sampling, the Decision Transformer | Exploring with money comes later; offline reinforcement learning comes first, as a variant. | Russo et al. 2018 (arXiv:1707.02038); Chen et al., NeurIPS 2021 (arXiv:2106.01345) |
| Hyperband, BOHB | Many trials make a lucky best, so we keep the trials few and counted. | Li et al. 2018 (arXiv:1603.06560); Falkner et al., ICML 2018 |
| Augmenting time series | Made-up variations of prices can teach patterns that are not there. | Wen et al., IJCAI 2021 (arXiv:2002.12478) |
| Learning with noisy labels, the survey | A map of the field. ELR and co-teaching are taken from it into the second line. | Song et al., IEEE TNNLS 2022 (arXiv:2007.08199) |
| Deep double descent | A behaviour to know, not a technique: the test error can fall again as a model grows far past its data. | Nakkiran et al., ICLR 2020 (arXiv:1912.02292) |
