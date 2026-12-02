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

## Now

| What | Why |
|---|---|
| Each member of the ensemble judged alone on 2018 (`members.py`, a diagnostic, nothing learned) | If the first seed is the best of the five at the long horizons, the ensemble is the fairer picture and step 3 comes next. If most members beat the ensemble there, the way of the weights is chosen per band on the quarter, by the return's correlation. |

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
| New architectures: Mamba, PatchTST, KAN, sparse mixtures of experts, hypernetworks, ResNet and FT-Transformer for tables, TabPFN, TimesFM and Chronos | On noisy returns a shallow network wins, and the ridge is hard to beat. | arXiv:2312.00752, 2211.14730, 2404.19756, 1701.06538, 1609.09106, 2106.11959, 2310.10688; TabPFN, Nature 637 (2025) |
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
