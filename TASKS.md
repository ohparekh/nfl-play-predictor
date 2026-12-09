# Work split: 4 independent parts

Every part already has a **working v0** in the repo, and `python -m src.run_all` produces real
results today. Your job is to make your part *good* and to write it up. Because each step
reads only the files the step before it writes, **nobody has to wait on anybody**. Work
against the current files on `main`, and pull whenever someone merges.

| Part | Owner | Files you own | Report sections | Video segment |
| --- | --- | --- | --- | --- |
| 1. Data & Features | Ohm Parekh | `src/data.py`, `src/features.py`, `notebooks/1_data_features.ipynb` | Data: sources/collection, curation (training side), feature availability | Data + features (~1 min) |
| 2. Test Set | Deep Patel | `src/parse_2026.py`, `data/test/*`, `notebooks/2_test_set.ipynb` | Data: test-set collection, labeling rules, label quality | Motivation + use case + test set (~1.5 min) |
| 3. Models | Aaryan Singh | `src/models.py`, `src/train.py`, `notebooks/3_models.ipynb` | ML Approach: baselines, proposed model, training + hyperparameters | Approach (~1.5 min) |
| 4. Evaluation & Demo | Shiv Bhavsar | `src/evaluate.py`, `notebooks/4_results_demo.ipynb`, `results/` | Experiments & Analysis; assembles the report | Results + demo (~1.5 min) |

**Shared:** problem description section (Part 2 drafts, everyone edits), group contributions,
acknowledgements, code link. **No AI for the slides or the video**, per the spec. Everyone
makes and records their own slides.

## Timeline

| Date | Milestone |
| --- | --- |
| Mon Nov 30 | Repo up, everyone runs `python -m src.run_all` successfully |
| **Sat Dec 5** | Part 1 features frozen · Part 2 manual review done · Parts 3/4 have a first version of their experiments |
| **Tue Dec 8** | Part 2 refreshes 2026 data (new weeks) and finalizes test set · Part 3 picks the final model **on val** |
| **Thu Dec 10** | Final full run on `main` · Part 4 locks tables and figures · report draft complete |
| Fri Dec 11–Sat 12 | Record video segments, stitch, edit report |
| **Sun Dec 13** | Submit on Gradescope (once per group; add all members; tag pages) |

---

## Part 1: Data & Features

**Goal:** the best pre-snap feature set that is actually available at test time, with no leakage.

Reads: nflverse raw data. Writes: `data/processed/*.parquet` (contract in README).

- [ ] Run `notebooks/1_data_features.ipynb`. Sanity-check feature distributions by season,
      missing rates, and train vs. test.
- [ ] **Feature-availability table** for the report (answers the TA): every feature and
      whether it exists for 2016–21, 2022–25, and 2026 at test time. NGS participation
      (formation/personnel) is *not* published for 2026 yet, so we use FTN charting instead.
      Re-check before Dec 8 in case participation data shows up.
- [ ] **Leakage audit:** prove the tendency and previous-play features only use earlier plays
      (e.g., recompute a few rows by hand). Never use post-snap FTN fields (`is_play_action`,
      `is_screen_pass`, `is_rpo`, `n_pass_rushers`, …). They describe the play itself.
- [ ] New features to try, each added to a feature set in `FEATURE_SETS`:
  - drive context: play number in drive, previous play's yards gained and success, plays since last pass
  - **defense tendencies**: rolling rates of each class *allowed* by `defteam`
  - situation-specific offense tendencies (red zone, 3rd and long) and tendency window size (`TENDENCY_WINDOW` = 100/300/1000)
  - environment from pbp: `roof`, `surface`, `wind`, `temp`
  - interactions linear models can't learn on their own: e.g., distance × down, score × time
- [ ] Tell Part 3 which feature sets to run (name them in `FEATURE_SETS`).
- [ ] Write: data sources, collection, curation, feature table, leakage prevention.

## Part 2: Test Set (our collected data)

**Goal:** a clean, documented, hand-verified 2026 test set. This is the part that satisfies
the "final evaluation must use data we collect" requirement and earns the Data "quality/effort" points.

Reads: 2026 play-by-play text. Writes: `data/test/test_2026.csv` (contract in README).

- [ ] Write down **labeling rules** (in the notebook and later the report): what counts as
      middle (only "up the middle"; guard runs → left/right, as in nflverse), scrambles and
      sacks excluded (no designed direction), throwaways, laterals, plays nullified by penalty.
- [ ] Fill in `manual_label` in `data/test/manual_review.csv` (all parser/nflverse
      disagreements + 300 random plays), then run `python -m src.parse_2026 finalize`.
      Report parser accuracy on the hand-checked rows.
- [ ] **Video spot-check (big win):** check ~50 plays against NFL highlights/game film and
      record whether the text direction matches what really happened. This measures label
      noise and directly answers the TA's video question.
- [ ] Improve the parser where the review finds errors. Include the parse-failure rate and
      examples in the report.
- [ ] On ~Dec 8: `python -m src.data --refresh && python -m src.parse_2026 parse` to pull new
      weeks, review the new disagreements, finalize. **Test set frozen after this.**
- [ ] Test-set stats for the report: plays per week, class distribution, strata sizes (3rd
      down, red zone, two-minute).
- [ ] Draft the problem description and use case (goal, user, why ML) from the proposal.

## Part 3: Models

**Goal:** a well-justified baseline vs. proposed comparison, tuned on val only.

Reads: `data/processed/*.parquet`. Writes: `results/predictions/*` (contract in README).

- [ ] Run `notebooks/3_models.ipynb`; get familiar with the starter results (val, 2025).
- [ ] Hyperparameter tuning **on val**: logistic regression `C`; GBM `learning_rate`,
      `max_leaf_nodes`, `max_iter`, `l2_regularization`. Record a table of every
      configuration tried (the report needs "training approach and hyperparameters").
- [ ] **Rare classes:** v0 almost never predicts `pass_middle` (recall ≈ 0). Try
      `class_weight="balanced"` / sample weights, and report the trade-off with top-1 accuracy.
- [ ] **Calibration:** log loss is a metric, so try temperature scaling fit on val.
- [ ] The key comparison from the proposal: two-stage vs. single 6-class GBM, on the same
      features and splits. Also with and without tendency and FTN features (ablation).
- [ ] Optional: a small MLP (`sklearn.neural_network.MLPClassifier`) or LightGBM as a third model.
- [ ] Add each final configuration to `EXPERIMENTS` in `train.py` with a clear name.
- [ ] Write: baseline and proposed designs and why, training procedure, hyperparameters.

## Part 4: Evaluation, Demo & Report assembly

**Goal:** convincing, statistically sound results and the "application" demo.

Reads: `results/predictions/*` only. Writes: `results/*.csv`, `results/figures/*`.

- [ ] Already in v0: top-1/top-2, log loss, run/pass accuracy, direction accuracy given play
      type, per-class precision/recall, strata table (overall **and** stratified, as the TA
      asked), game-level bootstrap 95% CIs, McNemar significance tests, confusion matrix.
- [ ] Make it report-ready: bar chart of top-1/top-2 with CIs for all models; strata chart;
      per-class chart; calibration (reliability) plot.
- [ ] **Learning curve:** val accuracy vs. number of training seasons (shows whether more data helps).
- [ ] **Feature importance:** permutation importance on val for the final model (coordinate with Part 3 to get the fitted model).
- [ ] Error analysis: which situations and teams are hardest? A few correct and incorrect example plays for the video.
- [ ] **Demo:** in `notebooks/4_results_demo.ipynb`, pick a real 2026 play, show the 6
      probabilities as a heat map over the field (left/middle/right × run/pass). This is the
      application shown in the video.
- [ ] Assemble the report in the course template; collect contributions; check the code
      link works for the graders (make repo public or add the TAs).
