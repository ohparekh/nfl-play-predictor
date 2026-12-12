# Part 1: Data & Features

Report-ready text for the Data section: training-side curation and features. The 2026 test-set
labels are Part 2's and are documented in `notebooks/2_test_set.ipynb`. Reproduce every number here
with `python -m src.features` and `notebooks/1_data_features.ipynb`.

## Data sources

| Source | What we use | Seasons | Published |
|---|---|---|---|
| nflverse play-by-play (`play_by_play_{season}.parquet`) | game state, teams, play type, run/pass location (training labels), yards gained, drive id, roof, surface, kickoff weather | 2016–2026 | within a day of each game |
| FTN pre-snap charting (`ftn_charting_{season}.parquet`, via nflverse) | QB alignment, starting hash, backfield count, defenders in the box, motion | 2022–2026 | weekly during the season |

Both are downloaded as parquet files from the nflverse GitHub releases by `src/data.py` and cached
in `data/raw/`. All inputs are structured play-by-play and charting tables. We use no video and no
NGS player tracking. NGS participation data (formation, personnel) only comes out after the season,
so it doesn't exist for our 2026 test weeks and is not used.

## Collection and cleaning

1. **One row per designed run or pass.** We keep regular-season plays whose `play_type` is `run` or `pass`.
2. **Training label.** `label = 3·is_pass + direction`, where direction comes from nflverse
   `run_location` or `pass_location` (left / middle / right), giving 6 classes. This label is used
   for train (2016–2024) and val (2025) only. Test labels come from our own parser plus manual
   checks (Part 2).
3. **FTN join.** FTN is joined on (`game_id`, `play_id`). FTN codes `"0"`/`0` for "not charted" are
   converted to missing, and post-snap FTN fields are never loaded (see *Leakage prevention*).
4. **Environment cleaning.** The raw 2026 play-by-play has a blank `surface` on 64% of plays and
   NaN `temp`/`wind` on 75%, so we repair them:
   - `surface` is lower-cased and stripped (`"grass "` → `"grass"`). Blanks are filled with the
     same stadium's surface from other games, and failing that the home team's usual surface.
   - `temp`/`wind` are parsed from the free-text kickoff weather string
     (`"Sunny Temp: 59° F, Humidity: 38%, Wind: S 10 mph"`) when the numeric columns are empty.
   - Domes and closed roofs get `wind = 0` and `temp = 68` (climate-controlled).

   After cleaning, environment features are missing on 0% of 2026 test plays. All of this is
   known before kickoff.
5. **Chronological order.** Plays are sorted by (`game_date`, `game_id`, `order_sequence`). Every
   rolling feature relies on this order.

### Excluded plays and why (2016–2025 regular season)

| | Plays | Why excluded |
|---|---:|---|
| Run/pass plays, regular season | 329,357 | |
| QB scrambles | −8,823 | designed passes, so the run direction is not the play call |
| Sacks | −12,558 | no direction to predict |
| Two-point tries (these are also the plays with no `down`) | −1,228 | different decision problem, not a down-and-distance play |
| Spikes / kneels | 0 | already excluded by `play_type` (`qb_spike`/`qb_kneel`) |
| **Kept** | **306,753** | a few plays fall in more than one category |
| Kept but no direction recorded (`label = -1`) | 1,081 | not used as training/val rows; still count toward tendency history |
| **Train 2016–2024 / val 2025** | **275,329 / 30,343** | |

Playoff games are excluded; only regular-season plays are used. Sacks, scrambles, kneels and spikes are dropped as rows **after** drive context is computed, so they
still count as snaps in the drive (see below).

## Features

All features are computed in `src/features.py`, except drive context, which is computed in
`src/data.py` on the full snap stream. Sets are defined in `FEATURE_SETS`. **Bold** groups are in
`final`.

| Group | Features | Definition |
|---|---|---|
| **Situation** (14) | `down, ydstogo, yardline_100, goal_to_go, qtr, half_seconds_remaining, game_seconds_remaining, score_differential, posteam_/defteam_timeouts_remaining, two_minute, is_home, shotgun, no_huddle` | game state at the snap |
| Offense tendency, window 300 (7) | `tend_0..5, tend_pass_same_down` | share of each class in the offense's previous 300 plays; pass rate on this down over its previous 100 plays on this down |
| **Offense tendency, window 100** (7) | `tend100_0..5, tend_pass_same_down` | same, previous 100 plays (replaces window 300 in `final`) |
| Offense tendency, window 1000 (7) | `tend1000_0..5, tend_pass_same_down` | same, previous 1000 plays |
| **Previous play** (7) | `prev_0..5, prev_none` | class of the offense's previous labeled play in this game |
| **FTN charting** (10) | `qb_under_center, qb_shotgun, qb_pistol, hash_left/middle/right, n_offense_backfield, n_defense_box, is_motion, ftn_missing` | pre-snap alignment, charted by FTN |
| **Defense tendency** (6) | `dtend_0..5` | share of each class the **defense** faced in its previous 300 plays |
| **Drive context** (3) | `drive_play_num, prev_yards, plays_since_pass` | snap number in the drive; yards gained on the offense's previous snap in this drive; snaps since the offense's last dropback (pass, sack or scramble) this game |
| Situational tendency (12) | `tend3l_0..5, tendrz_0..5` | offense's class shares over its previous 100 plays on 3rd-and-7+ / in the red zone |
| Environment (7) | `roof_outdoors/dome/closed/open, surface_grass, temp, wind` | stadium and kickoff weather (cleaned as above) |

`final` = situation + previous play + FTN + offense tendency (100) + defense tendency + drive
context, for **47 features**.

**The submitted model does not use `final`.** It is `two_stage__full_2016`: the two-stage GBM on the
38-feature `full` set, trained on all of 2016–2024. FTN is missing before 2022, and the GBMs treat
NaN as its own value. See *What the final model uses* below. `final` is reported as the Part 1
feature ablation.

## Leakage prevention

- **Rolling features use only earlier plays.** Every tendency is `groupby(team).shift(1).rolling(N)`,
  so the current play is never in its own window. Situational tendencies are computed on the
  in-situation plays only, then `shift(1)` and forward-filled within the team, so every row sees only
  in-situation plays strictly before it. Windows cross season boundaries on purpose, so week-1
  plays still have history from last season.
- **Drive context uses only earlier snaps.** `prev_yards` is the previous snap's outcome
  (`shift(1)` within the drive), and `plays_since_pass` uses only dropbacks before the current snap.
  Nothing from the current play's outcome is used.
- **No post-snap FTN fields.** `is_play_action`, `is_screen_pass`, `is_rpo`, `n_pass_rushers`,
  etc. describe the play itself and are never loaded (`data.FTN_COLS`).
- **Pre-game environment only.** Roof, surface and the kickoff weather report are fixed before the
  game.
- **Model selection on val only.** Every number below is val 2025. Test (2026) was used only to
  measure feature missing rates, never to score a model.
- **Audit** (`notebooks/1_data_features.ipynb`, *Leakage audit*):
  1. *By hand.* For 8 random val plays, every new feature was recomputed with plain loops over
     strictly earlier plays (drive context directly from raw play-by-play) and compared with
     `val.parquet`: **264/264 values match**.
  2. *Perturbation.* We randomized the label, play type, yards gained and dropback flag of the
     cut play **and every later play** in 2024–25, then rebuilt. **No new feature changed** on the
     30,699 plays up to and including the cut. Later plays did change, which confirms the test can
     detect a leak.

## Results

### Feature-group ablation (val 2025)

Each group is added on its own to `full` (the 38-feature v0 set). All rows are trained on
2022–2024 (93,449 plays) with default GBM6 / LogReg and scored on 2025 (30,343 plays). Decision rule,
fixed before the runs: keep a group if **GBM6** val log loss goes down or top-2 goes up. Δ is
relative to `full` for the same model. Source: `results/part1_ablation.csv`.

| Feature set | GBM6 top-1 | GBM6 top-2 | GBM6 log loss | LogReg top-1 | LogReg top-2 | LogReg log loss | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `full` (baseline) | 0.3068 | 0.5864 | 1.5579 | 0.2942 | 0.5761 | 1.5964 | — |
| `full+defense` | 0.3091 | 0.5876 | 1.5580 | 0.2959 | 0.5762 | **1.5951** | keep |
| `full+drive` | 0.3089 | **0.5882** | **1.5570** | 0.2943 | 0.5752 | 1.5959 | keep |
| `full_tend100` (window 100) | 0.3073 | 0.5869 | **1.5559** | 0.2908 | 0.5754 | 1.5964 | keep window 100 |
| `full_tend1000` (window 1000) | 0.3087 | 0.5877 | 1.5587 | 0.2933 | 0.5755 | 1.5981 | drop |
| `full+sit_tend` | 0.3059 | 0.5854 | 1.5612 | 0.2941 | 0.5771 | 1.5968 | drop |
| `full+env` | 0.3067 | 0.5864 | 1.5590 | 0.2944 | 0.5748 | 1.5968 | drop |
| **`final`** | **0.3105** | **0.5886** | **1.5552** | 0.2920 | 0.5752 | **1.5950** | — |

Paired game-level bootstrap (1,000 resamples of val games, 95% CI of the change from `full`):

- **Significant:**
  - `final`, GBM6 log loss: −0.0027 [−0.0053, −0.0003].
  - Window 100, GBM6 log loss: −0.0020 [−0.0041, −0.0001].
  - Defense, LogReg log loss: −0.0012 [−0.0022, −0.0003].
  - Situational tendencies **hurt** GBM6 log loss: +0.0033 [+0.0013, +0.0054].
  - Window 1000 **hurt** LogReg log loss: +0.0018 [+0.0007, +0.0028].
- **Not significant:** every top-1 and top-2 change, including `final` GBM6 (top-2 +0.22 pp,
  top-1 +0.37 pp). Feature engineering at this level moves accuracy by tenths of a point. The
  clearer gain is in calibration (log loss).
- **Environment** ties on top-2 (+1 play out of 30,343) and is worse on log loss for both models,
  so we count it as no improvement and drop it.

### What the final model uses

The ablation above holds training fixed at 2022–2024 with default hyperparameters. After Part 3
tuned the models and found that training on **all of 2016–2024** helps, we compared `full` and
`final` again under the final setup. Both use the same tuned settings as `two_stage__full_2016`
(`learning_rate=0.1, max_leaf_nodes=45`; GBM6 `0.06 / 10`), train on 2016–2024, and are scored on
val 2025:

| Model | Feature set | Top-1 | Top-2 | Log loss |
|---|---|---:|---:|---:|
| **Two-stage (submitted)** | `full` | **0.3100** | **0.5907** | 1.5466 |
| Two-stage | `final` | 0.3056 | 0.5899 | **1.5444** |
| GBM6 | `full` | 0.3088 | 0.5903 | 1.5495 |
| GBM6 | `final` | 0.3089 | 0.5898 | 1.5484 |

The team selects on val top-1, and on that metric `final` does not beat `full` once the models
train from 2016. It still gives the best log loss. Every difference in this table is within val
noise (about ±0.4 pp top-1). The larger lesson: **six more training seasons helped more than the
new feature groups**. Two-stage on `full` improves from 0.3058 to 0.3100 top-1 going from 2022+ to
2016+ training.

### Feature availability (share of plays with ≥1 feature of the group missing)

2026 test = the frozen 21,822-play test set (weeks 1–13).

| Group | # | 2016–21 | 2022–25 | 2026 test | In `final` set |
|---|---:|---:|---:|---:|---|
| Situation | 14 | 0.0% | 0.0% | 0.0% | yes |
| Offense tendency (300) | 7 | 0.8% | 0.0% | 0.0% | no (replaced by 100) |
| Offense tendency (100) | 7 | 0.8% | 0.0% | 0.0% | yes |
| Offense tendency (1000) | 7 | 0.8% | 0.0% | 0.0% | no |
| Previous play | 7 | 0.0% | 0.0% | 0.0% | yes |
| FTN charting | 10 | **100%** (not charted before 2022) | 1.2% | 0.1% | yes |
| Defense tendency | 6 | 0.5% | 0.0% | 0.0% | yes |
| Drive context | 3 | 19.0% | 18.7% | 19.2% | yes |
| Situational tendency | 12 | 3.8% | 0.0% | 0.0% | no |
| Environment (after cleaning) | 7 | 0.3% | 0.3% | 0.0% | no |

Notes:
- Tendency gaps are the first ~30 plays of 2016, which has no earlier history.
- Drive-context gaps are **structural, not missing data**:
  - `prev_yards` is undefined on the first snap of a drive (17.8% of test plays).
  - `plays_since_pass` is undefined before the offense's first dropback of a game (3.1%).

  Both rates are the same across eras, and the models treat NaN as its own value.
- FTN is fully available at test time (0.1% of 2026 plays uncharted, vs 1.2% in 2022–25). Before
  the Dec 8 refresh, the newest week was 66% uncharted because FTN charting lags a few days. The
  refreshed data fills it in. `ftn_missing` flags any uncharted play for the model.
