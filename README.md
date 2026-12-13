# NFL Play & Direction Predictor — CS 441 Final Project (FA26)

Predict, **before the snap**, whether an NFL offense will run or pass and to which side
(left / middle / right): a probability over 6 classes
`run_left, run_middle, run_right, pass_left, pass_middle, pass_right`.

Team: Ohm Parekh (opare) · Deep Patel (dpate401) · Aaryan Singh (aaryans4) · Shiv Bhavsar (sbhav12)

**Due Sun Dec 13, 11:59pm — no late days.** The work split is in **[TASKS.md](TASKS.md)**.

## Setup (once)

```bash
git clone <https://github.com/ohparekh/nfl-play-predictor> && cd nfl-play-predictor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.run_all          # downloads ~230 MB of data, builds everything, ~3 min
```

After that, `results/` has metrics tables and `results/figures/` has plots. Everyone can run
the full pipeline on their own laptop. No GPU or Colab needed.

## Pipeline

| Step | Command | Writes | Owner |
|---|---|---|---|
| 1. Download raw data | `python -m src.data` | `data/raw/*.parquet` | Part 1 |
| 2. Our 2026 test labels | `python -m src.parse_2026 parse` / `finalize` | `data/test/*.csv` | Part 2 |
| 3. Features + splits | `python -m src.features` | `data/processed/{train,val,test}.parquet` | Part 1 |
| 4. Train models | `python -m src.train` | `results/predictions/{val,test}/*.parquet` | Part 3 |
| 5. Evaluate | `python -m src.evaluate` | `results/*.csv`, `results/figures/` | Part 4 |

Each step only reads the files the step before it writes. **These file formats are the
contracts between us.** Change your own module however you like, but don't change the file
formats without telling the group.

- `data/test/test_2026.csv`: `game_id, play_id, week, label, label_source, third_down, red_zone, two_minute`
- `data/processed/*.parquet`: `game_id, play_id, season, week, posteam, label` + every column in `features.FEATURE_SETS`
- `results/predictions/{split}/{experiment}.parquet`: `game_id, play_id, label, p0..p5` (column order = `config.LABELS`)

## Data splits

| Split | Seasons | Labels from | Used for |
|---|---|---|---|
| train | 2016–2024 (2022–2024 for `full` features) | nflverse `run_location`/`pass_location` | fitting |
| val | 2025 | nflverse | tuning + **choosing the final model** |
| test | 2026 weeks 1–(latest) | **our parser + manual checks** (`data/test/`) | final numbers only |

The spec requires the final evaluation to use data we curated ourselves. The 2026 labels come
from our own parser of the raw play text plus hand checks, not from an ML dataset.

### Feature availability (the TA's question)
NGS participation data (formation, personnel, and NGS defenders-in-box) is **not published
for 2026 yet** (it's released after the season), so it can't be a test-time feature. Instead
we use **FTN pre-snap charting**, which is published every week: QB alignment
(under center/shotgun/pistol), number of backs, defenders in the box, motion, and hash mark.
FTN data starts in 2022, so the `full` feature set trains on 2022–2024. All inputs come from
structured play-by-play and charting data, **not from video**.

## Ground rules
- `main` must always run with `python -m src.run_all`. Work on a branch and merge with a PR.
- Each person only edits their own files (see TASKS.md). Shared files (`config.py`,
  `README.md`) need a heads-up in the group chat.
- **Choose the model on val (2025), never on test.** Look at test only for the final report.
- Don't commit `data/raw`, `data/processed`, or `results/predictions` (they're gitignored).
  **Do** commit `data/test/*.csv` and the result CSVs and figures.
- Only Part 4 commits `results/`. Everyone else runs `git restore results/` before committing,
  since every run rewrites those files.
