"""Build and review the 2026 labels while preserving the README test CSV contract.

    python -m src.parse_2026 parse
    python -m src.parse_2026 parse --snapshot  # reprocess the checked-in descriptions offline
    python -m src.parse_2026 review
    python -m src.parse_2026 finalize
    python -m src.parse_2026 finalize --freeze  # after the last refresh and review
"""
import argparse
import hashlib
import json
import re
from tempfile import NamedTemporaryFile

import pandas as pd

from .config import DIRECTIONS, KEY, LABELS, SEED, TEST_DIR, TEST_SEASON
from .data import load_plays

KEY_COLS = KEY
STRATA = ["third_down", "red_zone", "two_minute"]
FINAL_COLS = KEY + ["week", "label", "label_source"] + STRATA
SOURCE_COLS = KEY + ["week", "posteam", "down", "ydstogo", "yardline_100",
                     "half_seconds_remaining", "quarter", "quarter_source", "desc", "nflverse_label"]
LABEL_VALUES = set(range(-1, 6))
PARSER_FAILURE_REASONS = {"missing_description", "unresolved_direction", "conflicting_actions"}
HUMAN_FIELDS = ["manual_label", "notes", "confirmed_desc"]
SUGGESTION_FIELDS = ["suggested_label", "suggestion_note", "suggestion_uncertain"]
MISSING_TEXT = "[missing description]"

PASS_RE = re.compile(r"\bpass(?: incomplete)? (?:short|deep) (left|middle|right)\b", re.I)
RUN_RE = re.compile(r"\b(left|right) (?:end|tackle|guard)\b|\bup the (middle)\b", re.I)
IS_PASS_RE = re.compile(r"\bpass(?:es|ed)?\b|\bintercepted\b", re.I)

# Strip clock/formation, eligibility notices and the primary player's number/name.
PREFIX_RE = re.compile(
    r"^(?:\([^)]*\)\s*|\d+-[^()]+? reported in as eligible\.\s*"
    r"|direct snap to \d+-.*?\.\s+(?=\d+-))+",
    re.I,
)
PLAYER_RE = re.compile(r"^\d+-\S+(?: [A-Z][a-z.'-]+)*\s+")
REVERSED_RE = re.compile(r"\b(?:play|ruling) (?:was |is )?reversed[.:]\s*", re.I)
NULLIFIED_RE = re.compile(r"[-–]\s*no play\b|\bno play\s*\.|\bnullified by (?:a )?penalty\b", re.I)
THROWAWAY_RE = re.compile(r"\b(?:intentional grounding|throw[ -]?away|thro(?:w|ws|wn|ew) (?:the ball )?away)\b", re.I)
NON_DESIGNED_RE = re.compile(r"\b(?:scrambl(?:es?|ed|ing)|sack(?:ed)?|spik(?:es?|ed)|kneel(?:s|ed)?)\b", re.I)
ILLEGAL_PASS_RE = re.compile(r"\billegal forward pass\b", re.I)
PENALTY_RE = re.compile(r"\bpenalty\s*(?:on\b|,)", re.I)
FUMBLE_RE = re.compile(r"\bfumbles\b", re.I)
CLOCK_RE = re.compile(r"^\((\d*):(\d{2})\)")


def baseline_label(desc):
    """Reproduce the starter parser so both versions can be scored on the same rows."""
    if not isinstance(desc, str):
        return -1
    if IS_PASS_RE.search(desc):
        match = PASS_RE.search(desc)
        return 3 + DIRECTIONS.index(match[1].lower()) if match else -1
    match = RUN_RE.search(desc)
    return DIRECTIONS.index((match[1] or match[2]).lower()) if match else -1


def classify_desc(desc):
    """Return (label, outcome reason) based on the opening action in the final ruling."""
    if not isinstance(desc, str) or not desc.strip():
        return -1, "missing_description"
    ruling = REVERSED_RE.split(desc)[-1].strip()
    if NULLIFIED_RE.search(ruling):
        return -1, "nullified"
    action_text, *penalties = PENALTY_RE.split(ruling)
    accepted_calls = [part.strip().split(". ", 1)[0] for part in penalties]
    accepted_calls = [call for call in accepted_calls if not re.search(r"\bdeclined\b", call, re.I)]
    if THROWAWAY_RE.search(action_text) or any(THROWAWAY_RE.search(call) for call in accepted_calls):
        return -1, "throwaway_or_grounding"

    action = PREFIX_RE.sub("", ruling.strip())
    action = PLAYER_RE.sub("", action, count=1)
    if NON_DESIGNED_RE.match(action):
        return -1, "sack_scramble_spike_or_kneel"
    run = RUN_RE.match(action)
    forward = PASS_RE.match(action)
    illegal_pass = next((call for call in accepted_calls if ILLEGAL_PASS_RE.search(call)), None)
    if run:
        # An accepted illegal pass after a stated run does not supply a legal pass direction.
        if PASS_RE.search(action_text) and illegal_pass is None:
            return -1, "conflicting_actions"
        return DIRECTIONS.index((run[1] or run[2]).lower()), "directional_run"
    if forward:
        if illegal_pass is not None:
            # If a later exchange is shown, keep the initial pass only when another player threw illegally.
            passer = re.match(r"(\d+)-", PREFIX_RE.sub("", ruling))
            offender = re.match(r"[^-\s]+-(\d+)-", illegal_pass)
            later_exchange = re.search(r"\blateral\b", action_text, re.I)
            if passer and offender and passer[1] == offender[1]:
                return -1, "illegal_forward_pass"
            if not later_exchange or not passer or not offender:
                return -1, "conflicting_actions"
        return 3 + DIRECTIONS.index(forward[1].lower()), "directional_pass"
    if re.search(r"\baborted\b", ruling, re.I):
        return -1, "aborted_snap"
    fumble = FUMBLE_RE.search(action_text)
    if fumble and re.search(r"\b(?:pass|ran ob|pushed ob|handoff to|lateral to)\b",
                            action_text[fumble.end():], re.I):
        return -1, "broken_play"
    if re.search(r"\blateral\b|\bbackward pass\b", ruling, re.I):
        return -1, "lateral_without_direction"
    return -1, "unresolved_direction"


def parse_desc(desc: str) -> int:
    """Return class 0–5 or -1 for an excluded or unresolved play."""
    return classify_desc(desc)[0]


def add_strata(df):
    df["third_down"] = (df["down"] == 3).astype(int)
    df["red_zone"] = (df["yardline_100"] <= 20).astype(int)
    df["two_minute"] = (df["half_seconds_remaining"] <= 120).astype(int)
    return df


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def clean_keys(frame, name):
    if frame[KEY].isna().any().any():
        raise ValueError(f"{name} contains a missing play key")
    # Duplicate identical source rows are harmless. Conflicting copies require investigation.
    frame = frame.drop_duplicates()
    if frame.duplicated(KEY).any():
        raise ValueError(f"{name} contains conflicting rows for the same game_id and play_id")
    return frame


def write_csv(frame, path):
    # Replace the file only after a complete write.
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = path.parent / temp.name
        try:
            frame.to_csv(temp, index=False)
            temp.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def infer_quarters(plays):
    """Recover snapshot-only quarters from clock and chronological half-clock resets."""
    quarters = pd.Series(pd.NA, index=plays.index, dtype="Int64")
    for _, game in plays.groupby("game_id", sort=False):
        half, previous = 0, None
        for index, desc, remaining in game[["desc", "half_seconds_remaining"]].itertuples():
            match = CLOCK_RE.match(desc) if isinstance(desc, str) else None
            if not match or pd.isna(remaining):
                continue
            if previous is not None and remaining > previous + 480:
                half += 1
            previous = remaining
            clock = int(match[1] or 0) * 60 + int(match[2])
            if half < 2 and remaining - clock in (0, 900):
                quarters.at[index] = 2 * half + (1 if remaining - clock == 900 else 2)
            # The snapshot cannot reliably distinguish overtime from a clock correction.
    return quarters


def build_parsed(plays):
    out = clean_keys(plays[SOURCE_COLS], "play source").reset_index(drop=True).copy()
    decisions = out.desc.map(classify_desc)
    out["parsed_label"] = decisions.map(lambda item: item[0])
    out["parse_reason"] = decisions.map(lambda item: item[1])
    out["baseline_label"] = out.desc.map(baseline_label)
    return add_strata(out)


def validate_manual_labels(labels):
    numeric = pd.to_numeric(labels, errors="coerce")
    if (labels.notna() & ~numeric.isin(LABEL_VALUES)).any():
        raise ValueError("manual_label must be blank, -1, or an integer class from 0 to 5")
    return numeric


def build_review(parsed, previous, n_review):
    if n_review < 0:
        raise ValueError("--n-review must be nonnegative")
    review = parsed.copy()
    # Seeded pseudorandom ranks over the whole collected pool, including exclusions.
    ranks = [hashlib.sha256(f"{SEED}:{game}:{float(play):g}".encode()).digest()
             for game, play in review[KEY].itertuples(index=False, name=None)]
    sampled = sorted(range(len(ranks)), key=ranks.__getitem__)[:n_review]
    review["random_sample"] = review.index.isin(sampled)
    review["disagreement"] = review.parsed_label.ne(review.nflverse_label)
    review["baseline_disagreement"] = review.baseline_label.ne(review.nflverse_label)
    review["unresolved"] = review.parse_reason.isin(PARSER_FAILURE_REASONS)
    # Retain starter queue coverage on migration. Its random draw used only v0-labelable plays.
    if "starter_queue" not in previous:
        previous["starter_queue"] = True
    starter_keys = pd.MultiIndex.from_frame(previous.loc[previous.starter_queue.eq(True), KEY])
    review["starter_queue"] = pd.MultiIndex.from_frame(review[KEY]).isin(starter_keys)
    review["required"] = review[["random_sample", "disagreement", "baseline_disagreement",
                                 "unresolved"]].any(axis=1)
    review["active"] = True
    fields = HUMAN_FIELDS + SUGGESTION_FIELDS
    for field in fields:
        if field not in previous:
            previous[field] = pd.NA
    previous["manual_label"] = validate_manual_labels(previous.manual_label)
    previous["confirmed_desc"] = previous.confirmed_desc.astype(object)
    legacy = previous.manual_label.notna() & previous.confirmed_desc.isna()
    previous.loc[legacy, "confirmed_desc"] = previous.loc[legacy, "desc"].fillna(MISSING_TEXT)
    saved = previous[fields].notna().any(axis=1)
    carry = previous.loc[saved, KEY + ["desc"] + fields]
    carry = carry.assign(desc=carry.desc.fillna(MISSING_TEXT))
    review = review.merge(carry.rename(columns={"desc": "previous_desc"}), on=KEY,
                          how="left", validate="one_to_one")
    text_changed = review.previous_desc.notna() & review.previous_desc.ne(review.desc.fillna(MISSING_TEXT))
    review.loc[text_changed, SUGGESTION_FIELDS] = pd.NA
    review = review.drop(columns="previous_desc")
    review = review[review.required | review.starter_queue
                    | review[HUMAN_FIELDS + SUGGESTION_FIELDS].notna().any(axis=1)]
    archived = previous.loc[saved].merge(parsed[KEY], on=KEY, how="left", indicator=True)
    archived = archived[archived._merge.eq("left_only")].drop(columns="_merge")
    if len(archived):
        archived[["active", "required", "random_sample", "disagreement",
                  "baseline_disagreement", "unresolved"]] = False
        review = pd.concat([review, archived], ignore_index=True)
    return review.assign(review_status=review_status(review)).reset_index(drop=True)


def review_status(review):
    status = pd.Series("pending", index=review.index)
    labeled = review.manual_label.notna()
    current = review.confirmed_desc.isna() | review.confirmed_desc.eq(review.desc.fillna(MISSING_TEXT))
    status.loc[labeled & current] = "confirmed"
    status.loc[labeled & ~current] = "needs_recheck"
    status.loc[~review.active] = "archived"
    return status


def parse(n_review=300, snapshot=False):
    if (TEST_DIR / "freeze_2026.json").exists():
        raise ValueError("The 2026 test set is frozen")
    parsed_path = TEST_DIR / "parsed_2026.csv"
    previous_snapshot = read_csv(parsed_path) if parsed_path.exists() else None
    if snapshot:
        if previous_snapshot is None:
            raise ValueError("No 2026 snapshot is available. Run parse without --snapshot first.")
        plays = previous_snapshot.copy()
        if "quarter" not in plays:
            plays["quarter"] = infer_quarters(plays)
            plays["quarter_source"] = plays.quarter.notna().map({True: "inferred from clocks", False: ""})
    else:
        plays = load_plays([TEST_SEASON]).rename(columns={"label": "nflverse_label", "qtr": "quarter"})
        plays["quarter_source"] = "nflverse"
    parsed = build_parsed(plays)
    path = TEST_DIR / "manual_review.csv"
    previous = clean_keys(read_csv(path), "manual review") if path.exists() else pd.DataFrame(columns=KEY + ["desc"])
    review = build_review(parsed, previous, n_review)
    if snapshot and "new_to_snapshot" in previous:
        new_keys = pd.MultiIndex.from_frame(previous.loc[previous.new_to_snapshot.eq(True), KEY])
    elif previous_snapshot is not None:
        old_keys = pd.MultiIndex.from_frame(previous_snapshot[KEY])
        new_keys = pd.MultiIndex.from_frame(parsed[KEY]).difference(old_keys)
    else:
        new_keys = pd.MultiIndex.from_frame(parsed[KEY])
    review["new_to_snapshot"] = review.active & pd.MultiIndex.from_frame(review[KEY]).isin(new_keys)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(parsed, parsed_path)
    write_csv(review, path)
    print(f"{len(parsed):,} plays; {int(review.disagreement.sum())} current disagreements; "
          f"{int(review.random_sample.sum())} random plays")
    new_pending = review.new_to_snapshot & review.required & review.review_status.eq("pending")
    print(f"{int(new_pending.sum())} new plays in the required review queue")
    print(review.review_status.value_counts().to_string())


def confirmed_mask(review):
    return review_status(review).eq("confirmed")


def accuracy_table(review):
    confirmed = review.loc[confirmed_mask(review)].copy()
    cohorts = {"All confirmed": confirmed, "Random sample": confirmed[confirmed.random_sample],
               "Current disagreements": confirmed[confirmed.disagreement],
               "Current disagreements outside random sample":
                   confirmed[confirmed.disagreement & ~confirmed.random_sample],
               "Starter disagreements": confirmed[confirmed.baseline_disagreement]}
    rows = []
    for cohort, subset in cohorts.items():
        for parser, column in [("Starter", "baseline_label"), ("Improved", "parsed_label")]:
            correct = int(subset[column].eq(subset.manual_label).sum())
            rows.append({"sample": cohort, "parser": parser, "reviewed": len(subset),
                         "correct": correct, "incorrect": len(subset) - correct,
                         "confirmed exclusions": int(subset.manual_label.eq(-1).sum()),
                         "accuracy (%)": 100 * correct / len(subset) if len(subset) else None})
    return pd.DataFrame(rows)


def apply_review(parsed, review):
    parsed = clean_keys(parsed, "parsed data")
    review = clean_keys(review, "manual review").copy()
    review["manual_label"] = validate_manual_labels(review.manual_label)
    # Compare against the current source, even if parse was interrupted between CSV writes.
    valid = review[confirmed_mask(review)][KEY + ["desc", "manual_label"]]
    merged = parsed.merge(valid, on=KEY + ["desc"], how="left", validate="one_to_one")
    merged["label"] = merged.manual_label.fillna(merged.parsed_label).astype(int)
    if not merged.label.isin(LABEL_VALUES).all():
        raise ValueError("Unexpected label outside -1 and 0–5")
    merged["label_source"] = merged.manual_label.notna().map({True: "manual", False: "parser"})
    return merged


def finalize(freeze=False):
    marker = TEST_DIR / "freeze_2026.json"
    final = TEST_DIR / "test_2026.csv"
    if marker.exists():
        expected = json.loads(marker.read_text())["sha256"]
        if hashlib.sha256(final.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen test CSV does not match the recorded checksum")
        print(f"2026 test set is frozen: {final}")
        return
    parsed = read_csv(TEST_DIR / "parsed_2026.csv")
    review = read_csv(TEST_DIR / "manual_review.csv")
    merged = apply_review(parsed, review)
    pending = (review.required & ~confirmed_mask(review)) | review_status(review).eq("needs_recheck")
    if freeze:
        required = review.loc[review.required, KEY + ["desc"]]
        current = parsed.merge(required, on=KEY + ["desc"], how="inner")
        if pending.any() or len(current) != len(required) or not len(required):
            raise ValueError("Complete all current review rows before freezing")
    valid = merged.loc[merged.label.ge(0), FINAL_COLS]
    write_csv(valid, final)
    if freeze:
        marker.write_text(json.dumps({"sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
                                      "rows": len(valid), "last_week": int(parsed.week.max())},
                                     indent=2) + "\n")
    print(f"{len(valid):,} test plays, {int(valid.label_source.eq('manual').sum())} manually labeled, "
          f"{int(pending.sum())} review rows pending")
    print(accuracy_table(review).fillna("pending").to_string(index=False))


def review_plays(limit=None, include_starter=False):
    path = TEST_DIR / "manual_review.csv"
    if (TEST_DIR / "freeze_2026.json").exists():
        raise ValueError("The 2026 test set is frozen")
    review = read_csv(path)
    status = review_status(review)
    in_queue = review.required | (review.starter_queue & include_starter)
    pending = review.loc[(in_queue & status.eq("pending")) | status.eq("needs_recheck")].copy()
    pending["priority"] = pending.suggestion_uncertain.eq(True) | pending.disagreement
    pending = pending.sort_values("priority", ascending=False, kind="stable").head(
        len(pending) if limit is None else limit)
    print(f"Showing {len(pending)} plays. Press q to quit and resume later.")
    print("Labels: " + ", ".join(f"{i} {label.replace('_', ' ')}" for i, label in enumerate(LABELS))
          + ", -1 exclude")
    for index, row in pending.iterrows():
        new = " | new to snapshot" if row.get("new_to_snapshot", False) else ""
        print(f"\nWeek {row.week} | {row.game_id} | play {row.play_id:g}{new}")
        print(row.desc if pd.notna(row.desc) else "(description missing)")
        if status.at[index] == "needs_recheck":
            print(f"Previously confirmed as {int(row.manual_label)} from: {row.confirmed_desc}")
        suggested = row.suggested_label
        if pd.notna(suggested):
            print(f"AI suggestion: {int(suggested)} | {row.suggestion_note}")
        while True:
            try:
                answer = input("[Enter] accept suggestion, [-1 or 0–5] label, [s] skip, [q] quit: ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if answer == "q":
                return
            if answer == "s":
                break
            if answer in {str(label) for label in LABEL_VALUES} or (not answer and pd.notna(suggested)):
                review.at[index, "manual_label"] = int(answer) if answer else int(suggested)
                review["confirmed_desc"] = review.confirmed_desc.astype(object)
                review.at[index, "confirmed_desc"] = row.desc if pd.notna(row.desc) else MISSING_TEXT
                review["review_status"] = review_status(review)
                write_csv(review, path)
                break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["parse", "review", "finalize"])
    ap.add_argument("--n-review", type=int, default=300)
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--include-starter", action="store_true", help="also show the original sample")
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.step == "parse":
        parse(args.n_review, args.snapshot)
    elif args.step == "review":
        review_plays(args.limit, args.include_starter)
    else:
        finalize(args.freeze)
