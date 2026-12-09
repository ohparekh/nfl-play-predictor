"""Part 2 regression tests. Run from the repo root with python -m unittest discover -s data/test."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src import parse_2026 as parser


def play(play_id, desc, nflverse_label=0):
    return dict(game_id="2026_01_CLE_JAX", play_id=play_id, week=1, posteam="JAX",
                down=3, ydstogo=9, yardline_100=20, half_seconds_remaining=120,
                quarter=2, quarter_source="test", desc=desc, nflverse_label=nflverse_label)


class DescriptionTests(unittest.TestCase):
    def test_runs_passes_and_explicit_directions(self):
        examples = [
            ("22-Henry left guard for 2 yards", 0),
            ("22-Henry up the middle for no gain", 1),
            ("22-Henry right end to BAL 38", 2),
            ("(2:00) (Shotgun) 10-Maye pass incomplete deep left to 85-Henry", 3),
            ("10-Maye pass short middle intended for 85-Henry INTERCEPTED by 3-Jones", 4),
            ("10-Maye pass short right to 85-Henry", 5),
            ("22-Henry to BAL 38 for 2 yards", -1),
            ("(13:00) 5-Daniels scrambles right end for 4 yards", -1),
            ("5-Daniels sacked at WAS 30", -1),
            ("Direct snap to 22-D.Henry. 22-D.Henry left tackle to BAL 35 for 5 yards.", 0),
        ]
        for desc, expected in examples:
            with self.subTest(desc=desc):
                self.assertEqual(parser.parse_desc(desc), expected)

    def test_penalties_and_laterals(self):
        examples = [
            ("16-T.Lawrence left end for 2 yards. 16-T.Lawrence pass incomplete short left. "
             "PENALTY on JAX-16-T.Lawrence, Illegal Forward Pass, 5 yards.", (0, "directional_run")),
            ("22-Henry right end for a TOUCHDOWN NULLIFIED by Penalty.", (-1, "nullified")),
            ("22-Henry right end for 4 yards. Defensive Offside, declined.", (2, "directional_run")),
            ("10-Maye pass incomplete short left. PENALTY, Intentional Grounding.", (-1, "throwaway_or_grounding")),
            ("10-Maye pass incomplete short left to 85-Henry. Penalty on NE-10-Maye, "
             "Intentional Grounding, declined.", (3, "directional_pass")),
            ("10-Maye pass short left to 85-Henry. Lateral to 32-R.Stevenson.", (3, "directional_pass")),
            ("16-J.Goff pass short left to 14-A.St. Brown. Lateral to 0-J.Gibbs. "
             "PENALTY on DET-0-J.Gibbs, Illegal Forward Pass, 0 yards.", (3, "directional_pass")),
            ("4-D.Prescott pass short right to 3-G.Pickens. PENALTY on DAL-3-G.Pickens, "
             "Illegal Forward Pass, 5 yards.", (-1, "conflicting_actions")),
            ("10-Maye pass short left. PENALTY on NE-10-Maye, Illegal Forward Pass, "
             "5 yards.", (-1, "illegal_forward_pass")),
            ("10-Maye Lateral to 32-R.Stevenson at NE 25.", (-1, "lateral_without_direction")),
            ("10-Maye FUMBLES (Aborted) at NE 30.", (-1, "aborted_snap")),
            ("60-Center to SF 35. FUMBLES, recovered at SF 28. 13-Purdy pass short middle.", (-1, "broken_play")),
            ("6-Shough to NO 26. FUMBLES, and recovers at NO 26. 6-Shough ran ob at NO 37.", (-1, "broken_play")),
        ]
        for desc, expected in examples:
            with self.subTest(desc=desc):
                self.assertEqual(parser.classify_desc(desc), expected)

    def test_final_replay_ruling(self):
        desc = ("11-C.Wentz pass incomplete short right to 18-J.Jefferson. Buffalo challenged the "
                "forward pass ruling, and the play was REVERSED. 11-C.Wentz FUMBLES (Aborted) at MIN 43.")
        self.assertEqual(parser.baseline_label(desc), 5)
        self.assertEqual(parser.classify_desc(desc), (-1, "aborted_snap"))
        self.assertEqual(parser.parse_desc("PENALTY - No Play. The play was REVERSED. "
                                           "4-D.Watson pass deep middle to 12-Boston."), 4)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patcher = patch.object(parser, "TEST_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.initial = pd.DataFrame([play(1, "10-Q pass short left to 12-R"),
                                     play(2, "10-Q pass short right to 12-R")])

    def write_source(self, source):
        # Mock only Part 1's input. Exercise the normal parse entry point used after a download.
        rows = source.rename(columns={"quarter": "qtr", "nflverse_label": "label"})
        with patch.object(parser, "load_plays", return_value=rows):
            parser.parse(n_review=1)

    def edit_review(self, **fields):
        path = self.root / "manual_review.csv"
        review = parser.read_csv(path).set_index("play_id")
        for field, value in fields.items():
            review[field] = review[field].astype(object)
            review.at[1, field] = value
        parser.write_csv(review.reset_index(), path)

    def test_refresh_preserves_human_label_adds_disagreement_and_ignores_suggestions(self):
        self.write_source(self.initial)
        self.edit_review(manual_label=4, notes="human note", suggested_label=5)
        new = play(3, "22-R right guard for 4 yards")
        self.write_source(pd.concat([self.initial, pd.DataFrame([new, new])], ignore_index=True))
        review = parser.read_csv(self.root / "manual_review.csv").set_index("play_id")
        self.assertEqual(review.at[1, "manual_label"], 4)
        self.assertEqual(review.at[1, "notes"], "human note")
        self.assertEqual(review.at[3, "review_status"], "pending")
        self.assertTrue(review.at[3, "disagreement"])
        self.assertTrue(review.at[3, "new_to_snapshot"])
        self.assertFalse(review.at[1, "new_to_snapshot"])
        self.assertEqual(int(review.random_sample.sum()), 1)
        parser.finalize()
        final = parser.read_csv(self.root / "test_2026.csv")
        self.assertEqual(list(final), parser.FINAL_COLS)
        self.assertEqual(final.label.tolist(), [4, 5, 2])
        self.assertEqual(final.label_source.tolist(), ["manual", "parser", "parser"])
        self.assertTrue(final[parser.STRATA].eq(1).all().all())

    def test_changed_descriptions_preserve_old_label_and_request_recheck(self):
        self.write_source(self.initial)
        self.edit_review(manual_label=4, suggested_label=5)
        self.initial.loc[0, "desc"] = "10-Q pass short right to 12-R"
        self.write_source(self.initial)
        review = parser.read_csv(self.root / "manual_review.csv").set_index("play_id")
        self.assertEqual(review.at[1, "manual_label"], 4)
        self.assertTrue(pd.isna(review.at[1, "suggested_label"]))
        self.assertEqual(review.at[1, "review_status"], "needs_recheck")
        parser.finalize()
        final = parser.read_csv(self.root / "test_2026.csv").set_index("play_id")
        self.assertEqual(final.at[1, "label"], 5)

    def test_invalid_labels_and_conflicting_duplicates_are_rejected(self):
        self.write_source(self.initial)
        self.edit_review(manual_label=2.5)
        with self.assertRaisesRegex(ValueError, "manual_label"):
            parser.finalize()
        duplicates = pd.concat([self.initial, self.initial.iloc[:1].assign(desc="conflict")])
        with self.assertRaisesRegex(ValueError, "conflicting rows"):
            self.write_source(duplicates)

    def test_restored_missing_description_requires_recheck(self):
        self.initial.loc[0, "desc"] = None
        self.write_source(self.initial)
        self.edit_review(manual_label=-1, suggested_label=-1)
        self.initial.loc[0, "desc"] = "10-Q pass short left to 12-R"
        self.write_source(self.initial)
        row = parser.read_csv(self.root / "manual_review.csv").set_index("play_id").loc[1]
        self.assertEqual(row.manual_label, -1)
        self.assertEqual(row.review_status, "needs_recheck")
        self.assertTrue(pd.isna(row.suggested_label))

    def test_review_saves_only_explicit_confirmation_and_preserves_archived_label(self):
        self.write_source(self.initial)
        self.edit_review(suggested_label=3)
        with patch("builtins.input", side_effect=["q"]):
            parser.review_plays(limit=1)
        path = self.root / "manual_review.csv"
        self.assertTrue(parser.read_csv(path).manual_label.isna().all())
        with patch("builtins.input", side_effect=["", "q"]):
            parser.review_plays()
        review = parser.read_csv(path).set_index("play_id")
        self.assertEqual(review.at[1, "manual_label"], 3)
        self.assertTrue(pd.isna(review.at[2, "manual_label"]))
        self.write_source(self.initial.iloc[1:])
        review = parser.read_csv(path).set_index("play_id")
        self.assertEqual(review.at[1, "manual_label"], 3)
        self.assertEqual(review.at[1, "review_status"], "archived")

    def test_freeze_requires_confirmation_and_exclusions_drop_from_export(self):
        self.write_source(self.initial.iloc[:1])
        with self.assertRaisesRegex(ValueError, "Complete all current review rows"):
            parser.finalize(freeze=True)
        self.edit_review(manual_label=-1)
        # Include one valid row so the frozen last week is defined.
        self.write_source(pd.concat([self.initial.iloc[:1],
                                     self.initial.iloc[1:].assign(nflverse_label=5)]))
        path = self.root / "manual_review.csv"
        review = parser.read_csv(path)
        review["manual_label"] = review.manual_label.fillna(review.parsed_label)
        parser.write_csv(review, path)
        parser.finalize(freeze=True)
        self.assertEqual(parser.read_csv(self.root / "test_2026.csv").play_id.tolist(), [2])
        with self.assertRaisesRegex(ValueError, "frozen"):
            parser.parse()
        parser.finalize()


if __name__ == "__main__":
    unittest.main()
