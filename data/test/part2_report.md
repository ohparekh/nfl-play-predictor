# NFL Play & Direction Predictor — Part 2 report draft

## Problem description and use case

We predict the type and direction of an NFL offensive play before the ball is snapped. For each eligible play, the model returns six probabilities: run left, run middle, run right, pass left, pass middle, and pass right. Directions are measured from the offense’s perspective. The model can use the down, yards to go, field position, score, clock, timeouts, and tendencies from earlier snaps. When available, the pre-snap charting also includes QB alignment, offensive backfield count, defenders in the box, motion, and the starting hash mark. The current play description, yards gained, and outcome are recorded after the snap and are excluded from the model inputs for that snap.

A defensive coordinator could use these probabilities while preparing for an opponent. For example, if the model assigns more probability to a short-yardage run through the middle than to other options, a coach can practice defending that situation while still preparing for a pass. An analyst could compare the predicted distribution across downs and field positions. Machine learning can estimate patterns across several variables at once using past games. Football decisions are uncertain, so these probabilities describe how likely the options are in a situation and give coaches one more piece of evidence for their decisions.

## Test-set data collection

We collected 2026 regular-season play descriptions from the nflverse play-by-play release. The shared loader first limits the pool to run/pass candidates with a down and removes two-point attempts, spikes, kneels, sacks, and quarterback scrambles. The Part 2 parser reads the text for the remaining plays and assigns our target label and a reason for its decision. We use the structured nflverse direction as a comparison for finding disagreements. The exported test label comes from our description parser or a confirmed human label. [nflverse play-by-play releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp)

The 2026 season is held out for final evaluation. The team trains on 2016–2024, or 2022–2024 for models using FTN charting, and uses 2025 to compare models and choose the final one. Our collection work consists of building the 2026 labels, reviewing descriptions, and sampling a separate video check. The underlying descriptions and the structured comparison labels share the nflverse feed, which limits what agreement between the two can establish.

## Labeling rules

| Label | Class | Rule |
| --- | --- | --- |
| 0 | Run left | The description says left guard, left tackle, or left end. |
| 1 | Run middle | The description explicitly says “up the middle.” |
| 2 | Run right | The description says right guard, right tackle, or right end. |
| 3 | Pass left | The short or deep forward pass is described as left. |
| 4 | Pass middle | The short or deep forward pass is described as middle. |
| 5 | Pass right | The short or deep forward pass is described as right. |
| -1 | Excluded or unclear | The play is out of scope or the text cannot establish a reliable opening direction. |

For passes, the same direction rule applies to completions, incompletions, and interceptions. We exclude explicit throwaways and accepted intentional grounding. An incomplete pass with a recorded direction and an unnamed receiver keeps that direction provisionally and is flagged if selected for review. We exclude sacks, scrambles, spikes, and kneels. When a ruling is reversed, we use the revised description.

We keep the opening direction if a later fumble, lateral, or return follows a clear run or legal forward pass. A lateral-only play or a broken snap without a clear original direction is excluded. If a clear run precedes a penalized illegal forward pass, the opening run supplies the direction. We keep an initial pass if the text shows a later exchange and identifies a different player for the illegal throw. Conflicting accounts stay unresolved. Plays explicitly marked no play or nullified by penalty are excluded. A declined penalty or a foul enforced after a valid play can leave its direction intact.

## Label quality

The frozen snapshot has 52 disagreements between the revised parser and nflverse. We put every disagreement in the review queue and select 300 plays using a fixed seed and a pseudorandom rank of each play’s game ID and play ID. This samples the full candidate pool, including exclusions. We also queue starter-parser disagreements and unresolved descriptions. These groups overlap, giving 354 required reviews in the final queue. The worksheet retains the earlier sample and confirmations. It contains 649 AI-generated suggestions, including 36 flagged for closer review. The final review added 20 plays whose labels were assigned from their descriptions.

We confirmed all 354 entries in the final required queue and retained 17 earlier confirmations outside that queue. The 371 confirmed plays include 55 exclusions. The export contains the remaining 316 confirmed plays. We scored both parsers against the same confirmed labels.

| Review group | Reviewed | Confirmed exclusions | Starter correct / incorrect | Revised correct / incorrect | Starter accuracy | Revised accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All confirmed | 371 | 55 | 317 / 54 | 371 / 0 | 85.44% | 100% |
| Random sample | 300 | 3 | 298 / 2 | 300 / 0 | 99.33% | 100% |
| Revised parser and nflverse disagreements | 52 | 52 | 0 / 52 | 52 / 0 | 0% | 100% |

The groups overlap. The random sample better represents the candidate pool because we deliberately reviewed every disagreement. The reviewer could see suggested labels, and the revised parser was developed using this snapshot. The scores describe this review and may differ on a blind review or a later week.

The revised parser examines the opening action in the final ruling. The starter parser could accept a direction from the middle of a sentence describing a later event. For instance, we changed Wentz’s incomplete pass right in Buffalo at Minnesota (Week 9, play 569) from pass right to excluded after the snap was ruled aborted on replay. In Cleveland at Jacksonville (Week 1, play 708), we changed pass left to run left because Lawrence first ran left end before an illegal throw. In New Orleans at Detroit (Week 1, play 1692), an accepted grounding penalty changes what looks like a pass middle to an exclusion. The two versions produce different labels on 54 candidates.

The revised parser has three unresolved descriptions out of 21,938 candidates, a **0.0137% unresolved parse rate**. There are also 113 rule-based exclusions in that pool. We count these separately because an aborted snap or explicit nullification has a known reason for exclusion. The parse rate measures whether we can apply the text rules. Labels assigned from the text can still disagree with the footage.

**Video spot-check.** The worksheet contains 50 plays across 12 games and all six classes. The reviewer used clips and game highlights where accessible and judged direction from the offense’s perspective. 27 plays received an observed direction; the other 23 are marked unclear (11) or unavailable (12, including ten left unreviewed because the reviewer lacked full-game replay access). Only 2 of the 27 were tied to an official clip that identifies the play, and both matched the text direction. For the other 25, the quarter and game clock were inferred from the play-by-play and were not confirmed against the footage, and no clip was recorded, so we cannot be sure the footage watched was the listed play. Among those 25, 7 matched the text (9 of 27 overall, 33.3%). Agreement at that level is about what chance would give over three directions, and it is inconsistent with the hand review of 300 random plays above, where the description-based label was correct 99.3% of the time. We therefore treat the spot-check as **inconclusive**: it does not give a usable estimate of label noise, and the low agreement most likely reflects unconfirmed play matching rather than wrong labels. A reliable video check would require confirming each play's quarter and clock against full-game replay, which we did not have. [NFL replay access](https://support.nfl.com/hc/en-us/articles/35869783015444-How-do-I-watch-game-replays)

## Test-set statistics

We froze the Weeks 1–13 test set after the December 8 refresh. It contains **21,938 candidates** across **193 games**, with **21,822 valid labels** and **116 exclusions**. The companion notebook computes every table and regenerates the weekly and class charts from the CSVs.

| Class | Plays | Share of valid plays |
| --- | ---: | ---: |
| Run left | 3,395 | 15.56% |
| Run middle | 2,816 | 12.90% |
| Run right | 3,159 | 14.48% |
| Pass left | 4,672 | 21.41% |
| Pass middle | 2,651 | 12.15% |
| Pass right | 5,129 | 23.50% |

| Week | Games | Candidates | Valid plays |
| --- | ---: | ---: | ---: |
| 1 | 16 | 1,760 | 1,752 |
| 2 | 16 | 1,780 | 1,767 |
| 3 | 16 | 1,870 | 1,864 |
| 4 | 16 | 1,857 | 1,848 |
| 5 | 15 | 1,725 | 1,714 |
| 6 | 14 | 1,665 | 1,656 |
| 7 | 14 | 1,601 | 1,595 |
| 8 | 14 | 1,601 | 1,589 |
| 9 | 15 | 1,682 | 1,670 |
| 10 | 14 | 1,570 | 1,563 |
| 11 | 13 | 1,481 | 1,475 |
| 12 | 16 | 1,789 | 1,778 |
| 13 | 14 | 1,557 | 1,551 |

| Situation | Valid plays | Definition |
| --- | ---: | --- |
| Third down | 4,299 | Down equals 3 |
| Red zone | 3,396 | 20 yards or less to the goal line |
| Two-minute | 2,489 | 120 seconds or less in the half |

There are 9,370 runs and 12,452 passes. Across both types, 8,067 plays go left, 5,467 go middle, and 8,288 go right. The export has no missing fields or duplicate play IDs within a game.

![Valid test plays by week and class](test_set_summary.png)
