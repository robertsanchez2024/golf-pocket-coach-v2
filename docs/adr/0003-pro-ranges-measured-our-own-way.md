# 3. Take the pro ranges from pros measured our own way

Date: 2026-12-21. Status: accepted.

## Problem

The report compared hip hinge with 35-45° and knee flex with 15-25°. Almost nobody landed in the hip range, including tour pros. The number comes from studies that draw the line somewhere else. [Kim et al. (2018)](https://www.jssm.org/jssm-17-589.xml-Fulltext) measured 41.5° from the base of the neck to the back of the pelvis. We measure from the middle of the hips to the middle of the shoulders, and no formula turns one into the other.

## What we measured

We ran the app's own code on 80 down-the-line clips of tour pros from [GolfDB](https://github.com/wmcnally/golfdb), on the setup frame marked by hand. 78 could be measured, showing 65 players.

| | Middle pro | Middle 80% of pros | Inside the old range |
|---|---|---|---|
| Hip hinge | 30.0° | 23.7-36.0° | 14% |
| Knee flex | 24.8° | 12.5-36.5° | 35% |

The club matters. The middle hip hinge was 29.0° with a driver (60 clips) and 34.5° with anything else (18 clips).

## Options

| Option | Good | Breaks |
|---|---|---|
| **A. One range from pros measured our way (chosen)** | Same code and same angle for the golfer and the pros | Too loose for a driver, a bit tight for an iron |
| B. A range for each club | Fits the evidence best | The app has to ask for the club, and we have only 9 iron clips |
| C. Knees from the study (19-30°) | Motion capture | Ignores our own measuring error. More than half of our pro clips would fail |
| D. A typical number and no range | Claims the least | Can't say whether anything needs work |

## Decision

Hips 24-37° and knees 12-36°. Each covers the middle 80% of the pros, with driver and other clubs counted equally because 77% of the clips are drivers. 81% of the clips are inside on hips and 79% on knees.

## What this doesn't tell you

- It shows where most tour pros are, not what makes a good swing. Say "typical for tour pros", not "correct".
- We have no amateurs to compare with. They may land in the same range.
- The edges are soft: about 2-3° either way for hips, and more for knees. Two videos of the same pro with the same club differed by 3.7° on hips on average.
- The knee range is wide, partly because of measuring error, so it only catches extreme knees.
- The clips are only 160 x 160 pixels. Shrinking 8 of our own clips to that size moved the angles by about 1° on average, but single knee angles by up to 8°.
- We didn't check the camera's tilt in the clips. One degree of tilt moves hip hinge by about one degree.

## When to look again

When the app knows which club was used, and we have more iron clips. Then B is the better option.
