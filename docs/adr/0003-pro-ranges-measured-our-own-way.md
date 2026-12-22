# 3. Take the pro ranges from pros measured our own way

Date: 2026-12-21. Status: accepted.

## Problem

The report compared hip hinge with 35-45° and knee flex with 15-25°. Only 14% of the tour pro clips we measured fell in the hip range. The best-documented number near 40° draws the line somewhere else: [Kim et al. (2018)](https://www.jssm.org/jssm-17-589.xml-Fulltext) measured 41.5° from the base of the neck to the back of the pelvis. We measure from the middle of the hips to the middle of the shoulders, and we found no tested way to convert one into the other.

## What we measured

We ran the app's own code on 80 clips of tour pros labeled down-the-line in [GolfDB](https://github.com/wmcnally/golfdb), on the setup frame marked by hand. 78 could be measured, showing 65 players. One was really filmed from the front, and no body was found in the other.

| | Hip hinge | Knee flex |
|---|---|---|
| Middle clip | 30.0° | 24.8° |
| Middle 80% of the 78 clips | 23.7-36.0° | 12.5-36.5° |
| Middle 80% with one value per player and club group (70), driver and other clubs counted equally | 24.3-36.8° | 13.4-36.4° |
| Clips inside the old range | 14% | 35% |

The club matters. The middle hip hinge was 29.0° with a driver (60 clips) and 34.5° with anything else (18 clips).

## Options

| Option | Good | Breaks |
|---|---|---|
| **A. One range from pros measured our way (chosen)** | Same code and same angle for the golfer and the pros | Sits a bit high for a driver and a bit low for an iron |
| B. A range for each club | Pros bend about 5° less at the hips with a driver | The app has to ask for the club, and we have only 9 iron clips |
| C. Knees from the study (19-30°) | Motion capture | Ignores our own measuring error. More than half of our pro clips would fail |
| D. A typical number and no range | Claims the least | Nothing to compare against except one number |

## Decision

Hips 24-37° and knees 12-36°. They're provisional.

They follow the row that counts driver and other clubs equally, because 77% of the clips are drivers. The lower knee edge is a judgment call: 12° instead of 13°, because the plain figure is 12.5° and the edges aren't exact.

81% of the clips are inside on hips, 79% on knees and 64% on both. Those are the same clips we chose the ranges from, so we don't know how many other pros would be inside.

## What this doesn't tell you

- It shows where most of these tour pros were, not what makes a good swing or what needs fixing. Say "typical for tour pros", not "correct".
- We have no amateurs to compare with. They may land in the same range.
- With 78 clips, the edges are uncertain: about 2-3° either way for hips, and more for knees.
- One upload has its own error on top. Two videos of the same pro with the same club differed by 3.7° on hips on average (8 pairs), partly because no two swings are the same.
- The pros were measured on frames marked by hand, but the app picks the frame itself. It found the setup in 76 of the 78 clips. The middle change was only 0.5° on knees, but 6 clips moved by more than 5°, enough to cross an edge.
- Neither the pros' angles nor the golfer's have been checked against motion capture.
- The knee range is wide, partly because of measuring error. Even so, 21% of these clips fall outside it.
- The clips are only 160 x 160 pixels. Shrinking 8 of our own clips to that size moved the angles by about 1° on average, but single knee angles by up to 8°.
- We didn't check the camera's tilt in the clips. One degree of tilt moves hip hinge by about one degree.

## When to look again

When the app knows which club was used, and we have more iron clips. Then B may fit better.
