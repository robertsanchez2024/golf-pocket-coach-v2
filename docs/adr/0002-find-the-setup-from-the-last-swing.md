# 2. Find the setup from the last swing

Date: 2026-12-12. Status: accepted.

## Problem

We measure one frame, so it has to be the right one. We used to compare whole pictures and take the stillest moment before the first big change. Grass and camera movement hid a small golfer, walking looked like a swing, and a practice swing would have been judged instead of the real one.

## Options

| Option | Why not, or why |
|---|---|
| Improve the picture comparison | It did badly even on small clips already cropped to the golfer, and can't tell a swing from walking |
| Train our own model | Probably the most accurate, but far more work, and it needs data we're allowed to use |
| **Follow the golfer's hands (chosen)** | A swing has a shape: hands go up, down, and up again. Walking doesn't |

To choose between several swings, we also looked at finding the ball (tiny, often hidden, and a range has many), listening for the hit (needs another tool, and some videos are silent), and asking the user (needs a screen we don't have yet).

## Decision

Follow the hands through the video, find the last swing, and step back to just before the hands started moving. People practice first and then hit, so the last swing is usually the real one. A single swing is measured with or without a ball. Every time is compared with the golfer's own backswing, so slow motion works too.

## Results

Each clip has its setup marked by hand, from [GolfDB](https://github.com/wmcnally/golfdb). We chose the settings on the first 50 clips only. Right means between 1 second before the mark and 10% of the way into the backswing.

"First version" is the method as chosen. "After review" adds the fixes from the first code review.

| Right moment | Before | First version | After review |
|---|---|---|---|
| 50 clips used for choosing settings | 17 | 45 | 45 |
| 50 other clips | 18 | 40 | 43 |
| 9 videos of our own, checked by eye | 4 | 9 | 9 |

We joined 34 pairs of the other clips to imitate a practice swing and then a real one. The first version was right in 29, late in 3, and picked the first swing in 2. After review: right in 31, late in 1, first swing in 2.

40 is the fairer number for the other clips. The review fixes were tested on them, so they no longer count as unseen. The 3 extra right answers all come from one fix: stepping back from the backswing in frames instead of in looks, because looks are missing wherever nobody was found. With only that fix undone, the scores go back to 40 and 29.

## What still gives wrong answers

- A full practice swing after the real one is measured instead. Lowering and raising the hands twice after the finish can look like one.
- A quick half backswing just before the real swing can be taken for the swing, and then the real backswing looks like its finish. Example: hands start back, return low for about 4 looks, then the real swing starts. The setup picked is the one before the rehearsal.
- If the body isn't found for a few looks during the backswing, the pick can land in the backswing. The smoothing treats the looks on either side of the gap as neighbors.
- Slow motion is weakest: 4 of 10 were a bit late in the first version, 2 of 10 after review.
- With two golfers side by side, it usually finds no swing.

## When to look again

When the results screen can say "swing 2 of 2" and let the user choose, or when we have real videos of a practice swing followed by a hit.
