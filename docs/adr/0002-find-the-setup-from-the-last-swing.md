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

| Right moment | Before | Now |
|---|---|---|
| 50 clips used for choosing settings | 17 | 45 |
| 50 other clips | 18 | 40 |
| 9 videos of our own, checked by eye | 4 | 9 |

We joined 34 pairs of clips to imitate a practice swing and then a real one. It was right in 29, late in 3, and picked the first swing in 2.

A review then found that raising a hand soon after the finish could be mistaken for another swing. After fixing that, the second row is 43, but 40 is the fairer number, because those clips had been used by then.

## What still gives wrong answers

- A full practice swing after the real one is measured instead. Lowering and raising the hands twice after the finish can look like one.
- Slow motion is weakest: 4 of 10 were a bit late.
- With two golfers side by side, it usually finds no swing.

## When to look again

When the results screen can say "swing 2 of 2" and let the user choose, or when we have real videos of a practice swing followed by a hit.
