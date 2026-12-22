# 1. Measure setup angles in 2D, in pixels

Date: 2026-12-12. Status: accepted.

## Problem

MediaPipe gives a body point's x as a fraction of the picture's width, and its y as a fraction of the height. We used them as if they were the same unit, so the same golfer got different angles in a portrait and a landscape video. Hips were measured in 2D and knees in 3D, so the two numbers weren't comparable either.

## Options

We measured one frame of one golfer three ways: the full picture, cropped to the golfer, and padded to a square. A good method gives the same answer each time. Values are hip hinge / left knee / right knee, in degrees.

| Method | Full | Cropped | Square |
|---|---|---|---|
| Fractions, 2D (old hips) | 16.6 / 12.8 / 15.3 | 56.2 / 53.2 / 69.5 | 27.9 / 22.5 / 26.9 |
| Fractions, 3D (old knees) | 22.3 / 16.5 / 16.7 | 61.7 / 34.9 / 44.2 | 36.1 / 24.8 / 28.5 |
| **Pixels, 2D (chosen)** | **27.9 / 22.5 / 26.8** | **29.1 / 21.5 / 29.0** | **27.9 / 22.5 / 26.9** |
| Pixels, 3D | 36.0 / 23.9 / 27.8 | 34.7 / 24.6 / 27.6 | 36.1 / 24.8 / 28.5 |
| MediaPipe world 3D | 32.3 / 9.9 / 16.9 | 32.0 / 13.2 / 21.6 | 32.3 / 9.8 / 16.7 |

This shows which methods are **consistent**, not which is **correct**. We have no motion-capture measurement of this golfer.

## Decision

Convert points to pixels and measure every side-view angle in 2D.

- The setup is filmed from the side of the body, so the bend we care about is already visible in the picture.
- 3D adds depth, which MediaPipe has to guess from one camera. A depth error of 0.05 at the knee made a straight leg read 28° of flex.
- 2D is easier to explain and to check against the picture.

Three related choices:

- **Turn the video upright first.** Phones store portrait video sideways with a rotation tag, and our version of OpenCV ignores it by default.
- **Use the knee facing the camera.** The far one is mostly hidden. Averaging them could also make two bad knees look good.
- **Reject the video if a joint we need is hidden or outside the picture.** MediaPipe guesses those instead of leaving them out.

## Research

- [A 2026 study of golf faults](https://arxiv.org/abs/2611.11515) is the closest to this app: MediaPipe and ordinary video, filmed down the line. It corrects x by width / height for the same reason.
- [GolfPose (2024)](https://minghanlee.github.io/papers/ICPR_2024_GolfPose.pdf) found that ordinary pose models struggle with golf. Training on golf swings cut the 3D error from 109.4 to 35.6 mm.
- [OpenCap Monocular (2026)](https://arxiv.org/abs/2603.24733) reached a 4.8° average error from one phone, but was tested on walking, squatting and sit-to-stand, not golf.

We found no study that checks MediaPipe's golf angles against motion capture.

## What still gives wrong answers

- Filming off-angle changes a 2D angle. Videos from the front or back are rejected, but smaller errors aren't noticed.
- The wrong setup frame gives correct angles for the wrong moment ([how we find it](0002-find-the-setup-from-the-last-swing.md)).
- The pro ranges are provisional. They show what's typical in 78 clips of tour pros, not what's correct ([where they come from](0003-pro-ranges-measured-our-own-way.md)).

## When to look again

When we analyze the full swing. Shoulder and hip rotation happen toward and away from the camera, so 2D can't measure them.
