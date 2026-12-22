# 5. Measure arm hang from the shoulder to the wrist

Date: 2026-12-21. Status: accepted.

## Problem

At setup, the arms should hang more or less straight down from the shoulders. Hands far out toward the ball or close to the body don't show in the hip or knee angle, so the report missed them.

## What we measure

The angle between straight down and the line from the near shoulder to the near wrist, in 2D and in pixels like the other angles ([ADR 0001](0001-measure-angles-in-2d-pixels.md)).

- 0° means the hands are right under the shoulder. Positive means they reach toward the ball, and negative means they're closer to the body.
- The ball's side comes from the way the golfer leans (`facing`, [ADR 0004](0004-send-the-setup-picture-in-the-report.md)), so left-handed and right-handed golfers get the same sign.
- The line skips the elbow. A bent elbow doesn't change where the hands are.

## When the wrist is hidden

| Option | Good | Breaks |
|---|---|---|
| **Leave arm hang out (chosen)** | Hips and knees still show | The report can have two or three angles, so the screen has to handle both |
| Reject the video | Always three angles | Throws away two good angles |
| Use MediaPipe's guess | Always three angles | Shows a guess as if it were measured |

The near wrist was visible in all 78 pro clips below and in all 8 of our own clips that could be measured.

## The range

0-15°, and provisional. The idea came from coaching cues. We then ran the app's own code on the same tour pro clips as [ADR 0003](0003-pro-ranges-measured-our-own-way.md):

| | Middle clip | Middle 80% | Inside 0-15° |
|---|---|---|---|
| All 78 clips | 8.8° | 2.4 to 14.8° | 83% |
| Driver (60) | 9.8° | 4.9 to 15.9° | 87% |
| Other clubs (18) | 3.8° | -2.2 to 8.4° | 72% |

## What this doesn't tell you

- It shows what's typical for these pros, not what's correct. The limits in ADR 0003 apply here too.
- One range covers every club. A normal iron setup can be just below 0°, and a normal driver setup just over 15°.
- A tilted phone changes this angle, like hip hinge.
- For someone standing almost straight up, `facing` can be wrong. That would flip the sign.
- Arm hang and hip hinge move together in the pro clips (correlation -0.61). A score that counts both would partly count the same thing twice.

## When to look again

When the app knows which club was used, or when we design a score.
