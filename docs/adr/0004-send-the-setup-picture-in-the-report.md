# 4. Send the setup picture and the joints in the report

Date: 2026-12-21. Status: accepted.

## Problem

The report only had two angles. If we pick the wrong moment or misplace a joint, the numbers still look normal, so the golfer can't tell. We want to show them their own setup with the measured lines on it, and later a drawn figure that stands like them. Both need to know where the joints are, and the first also needs the picture.

## Where the picture comes from

| Option | Good | Bad |
|---|---|---|
| **In the report, as a data URL (chosen)** | It's exactly the picture we measured. One request, and nothing new to store | A bigger report. The picture can't be cached or loaded separately |
| Its own URL on the server | Small report, can be cached | Another file to store and delete, and another route that has to protect a picture of a person |
| The browser takes it from the video on the phone | Nothing to send | Jumping to a time can land on a different frame, so the lines would miss the body. Some browsers can't show iPhone video at all |

At 1080 pixels on the longest side and JPEG quality 80, the whole report was 43 to 224 KB on eight real clips. The videos are many MB, so the wait barely changes.

## Joints

- They're in pixels of the picture we send, not of the video, so they can be drawn on it as they are.
- They're grouped by the side facing the camera (`near`) and the other one (`far`), because that's what decides what we can see and what we measure.
- MediaPipe guesses the joints it can't see. We send those as `null`, so nobody draws a guess as if it were real. On five of those clips, the near elbow and wrist scored 0.84 or higher for visibility, and the far ones 0.12 or lower. Our limit is 0.5.
- `facing` comes from the lean: at setup, the shoulders are closer to the ball than the hips. Someone standing straight up counts as facing right, and with very little lean it can be wrong. It matched the direction of the near wrist on eight real clips and their mirrored copies.

## When to look again

When we save reports in a database. Then the picture should be its own file with its own URL, so listing old reports doesn't load every picture.
