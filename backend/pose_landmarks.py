import cv2
import mediapipe as mp
import numpy as np

from video import open_video

LANDMARK_NAMES = {
    0: "Nose",
    1: "Left Eye Inner",
    2: "Left Eye",
    3: "Left Eye Outer",
    4: "Right Eye Inner",
    5: "Right Eye",
    6: "Right Eye Outer",
    7: "Left Ear",
    8: "Right Ear",
    9: "Mouth Left",
    10: "Mouth Right",
    11: "Left Shoulder",
    12: "Right Shoulder",
    13: "Left Elbow",
    14: "Right Elbow",
    15: "Left Wrist",
    16: "Right Wrist",
    17: "Left Pinky",
    18: "Right Pinky",
    19: "Left Index Finger",
    20: "Right Index Finger",
    21: "Left Thumb",
    22: "Right Thumb",
    23: "Left Hip",
    24: "Right Hip",
    25: "Left Knee",
    26: "Right Knee",
    27: "Left Ankle",
    28: "Right Ankle",
    29: "Left Heel",
    30: "Right Heel",
    31: "Left Foot",
    32: "Right Foot",
}

# A joint scoring lower than this is probably hidden. In a clear side view the near leg scores above 0.9.
MIN_VISIBILITY = 0.5

# Provisional: the studies behind these measure the body differently than we do.
# Pro reference ranges (degrees) — based on PGA tour biomechanics data
# Sources: TPI (Titleist Performance Institute), PGA teaching standards
KNEE_FLEX_RANGE = (15, 25)  # Rory/Tiger both ~15-20° at address
# Forward bend from vertical; pros average about 40 (GOLFTEC; JSSM 2018 study of 11 KPGA pros)
HIP_HINGE_RANGE = (35, 45)


class PoseLandmarkExtractor:
    def __init__(self, video_path: str):
        self.video_path = video_path
        self._mp_pose = mp.solutions.pose
        self._landmarks: dict[str, dict[str, float]] | None = None
        self._frame_size = (0, 0)

    def extract_landmarks(self, frame_number: int = 0) -> dict | None:
        """
        Extract pose landmarks from a specific frame in the video.
        Returns a dict mapping real body part names to (x, y, z, visibility).
        x and y are normalized [0, 1]; z is depth relative to hips.
        """
        cap = open_video(self.video_path)
        if not cap.isOpened():
            print(f"Could not open video: {self.video_path}")
            return None

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            print(f"Could not read frame {frame_number}.")
            return None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        with self._mp_pose.Pose(static_image_mode=True) as pose:
            results = pose.process(frame_rgb)

        if not results.pose_landmarks:
            print("No pose detected in frame.")
            return None

        landmarks = {}
        for idx, lm in enumerate(results.pose_landmarks.landmark):
            name = LANDMARK_NAMES.get(idx, f"Landmark {idx}")
            landmarks[name] = {
                "x": lm.x,
                "y": lm.y,
                "z": lm.z,
                "visibility": lm.visibility,
            }

        self._landmarks = landmarks
        self._frame_size = (frame.shape[1], frame.shape[0])
        return landmarks

    def _get_point(self, name: str) -> np.ndarray | None:
        """Returns (x, y) in pixels.

        MediaPipe gives x as a fraction of the width and y as a fraction of the height. Those are different units
        unless the video is square, so an angle between them would change with the video's shape.
        """
        if not self._landmarks or name not in self._landmarks:
            return None
        lm = self._landmarks[name]
        width, height = self._frame_size
        return np.array([lm["x"] * width, lm["y"] * height])

    def near_side(self) -> str:
        """The side facing the camera, "Left" or "Right". Its leg hides the other one, so MediaPipe sees it better."""
        return max(("Left", "Right"), key=self._leg_visibility)

    def _leg_visibility(self, side: str) -> float:
        landmarks = self._landmarks or {}
        return min(landmarks[f"{side} {joint}"]["visibility"] for joint in ("Hip", "Knee", "Ankle"))

    def sees_body(self) -> bool:
        """Whether every joint we measure is really in the picture. MediaPipe guesses the ones it can't see."""
        landmarks = self._landmarks or {}
        side = self.near_side()
        joints = ("Left Shoulder", "Right Shoulder", "Left Hip", "Right Hip", f"{side} Knee", f"{side} Ankle")
        return all(
            landmarks[j]["visibility"] >= MIN_VISIBILITY and 0 <= landmarks[j]["x"] <= 1 and 0 <= landmarks[j]["y"] <= 1
            for j in joints
        )

    def get_joint_angle(self, a: str, joint: str, b: str) -> float | None:
        """
        Angle in degrees at `joint` between the vectors joint->a and joint->b, as seen in the picture.
        Straight line = 180°, fully bent = 0°.
        """
        pa = self._get_point(a)
        pj = self._get_point(joint)
        pb = self._get_point(b)

        if pa is None or pj is None or pb is None:
            return None

        v1 = pa - pj
        v2 = pb - pj
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))

    def check_knee_flex(self) -> dict:
        """
        Knee flex at address. Measured as 180° minus the hip-knee-ankle angle.
        """
        left_angle = self.get_joint_angle("Left Hip", "Left Knee", "Left Ankle")
        right_angle = self.get_joint_angle("Right Hip", "Right Knee", "Right Ankle")

        left_flex = round(180 - left_angle, 1) if left_angle is not None else None
        right_flex = round(180 - right_angle, 1) if right_angle is not None else None

        return {
            "near_side": self.near_side().lower(),
            "left_knee_flex_deg": left_flex,
            "right_knee_flex_deg": right_flex,
        }

    def check_hip_hinge(self) -> dict:
        """
        Forward bend / hip hinge. Measures the angle of the torso from vertical in the picture,
        so it is only right when filmed from the golfer's trail side, with the camera pointing at the target.
        """
        lh2 = self._get_point("Left Hip")
        rh2 = self._get_point("Right Hip")
        ls2 = self._get_point("Left Shoulder")
        rs2 = self._get_point("Right Shoulder")

        if lh2 is None or rh2 is None or ls2 is None or rs2 is None:
            return {"forward_bend_deg": None}

        mid_hip = (lh2 + rh2) / 2
        mid_shoulder = (ls2 + rs2) / 2
        torso_vec = mid_shoulder - mid_hip

        vertical = np.array([0.0, -1.0])  # upward in image y-coords
        cos_angle = np.dot(torso_vec, vertical) / (np.linalg.norm(torso_vec) * np.linalg.norm(vertical))
        forward_bend = round(float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))), 1)

        return {"forward_bend_deg": forward_bend}

    def analyze_stance(self, frame_number: int = 0) -> dict:
        """
        Run all stance checks on a single frame and return a full report.
        Call this instead of extract_landmarks() + individual checks manually.
        """
        landmarks = self.extract_landmarks(frame_number)
        if landmarks is None:
            return {"error": "No pose detected — check video path and frame number."}
        if not self.sees_body():
            return {"error": "Part of the body is hidden or out of frame."}

        return {
            "knee_flex": self.check_knee_flex(),
            "hip_hinge": self.check_hip_hinge(),
        }
