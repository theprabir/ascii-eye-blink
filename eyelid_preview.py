
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent
IMAGE_PATH = BASE / "input" / "photo.jpg"
OUT = BASE / "frames" / "eyelid_preview"

OUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Photo not found")

H, W = image.shape[:2]

# MediaPipe eye contour indices
EYES = [
    [362, 385, 387, 263, 373, 380],
    [33, 160, 158, 133, 153, 144]
]

mp_mesh = mp.solutions.face_mesh

with mp_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
) as detector:

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = detector.process(rgb)

    if not result.multi_face_landmarks:
        raise RuntimeError("Face not detected")

    lm = result.multi_face_landmarks[0].landmark

    def get_point(index):
        return np.array([
            lm[index].x * W,
            lm[index].y * H
        ], dtype=np.float32)

    def create_preview(level):
        frame = image.copy()

        for indices in EYES:

            # Eye corner and eyelid landmarks
            points = np.array(
                [get_point(i) for i in indices]
            )

            left, upper1, upper2, right, lower2, lower1 = points

            # Work in the eye's local coordinate system
            width = np.linalg.norm(right - left)

            if width < 5:
                continue

            top = (upper1 + upper2) / 2
            bottom = (lower1 + lower2) / 2

            center = (top + bottom) / 2

            # Approximate eye-region rectangle
            radius_x = int(width * 0.65)
            radius_y = int(max(8, np.linalg.norm(bottom - top) * 2))

            cx, cy = center.astype(int)

            x1 = max(0, cx - radius_x)
            x2 = min(W, cx + radius_x)
            y1 = max(0, cy - radius_y)
            y2 = min(H, cy + radius_y)

            roi = frame[y1:y2, x1:x2]

            if roi.size == 0:
                continue

            rh, rw = roi.shape[:2]

            # Experimental skin-tone estimate from
            # the area immediately above the eye.
            sample_y = max(0, int(rh * 0.10))
            sample = roi[sample_y:sample_y + max(2, rh // 10)]

            if sample.size == 0:
                continue

            skin = np.median(
                sample.reshape(-1, 3),
                axis=0
            )

            # Curved mask that moves down as blink progresses
            mask = np.zeros((rh, rw), np.uint8)

            amount = int(level * rh * 0.65)

            for px in range(rw):
                normalized = (px / max(1, rw - 1)) * 2 - 1

                curve = int(
                    rh * 0.22
                    + amount
                    + (normalized ** 2) * rh * 0.12
                )

                curve = np.clip(curve, 0, rh)

                mask[:curve, px] = 255

            mask = cv2.GaussianBlur(mask, (0, 0), 2)

            alpha = mask.astype(np.float32) / 255.0
            alpha = alpha[:, :, None] * 0.75

            fill = np.full_like(roi, skin)

            blended = (
                roi.astype(np.float32) * (1 - alpha)
                + fill.astype(np.float32) * alpha
            )

            frame[y1:y2, x1:x2] = np.clip(
                blended, 0, 255
            ).astype(np.uint8)

        return frame

    levels = [0.0, 0.25, 0.50, 0.75, 1.0]

    for i, level in enumerate(levels):
        preview = create_preview(level)

        path = OUT / f"preview_{i}.png"

        cv2.imwrite(str(path), preview)

        print(f"Saved {path.name}: {level * 100:.0f}%")

print("\nFive preview frames generated.")
