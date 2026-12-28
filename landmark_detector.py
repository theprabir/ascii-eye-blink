
import cv2
import mediapipe as mp
from pathlib import Path

BASE = Path(__file__).parent
IMAGE_PATH = BASE / "input" / "photo.jpg"
OUTPUT_DIR = BASE / "frames"

OUTPUT_DIR.mkdir(exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Photo not found")

height, width = image.shape[:2]

print(f"Image dimensions: {width} x {height}")

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

with mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
) as detector:

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    if not results.multi_face_landmarks:
        raise RuntimeError("No face detected")

    landmarks = results.multi_face_landmarks[0]

    preview = image.copy()

    radius = max(8, min(width, height) // 150)
    thickness = max(3, radius // 3)

    for name, indices in [
        ("LEFT", LEFT_EYE),
        ("RIGHT", RIGHT_EYE)
    ]:

        points = []

        for index in indices:
            lm = landmarks.landmark[index]

            px = round(lm.x * width)
            py = round(lm.y * height)

            points.append((px, py))

            cv2.circle(
                preview,
                (px, py),
                radius,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                preview,
                str(index),
                (px + radius, py - radius),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # Draw the eye contour
        contour = points[:4] + points[4:][::-1]

        cv2.polylines(
            preview,
            [__import__("numpy").array(contour, dtype="int32")],
            False,
            (255, 0, 0),
            thickness,
            cv2.LINE_AA
        )

        print(f"{name}: {points}")

        # Crop around eye landmarks
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        pad_x = int((max(xs) - min(xs)) * 1.5)
        pad_y = int((max(ys) - min(ys)) * 2.0)

        x1 = max(0, min(xs) - pad_x)
        x2 = min(width, max(xs) + pad_x)
        y1 = max(0, min(ys) - pad_y)
        y2 = min(height, max(ys) + pad_y)

        crop = preview[y1:y2, x1:x2]

        enlarged = cv2.resize(
            crop,
            None,
            fx=4,
            fy=4,
            interpolation=cv2.INTER_CUBIC
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{name.lower()}_landmarks.png"),
            enlarged
        )

    # Resize full preview for easier viewing
    scale = min(1600 / width, 1200 / height, 1.0)

    display = cv2.resize(
        preview,
        None,
        fx=scale,
        fy=scale
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "landmark_preview.jpg"),
        preview
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "landmark_preview_small.jpg"),
        display
    )

    print("\nAll diagnostic images saved!")
