
import cv2
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
IMAGE_PATH = BASE_DIR / "input" / "photo.jpg"

# Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Could not load input/photo.jpg")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Load OpenCV's built-in face and eye detectors
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

# Detect face
faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(80, 80)
)

if len(faces) == 0:
    raise RuntimeError("No face detected. Try another photograph.")

# Select the largest detected face
x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

# Detect eyes within the face
face_gray = gray[y:y+h, x:x+w]

eyes = eye_detector.detectMultiScale(
    face_gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(15, 15)
)

print(f"Face detected: x={x}, y={y}, width={w}, height={h}")
print(f"Eyes detected: {len(eyes)}")

# Draw detection rectangles for inspection
preview = image.copy()

cv2.rectangle(
    preview, (x, y), (x+w, y+h), (0, 255, 0), 2
)

for ex, ey, ew, eh in eyes:
    cv2.rectangle(
        preview,
        (x+ex, y+ey),
        (x+ex+ew, y+ey+eh),
        (255, 0, 0),
        2
    )

# Save preview
output_path = BASE_DIR / "frames" / "detection_preview.jpg"
cv2.imwrite(str(output_path), preview)

print(f"Preview saved to: {output_path}")

# Display preview
cv2.imshow("Face and Eye Detection", preview)
cv2.waitKey(0)
cv2.destroyAllWindows()
