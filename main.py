"""ASCII Eye Blink - turn a photograph into a blinking ASCII animation.

Usage:
    python main.py            Generate frames and GIF, then open the preview.
    python main.py --preview  Open the preview with the frames in output/.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageTk


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = BASE_DIR / "input" / "photo.jpg"
OUTPUT_DIR = BASE_DIR / "output"
GIF_FILENAME = "ascii_blink.gif"

COLUMNS = 450
FONT_SIZE = 11
FONT_CANDIDATES = ("consola.ttf", "cour.ttf")

CHARS = (
    " .'`^\",:;Il!i~+_-?][}{1)(|/"
    "tfjrxnuvczXYUJCLQ0OZmwqpdbkhao"
    "*#MW&8%B@$"
)

BACKGROUND = (8, 8, 8)

BLINK_LEVELS = [
    0.0, 0.15, 0.35, 0.60, 0.85,
    1.0,
    0.85, 0.60, 0.35, 0.15, 0.0
]

FRAME_DURATIONS = [
    450, 85, 85, 85, 100,
    180,
    100, 85, 85, 85, 450
]

EYES = [
    [362, 385, 387, 263, 373, 380],
    [33, 160, 158, 133, 153, 144]
]

GIF_MAX_WIDTH = 1800
PREVIEW_MAX_WIDTH = 1800


# ============================================================
# FONT AND IMAGE HELPERS
# ============================================================

def load_font(font_size=FONT_SIZE):
    """Load a monospace font, with safe fallbacks."""
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass
class AsciiBase:
    """ASCII grid and colours shared by all blink frames."""
    columns: int
    rows: int
    cell_width: float
    cell_height: int
    font: object
    base_ascii: object
    color_grid: object
    image_rgb: object


# ============================================================
# IMAGE PROCESSING
# ============================================================

def prepare_base(image_bgr, columns, font):
    """Convert the photograph into an ASCII grid and colour grid."""
    import cv2
    import numpy as np

    height, width = image_bgr.shape[:2]

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    cell_width = font.getlength("M")
    bbox = font.getbbox("M")
    cell_height = bbox[3] - bbox[1] + 2

    rows = max(
        1,
        round(
            (height / width)
            * columns
            * cell_width / cell_height
        )
    )

    print(f"Original resolution: {width} x {height}")
    print(f"ASCII resolution: {columns} x {rows}")

    print("Enhancing photograph...")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    enhanced = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)

    small_gray = cv2.resize(
        enhanced,
        (columns, rows),
        interpolation=cv2.INTER_AREA
    )

    small_rgb = cv2.resize(
        image_rgb,
        (columns, rows),
        interpolation=cv2.INTER_AREA
    )

    color_image = Image.fromarray(small_rgb)
    color_image = ImageEnhance.Color(color_image).enhance(1.08)
    color_image = ImageEnhance.Brightness(color_image).enhance(1.04)
    small_rgb = np.array(color_image)

    color_grid = small_rgb.astype(np.uint8)

    char_indices = (
        small_gray.astype(np.float32)
        / 255
        * (len(CHARS) - 1)
    ).astype(np.int32)

    base_ascii = np.array([
        [CHARS[index] for index in row]
        for row in char_indices
    ])

    print("Image processing complete.")

    return AsciiBase(
        columns=columns,
        rows=rows,
        cell_width=cell_width,
        cell_height=cell_height,
        font=font,
        base_ascii=base_ascii,
        color_grid=color_grid,
        image_rgb=image_rgb,
    )


def detect_eye_geometry(image_rgb, columns, rows):
    """Detect eye landmarks with MediaPipe and map them to ASCII grid cells."""
    import mediapipe as mp
    import numpy as np

    print("Detecting eye landmarks...")

    mp_mesh = mp.solutions.face_mesh

    with mp_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as detector:

        result = detector.process(image_rgb)

        if not result.multi_face_landmarks:
            raise RuntimeError(
                "No face detected in the photograph. "
                "Try a clear, front-facing photo where the eyes are visible."
            )

        landmarks = result.multi_face_landmarks[0].landmark

    def get_ascii_point(index):
        lm = landmarks[index]
        return np.array(
            [lm.x * columns, lm.y * rows],
            dtype=np.float32
        )

    return [
        [get_ascii_point(i) for i in indices]
        for indices in EYES
    ]


# ============================================================
# BLINK FRAME GENERATION
# ============================================================

def make_ascii_frame(base, eye_geometry, level):
    """Build the character and colour grids for one blink level."""
    import numpy as np

    columns = base.columns
    rows = base.rows

    chars = base.base_ascii.copy()
    colors = base.color_grid.copy()

    for points in eye_geometry:

        left = points[0]
        right = points[3]

        upper = np.array([
            points[0], points[1], points[2], points[3]
        ])
        lower = np.array([
            points[0], points[5], points[4], points[3]
        ])

        upper = upper[np.argsort(upper[:, 0])]
        lower = lower[np.argsort(lower[:, 0])]

        start_x = max(0, int(np.ceil(left[0])))
        end_x = min(columns - 1, int(np.floor(right[0])))

        for col in range(start_x, end_x + 1):

            top_y = np.interp(col, upper[:, 0], upper[:, 1])
            bottom_y = np.interp(col, lower[:, 0], lower[:, 1])

            if bottom_y < top_y:
                top_y, bottom_y = bottom_y, top_y

            lid_y = top_y + level * (bottom_y - top_y)

            sample_row = int(np.clip(top_y - 2, 0, rows - 1))

            skin_color = colors[sample_row, col].copy()
            skin_char = chars[sample_row, col]

            for row in range(
                max(0, int(np.ceil(top_y))),
                min(rows, int(np.floor(lid_y)) + 1)
            ):
                chars[row, col] = skin_char
                colors[row, col] = skin_color

            if level > 0.05:

                lid_row = int(round(lid_y))

                if 0 <= lid_row < rows:
                    chars[lid_row, col] = "_" if level > 0.85 else "-"
                    colors[lid_row, col] = (
                        skin_color.astype(np.float32) * 0.78
                    ).clip(0, 255).astype(np.uint8)

    return chars, colors


def render_ascii(chars, colors, base):
    """Draw the character and colour grids into a PIL image."""
    output_width = math.ceil(base.columns * base.cell_width)
    output_height = math.ceil(base.rows * base.cell_height)

    canvas = Image.new("RGB", (output_width, output_height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)

    cell_width = base.cell_width
    cell_height = base.cell_height
    font = base.font

    for row in range(base.rows):

        y = round(row * cell_height)

        for col in range(base.columns):

            char = chars[row, col]

            if char == " ":
                continue

            x = round(col * cell_width)
            color = tuple(int(v) for v in colors[row, col])

            draw.text((x, y), char, fill=color, font=font)

    return canvas


# ============================================================
# GIF EXPORT
# ============================================================

def export_gif(rendered_frames, gif_path, durations):
    """Export the rendered frames as an animated GIF."""
    print("Exporting GIF...")

    gif_frames = []

    for frame in rendered_frames:

        if frame.width > GIF_MAX_WIDTH:
            ratio = GIF_MAX_WIDTH / frame.width
            new_size = (GIF_MAX_WIDTH, round(frame.height * ratio))
            frame = frame.resize(new_size, Image.Resampling.LANCZOS)

        # Convert to adaptive palette for smaller GIF files
        frame = frame.convert("RGB").quantize(
            colors=256,
            method=Image.Quantize.MEDIANCUT
        )

        gif_frames.append(frame)

    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
        disposal=2
    )

    return gif_path


# ============================================================
# FULL PIPELINE
# ============================================================

def generate_animation(image_path=IMAGE_PATH, output_dir=OUTPUT_DIR):
    """Run the complete pipeline and return (frames, gif_path)."""
    import cv2

    image_path = Path(image_path)
    output_dir = Path(output_dir)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Cannot find photograph: {image_path}\n"
            "Place a photo at input/photo.jpg or change IMAGE_PATH in main.py."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading photograph...")

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise FileNotFoundError(
            f"Cannot read photograph: {image_path}\n"
            "Make sure the file is a valid image (JPG or PNG)."
        )

    font = load_font()

    base = prepare_base(image_bgr, COLUMNS, font)
    eye_geometry = detect_eye_geometry(base.image_rgb, base.columns, base.rows)

    print("Blink system ready.")
    print("Generating ASCII animation...")

    rendered_frames = []

    for i, level in enumerate(BLINK_LEVELS):

        chars, colors = make_ascii_frame(base, eye_geometry, level)

        ascii_text = "\n".join(
            "".join(row) for row in chars
        )

        (output_dir / f"frame_{i:02d}.txt").write_text(
            ascii_text,
            encoding="utf-8"
        )

        rendered = render_ascii(chars, colors, base)
        rendered.save(output_dir / f"frame_{i:02d}.png")
        rendered_frames.append(rendered)

        print(f"Frame {i + 1}/{len(BLINK_LEVELS)} - {level:.0%} blink")

    gif_path = export_gif(
        rendered_frames,
        output_dir / GIF_FILENAME,
        FRAME_DURATIONS
    )

    return rendered_frames, gif_path


# ============================================================
# LOAD GENERATED FRAMES (PREVIEW MODE)
# ============================================================

def load_generated_frames(output_dir=OUTPUT_DIR):
    """Load the frame PNG files already present in output/."""
    output_dir = Path(output_dir)

    paths = sorted(output_dir.glob("frame_[0-9][0-9].png"))

    if not paths:
        raise FileNotFoundError(
            f"No generated frames found in: {output_dir}\n"
            "Run 'python main.py' first to generate the frames and GIF."
        )

    frames = []

    for path in paths:
        with Image.open(path) as frame:
            frames.append(frame.convert("RGB"))

    return frames


# ============================================================
# INTERACTIVE PREVIEW
# ============================================================

class ASCIIViewer:
    """Tkinter preview with preloaded, pre-scaled frames.

    The preview resizes each frame once per zoom level and keeps the
    resulting PhotoImage objects in a cache. Playback only swaps cached
    images, so the Tkinter main thread stays responsive and the timing
    matches the GIF frame durations.
    """

    def __init__(self, root, frames, durations):
        self.root = root
        self.source_frames = [self._prepare_source(f) for f in frames]
        self.durations = [max(1, int(d)) for d in durations]

        self.index = 0
        self.playing = True
        self.zoom = 0.35

        self._photo_cache = {}
        self._cache_key = None
        self._image_item = None
        self._after_id = None
        self._next_frame_time = 0.0
        self._slider_lock = False

        self.root.title("ASCII Eye Blink")
        self.root.geometry("1200x850")
        self.root.minsize(700, 500)
        self.root.configure(bg="#101713")

        self.build_interface()

        self.root.bind("<space>", lambda e: self.toggle_play())
        self.root.bind("<Left>", lambda e: self.previous_frame())
        self.root.bind("<Right>", lambda e: self.next_frame())
        self.root.bind("<plus>", lambda e: self.zoom_by(1.2))
        self.root.bind("<equal>", lambda e: self.zoom_by(1.2))
        self.root.bind("<minus>", lambda e: self.zoom_by(0.8))
        self.root.bind("<KP_Add>", lambda e: self.zoom_by(1.2))
        self.root.bind("<KP_Subtract>", lambda e: self.zoom_by(0.8))
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.root.after(100, self._start)

    # --------------------------------------------------------
    # PRELOAD
    # --------------------------------------------------------

    @staticmethod
    def _prepare_source(frame):
        """Shrink the source frame once with a fast box filter.

        reduce() is an integer-factor box filter: fast and clean for
        downscaling. The cached display frames are then resized from
        these smaller sources, which keeps zoom changes quick.
        """
        if frame.width > PREVIEW_MAX_WIDTH:
            factor = math.ceil(frame.width / PREVIEW_MAX_WIDTH)
            return frame.reduce(factor)
        return frame

    def _duration(self, index):
        if index < len(self.durations):
            return self.durations[index]
        return 100

    def _start(self):
        self.root.update_idletasks()
        self.fit_image()
        self._reset_timing()
        if self.playing:
            self._schedule_animation()

    # --------------------------------------------------------
    # INTERFACE
    # --------------------------------------------------------

    def build_interface(self):

        header = tk.Frame(self.root, bg="#101713")
        header.pack(fill="x", padx=15, pady=10)

        tk.Label(
            header,
            text="ASCII Eye Blink",
            font=("Consolas", 19, "bold"),
            fg="#70E49B",
            bg="#101713"
        ).pack(side="left")

        tk.Label(
            header,
            text=" // INTERACTIVE PREVIEW",
            font=("Consolas", 10),
            fg="#718C79",
            bg="#101713"
        ).pack(side="left", pady=7)

        self.status = tk.Label(
            header,
            text="READY",
            font=("Consolas", 10),
            fg="#70E49B",
            bg="#101713"
        )
        self.status.pack(side="right")

        main = tk.Frame(self.root, bg="#080D0A")
        main.pack(fill="both", expand=True, padx=15)

        self.canvas = tk.Canvas(
            main,
            bg="#080D0A",
            highlightthickness=1,
            highlightbackground="#294332"
        )
        self.canvas.pack(side="left", fill="both", expand=True)

        vertical = tk.Scrollbar(
            main,
            orient="vertical",
            command=self.canvas.yview
        )
        vertical.pack(side="right", fill="y")

        horizontal = tk.Scrollbar(
            self.root,
            orient="horizontal",
            command=self.canvas.xview
        )
        horizontal.pack(fill="x", padx=15)

        self.canvas.configure(
            xscrollcommand=horizontal.set,
            yscrollcommand=vertical.set
        )

        self.canvas.bind("<MouseWheel>", self.mouse_zoom)
        self.canvas.bind("<ButtonPress-1>", self.start_pan)
        self.canvas.bind("<B1-Motion>", self.pan)

        controls = tk.Frame(self.root, bg="#101713")
        controls.pack(fill="x", padx=15, pady=12)

        self.make_button(controls, "|<", self.previous_frame)

        self.play_button = self.make_button(
            controls,
            "PAUSE",
            self.toggle_play
        )

        self.make_button(controls, ">|", self.next_frame)
        self.make_button(controls, "-", lambda: self.zoom_by(0.8))
        self.make_button(controls, "+", lambda: self.zoom_by(1.2))
        self.make_button(controls, "FIT", self.fit_image)
        self.make_button(controls, "RESET", self.reset_zoom)

        self.frame_label = tk.Label(
            controls,
            text="FRAME 01",
            font=("Consolas", 10),
            fg="#70E49B",
            bg="#101713"
        )
        self.frame_label.pack(side="right", padx=10)

        timeline = tk.Frame(self.root, bg="#101713")
        timeline.pack(fill="x", padx=20, pady=(0, 12))

        self.slider = tk.Scale(
            timeline,
            from_=0,
            to=len(self.source_frames) - 1,
            orient="horizontal",
            showvalue=False,
            resolution=1,
            bg="#101713",
            fg="#70E49B",
            troughcolor="#294332",
            highlightthickness=0,
            activebackground="#70E49B",
            command=self.slider_changed
        )
        self.slider.pack(fill="x")

        tk.Label(
            self.root,
            text=(
                "SPACE: Play/Pause    "
                "LEFT/RIGHT: Frame    "
                "SCROLL: Zoom    "
                "DRAG: Pan"
            ),
            font=("Consolas", 9),
            fg="#718C79",
            bg="#101713"
        ).pack(pady=(0, 12))

    def make_button(self, parent, label, command):

        button = tk.Button(
            parent,
            text=label,
            command=command,
            bg="#1B3023",
            fg="#9BF0B4",
            activebackground="#31543A",
            activeforeground="white",
            relief="flat",
            font=("Consolas", 10, "bold"),
            padx=12,
            pady=7,
            cursor="hand2"
        )
        button.pack(side="left", padx=4)
        return button

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    def _ensure_cache(self):
        """Resize every frame once for the current zoom and cache photos."""
        key = round(self.zoom, 6)

        if self._cache_key == key and self._photo_cache:
            return

        first = self.source_frames[0]
        width = max(1, int(first.width * self.zoom))
        height = max(1, int(first.height * self.zoom))

        cache = {}

        for i, frame in enumerate(self.source_frames):
            if frame.size != (width, height):
                frame = frame.resize(
                    (width, height),
                    Image.Resampling.LANCZOS
                )
            cache[i] = ImageTk.PhotoImage(frame)

        self._photo_cache = cache
        self._cache_key = key

        self.canvas.configure(scrollregion=(0, 0, width, height))

    def show_frame(self):
        """Show the current frame from the preloaded cache."""
        self._ensure_cache()

        photo = self._photo_cache[self.index]

        if self._image_item is None:
            self._image_item = self.canvas.create_image(
                0, 0,
                anchor="nw",
                image=photo
            )
        else:
            self.canvas.itemconfigure(self._image_item, image=photo)

        self.frame_label.config(
            text=(
                f"FRAME {self.index + 1:02d} "
                f"/ {len(self.source_frames)}"
            )
        )

        self._slider_lock = True
        try:
            self.slider.set(self.index)
        finally:
            self._slider_lock = False

        self.status.config(text=f"ZOOM {self.zoom * 100:.0f}%")

    # --------------------------------------------------------
    # PLAYBACK
    # --------------------------------------------------------

    def _reset_timing(self):
        self._next_frame_time = (
            time.perf_counter()
            + self._duration(self.index) / 1000.0
        )

    def _schedule_animation(self):
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

        delay = self._duration(self.index)
        self._after_id = self.root.after(delay, self._animate)

    def _resync_animation(self):
        """Restart the clock after manual navigation or resume."""
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

        if self.playing:
            self._reset_timing()
            self._schedule_animation()

    def _animate(self):
        self._after_id = None

        if not self.playing:
            return

        now = time.perf_counter()

        if now >= self._next_frame_time:
            # Advance on the schedule; skip frames if the UI was busy.
            while now >= self._next_frame_time:
                self.index = (
                    self.index + 1
                ) % len(self.source_frames)
                self._next_frame_time += (
                    self._duration(self.index) / 1000.0
                )
            self.show_frame()

        remaining = self._next_frame_time - time.perf_counter()
        delay = max(1, int(round(remaining * 1000)))
        self._after_id = self.root.after(delay, self._animate)

    def toggle_play(self):
        self.playing = not self.playing
        self.play_button.config(
            text="PAUSE" if self.playing else "PLAY"
        )

        if self.playing:
            self._resync_animation()
        else:
            if self._after_id is not None:
                self.root.after_cancel(self._after_id)
                self._after_id = None

    def previous_frame(self):
        self.index = (
            self.index - 1
        ) % len(self.source_frames)
        self.show_frame()
        self._resync_animation()

    def next_frame(self):
        self.index = (
            self.index + 1
        ) % len(self.source_frames)
        self.show_frame()
        self._resync_animation()

    def slider_changed(self, value):
        if self._slider_lock:
            return

        index = int(float(value))

        # Tk also calls this callback after slider.set() in show_frame.
        if index == self.index:
            return

        self.index = index
        self.show_frame()
        self._resync_animation()

    # --------------------------------------------------------
    # ZOOM
    # --------------------------------------------------------

    def zoom_by(self, factor):
        self.zoom = max(0.08, min(3.0, self.zoom * factor))
        self.show_frame()

    def mouse_zoom(self, event):
        if event.delta > 0:
            self.zoom_by(1.2)
        else:
            self.zoom_by(0.8)

    def fit_image(self):
        self.root.update_idletasks()

        frame = self.source_frames[0]

        available_width = max(100, self.canvas.winfo_width() - 30)
        available_height = max(100, self.canvas.winfo_height() - 30)

        scale_x = available_width / frame.width
        scale_y = available_height / frame.height

        new_zoom = max(0.08, min(scale_x, scale_y, 1.0))

        self.zoom = new_zoom
        self.show_frame()

    def reset_zoom(self):
        self.zoom = 0.35
        self.show_frame()

    # --------------------------------------------------------
    # PAN
    # --------------------------------------------------------

    def start_pan(self, event):
        self.canvas.scan_mark(event.x, event.y)

    def pan(self, event):
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    # --------------------------------------------------------
    # CLEAN EXIT
    # --------------------------------------------------------

    def close(self):
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self.root.destroy()


def launch_preview(frames):
    """Open the interactive Tkinter preview for the given frames."""
    root = tk.Tk()
    ASCIIViewer(root, frames, FRAME_DURATIONS)
    root.mainloop()


# ============================================================
# COMMAND LINE ENTRY POINT
# ============================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "ASCII Eye Blink - turn a photograph into a blinking "
            "ASCII animation and preview it."
        ),
        epilog=(
            "Examples:\n"
            "  python main.py            "
            "Generate frames and GIF, then open the preview.\n"
            "  python main.py --preview  "
            "Open the preview using frames already in output/."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--preview",
        action="store_true",
        help=(
            "preview only: load existing frames from output/ and do not "
            "reload the photo or regenerate anything"
        )
    )

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.preview:
        try:
            frames = load_generated_frames(OUTPUT_DIR)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(f"Loaded {len(frames)} generated frames from: {OUTPUT_DIR}")
    else:
        try:
            frames, gif_path = generate_animation(IMAGE_PATH, OUTPUT_DIR)
        except ImportError as exc:
            print(
                f"Error: missing dependency: {exc}\n"
                "Install all dependencies with: pip install -r requirements.txt",
                file=sys.stderr
            )
            return 1
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(f"GIF saved: {gif_path}")

    print("Opening interactive preview...")
    launch_preview(frames)
    print("Viewer closed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
