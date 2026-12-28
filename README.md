# ASCII Eye Blink

Just an unimportant little repository I created to animate the eyes in a photograph. It originally started as an attempt to animate my girlfriend's photo. Things escalated, and now we have an entire ASCII animation pipeline.

ASCII Eye Blink turns one photograph into colourful ASCII art, finds the eyes with MediaPipe, and simulates a blink. It exports the result as an animated GIF and shows it in an interactive desktop preview. Everything runs locally. Your photo never leaves your computer.

## Preview

Exported blink animation:

![ASCII Eye Blink demo GIF](docs/demo_gif.gif)

Desktop preview window:

![ASCII Eye Blink preview window](docs/preview_window.png)

In the preview: **Space** plays or pauses, **Left/Right** steps frames, the **mouse wheel** zooms, and **drag** pans.

## Features

- Colourful ASCII art from a single photograph.
- Eye detection with MediaPipe Face Mesh landmarks.
- Smooth blink animation: open, closing, closed, opening, open.
- Exports PNG frames, plain-text ASCII frames, and an animated GIF.
- Interactive preview with playback, zoom, pan and a frame slider.
- Two modes: full generation, or preview of existing files only.
- Fully local. No uploads and no network calls.

## Requirements

- Python 3.9 - 3.12 (tested with 3.11.9)
- Tkinter (included with the standard Windows Python installer)
- Dependencies from `requirements.txt`: `mediapipe==0.10.21`, `opencv-contrib-python==4.11.0.86`, `numpy==1.26.4`, `pillow==13.0.0`

Do not install `opencv-python` together with `opencv-contrib-python`. MediaPipe needs `opencv-contrib-python`, and two OpenCV copies conflict.

## Installation (Windows PowerShell)

```powershell
git clone https://github.com/theprabir/ascii-eye-blink.git

cd ascii-eye-blink

python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same window, then activate again.

## Input Photograph

Place your photo at:

```text
input/photo.jpg
```

Use a clear, front-facing photo with both eyes visible. To use another file, change `IMAGE_PATH` near the top of `main.py`. The `input/` folder is ignored by Git, so your photo is not committed.

## Running

Full generation (default):

```powershell
python main.py
```

This loads the photo, detects landmarks, builds the ASCII frames, saves the frames and GIF to `output/`, then opens the preview.

Preview only:

```powershell
python main.py --preview
```

This loads the existing frames from `output/` and opens the preview. It does not touch the photo, run MediaPipe, or change any file. If no frames exist, it tells you to run `python main.py` first.

Show help:

```powershell
python main.py --help
```

## Output Files

All files are written directly into `output/` (created automatically):

- `ascii_blink.gif` — the animated blink GIF.
- `frame_00.png` ... `frame_10.png` — rendered frames for the preview.
- `frame_00.txt` ... `frame_10.txt` — plain-text ASCII frames.

## Configuration

Edit the constants at the top of `main.py`:

| Setting | Meaning | Default |
| --- | --- | --- |
| `IMAGE_PATH` | Input photo path. | `input/photo.jpg` |
| `COLUMNS` | ASCII columns (detail level). | `450` |
| `FONT_SIZE` | Pixel font size. | `11` |
| `CHARS` | ASCII brightness ramp. | 70-character ramp |
| `BLINK_LEVELS` | Eyelid closure per frame (`0.0` open, `1.0` closed). | 11 levels |
| `FRAME_DURATIONS` | Frame time in milliseconds for GIF and preview. | 11 values |
| `BACKGROUND` | Canvas background colour. | `(8, 8, 8)` |
| `GIF_MAX_WIDTH` | Maximum GIF width. | `1800` |

## Privacy

The project processes your photo on your machine. It does not upload the image or send data anywhere.

The preview window and demo GIF show a portrait of American actress Sadie Sink. Her picture is used for demo purposes only.

## License

MIT License. See [LICENSE](LICENSE).

Copyright (c) 2026 Prabir Kumar Das
