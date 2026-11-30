import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(title="Cartoonify Studio API", version="0.2.0")

# For the first test, allow the Spck preview/site to call this API.
# Once deployed, replace "*" with your website's exact address if desired.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB starter limit


def make_cartoon(frame: np.ndarray, style: str) -> np.ndarray:
    """OpenCV-based visual effects. These are starter filters, not generative AI."""
    style = style.lower().strip()
    if style == "pencil sketch":
        gray, _ = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if style == "comic style":
        smooth = cv2.bilateralFilter(frame, 9, 90, 90)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 7)
        edges = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 9, 2
        )
        # Stronger edge contrast for a comic-book effect.
        return cv2.bitwise_and(smooth, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))

    if style == "anime":
        smooth = cv2.bilateralFilter(frame, 9, 120, 120)
        smooth = cv2.bilateralFilter(smooth, 9, 120, 120)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(
            cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 9, 3
        )
        return cv2.bitwise_and(smooth, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))

    if style == "3d cartoon":
        # A glossy, softened colour treatment as a lightweight approximation.
        smooth = cv2.bilateralFilter(frame, 11, 130, 130)
        smooth = cv2.edgePreservingFilter(smooth, flags=1, sigma_s=60, sigma_r=0.35)
        return smooth

    # Default: 2D Cartoon.
    smooth = cv2.bilateralFilter(frame, 9, 75, 75)
    smooth = cv2.bilateralFilter(smooth, 9, 75, 75)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 7), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 9, 2
    )
    return cv2.bitwise_and(smooth, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))


def convert_video(source: Path, output: Path, style: str) -> bool:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("The video could not be opened. Try an MP4 video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("The uploaded video has invalid dimensions.")

    silent_output = output.with_name("cartoon_silent.mp4")
    writer = cv2.VideoWriter(
        str(silent_output), cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise ValueError("Could not create the output video.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(make_cartoon(frame, style))
    finally:
        capture.release()
        writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg, "-y", "-i", str(silent_output), "-i", str(source),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264",
            "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(output)
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0 and output.exists() and output.stat().st_size > 0:
            silent_output.unlink(missing_ok=True)
            return True

    silent_output.replace(output)
    return False


@app.get("/")
def home():
    return {
        "name": "Cartoonify Studio API",
        "status": "online",
        "message": "Python video service is running.",
        "styles": ["2D Cartoon", "3D Cartoon", "Anime", "Comic Style", "Pencil Sketch"],
    }


@app.post("/convert")
async def convert(
    video: UploadFile = File(...),
    style: str = Form("2D Cartoon"),
):
    extension = Path(video.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Please upload MP4, MOV, AVI or MKV.")
    if style not in {"2D Cartoon", "3D Cartoon", "Anime", "Comic Style", "Pencil Sketch"}:
        raise HTTPException(status_code=400, detail="That cartoon style is not supported.")

    with tempfile.TemporaryDirectory() as folder:
        folder_path = Path(folder)
        source = folder_path / f"upload{extension}"
        output = folder_path / "cartoon_video.mp4"

        size = 0
        try:
            with source.open("wb") as target:
                while True:
                    chunk = await video.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Video is too large. Maximum size is 100 MB.")
                    target.write(chunk)
        finally:
            await video.close()

        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty.")

        try:
            audio_kept = convert_video(source, output, style)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=500, detail=f"Video conversion failed: {error}") from error

        # FileResponse is sent before the temporary folder is cleaned up.
        return FileResponse(
            output,
            media_type="video/mp4",
            filename="cartoon_video.mp4",
            headers={"X-Audio-Preserved": str(audio_kept).lower()},
            background=BackgroundTask(lambda: shutil.rmtree(folder, ignore_errors=True)),
        )
