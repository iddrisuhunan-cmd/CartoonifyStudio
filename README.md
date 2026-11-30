# Cartoonify Studio API

Python FastAPI backend for the Cartoonify Studio video-filter prototype.

## Deploy on Render
Connect this GitHub repository to Render as a Web Service. The included `render.yaml` defines the Python build and start commands.

## API
- `GET /` checks service status.
- `POST /convert` accepts a video file and a style field.

This prototype uses OpenCV filters. The Anime and 3D options are visual approximations, not generative AI character animation.
