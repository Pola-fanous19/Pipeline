# Sonder Pipeline

Live motherboard assembly guidance: detect components, evaluate a task graph, and animate the next installation on the camera frame.

<p align="center">
  <img src="assets/demo.svg" alt="Animated CPU installation guidance" width="640">
</p>

The SVG recreates the pipeline's animated guidance over a test image with an AI-added detached CPU.

## Run locally

```bash
git clone https://github.com/SonderOrg/Pipeline.git
cd Pipeline
python -m pip install -r requirements.txt
python live.py --list-cameras
python live.py --camera 1
```

Camera indices keep their original system order. The source resolution and aspect ratio are preserved. Press **Q / Esc** to stop or **R** to reset the assembly session.

## Layout

```text
core/         main pipeline, task engine, camera loop, renderer
models/       best.pt
assets/       input image and animated SVG
live.py       camera entry point
```

The starter task order is **CPU → RAM → Storage → GPU**. RAM repeats while detected external modules remain. External components use classes 1–4; installed/uninstalled board regions use classes 5–12. Guidance appears after the board and current action are confirmed.
