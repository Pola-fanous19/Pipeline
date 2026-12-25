# Sonder Pipeline

Live motherboard assembly guidance: detect components, evaluate a task graph, and animate the next installation on the camera frame.

<p align="center">
  <img src="assets/demo.svg" alt="Animated CPU installation guidance" width="640">
</p>

The SVG recreates the pipeline's animated guidance over a test image with an AI-added detached CPU.

## Connect your phone camera (Windows)

**Use USB for the camera feed.** Keep the phone and laptop on the same local network so the phone browser can also receive the annotated preview.

1. Install [DroidCam on your phone](https://droidcam.app/) and the [Windows client on your laptop](https://droidcam.app/windows/).
2. Connect the unlocked phone with a USB data cable and open DroidCam on it. On Android, enable **Developer options > USB debugging** and approve the laptop when prompted. On iPhone, tap **Trust** when prompted. [USB setup guide](https://droidcam.app/help/)
3. In the Windows client, choose **Add > DroidCam**, refresh the device list and select your phone's **USB** entry. Confirm that you see live video on the laptop.
4. In **File > Settings > Video**, set the output to **1280x720**. This is the recommended starting resolution for quality and speed. If the old resolution persists, remove and re-add the phone source. [DroidCam video settings](https://droidcam.app/help/)

## Run the pipeline

Use Python 3.11+ in a virtual environment. For an NVIDIA GPU, install the [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) in that environment first. The pipeline selects CUDA or CPU automatically.

```powershell
git clone https://github.com/SonderOrg/Pipeline.git
cd Pipeline
python -m pip install -r requirements.txt
python live.py --list-cameras
```

Find **DroidCam Video** in the list and use its index. For example, if it is camera 0:

```powershell
python live.py --camera 0
```

Check **Camera resolution** in the terminal for the dimensions actually received.

## See the guidance on your phone

Keep the USB camera feed running. Open the **Phone preview** URL printed in the laptop terminal in the phone's browser. The laptop and phone show the same installation guidance and FPS. Tap **Full screen** to expand the view. If prompted by Windows Firewall, allow Python on the private network.

In the laptop preview, **T** rotates the image, **M** mirrors it, **R** resets the assembly session and **Q / Esc** closes the preview and stream.

## Layout

```text
core/         main pipeline, task engine, camera loop, renderer
models/       best.pt
assets/       input image and animated SVG
live.py       camera entry point
```

The starter task order is **CPU → RAM → Storage → GPU**. RAM repeats while detected external modules remain. External components use classes 1–4; installed/uninstalled board regions use classes 5–12. Guidance appears after the board and current action are confirmed.
