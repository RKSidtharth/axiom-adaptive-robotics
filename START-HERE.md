# AXIOM simulation studio
The studio opens in **Adaptive lab**. See [the integrated experiment](docs/adaptive.md) for probe details, mechanical failure detection, forecast controls and benchmark results.

All tasks use virtual bodies. No robot, ROS, external camera or GPU is required. The recorded viewer needs a browser supporting WebGL.

## Open instantly

Open reports/AXIOM-Replay.html in Firefox or Chromium. This offline viewer contains nine recorded simulation runs. Orbit by dragging, scroll to zoom and scrub the timeline to inspect the motion. It cannot generate new trials.

## Generate new trials on Ubuntu

From the extracted folder run `bash Launch-AXIOM.sh`. This creates a local virtual environment with uv or Python 3.12, installs missing dependencies, checks the host and opens a loopback browser page. First launch requires internet for package downloads. Keep the terminal open. Ctrl+C stops the server. If the browser does not appear, use the studio URL printed in the terminal. The default is http://127.0.0.1:8080/studio.

The dashboard link opens the legacy planar controls, training and research reports. Studio results are documented separately in docs/studio.md. The original planar model and its metrics remain unchanged.

Select a scene and then press Run after changing any settings. Pause stops requesting new physics steps. The timeline replays captured frames. Stop ends the trial. The overlay shows a target and cosmetic joint housings. The marker and housings have no contact surfaces. The RGB option in Pick & place uses a simulated overhead camera. If EGL is unavailable, use State. No commands are sent to physical devices.
