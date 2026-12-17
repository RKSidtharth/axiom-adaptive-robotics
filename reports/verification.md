# Local verification

The adaptive build passed 42 pytest cases in the isolated Linux CPU environment. The test suite covers morphology and observations, replay data integrity, action bounds, mock safety checks, the API, discovery, damage detection and simulated recovery. Two third-party deprecation warnings were observed.

Chromium exercised the live and recorded versions of all nine studio scenes. See [browser observations](adaptive-browser.txt). A separate test exercised dashboard navigation and starting and stopping a training job. The launch script was tested with a spatial reaching run and an RGB-assisted placement run.

Run `python -m pytest -q` from the repository root in the configured environment. Browser checks are separate. See [the studio guide](../docs/studio.md). No physical robot, ROS 2 runtime, GPU or container tests were conducted.
