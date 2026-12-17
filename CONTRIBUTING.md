# Contributing to AXIOM

Use the [quick start](README.md#quick-start) and work in a separate branch. Keep experimental hardware interfaces read-only.

Before submitting a change, run `python -m pytest -q` from the project root. For viewer changes, check the live and recorded scenes using the [browser test instructions](docs/studio.md).

For experiment changes, document the seed range, training and evaluation split, observation inputs, controller and stopping rule. Preserve failed runs. Keep new benchmarks separate from existing published results, and label simulation-only or privileged measurements. Include a test for the behavior you changed.
