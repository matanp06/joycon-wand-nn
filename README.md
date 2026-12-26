# JoyCon Wand (Physical Wand NN Project)

This repository focuses on creating 3D motion-based spell casting in *Hogwarts Legacy* using a custom neural network and a Nintendo Joy-Con (R) controller.

> **Spec v3.7 (Work in Progress):** This repository is an active engineering portfolio project rather than a finished release. Core hardware I/O, dataset tooling, preprocessing, and the PyTorch model architecture are implemented; training artifacts, ONNX export, and in-game UE4SS integration are next.

## Current Status & Roadmap
- **Direct HID & Sensor Fusion (`movment_recognition.py`, `wand_visualizer.py`):** 200Hz Joy-Con (R) HID parsing, right-handed axis remapping, dynamic ZUPT bias stabilization, two-stage Madgwick warm-up, mode/aim toggles, and a real-time 3D orientation visualizer.
- **Dataset Recording & 3D QC (`spells_recorder.py`, `spell_inspector.py`, `rename_spell.py`):** 17-class `Spell` enum (`NOISE` + 16 spells), raw `.npz` recording with hands-free controller actions, label/metadata migration utility, and an interactive 3D trajectory inspector.
- **Preprocessing & Augmentation (`pipeline.py`):** Stratified train/cv/test splitting, physics-aware 3D IMU augmentation on training samples, 64×6 linear resampling, and Z-score normalization stats export.
- **Neural Network Architecture (`wand_spells_net.py`):** `WandSpellNet` (`Conv1d` + `BatchNorm1d` + `GRU` + `duration` fusion) with dual-output ONNX export support (class probabilities and 48-dim signature).
- **Game Integration & Combat Mechanics (Planned):** UE4SS Lua / UDP bridge, HUD & wand-tip state sync, directional *Protego* deflection, and *Ancient Magic* extensions.

### Next Steps
1. **Training & Evaluation (Sprint 3):** Train `WandSpellNet` on `nn-samples/` with early stopping, inspect the CV confusion matrix, run final test evaluation, and export the dual-output ONNX model.
2. **Personalization Engine:** Implement `UserSpellProfile` cosine-similarity scoring and filtered running-mean updates.
3. **Game Bridge & Combat Overhaul (Sprints 4–5):** Build the UE4SS Lua / UDP bridge, HUD & wand-tip state sync, directional *Protego* deflection, and *Ancient Magic* extensions.
4. **Polish & Packaging (Sprint 6):** Tune combat thresholds (Fizzle/Overcharge, deadzone, *Basic Cast* heuristics), package a standalone build, and document setup/demo media.

## Repository Structure
- `movment_recognition.py` — 200Hz HID reader, filtering, ZUPT, and state machine.
- `wand_visualizer.py` — Real-time 3D wand orientation viewer.
- `spells_recorder.py` — Raw IMU dataset recorder for 17 spell classes.
- `spell_inspector.py` — 3D trajectory replay and outlier cleanup tool.
- `rename_spell.py` — Dataset label/metadata migration utility.
- `pipeline.py` — Dataset splitting, augmentation, resampling, and normalization.
- `wand_spells_net.py` — PyTorch model definition and ONNX export mode.
- `docs/engineering-spec-v3.7.html` — Full Hebrew engineering specification and sprint breakdown.

## Setup (Local)
1. Create and activate a virtual environment.
2. Install dependencies (`hidapi`, `numpy`, `ahrs`, `matplotlib`, `torch`).
3. Raw recordings (`dataset/`), generated splits (`nn-samples/`), checkpoints (`.pt`/`.onnx`), and local IDE/venv files are intentionally excluded from version control.

## Disclaimer
This project is an independent, fan-made engineering modification that integrates with *Hogwarts Legacy* and is not affiliated with, endorsed by, or sponsored by Warner Bros. Games, Avalanche Software, or Nintendo. All rights, trademarks, and original game assets belong to their respective owners. No original game files are included in this repository.

## License
MIT License — see `LICENSE`.
