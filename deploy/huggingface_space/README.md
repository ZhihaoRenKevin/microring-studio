---
title: MicroRing Studio v4.0.0
emoji: "\U0001F52C"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: mit
short_description: License-free Photonic IC & Multiphysics CAD (121 Live Solvers)
---

# MicroRing Studio v4.0.0 — Live Online Photonic IC Workbench

Run **121 live first-principles photonic & multiphysics solvers** directly in your browser with zero installation and zero commercial licenses:

- **2D Conformal Vector Maxwell FEM** (`400 nm – 18 µm`, 56 bulk + 27 2D vdW materials)
- **2D Time-Domain Yee FDTD + CPML** & **3D Wide-Angle Padé(1,1) Split-Step BPM**
- **2D Plane-Strain Stress-Optic FEM**, **300 GHz Slow-Wave EOM RF**, **Si PN TCAD** & **Transient Thermal FEM**
- **Bidirectional `.GDS` Mask Export**, **Lab `.CSV` Auto-BIC Fitter** & **Verilog-A / SPICE / Lumerical `.lsf` Compiler**

## One-Minute Deployment to Your Own Hugging Face Space

1. Create a new **Docker** Space at [huggingface.co/new-space](https://huggingface.co/new-space) (free CPU Basic tier works cleanly).
2. Upload `Dockerfile` and `README.md` from `deploy/huggingface_space/`.
3. The live interactive workbench boots automatically on port `7860`.

Source repository: [ZhihaoRenKevin/microring-studio](https://github.com/ZhihaoRenKevin/microring-studio)
