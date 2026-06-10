# 3D Object Generation — Shap-E & Point-E Exploration

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)
![Models](https://img.shields.io/badge/Models-Shap--E%20%7C%20Point--E-blueviolet)
![Task](https://img.shields.io/badge/Task-3D%20Generative%20Modeling-blue)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

An end-to-end exploration of OpenAI's **Shap-E** and **Point-E** diffusion models for 3D object generation - covering text-to-3D, image-to-3D, point cloud upsampling, mesh reconstruction, and rotating 3D visualization. Applied to a custom product design use case: generating a 3D earbud model from text prompt and reference image.

---

## What's Implemented

| Pipeline | Model | Input | Output |
|----------|-------|-------|--------|
| Text → 3D mesh | Shap-E (text300M) | Text prompt | `.ply` / `.obj` mesh + NeRF render |
| Image → 3D mesh | Shap-E (image300M) | Reference image | `.ply` / `.obj` mesh + NeRF render |
| Text → Point Cloud | Point-E (base40M) | Text prompt | 4096-point RGB cloud |
| Image → Point Cloud | Point-E (base40M) | Reference image | 4096-point RGB cloud |
| Point Cloud → Mesh | Point-E SDF model | `.ply` point cloud | Watertight mesh |
| Visualization | Custom | Point cloud | Rotating 360° GIF |

---

## Use Case — Earbud 3D Generation

Both models were applied to a concrete product design task: generating a 3D model of a minimalist in-ear earbud.

**Text prompt used:**
```
"one simple white earbud, in-ear style, bulb front, flat circular back,
tapered nozzle, short S-curve stem, small cable nub, minimal design,
no branding, single piece"
```

This demonstrates how 3D generative models can be applied to rapid product concept visualization without CAD software.

---

## Model Overview

### Shap-E
Shap-E generates **implicit 3D representations** (NeRF + mesh) directly from text or images using a latent diffusion model. It produces watertight meshes exportable as `.ply` or `.obj`.

```
Text / Image → Latent Diffusion (text300M / image300M) → Implicit Function → Mesh
```

Key parameters used:
| Parameter | Text-to-3D | Image-to-3D |
|-----------|-----------|------------|
| Batch size | 6 | 2 |
| Guidance scale | 14.0 | 2.8 |
| Karras steps | 144 | 96 |
| σ_min / σ_max | 1e-3 / 125 | 1e-3 / 120 |
| s_churn | 12 | 15 |

### Point-E
Point-E generates **3D point clouds** (1024 → 4096 points with RGB color) via a two-stage diffusion pipeline: a base model followed by an upsampler.

```
Text / Image → Base Model (1024 pts) → Upsampler (4096 pts) → SDF Mesh
```

---

## Visualization Pipeline

A custom rotating GIF renderer was built to visualize generated point clouds:

```python
# Rotate 360° and save each frame → stitch into GIF
for angle in range(0, 360, 5):
    ax.view_init(elev=30, azim=angle)
    frames.append(capture_frame())
imageio.mimsave('pointcloud_rotation.gif', frames, fps=10)
```

> Add `results/pointcloud_rotation.gif` here

---

## Project Structure

```
3D-Generative-Models-ShapeE-PointE/
├── 3d_generative_exploration.ipynb  # Full pipeline: text→3D, image→3D, mesh, GIF
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/FatinIshraq/3D-Generative-Models-ShapeE-PointE
cd 3D-Generative-Models-ShapeE-PointE

# Install Shap-E
git clone https://github.com/openai/shap-e.git
cd shap-e && pip install -e . && cd ..

# Install Point-E
pip install git+https://github.com/openai/point-e.git

pip install -r requirements.txt
jupyter notebook notebook/3d_generative_exploration.ipynb
```

> **Recommended:** Run on GPU (CUDA). CPU inference is significantly slower, especially for Shap-E NeRF rendering.

---

## Key Concepts Demonstrated

- Latent diffusion models for 3D shape generation (Shap-E)
- Two-stage point cloud diffusion with upsampling (Point-E)
- Karras noise schedule for high-quality sampling
- Classifier-free guidance for text/image conditioning
- Marching cubes algorithm for point cloud → mesh conversion
- Custom 360° rotating GIF visualization of 3D point clouds
- Prompt engineering for product-specific 3D generation

---

## Roadmap

- [x] Shap-E: text → 3D mesh (NeRF + `.ply`)
- [x] Shap-E: image → 3D mesh
- [x] Point-E: text → point cloud
- [x] Point-E: image → point cloud
- [x] Point cloud → mesh via marching cubes SDF
- [x] Rotating 360° GIF visualization
- [ ] Side-by-side Shap-E vs Point-E quality comparison
- [ ] Batch generation across multiple product prompts
- [ ] Mesh post-processing and smoothing

---

## Author

**Fatin Ishraq** 

[![GitHub](https://img.shields.io/badge/GitHub-FatinIshraq-black?logo=github)](https://github.com/FatinIshraq)
