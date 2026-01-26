# AnyPlace RealSense Inference

**Inha University United @Home** - Real-time object placement using RealSense RGBD camera with VLM-guided surface extraction.

Based on [AnyPlace](https://any-place.github.io/) | [Paper](https://www.arxiv.org/abs/2502.04531)

---

## Overview

Real-time AnyPlace inference for robotic manipulation using:
- **Intel RealSense** RGBD camera for depth sensing
- **Molmo VLM** for intelligent placement location detection
- **SAM (Segment Anything Model)** for precise surface extraction
- **Normal-based placement** algorithm for stable object positioning

---

## Demo

### Example 1: VLM + SAM Surface Extraction
![Demo 1](1.png)

### Example 2: Normal-Based Placement Result
![Demo 2](2.png)

---

## Features

- 🎯 **VLM-guided placement**: Natural language prompts (e.g., `"place it on rubiks cube"`)
- 🔍 **SAM segmentation**: Automatic surface extraction from VLM-detected regions
- 📐 **Normal estimation**: Stable placement with surface normal alignment
- ⚡ **Real-time inference**: ~6-9ms per frame
- 🎮 **Interactive controls**: Live camera feed with keyboard/mouse interaction

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/inha-united-athome/anyplace.git
cd anyplace

python3.10 -m venv anyplace_env
source anyplace_env/bin/activate

pip install --upgrade pip
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install pyrealsense2
pip install -e .
```

### 2. Download Models

```bash
# SAM weights
mkdir -p sam_weights
# Download sam_vit_b_01ec64.pth to sam_weights/

# Molmo VLM (auto-downloaded on first run)
# Original: allenai/Molmo-7B-D-0924 (Apache 2.0 License)
# 4-bit quantized: cyan2k/molmo-7B-D-bnb-4bit
```

### 3. Run Inference

```bash
source anyplace_env.sh
python inference_nlc_realsense.py --prompt "place it on rubiks cube"
```

---

## Controls

| Key | Action |
|-----|--------|
| `SPACE` | Run inference on current frame |
| `LEFT CLICK` | Set placement location (SAM segments clicked region) |
| `v` | Run VLM to get placement location |
| `e` | Extract surface with SAM+VLM |
| `g` | Enter child object capture mode |
| `c` | Clear all locations and masks |
| `s` | Save current frame |
| `p` | Show pipeline panel view |
| `q` | Quit |

---

## Output Example

```
[NormalPlacement] Table normal: [0.021, 0.051, 0.998]
[NormalPlacement] Table height: 0.4356m
[NormalPlacement] Translation: [-0.0268, 0.0086, 0.4517]
[NormalPlacement] Rotation (deg): [-94.4, 67.1, -75.9]
Inference time: 8.9ms
```

---

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA 12.8+ (~8GB VRAM)
- Intel RealSense D400 series camera

---

## License

MIT License - See [LICENSE](LICENSE)

## Acknowledgments

- [AnyPlace](https://any-place.github.io/) by Yuchi Zhao et al.
- [Molmo](https://github.com/allenai/molmo)
- [SAM](https://github.com/facebookresearch/segment-anything)
