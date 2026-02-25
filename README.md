# 🩸 White Blood Cell (WBC) AI Detection System

A real-time white blood cell recognition and classification system built on **YOLOv7**, **Vision Transformer (ViT)**, **UNeXt** background removal, and an **LLM (Llama 3.2)** narrative assistant.

---

## 📌 Project Overview

This system is designed for microscope-based white blood cell (WBC) analysis. It can automatically detect, crop, remove the background from, and classify leukocytes into 13 categories, and generate a natural-language description of the detected cells using a local LLM.

### Key Capabilities
| Feature | Description |
|---|---|
| **Real-time detection** | YOLOv7 detects WBCs from live camera or video frames |
| **Background removal** | UNeXt model segments and removes cell backgrounds |
| **Cell classification** | ViT (Vision Transformer) classifies 13 WBC subtypes |
| **LLM narration** | Llama 3.2 generates Traditional Chinese descriptions of detected cells |
| **Voice output** | pyttsx3 reads the AI-generated narration aloud |
| **Exam mode** | Students can answer which WBC type is shown; images and results are saved |
| **AI recognition mode** | Fully automated detection with feedback and image saving |
| **Recording** | Video recording of the live session |

---

## 🏷️ Supported Cell Classes (13 types)

| # | Cell Name |
|---|---|
| 1 | NRBC |
| 2 | Atypic Lymphocyte |
| 3 | Band Neutrophil |
| 4 | Basophil |
| 5 | Eosinophil |
| 6 | Lymphoblast |
| 7 | Lymphocyte |
| 8 | Metamyelocyte |
| 9 | Monocyte |
| 10 | Myeloblast |
| 11 | Myelocyte |
| 12 | Neutrophil |
| 13 | Promyelocyte |

---

## 🗂️ Project Structure

```
20240329/
├── cell_GUI.py              # Main GUI application (Tkinter)
├── cell_detect.py           # Detection & classification pipeline
├── cell_UNeXt.py            # UNeXt background removal interface
├── detect.py                # YOLOv7 inference helper
├── train.py                 # YOLOv7 training script
├── llm_runner.py            # Subprocess wrapper for Ollama/Llama LLM
├── hubconf.py               # YOLOv7 hub config
├── cfg/                     # YOLOv7 model configuration files
├── models/                  # YOLOv7 model architecture definitions
├── utils/                   # YOLOv7 utility functions
├── realesrgan/              # Real-ESRGAN super-resolution module
├── ResNet_TripletLoss/      # ResNet18 + Triplet Loss module
├── UNeXt_modules/           # UNeXt segmentation modules
├── vit/                     # ViT model weights (not tracked in git)
├── model_data/              # Pretrained model weights (not tracked in git)
├── weights/                 # Additional weights (not tracked in git)
├── data/                    # Training / test data configuration
├── sound_file/              # Cell name MP3 pronunciation files
├── reference_img/           # Brightness reference images
├── answer/                  # Saved exam answers (generated at runtime)
├── video/                   # Input video files (not tracked in git)
├── logo.png                 # Application logo
└── WBC.bat / WBC.vbs        # Launch scripts
```

---

## ⚙️ Requirements

### Hardware
- NVIDIA GPU (CUDA-enabled) — recommended RTX 30-series or above
- Microscope camera (or use pre-recorded `.avi`/`.mp4` video)

### Software & Python Packages

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install timm opencv-python Pillow numpy scikit-learn
pip install gtts playsound pyttsx3
pip install ollama
```

> **Note:** This project also requires [Ollama](https://ollama.com/) installed locally with the `llama3.2:3b` model pulled:
> ```bash
> ollama pull llama3.2:3b
> ```

---

## 🚀 Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```

2. **Place model weight files** (not tracked by git — download separately):
   | Path | Description |
   |---|---|
   | `model_data/best.pt` | YOLOv7 WBC detection weights |
   | `model_data/03100118.pkl` | ResNet feature extractor weights |
   | `model_data/resnet_group/*.pkl` | ResNet group model weights |
   | `vit/new_data_best_model_1029.pth` | ViT classification weights |
   | `weights/realesr-animevideov3.pth` | Real-ESRGAN weights |

3. **Run the application**
   ```bash
   python cell_GUI.py
   ```
   Or double-click `WBC.bat`.

---

## 🖥️ GUI Usage

### Login Screen
- Enter a student ID in the format `AI-<number>` (e.g., `AI-01`).
- Choose one of two modes:

### AI Recognition Mode
- Starts live detection from camera or video.
- Displays the top-3 predicted cell classes in real-time.
- LLM generates a Chinese narration of detected cells every 3 seconds.
- Voice readout can be toggled with the speaker button.
- Click **開始測驗** to start a timed session and save cropped cell images.

### Student Exam Mode
- Students view cells under the microscope and input answers (1–13).
- Press **Enter** to confirm each answer; the system saves the crop + AI result.
- After exam ends, cell percentage statistics are auto-saved as a `.txt` report.

---

## 🔬 Model Pipeline

```
Live Frame / Video
      │
      ▼
  YOLOv7  ──── bounding box detection
      │
      ▼
  UNeXt   ──── background segmentation & removal
      │
      ▼
  ViT (vit_large_patch32_224)  ──── 13-class classification
      │
      ▼
  Llama 3.2  ──── Traditional Chinese cell narration
      │
      ▼
  pyttsx3  ──── Text-to-speech
```

---

## 📝 Notes

- Large model files (`.pt`, `.pkl`, `.pth`, `.avi`, `.mp4`) are excluded from version control via `.gitignore`.
- The `answer/` folder is generated auto at runtime and is also excluded.
- Default video source is hardcoded in `cell_detect.py` (`num = 1`); change to `num = 0` for live camera or `num = 2` to browse for a file.

---

## 📄 License

This project is for academic / research purposes.
