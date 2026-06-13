# 🎯 AI Real-Time Object Detection System

> **YOLOv8 + OpenCV + Streamlit** — Professional AI Surveillance Engine

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red)

---

## 📁 Project Structure

```
yolo_detection/
├── app.py                  ← Main Streamlit application
├── requirements.txt        ← Python dependencies
├── .streamlit/
│   └── config.toml        ← Streamlit dark-theme config
├── assets/
│   └── style.css          ← Custom CSS (dark HUD theme)
├── utils/
│   ├── __init__.py
│   ├── detector.py        ← YOLOv8 + OpenCV detection engine
│   ├── database.py        ← CSV detection log (auto-managed)
│   └── ui_components.py   ← Reusable Streamlit UI components
└── data/
    └── detections.csv     ← Auto-created on first run
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> The first run will automatically download **yolov8n.pt** (~6 MB) from the Ultralytics servers.

### 2. Run the app

```bash
streamlit run app.py
```

Your browser opens at **http://localhost:8501**

---

## 🎛️ Features

| Feature | Details |
|---------|---------|
| **Model** | YOLOv8 Nano — fast, accurate, 80 COCO classes |
| **Live Feed** | Webcam capture at up to 1280×720 @ 30 FPS |
| **Bounding Boxes** | Per-class colour-coded boxes with confidence % |
| **HUD Overlay** | Timestamp + object count burned into frame |
| **CSV Log** | Every detection saved with ID, class, confidence, time |
| **Detection History** | Scrollable live table in the UI |
| **Export** | One-click CSV download from the sidebar |
| **Stats Dashboard** | FPS · Total Detections · Frames · Unique Classes |
| **Error Handling** | Graceful fallback if webcam is unavailable |

---

## ⚙️ Configuration

Edit `utils/detector.py` to tune:

```python
ObjectDetector(
    model_name="yolov8n.pt",   # swap to yolov8s.pt for more accuracy
    conf_threshold=0.45,        # lower = more detections, higher = fewer but confident
    camera_index=0,             # change to 1, 2 … for external webcams
)
```

---

## 📦 Detectable Objects (COCO classes)

person · bicycle · car · motorcycle · airplane · bus · train · truck · boat ·
traffic light · fire hydrant · stop sign · cat · dog · horse · sheep · cow ·
elephant · bear · zebra · giraffe · backpack · umbrella · handbag · tie ·
suitcase · bottle · cup · fork · knife · spoon · bowl · banana · apple ·
sandwich · orange · chair · couch · laptop · mouse · keyboard · cell phone ·
book · clock · scissors · teddy bear · and **80 more**…

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| Webcam not found | Check camera index (0, 1, 2) in `detector.py` |
| Model not downloading | Ensure internet access on first run |
| Slow FPS | Switch to `yolov8n.pt` (nano) or reduce resolution |
| Port in use | `streamlit run app.py --server.port 8502` |

---

## 📄 License

MIT — free to use, modify, and distribute.
