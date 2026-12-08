<h1 align="center">🚗💥 Road Accident Detection</h1>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-111F68?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center"><b>Detects possible road accidents in traffic / dashcam video in real time.</b></p>

## ✨ How it works

```
Video ─▶ YOLOv8 (vehicles) ─▶ ByteTrack (IDs) ─▶ speed per track ─▶ collision heuristic ─▶ alert + CSV log
```

A pair of vehicles is flagged when their boxes **overlap** (IoU above threshold) **and** at least one of them shows a **sudden stop** (speed drops sharply over recent frames).

## 🚀 Quick start

```bash
git clone https://github.com/sherzodjonjorayev374-alt/road-accident-detection
cd road-accident-detection
pip install -r requirements.txt
python detect.py --source traffic.mp4 --show
python detect.py --source 0          # webcam
```

Outputs go to `output/`: annotated `result.mp4` and `events.csv` (frame, track ids).

| Argument | Default | Description |
|---|---|---|
| `--source` | — | video file, stream URL or webcam index |
| `--model` | `yolov8n.pt` | any YOLOv8 weights (`s/m/l` for higher accuracy) |
| `--conf` | `0.35` | detection confidence |
| `--show` | off | live preview window |

## 🧠 Tuning
`AccidentDetector(iou_thr, drop_ratio, min_speed, history)` controls sensitivity. For best results fine-tune YOLO on an accident dataset (Kaggle / Roboflow) and pass it with `--model`.

## 🗺️ Roadmap
- [ ] Fine-tuned accident classifier on top of the heuristic
- [ ] Telegram alert integration
- [ ] Streamlit dashboard

## 📄 License
MIT © Sherzodjon Jorayev
