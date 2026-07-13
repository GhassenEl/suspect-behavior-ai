# SuspectBehavior-AI — Détection de comportements suspects (vidéosurveillance)

Stack demandée :

| Techno | Rôle |
|--------|------|
| **OpenCV** | Capture vidéo, dessin HUD, démo synthétique |
| **YOLOv11** | Détection de personnes (`ultralytics` + poids `yolo11n.pt`) |
| **PyTorch** | Backend YOLO + tête d’anomalie fallback |
| **TensorFlow** | Tête d’anomalie (autoencoder léger) si installé |

## Comportements détectés

- `LOITERING` — flânage prolongé (faible déplacement)
- `RUNNING` — vitesse anormale (course)
- `ZONE_INTRUSION` — entrée dans une zone sensible
- Score **suspect** 0–100 + score **anomaly** (TF / PT / NumPy)

## Installation

```bat
cd mini-projects\ai\suspect-behavior-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> Au premier lancement YOLO, Ultralytics télécharge `yolo11n.pt`.

## Lancer

```bat
REM Infos stack
python src\main.py info

REM Démo rapide SANS YOLO (OpenCV blob + comportements)
python src\main.py demo --no-yolo --mode loiter --seconds 10
python src\main.py demo --no-yolo --mode run --seconds 8
python src\main.py demo --no-yolo --mode intrusion --seconds 8

REM Webcam + YOLOv11
python src\main.py webcam

REM Fichier vidéo
python src\main.py video path\to\video.mp4
```

Quitter la fenêtre : `Q` ou `ESC`.

## Architecture

```
src/
  config.py      seuils + zone
  detector.py    YOLOv11 personnes
  behavior.py    tracking IoU + heuristiques
  anomaly.py     TensorFlow / PyTorch / NumPy
  pipeline.py    assemblage OpenCV
  main.py        CLI
```

## Notes PFE

- Les heuristiques (loitering / running / zone) sont **interprétables** pour un jury.
- YOLO fournit la détection robuste ; TF/PT enrichissent un score d’anomalie.
- Remplacer la zone fixe par un polygone calendrier / planning de sécurité.
