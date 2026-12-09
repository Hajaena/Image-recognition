# Image-recognition

Application de bureau de détection d'objets avec YOLOv5su, Tkinter et Matplotlib.

## Installation et lancement

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Choisissez une image JPG ou PNG, réglez le seuil de confiance, puis lancez la détection. Vous pouvez aussi glisser-déposer une image dans la zone de sélection. Le modèle `yolov5su.pt` est téléchargé automatiquement par Ultralytics s'il n'est pas déjà présent.
