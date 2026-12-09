# Image-recognition

Application web de détection d'objets YOLOv5su avec une interface fidèle aux écrans d'accueil et de résultat. Le backend FastAPI est compatible avec Vercel; la version de bureau Tkinter reste disponible séparément.

## Tester en local

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python web_app.py
```

Ouvrez ensuite `http://127.0.0.1:8000`. Le modèle `yolov5su.pt` est chargé depuis le projet s'il existe, sinon Ultralytics le télécharge lors de la première détection. Vous pouvez préciser un autre modèle avec la variable d'environnement `YOLO_MODEL_PATH`.

## Déployer sur Vercel

Le fichier `app.py` expose l'application FastAPI et `public/index.html` fournit l'interface web. Importez le dépôt dans Vercel ou lancez `vercel` depuis sa racine; Vercel détectera le runtime Python et installera `requirements.txt`.

L'interface compresse les images avant envoi pour respecter la limite standard de 4,5 Mo des requêtes Vercel. Les images sont analysées sur le serveur et ne sont pas conservées par l'application.

Les dépendances PyTorch/Ultralytics peuvent dépasser la taille standard de bundle Vercel (500 Mo). Si le build signale cette limite, il faudra activer les Large Functions lorsque le projet y est éligible, ou héberger l'inférence sur un service séparé.

## Version de bureau

```bash
python -m pip install -r requirements-desktop.txt
python main.py
```
