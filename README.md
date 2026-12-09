# Image-recognition

Application web de détection d'objets YOLOv5su avec une interface fidèle aux écrans d'accueil et de résultat. Le backend FastAPI est compatible avec Vercel; la version de bureau Tkinter reste disponible séparément.

## Tester en local

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-desktop.txt
python -m pip install -r requirements.txt
python -m pip install onnx==1.17.0
python prepare_vercel.py
python web_app.py
```

Ouvrez ensuite `http://127.0.0.1:8000`. `prepare_vercel.py` exporte le modèle dans `vercel-assets/` et y prépare les images d'exemple. Le backend web utilise le modèle ONNX; la conversion évite d'inclure PyTorch dans la fonction Vercel. Vous pouvez préciser les poids source à convertir avec `YOLO_WEIGHTS_PATH` ou un autre modèle ONNX à charger avec `YOLO_MODEL_PATH`.

## Déployer sur Vercel

Le fichier `app.py` expose l'application FastAPI, `public/index.html` fournit l'interface web et `vercel.json` inclut les fichiers ONNX et exemples nécessaires à l'inférence. Après avoir exécuté `python prepare_vercel.py`, déployez depuis la racine du projet :

```bash
npx vercel --prod --yes --project hajaena-image-recognition --create-if-missing
```

Le modèle et les images d'exemple restent ignorés par GitHub. `.vercelignore` les inclut uniquement dans les déploiements CLI; une intégration Vercel directement depuis Git ne disposera pas de ces fichiers.

L'interface compresse les images avant envoi pour respecter la limite standard de 4,5 Mo des requêtes Vercel. Les images sont analysées sur le serveur et ne sont pas conservées par l'application.

L'inférence utilise ONNX Runtime plutôt que PyTorch/Ultralytics afin de rester sous la limite standard de bundle Vercel (500 Mo).

## Version de bureau

```bash
python -m pip install -r requirements-desktop.txt
python main.py
```
