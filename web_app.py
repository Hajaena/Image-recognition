import base64
import importlib.util
import io
import os
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT_DIR / "samples"
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
BOX_COLORS = (
    "#f97316",
    "#22b8e8",
    "#a855f7",
    "#f5b50a",
    "#22c55e",
    "#ec4899",
    "#14b8a6",
    "#ef4444",
)

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

app = FastAPI(title="Image-recognition YOLOv5 API")
model = None
model_lock = threading.Lock()
inference_lock = threading.Lock()


def load_model():
    global model
    with model_lock:
        if model is None:
            from ultralytics import YOLO

            configured_path = os.environ.get("YOLO_MODEL_PATH")
            local_path = ROOT_DIR / "yolov5su.pt"
            model_path = configured_path or (
                str(local_path) if local_path.is_file() else "yolov5su.pt"
            )
            model = YOLO(model_path)
    return model


def extract_detections(result):
    rows = []
    if result.boxes is None:
        return rows

    boxes = result.boxes
    for coordinates, confidence, class_id in zip(
        boxes.xyxy.cpu().tolist(),
        boxes.conf.cpu().tolist(),
        boxes.cls.cpu().tolist(),
    ):
        x1, y1, x2, y2 = (int(round(value)) for value in coordinates)
        rows.append(
            {
                "label": result.names[int(class_id)],
                "confidence": float(confidence),
                "x": x1,
                "y": y1,
                "w": max(0, x2 - x1),
                "h": max(0, y2 - y1),
            }
        )
    return rows


def create_plot(source_rgb, rows, filename, show_labels, show_scores, inference_ms):
    figure, axes = plt.subplots(figsize=(8, 5.2), dpi=90, facecolor="white")
    axes.imshow(source_rgb)
    for index, row in enumerate(rows):
        color = BOX_COLORS[index % len(BOX_COLORS)]
        axes.add_patch(
            Rectangle(
                (row["x"], row["y"]),
                row["w"],
                row["h"],
                fill=False,
                edgecolor=color,
                linewidth=1.8,
            )
        )
        text_parts = []
        if show_labels:
            text_parts.append(row["label"])
        if show_scores:
            text_parts.append(f'{row["confidence"]:.0%}')
        text = " ".join(text_parts)
        if text:
            axes.text(
                row["x"],
                max(row["y"] - 4, 14),
                f'{text} • {row["w"]}×{row["h"]}px',
                color="white",
                fontsize=7,
                va="bottom",
                ha="left",
                bbox={"facecolor": color, "edgecolor": color, "pad": 2},
            )

    axes.set_title(
        f"YOLOv5su Detection - {filename} "
        f"({len(rows)} objects detected • {inference_ms:.0f}ms)",
        fontsize=11,
    )
    axes.tick_params(labelsize=8)
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(
        output,
        format="jpeg",
        dpi=90,
        bbox_inches="tight",
        pil_kwargs={"quality": 86, "optimize": True},
    )
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def resolve_sample(name):
    samples = {
        "rue": ("rue.jpg", "bus.jpg"),
        "bureau": ("bureau.jpg", "zidane.jpg"),
        "parc": ("parc.jpg", "grace_hopper.jpg"),
    }
    if name not in samples:
        raise HTTPException(status_code=404, detail="Exemple introuvable.")

    filename, fallback = samples[name]
    local_path = SAMPLES_DIR / filename
    if local_path.is_file():
        return local_path

    if fallback == "grace_hopper.jpg":
        spec = importlib.util.find_spec("matplotlib")
        if spec and spec.origin:
            sample_path = Path(spec.origin).parent / "mpl-data" / "sample_data" / fallback
            if sample_path.is_file():
                return sample_path
    else:
        spec = importlib.util.find_spec("ultralytics")
        if spec and spec.origin:
            sample_path = Path(spec.origin).parent / "assets" / fallback
            if sample_path.is_file():
                return sample_path

    raise HTTPException(status_code=404, detail="Image d'exemple indisponible.")


@app.get("/")
def home():
    return FileResponse(ROOT_DIR / "public" / "index.html", media_type="text/html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/examples/{name}")
def get_example(name: str):
    return FileResponse(resolve_sample(name), media_type="image/jpeg")


@app.post("/api/detect")
def detect(
    file: UploadFile = File(...),
    confidence: float = Form(0.45),
    show_labels: bool = Form(True),
    show_scores: bool = Form(False),
):
    if confidence < 0.05 or confidence > 0.95:
        raise HTTPException(status_code=422, detail="Le seuil doit être compris entre 0,05 et 0,95.")

    filename = Path(file.filename or "image.jpg").name
    if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(status_code=415, detail="Choisissez une image JPG ou PNG.")

    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="L'image compressée dépasse la limite de 4 Mo. Choisissez une image plus petite.",
        )

    try:
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise HTTPException(status_code=415, detail="Choisissez une image JPG ou PNG.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            source_rgb = np.asarray(image)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Le fichier image est invalide.") from error

    detector = load_model()
    started = time.perf_counter()
    with inference_lock:
        result = detector(
            source_rgb[:, :, ::-1].copy(),
            conf=confidence,
            verbose=False,
        )[0]
    inference_ms = (time.perf_counter() - started) * 1000
    rows = extract_detections(result)
    plot = create_plot(
        source_rgb,
        rows,
        filename,
        show_labels,
        show_scores,
        inference_ms,
    )

    return {
        "filename": filename,
        "width": int(source_rgb.shape[1]),
        "height": int(source_rgb.shape[0]),
        "model": "YOLOv5su",
        "confidence_threshold": confidence,
        "inference_ms": round(inference_ms, 2),
        "detections": rows,
        "plot": plot,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web_app:app", host="127.0.0.1", port=8000)
