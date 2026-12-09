import base64
import ast
import importlib.util
import io
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "vercel-assets"
SAMPLES_DIR = ASSETS_DIR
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


@dataclass(frozen=True)
class Detector:
    session: ort.InferenceSession
    input_name: str
    output_name: str
    image_size: int
    names: dict[int, str]


detector: Detector | None = None
model_lock = threading.Lock()
inference_lock = threading.Lock()


def load_model() -> Detector:
    global detector
    with model_lock:
        if detector is None:
            model_path = Path(
                os.environ.get("YOLO_MODEL_PATH", ASSETS_DIR / "yolov5su.onnx")
            )
            if not model_path.is_file():
                raise HTTPException(
                    status_code=503,
                    detail="Le modèle ONNX est manquant. Vérifiez le fichier yolov5su.onnx.",
                )

            session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if (
                len(inputs) != 1
                or len(outputs) != 1
                or len(inputs[0].shape) != 4
                or inputs[0].shape[1] != 3
                or not isinstance(inputs[0].shape[2], int)
                or inputs[0].shape[2] != inputs[0].shape[3]
            ):
                raise RuntimeError("Le modèle ONNX doit avoir une entrée image carrée statique.")

            metadata = session.get_modelmeta().custom_metadata_map
            names_value = metadata.get("names")
            if names_value is None:
                raise RuntimeError("Le modèle ONNX ne contient pas les noms de classes.")
            parsed_names = ast.literal_eval(names_value)
            if not isinstance(parsed_names, dict):
                raise RuntimeError("Les noms de classes du modèle ONNX sont invalides.")

            detector = Detector(
                session=session,
                input_name=inputs[0].name,
                output_name=outputs[0].name,
                image_size=inputs[0].shape[2],
                names={int(class_id): str(name) for class_id, name in parsed_names.items()},
            )
    return detector


def prepare_input(source_rgb: np.ndarray, image_size: int):
    height, width = source_rgb.shape[:2]
    scale = min(image_size / width, image_size / height)
    resized_width = max(round(width * scale), 1)
    resized_height = max(round(height * scale), 1)
    pad_x = image_size - resized_width
    pad_y = image_size - resized_height
    left = round(pad_x / 2 - 0.1)
    right = round(pad_x / 2 + 0.1)
    top = round(pad_y / 2 - 0.1)
    bottom = round(pad_y / 2 + 0.1)

    resized = cv2.resize(
        source_rgb,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    canvas = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return tensor, scale, left, top


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, threshold: float):
    order = np.argsort(scores)[::-1]
    kept = []
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0, boxes[:, 3] - boxes[:, 1]
    )

    while order.size and len(kept) < 300:
        current = int(order[0])
        kept.append(current)
        remaining = order[1:]
        if not remaining.size:
            break

        left = np.maximum(boxes[current, 0], boxes[remaining, 0])
        top = np.maximum(boxes[current, 1], boxes[remaining, 1])
        right = np.minimum(boxes[current, 2], boxes[remaining, 2])
        bottom = np.minimum(boxes[current, 3], boxes[remaining, 3])
        intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
        union = areas[current] + areas[remaining] - intersection
        overlap = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection),
            where=union > 0,
        )
        order = remaining[overlap <= threshold]
    return kept


def extract_detections(
    prediction: np.ndarray,
    detector_model: Detector,
    confidence_threshold: float,
    scale: float,
    pad_x: int,
    pad_y: int,
    image_width: int,
    image_height: int,
):
    predictions = prediction[0]
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    class_scores = predictions[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    candidates = np.flatnonzero(scores >= confidence_threshold)
    if not candidates.size:
        return []

    centers = predictions[candidates, :2]
    sizes = predictions[candidates, 2:4]
    boxes = np.column_stack(
        (
            centers[:, 0] - sizes[:, 0] / 2,
            centers[:, 1] - sizes[:, 1] / 2,
            centers[:, 0] + sizes[:, 0] / 2,
            centers[:, 1] + sizes[:, 1] / 2,
        )
    )
    candidate_scores = scores[candidates]
    candidate_classes = class_ids[candidates]

    kept = []
    for class_id in np.unique(candidate_classes):
        class_indices = np.flatnonzero(candidate_classes == class_id)
        selected = non_max_suppression(
            boxes[class_indices],
            candidate_scores[class_indices],
            threshold=0.7,
        )
        kept.extend(class_indices[selected].tolist())
    kept = sorted(kept, key=lambda index: candidate_scores[index], reverse=True)[:300]

    rows = []
    for index in kept:
        x1, y1, x2, y2 = boxes[index]
        x1 = int(round(np.clip((x1 - pad_x) / scale, 0, image_width)))
        y1 = int(round(np.clip((y1 - pad_y) / scale, 0, image_height)))
        x2 = int(round(np.clip((x2 - pad_x) / scale, 0, image_width)))
        y2 = int(round(np.clip((y2 - pad_y) / scale, 0, image_height)))
        rows.append(
            {
                "label": detector_model.names[int(candidate_classes[index])],
                "confidence": float(candidate_scores[index]),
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
        "rue": "rue.jpg",
        "bureau": "bureau.jpg",
        "parc": "parc.jpg",
    }
    if name not in samples:
        raise HTTPException(status_code=404, detail="Exemple introuvable.")

    local_path = SAMPLES_DIR / samples[name]
    if local_path.is_file():
        return local_path

    if name == "parc":
        spec = importlib.util.find_spec("matplotlib")
        if spec and spec.origin:
            sample_path = Path(spec.origin).parent / "mpl-data" / "sample_data" / "grace_hopper.jpg"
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

    detector_model = load_model()
    model_input, scale, pad_x, pad_y = prepare_input(
        source_rgb,
        detector_model.image_size,
    )
    started = time.perf_counter()
    with inference_lock:
        prediction = detector_model.session.run(
            [detector_model.output_name],
            {detector_model.input_name: model_input},
        )[0]
    inference_ms = (time.perf_counter() - started) * 1000
    rows = extract_detections(
        prediction,
        detector_model,
        confidence,
        scale,
        pad_x,
        pad_y,
        int(source_rgb.shape[1]),
        int(source_rgb.shape[0]),
    )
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
