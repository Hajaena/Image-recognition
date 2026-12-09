import os
import shutil
from pathlib import Path

import matplotlib
import ultralytics
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "vercel-assets"


def main():
    ASSETS_DIR.mkdir(exist_ok=True)
    weights = os.environ.get("YOLO_WEIGHTS_PATH", "yolov5su.pt")
    exported_model = Path(
        YOLO(weights).export(
            format="onnx",
            imgsz=640,
            simplify=False,
            dynamic=False,
            nms=False,
        )
    )
    model_destination = ASSETS_DIR / "yolov5su.onnx"
    if exported_model.resolve() != model_destination.resolve():
        shutil.move(exported_model, model_destination)

    ultralytics_assets = Path(ultralytics.__file__).parent / "assets"
    matplotlib_assets = Path(matplotlib.__file__).parent / "mpl-data" / "sample_data"
    samples = {
        "rue.jpg": ultralytics_assets / "bus.jpg",
        "bureau.jpg": ultralytics_assets / "zidane.jpg",
        "parc.jpg": matplotlib_assets / "grace_hopper.jpg",
    }
    for filename, source in samples.items():
        if not source.is_file():
            raise FileNotFoundError(f"Image d'exemple introuvable : {source}")
        shutil.copyfile(source, ASSETS_DIR / filename)

    print(f"Modèle ONNX prêt : {model_destination} ({model_destination.stat().st_size} octets)")
    print(f"Images d'exemple prêtes : {len(samples)}")


if __name__ == "__main__":
    main()
