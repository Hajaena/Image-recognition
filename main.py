import csv
import importlib.util
import json
import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk as tk_ttk

import ttkbootstrap as ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from PIL import Image, ImageOps, ImageTk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    DND_FILES = None
    TkinterDnD = None


ROOT_DIR = Path(__file__).resolve().parent
BACKGROUND = "#f4f7f5"
WHITE = "#ffffff"
TEXT = "#1f2937"
MUTED = "#65717e"
GREEN = "#3b9b73"
PALE_GREEN = "#f0f8f2"
BORDER = "#d9e5dd"
IMAGE_FILTERS = (
    ("Images", "*.jpg *.jpeg *.png"),
    ("JPEG", "*.jpg *.jpeg"),
    ("PNG", "*.png"),
)
CLASS_COLORS = (
    ("#fff0e6", "#c65c13"),
    ("#e6f5fb", "#1888ae"),
    ("#f3eafe", "#8542bd"),
    ("#fff8d9", "#a77a00"),
    ("#e7f5e9", "#25804e"),
)


class ImageRecognitionApp:
    def __init__(self):
        if TkinterDnD is not None:
            self.root = TkinterDnD.Tk()
            self.drag_and_drop_available = True
            self.style = ttk.Style(theme="flatly")
        else:
            self.root = ttk.Window(themename="flatly")
            self.drag_and_drop_available = False
            self.style = self.root.style

        self.root.title("Image-recognition : Détection d'objets (YOLOv5)")
        self.root.geometry("1360x820")
        self.root.minsize(1100, 700)
        self.root.configure(bg=BACKGROUND)

        self.style.configure("Treeview", rowheight=32, font=("Arial", 10))
        self.style.configure("Treeview.Heading", font=("Arial", 10, "bold"))
        self.style.configure("TCombobox", padding=5)

        self.image_path = None
        self.model = None
        self.result_rows = []
        self.annotated_rgb = None
        self.image_size = (0, 0)
        self.inference_ms = 0.0
        self.preview_photo = None
        self.sample_photos = []

        self.confidence = tk.DoubleVar(value=0.45)
        self.show_labels = tk.BooleanVar(value=True)
        self.show_scores = tk.BooleanVar(value=False)
        self.use_matplotlib = tk.BooleanVar(value=True)
        self.confidence_text = tk.StringVar(value="Seuil de confiance (Confidence Threshold) : 0.45")
        self.status_text = tk.StringVar(value="Prêt • Sélectionnez une image pour commencer")

        self._build_header()
        self.content = tk.Frame(self.root, bg=BACKGROUND)
        self.content.grid(row=1, column=0, sticky="nsew", padx=18, pady=(10, 8))
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        self._build_statusbar()
        self.show_home()

    def _build_header(self):
        header = tk.Frame(self.root, bg=WHITE, height=82, highlightbackground=BORDER, highlightthickness=1)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(1, weight=1)
        header.grid_propagate(False)

        logo = self._icon(header, "image", GREEN, size=40, background="#e8f5ed")
        logo.grid(row=0, column=0, padx=(18, 12), pady=15)

        brand = tk.Frame(header, bg=WHITE)
        brand.grid(row=0, column=1, sticky="w")
        title_line = tk.Frame(brand, bg=WHITE)
        title_line.pack(anchor="w")
        tk.Label(title_line, text="Image-recognition", font=("Arial", 17, "bold"), fg=TEXT, bg=WHITE).pack(
            side="left"
        )
        tk.Label(title_line, text="v1.0.0", font=("Arial", 10), fg=MUTED, bg=WHITE).pack(
            side="left", padx=(9, 0), pady=(4, 0)
        )
        tk.Label(
            brand,
            text="Outil d'analyse et de détection d'objets par IA",
            font=("Arial", 10),
            fg=MUTED,
            bg=WHITE,
        ).pack(anchor="w", pady=(3, 0))

        badges = tk.Frame(header, bg=WHITE)
        badges.grid(row=0, column=2, padx=(8, 18))
        self._badge(badges, "Interface : Tkinter & Matplotlib", "#f0f4f8", "#526273")
        self.status_badge = self._badge(badges, "Statut : Prêt", "#eaf7ef", "#327a56")

    @staticmethod
    def _badge(parent, text, background, foreground):
        badge = tk.Label(
            parent,
            text=text,
            font=("Arial", 9),
            fg=foreground,
            bg=background,
            padx=10,
            pady=6,
        )
        badge.pack(side="left", padx=3)
        return badge

    def _build_statusbar(self):
        bar = tk.Frame(self.root, bg=WHITE, height=28, highlightbackground=BORDER, highlightthickness=1)
        bar.grid(row=2, column=0, sticky="ew")
        bar.grid_propagate(False)
        tk.Label(
            bar,
            textvariable=self.status_text,
            font=("Arial", 9),
            fg=MUTED,
            bg=WHITE,
            anchor="w",
        ).pack(fill="both", padx=18)

    @staticmethod
    def _icon(parent, name, color=MUTED, size=18, background=WHITE):
        scale = size / 24
        canvas = tk.Canvas(
            parent,
            width=size,
            height=size,
            bg=background,
            highlightthickness=0,
            bd=0,
        )
        width = max(1, scale * 1.8)

        def line(*points):
            canvas.create_line(
                *[point * scale for point in points],
                fill=color,
                width=width,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
            )

        if name == "image":
            canvas.create_rectangle(3 * scale, 4 * scale, 21 * scale, 20 * scale, outline=color, width=width)
            canvas.create_oval(7 * scale, 7 * scale, 10 * scale, 10 * scale, outline=color, width=width)
            line(4, 17, 9, 12, 13, 16, 16, 13, 20, 17)
        elif name == "settings":
            canvas.create_oval(7 * scale, 7 * scale, 17 * scale, 17 * scale, outline=color, width=width)
            canvas.create_oval(10 * scale, 10 * scale, 14 * scale, 14 * scale, outline=color, width=width)
            for angle in range(0, 360, 45):
                radians = math.radians(angle)
                line(
                    12 + 7 * math.cos(radians),
                    12 + 7 * math.sin(radians),
                    12 + 9 * math.cos(radians),
                    12 + 9 * math.sin(radians),
                )
        elif name == "file":
            canvas.create_rectangle(5 * scale, 3 * scale, 19 * scale, 21 * scale, outline=color, width=width)
            line(8, 9, 16, 9)
            line(8, 13, 16, 13)
            line(8, 17, 14, 17)
        elif name == "chart":
            line(3, 20, 3, 4)
            line(3, 20, 21, 20)
            line(6, 16, 10, 11, 14, 14, 19, 7)
        return canvas

    @staticmethod
    def _card(parent, title, icon="image"):
        panel = tk.Frame(parent, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        heading = tk.Frame(panel, bg=WHITE)
        heading.pack(fill="x", padx=16, pady=(13, 9))
        ImageRecognitionApp._icon(heading, icon).pack(side="left", padx=(0, 7))
        tk.Label(heading, text=title, font=("Arial", 12, "bold"), fg=TEXT, bg=WHITE).pack(side="left")
        body = tk.Frame(panel, bg=WHITE)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        return panel, body

    def show_home(self):
        self._clear_content()
        page = tk.Frame(self.content, bg=BACKGROUND)
        page.pack(fill="both", expand=True)
        page.grid_columnconfigure(0, weight=4, minsize=470)
        page.grid_columnconfigure(1, weight=6, minsize=570)
        page.grid_rowconfigure(0, weight=1)

        left = tk.Frame(page, bg=BACKGROUND)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=4)
        left.grid_rowconfigure(1, weight=5)

        select_panel, select_body = self._card(left, "Sélectionner une image", "image")
        select_panel.grid(row=0, column=0, sticky="nsew", pady=(0, 9))
        self._build_image_picker(select_body)

        settings_panel, settings_body = self._card(left, "Paramètres du modèle", "settings")
        settings_panel.grid(row=1, column=0, sticky="nsew", pady=(0, 0))
        self._build_settings(settings_body)

        preview_panel, preview_body = self._card(page, "Aperçu de l'image", "image")
        preview_panel.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        preview_body.grid_rowconfigure(0, weight=1)
        preview_body.grid_columnconfigure(0, weight=1)

        self.preview_canvas = tk.Canvas(
            preview_body,
            bg="#fafbfd",
            highlightbackground="#dce2e8",
            highlightthickness=1,
            bd=0,
        )
        self.preview_canvas.grid(row=0, column=0, sticky="nsew")
        self.preview_canvas.bind("<Configure>", self._draw_home_preview)

        sample_label = tk.Label(
            preview_body,
            text="Exemples d'images d'essai (cliquez pour tester) :",
            font=("Arial", 10, "bold"),
            fg=TEXT,
            bg=WHITE,
            anchor="w",
        )
        sample_label.grid(row=1, column=0, sticky="ew", pady=(13, 7))
        self._build_sample_cards(preview_body)
        self._draw_home_preview()

    def _build_image_picker(self, parent):
        top_text = "Glisser-déposer une image ici" if self.drag_and_drop_available else "Choisissez une image à analyser"
        drop = tk.Canvas(parent, height=210, bg=PALE_GREEN, highlightthickness=0, bd=0)
        drop.pack(fill="both", expand=True)
        rectangle = drop.create_rectangle(2, 2, 3, 3, outline="#a8cfb4", width=2, dash=(5, 4))

        contents = tk.Frame(drop, bg=PALE_GREEN)
        drop_window = drop.create_window(0, 0, window=contents)

        self._icon(contents, "image", "#778696", size=42, background=PALE_GREEN).pack(pady=(4, 0))
        tk.Label(contents, text=top_text, font=("Arial", 15, "bold"), fg=TEXT, bg=PALE_GREEN).pack(pady=(3, 1))
        tk.Label(
            contents,
            text="ou cliquez pour parcourir vos fichiers (.jpg, .png, .jpeg)",
            font=("Arial", 10),
            fg=MUTED,
            bg=PALE_GREEN,
        ).pack(pady=(0, 10))
        open_button = ttk.Button(
            contents,
            text="Ouvrir une image",
            bootstyle="success",
            command=self.open_image,
        )
        open_button.pack()
        tk.Label(contents, text="ou Sélectionner un fichier…", font=("Arial", 9), fg=MUTED, bg=PALE_GREEN).pack(
            pady=(7, 0)
        )

        def resize_drop(event):
            drop.coords(rectangle, 2, 2, event.width - 2, event.height - 2)
            drop.coords(drop_window, event.width / 2, event.height / 2)

        drop.bind("<Configure>", resize_drop)
        for widget in (drop, contents, open_button):
            self._register_drop_target(widget)

        tk.Label(
            parent,
            text="Format pris en charge : JPG, PNG • Taille maximale conseillée : 12 Mo",
            font=("Arial", 9),
            fg=MUTED,
            bg=WHITE,
        ).pack(pady=(8, 0))

    def _register_drop_target(self, widget):
        if self.drag_and_drop_available:
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", self._on_drop)

    def _on_drop(self, event):
        paths = self.root.tk.splitlist(event.data)
        if paths:
            self._select_image(paths[0])

    def _build_settings(self, parent):
        row = tk.Frame(parent, bg=WHITE)
        row.pack(fill="x", pady=(2, 8))
        tk.Label(row, text="Modèle :", font=("Arial", 10), fg=TEXT, bg=WHITE).pack(side="left")
        model_select = ttk.Combobox(
            row,
            state="readonly",
            values=("YOLOv5su (pré-entraîné)",),
            width=35,
        )
        model_select.current(0)
        model_select.pack(side="left", fill="x", expand=True, padx=(12, 0))

        tk.Label(
            parent,
            textvariable=self.confidence_text,
            font=("Arial", 10),
            fg=TEXT,
            bg=WHITE,
            anchor="w",
        ).pack(fill="x", pady=(5, 0))
        ttk.Scale(
            parent,
            from_=0.05,
            to=0.95,
            variable=self.confidence,
            command=self._update_confidence_text,
            bootstyle="success",
        ).pack(fill="x", pady=(5, 7))

        ttk.Checkbutton(
            parent,
            text="Afficher les labels",
            variable=self.show_labels,
            bootstyle="success",
        ).pack(anchor="w", pady=3)
        ttk.Checkbutton(
            parent,
            text="Afficher les scores (%)",
            variable=self.show_scores,
            bootstyle="success",
        ).pack(anchor="w", pady=3)
        ttk.Checkbutton(
            parent,
            text="Utiliser Matplotlib pour l'affichage",
            variable=self.use_matplotlib,
            bootstyle="success",
        ).pack(anchor="w", pady=3)

        self.detect_button = ttk.Button(
            parent,
            text="Lancer la détection YOLOv5",
            bootstyle="success",
            command=self.start_detection,
            state="disabled",
        )
        self.detect_button.pack(fill="x", pady=(10, 2), ipady=5)
        tk.Label(
            parent,
            text="Veuillez d'abord choisir une image",
            font=("Arial", 9),
            fg=MUTED,
            bg=WHITE,
        ).pack()

    def _update_confidence_text(self, _value=None):
        self.confidence_text.set(
            f"Seuil de confiance (Confidence Threshold) : {self.confidence.get():.2f}"
        )

    def _build_sample_cards(self, parent):
        row = tk.Frame(parent, bg=WHITE)
        row.grid(row=2, column=0, sticky="ew")
        for column in range(3):
            row.grid_columnconfigure(column, weight=1, uniform="samples")

        samples = self._sample_images()
        fallback_labels = (
            ("Rue / Circulation", "bus.jpg"),
            ("Personnes / Sport", "zidane.jpg"),
            ("Portrait / Exemple", "grace_hopper.jpg"),
        )
        self.sample_photos.clear()

        for index, (label, filename) in enumerate(fallback_labels):
            path = samples[index] if index < len(samples) else None
            card = tk.Frame(row, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
            card.grid(row=0, column=index, sticky="ew", padx=(0 if index == 0 else 5, 0))
            card.grid_columnconfigure(1, weight=1)
            card.bind("<Button-1>", lambda _event, image=path: self._select_image(image) if image else self.open_image())

            thumbnail = tk.Frame(card, bg=PALE_GREEN, width=48, height=42)
            thumbnail.grid(row=0, column=0, rowspan=2, padx=7, pady=6)
            thumbnail.grid_propagate(False)
            self._icon(thumbnail, "image", GREEN, size=24, background=PALE_GREEN).place(
                relx=0.5, rely=0.5, anchor="center"
            )
            if path:
                try:
                    image = Image.open(path).convert("RGB")
                    image = ImageOps.fit(image, (48, 42))
                    photo = ImageTk.PhotoImage(image)
                    self.sample_photos.append(photo)
                    for child in thumbnail.winfo_children():
                        child.destroy()
                    tk.Label(thumbnail, image=photo, bg=PALE_GREEN).place(relx=0.5, rely=0.5, anchor="center")
                except OSError:
                    pass
            title = tk.Label(card, text=label, font=("Arial", 9, "bold"), fg=TEXT, bg=WHITE, anchor="w")
            title.grid(row=0, column=1, sticky="sw", pady=(8, 0))
            sub = tk.Label(card, text=f"({filename})", font=("Arial", 8), fg=MUTED, bg=WHITE, anchor="w")
            sub.grid(row=1, column=1, sticky="nw", pady=(0, 8))
            for widget in (thumbnail, *thumbnail.winfo_children(), title, sub):
                widget.bind(
                    "<Button-1>",
                    lambda _event, image=path: self._select_image(image) if image else self.open_image(),
                )

    @staticmethod
    def _sample_images():
        images = []
        ultralytics_spec = importlib.util.find_spec("ultralytics")
        if ultralytics_spec and ultralytics_spec.origin:
            assets = Path(ultralytics_spec.origin).parent / "assets"
            for filename in ("bus.jpg", "zidane.jpg"):
                image = assets / filename
                if image.is_file():
                    images.append(image)

        matplotlib_spec = importlib.util.find_spec("matplotlib")
        if matplotlib_spec and matplotlib_spec.origin:
            image = Path(matplotlib_spec.origin).parent / "mpl-data" / "sample_data" / "grace_hopper.jpg"
            if image.is_file():
                images.append(image)
        return images

    def _draw_home_preview(self, _event=None):
        if not hasattr(self, "preview_canvas") or not self.preview_canvas.winfo_exists():
            return
        canvas = self.preview_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 100)
        height = max(canvas.winfo_height(), 100)
        if self.image_path:
            try:
                image = Image.open(self.image_path).convert("RGB")
                image.thumbnail((width - 30, height - 30), Image.Resampling.LANCZOS)
                self.preview_photo = ImageTk.PhotoImage(image)
                canvas.create_image(width / 2, height / 2, image=self.preview_photo, anchor="center")
            except OSError as error:
                canvas.create_text(width / 2, height / 2, text=f"Impossible d'ouvrir l'image : {error}", fill=MUTED)
            return

        center_x = width / 2
        center_y = height / 2 - 45
        canvas.create_rectangle(center_x - 27, center_y - 20, center_x + 27, center_y + 20, outline="#8292a2", width=2)
        canvas.create_oval(center_x - 15, center_y - 12, center_x - 8, center_y - 5, outline="#8292a2", width=2)
        canvas.create_line(
            center_x - 24, center_y + 14,
            center_x - 8, center_y - 3,
            center_x + 1, center_y + 8,
            center_x + 10, center_y,
            center_x + 24, center_y + 14,
            fill="#8292a2",
            width=2,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
        )
        canvas.create_text(
            width / 2,
            height / 2 + 38,
            text="Aucune image sélectionnée",
            font=("Arial", 17, "bold"),
            fill=TEXT,
        )
        canvas.create_text(
            width / 2,
            height / 2 + 80,
            text="Sélectionnez ou glissez une image pour démarrer l'analyse.\n"
            "YOLOv5 détecte automatiquement les personnes, véhicules, animaux\n"
            "et objets du quotidien.",
            font=("Arial", 10),
            fill=MUTED,
            justify="center",
        )

    def open_image(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Sélectionner une image",
            filetypes=IMAGE_FILTERS,
        )
        if path:
            self._select_image(path)

    def _select_image(self, path):
        if path is None:
            self.open_image()
            return
        image_path = Path(path)
        if not image_path.is_file():
            messagebox.showerror("Image introuvable", "Le fichier sélectionné n'existe pas.", parent=self.root)
            return
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            messagebox.showerror("Format non pris en charge", "Choisissez une image JPG ou PNG.", parent=self.root)
            return
        try:
            with Image.open(image_path) as image:
                self.image_size = image.size
                image.verify()
        except (OSError, ValueError) as error:
            messagebox.showerror("Image invalide", str(error), parent=self.root)
            return

        self.image_path = image_path
        self.detect_button.configure(state="normal")
        self.status_text.set(f"Image sélectionnée : {image_path.name}")
        self._draw_home_preview()

    def start_detection(self):
        if not self.image_path:
            return
        image_path = self.image_path
        confidence = self.confidence.get()
        show_labels = self.show_labels.get()
        show_scores = self.show_scores.get()

        self.detect_button.configure(state="disabled", text="Détection en cours…")
        self.status_text.set("Chargement du modèle et analyse de l'image…")
        self.status_badge.configure(text="Statut : Analyse en cours", bg="#fff5df", fg="#946b12")
        threading.Thread(
            target=self._detect_worker,
            args=(image_path, confidence, show_labels, show_scores),
            daemon=True,
        ).start()

    def _detect_worker(self, image_path, confidence, show_labels, show_scores):
        try:
            if self.model is None:
                from ultralytics import YOLO

                local_model = ROOT_DIR / "yolov5su.pt"
                self.model = YOLO(str(local_model) if local_model.is_file() else "yolov5su.pt")

            started = time.perf_counter()
            result = self.model(str(image_path), conf=confidence, verbose=False)[0]
            inference_ms = (time.perf_counter() - started) * 1000
            plotted = result.plot(labels=show_labels, conf=show_scores)
            annotated_rgb = plotted[:, :, ::-1].copy()
            rows = self._extract_rows(result)
            image_size = (result.orig_shape[1], result.orig_shape[0])
            self.root.after(
                0,
                lambda: self._show_results(rows, annotated_rgb, image_size, inference_ms),
            )
        except Exception as error:
            error_message = str(error)
            self.root.after(0, lambda: self._show_detection_error(error_message))

    @staticmethod
    def _extract_rows(result):
        rows = []
        if result.boxes is None:
            return rows

        boxes = result.boxes
        coordinates = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        classes = boxes.cls.cpu().tolist()
        for xyxy, confidence, class_id in zip(coordinates, confidences, classes):
            x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
            label = result.names[int(class_id)]
            rows.append(
                {
                    "label": label,
                    "confidence": float(confidence),
                    "x": x1,
                    "y": y1,
                    "w": max(0, x2 - x1),
                    "h": max(0, y2 - y1),
                }
            )
        return rows

    def _show_detection_error(self, error):
        self.detect_button.configure(state="normal", text="Lancer la détection YOLOv5")
        self.status_badge.configure(text="Statut : Erreur", bg="#fdecec", fg="#a33838")
        self.status_text.set("La détection n'a pas pu aboutir")
        messagebox.showerror(
            "Erreur pendant la détection",
            "La détection a échoué.\n\n"
            f"{error}\n\n"
            "Vérifiez les dépendances avec : python -m pip install -r requirements.txt",
            parent=self.root,
        )

    def _show_results(self, rows, annotated_rgb, image_size, inference_ms):
        self.result_rows = rows
        self.annotated_rgb = annotated_rgb
        self.image_size = image_size
        self.inference_ms = inference_ms
        self.status_badge.configure(
            text=f"Statut : Terminé en {inference_ms:.0f} ms",
            bg="#eaf7ef",
            fg="#327a56",
        )
        self.status_text.set(f"Prêt • {len(rows)} objet(s) détecté(s) dans {self.image_path.name}")
        self.show_results_page()

    def show_results_page(self):
        self._clear_content()
        page = tk.Frame(self.content, bg=BACKGROUND)
        page.pack(fill="both", expand=True)
        page.grid_columnconfigure(0, weight=4, minsize=470)
        page.grid_columnconfigure(1, weight=6, minsize=570)
        page.grid_rowconfigure(0, weight=4)
        page.grid_rowconfigure(1, weight=6)

        left = tk.Frame(page, bg=BACKGROUND)
        left.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(9, 0))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=3)
        left.grid_rowconfigure(1, weight=7)

        info_panel, info_body = self._card(left, "Informations fichier", "file")
        info_panel.grid(row=0, column=0, sticky="nsew", pady=(0, 9))
        self._build_file_info(info_body)

        detections_panel, detections_body = self._card(
            left,
            f"Objets détectés ({len(self.result_rows)} trouvés)",
            "settings",
        )
        detections_panel.grid(row=1, column=0, sticky="nsew")
        self._build_detection_table(detections_body)

        plot_panel, plot_body = self._card(page, "Résultat de la détection : Matplotlib View", "chart")
        plot_panel.grid(row=0, column=0, columnspan=2, sticky="nsew")
        plot_body.grid_rowconfigure(0, weight=1)
        plot_body.grid_columnconfigure(0, weight=1)
        self._build_result_plot(plot_body)

    def _build_file_info(self, parent):
        image_name = self.image_path.name if self.image_path else "Non disponible"
        values = (
            ("Nom :", image_name),
            ("Résolution :", f"{self.image_size[0]} × {self.image_size[1]} px"),
            ("Temps d'inférence :", f"{self.inference_ms:.1f} ms"),
            ("Modèle :", "YOLOv5su (Ultralytics)"),
            ("Confiance minimale :", f"{self.confidence.get():.2f}"),
        )
        for label, value in values:
            row = tk.Frame(parent, bg=WHITE)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=label, font=("Arial", 10), fg=MUTED, bg=WHITE, anchor="w").pack(side="left")
            tk.Label(
                row,
                text=value,
                font=("Arial", 10),
                fg=TEXT,
                bg=WHITE,
                anchor="e",
            ).pack(side="right", fill="x", expand=True, padx=(8, 0))

    def _build_detection_table(self, parent):
        table_frame = tk.Frame(parent, bg=WHITE)
        table_frame.pack(fill="both", expand=True)
        tree = tk_ttk.Treeview(
            table_frame,
            columns=("label", "details"),
            show="headings",
            selectmode="browse",
        )
        tree.heading("label", text="Label")
        tree.heading("details", text="Mesures/coordonnées x, y, w, h")
        tree.column("label", width=130, minwidth=110, stretch=False)
        tree.column("details", width=330, minwidth=210, stretch=True)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for index, (background, foreground) in enumerate(CLASS_COLORS):
            tree.tag_configure(f"class_{index}", background=background, foreground=foreground)

        if not self.result_rows:
            tree.insert("", "end", values=("Aucun objet", "Aucune détection au seuil choisi"))
        else:
            for index, row in enumerate(self.result_rows):
                label = f"{row['label']} [{row['confidence']:.2f}]"
                details = (
                    f"{row['label']} • {row['confidence']:.0%} • "
                    f"(x:{row['x']}, y:{row['y']}, w:{row['w']}, h:{row['h']}) px"
                )
                tree.insert("", "end", values=(label, details), tags=(f"class_{index % len(CLASS_COLORS)}",))

        buttons = tk.Frame(parent, bg=WHITE)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(
            buttons,
            text="Sauvegarder l'image annotée",
            bootstyle="secondary-outline",
            command=self.save_annotated_image,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(
            buttons,
            text="Exporter les données (CSV/JSON)",
            bootstyle="secondary-outline",
            command=self.export_data,
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Button(
            parent,
            text="Ouvrir une autre image",
            bootstyle="success",
            command=self.show_home,
        ).pack(fill="x", pady=(8, 0), ipady=3)

    def _build_result_plot(self, parent):
        if self.use_matplotlib.get():
            figure = Figure(figsize=(7, 5), dpi=100, facecolor=WHITE)
            axes = figure.add_subplot(111)
            axes.imshow(self.annotated_rgb)
            axes.set_title(
                f"YOLOv5su Detection - {self.image_path.name} "
                f"({len(self.result_rows)} objets détectés • {self.inference_ms:.0f} ms)",
                fontsize=11,
            )
            figure.tight_layout()
            canvas = FigureCanvasTkAgg(figure, master=parent)
            canvas.draw()
            canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
            toolbar = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
            toolbar.update()
            toolbar.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        else:
            image = Image.fromarray(self.annotated_rgb)
            image.thumbnail((900, 650), Image.Resampling.LANCZOS)
            self.result_photo = ImageTk.PhotoImage(image)
            tk.Label(parent, image=self.result_photo, bg=WHITE).grid(row=0, column=0, sticky="nsew")

    def save_annotated_image(self):
        if self.annotated_rgb is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Sauvegarder l'image annotée",
            initialfile=f"{self.image_path.stem}_detection.jpg",
            defaultextension=".jpg",
            filetypes=(("JPEG", "*.jpg"), ("PNG", "*.png")),
        )
        if not path:
            return
        try:
            Image.fromarray(self.annotated_rgb).save(path)
        except OSError as error:
            messagebox.showerror("Sauvegarde impossible", str(error), parent=self.root)
            return
        self.status_text.set(f"Image annotée enregistrée : {Path(path).name}")

    def export_data(self):
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Exporter les détections",
            initialfile=f"{self.image_path.stem}_detections.csv",
            defaultextension=".csv",
            filetypes=(("CSV", "*.csv"), ("JSON", "*.json")),
        )
        if not path:
            return
        destination = Path(path)
        metadata = {
            "image": self.image_path.name,
            "width": self.image_size[0],
            "height": self.image_size[1],
            "model": "YOLOv5su",
            "confidence_threshold": self.confidence.get(),
            "inference_ms": round(self.inference_ms, 2),
            "detections": self.result_rows,
        }
        try:
            if destination.suffix.lower() == ".json":
                destination.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                with destination.open("w", newline="", encoding="utf-8-sig") as file:
                    writer = csv.DictWriter(
                        file,
                        fieldnames=("label", "confidence", "x", "y", "w", "h"),
                    )
                    writer.writeheader()
                    writer.writerows(self.result_rows)
        except OSError as error:
            messagebox.showerror("Export impossible", str(error), parent=self.root)
            return
        self.status_text.set(f"Données exportées : {destination.name}")

    def _clear_content(self):
        for widget in self.content.winfo_children():
            widget.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    ImageRecognitionApp().run()
