"""Fabric defect segmentation demo (Gradio).

    python app/app.py --weights weights/best.pt          # local: http://127.0.0.1:7860
    python app/app.py --weights weights/best.pt --share  # public link (e.g. from Colab)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import gradio as gr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import CLASS_COLORS_HEX, CLASS_NAMES, list_images, upright  # noqa: E402
from inference import draw, load_model, predict  # noqa: E402

COLUMNS = ["#", "Defect", "Confidence", "Area (% of image)"]


def build(weights: str, imgsz: int = 640, device=None) -> gr.Blocks:
    model = load_model(weights)

    def run(img: Image.Image | None, conf: float):
        if img is None:
            return None, "Upload a fabric photo first.", []
        img = upright(img)  # phone photos: apply the rotation tag so masks line up
        dets = predict(model, img, conf=conf, imgsz=imgsz, device=device)
        annotated = draw(img, dets)
        if not dets:
            verdict = "### ✅ No defects found\nThe fabric looks defect-free at this confidence threshold."
        else:
            counts = {c: sum(d["class"] == c for d in dets) for c in CLASS_NAMES}
            parts = ", ".join(f"{n} {c}" for c, n in counts.items() if n)
            verdict = f"### ⚠️ {len(dets)} defect{'s' if len(dets) > 1 else ''} found\n{parts}"
        rows = [[i + 1, d["class"], round(d["conf"], 3), round(d["area_pct"], 3)]
                for i, d in enumerate(sorted(dets, key=lambda d: -d["conf"]))]
        return annotated, verdict, rows

    legend = " ".join(f"<span style='display:inline-flex;align-items:center;gap:6px;margin-right:14px'>"
                      f"<span style='width:12px;height:12px;border-radius:3px;background:{c}'></span>{n}</span>"
                      for n, c in zip(CLASS_NAMES, CLASS_COLORS_HEX))
    examples_dir = ROOT / "data" / "processed" / "yolo" / "test" / "images"
    examples = [[str(p)] for p in list_images(examples_dir)[:: 25][:8]] if examples_dir.exists() else []

    with gr.Blocks(title="Fabric Defect Segmentation") as demo:
        gr.Markdown("# Fabric Defect Segmentation\nUpload a photo of fabric. The YOLOv11-seg model outlines "
                    "**needle marks, holes, missing yarn and stains**.")
        gr.HTML(f"<div style='font-size:14px'>{legend}</div>")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Fabric photo")
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold",
                                 info="Lower = finds more (and more false alarms)")
                btn = gr.Button("Detect defects", variant="primary")
            with gr.Column():
                out_img = gr.Image(type="pil", label="Detected defects")
                verdict = gr.Markdown()
                table = gr.Dataframe(headers=COLUMNS, label="Detections", interactive=False)
        btn.click(run, [inp, conf], [out_img, verdict, table])
        inp.upload(run, [inp, conf], [out_img, verdict, table])
        if examples:
            gr.Examples(examples, inputs=[inp], label="Test-set examples")
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.environ.get("FABRIC_WEIGHTS", str(ROOT / "weights" / "best.pt")))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if not Path(a.weights).exists():
        sys.exit(f"Weights not found: {a.weights}\nTrain first (src/train_yolo.py) or pass --weights.")
    build(a.weights, a.imgsz, a.device).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
