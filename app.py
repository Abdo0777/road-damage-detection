import gradio as gr
from ultralytics import YOLO

# Local relative path — put road_damage_best.pt in the same folder as this file
model = YOLO("road_damage_best.pt")


def detect_damage(image, conf_threshold):
    results = model.predict(image, conf=conf_threshold, imgsz=640)
    annotated = results[0].plot(line_width=3, font_size=16)
    annotated_rgb = annotated[:, :, ::-1]

    boxes = results[0].boxes
    if len(boxes) == 0:
        summary = "✅ No damage detected."
    else:
        class_names = model.names
        counts = {}
        for cls_id in boxes.cls.tolist():
            name = class_names[int(cls_id)]
            counts[name] = counts.get(name, 0) + 1
        lines = [f"🔹 **{name}**: {count}" for name, count in counts.items()]
        summary = f"⚠️ **{len(boxes)} damage instance(s) found:**\n\n" + "\n".join(lines)

    return annotated_rgb, summary


def detect_webcam(frame, conf_threshold):
    if frame is None:
        return None
    results = model.predict(frame, conf=conf_threshold, imgsz=640, verbose=False)
    annotated = results[0].plot(line_width=3, font_size=16)
    return annotated[:, :, ::-1]


# ── Theme: dark navy / lime green ──
custom_css = """
.gradio-container { background: linear-gradient(135deg, #0a1128 0%, #16213e 100%) !important; }
#title { color: #c6ff00 !important; text-align: center; font-weight: 800; text-shadow: 0 0 12px rgba(198,255,0,0.4); }
#subtitle { color: #b8c4d9 !important; text-align: center; }
.gr-button { background: #c6ff00 !important; color: #0a1128 !important; font-weight: 700 !important; border: none !important; }
.gr-button:hover { background: #a8e000 !important; }
label { color: #c6ff00 !important; font-weight: 600 !important; }
"""

theme = gr.themes.Base(primary_hue="lime", secondary_hue="slate", neutral_hue="slate").set(
    body_background_fill="#0a1128",
    block_background_fill="#16213e",
    block_border_color="#c6ff00",
    button_primary_background_fill="#c6ff00",
    button_primary_text_color="#0a1128",
)

with gr.Blocks(css=custom_css, theme=theme, title="Road Damage Detection") as demo:
    gr.Markdown("# 🛣️ Road Damage Detection", elem_id="title")
    gr.Markdown(
        "YOLOv9t (tuned) — best of 4 compared models | mAP50: **0.496** | "
        "mAP50-95: **0.293** | Size: **4.6 MB**",
        elem_id="subtitle",
    )

    with gr.Tabs():
        with gr.Tab("📷 Image Detection"):
            with gr.Row():
                with gr.Column():
                    input_image = gr.Image(type="numpy", label="📤 Upload Road Image")
                    conf_slider = gr.Slider(
                        0.1, 0.9, value=0.25, step=0.05, label="🎯 Confidence Threshold"
                    )
                    detect_btn = gr.Button("🔍 Detect Damage", variant="primary", size="lg")
                with gr.Column():
                    output_image = gr.Image(type="numpy", label="🖼️ Detection Result")
                    output_text = gr.Markdown()
            detect_btn.click(
                fn=detect_damage,
                inputs=[input_image, conf_slider],
                outputs=[output_image, output_text],
            )
            input_image.change(
                fn=detect_damage,
                inputs=[input_image, conf_slider],
                outputs=[output_image, output_text],
            )

        with gr.Tab("🔴 Live Webcam Detection"):
            with gr.Row():
                with gr.Column():
                    webcam_input = gr.Image(
                        sources=["webcam"], streaming=True, label="📹 Live Feed"
                    )
                    webcam_conf_slider = gr.Slider(
                        0.1, 0.9, value=0.25, step=0.05, label="🎯 Confidence Threshold"
                    )
                with gr.Column():
                    webcam_output = gr.Image(label="🖼️ Live Detection")
            webcam_input.stream(
                fn=detect_webcam,
                inputs=[webcam_input, webcam_conf_slider],
                outputs=webcam_output,
                stream_every=0.1,
            )

    gr.Markdown(
        "---\n*Classes: alligator cracking · block cracking · crack · "
        "longitudinal crack · pothole · transverse crack*"
    )

if __name__ == "__main__":
    demo.launch()
