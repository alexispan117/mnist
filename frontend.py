"""
MNIST Digit Predictor - Streamlit Frontend (28×28)
Provides a drawable canvas for users to draw digits and get CNN predictions.
Run with: streamlit run frontend.py
"""
import streamlit as st
import numpy as np
import requests
from PIL import Image
import time

# Page config
st.set_page_config(
    page_title="MNIST Digit Predictor",
    page_icon="✏️",
    layout="centered",
)

st.title("✏️ MNIST Digit Predictor (CNN 28×28)")
st.markdown(
    "Draw a digit (0-9) on the canvas below. "
    "Your drawing is sent to a PyTorch CNN for real-time prediction."
)

# Backend URL
BACKEND_URL = st.sidebar.text_input(
    "Backend API URL",
    value="http://localhost:8000",
    help="The URL of the FastAPI backend server",
)

# Check backend health
try:
    resp = requests.get(f"{BACKEND_URL}/health", timeout=2)
    if resp.status_code == 200:
        health = resp.json()
        if health.get("model_loaded"):
            st.sidebar.success("✅ Backend connected (PyTorch CNN)")
        else:
            st.sidebar.error("⚠️ Model not loaded — run train_model.py first")
    else:
        st.sidebar.warning("⚠️ Backend unreachable")
except requests.exceptions.ConnectionError:
    st.sidebar.error(
        "❌ Cannot connect to backend.\n\n"
        "Start it with:\n```\nuvicorn backend:app --port 8000\n```"
    )

# --- Canvas ---
st.subheader("Draw a digit below:")

try:
    from streamlit_drawable_canvas import st_canvas

    # 280×280 canvas: 10× scale from 28×28 for comfortable drawing
    canvas_result = st_canvas(
        fill_color="#000000",       # black background
        stroke_width=18,            # thick pen for clear strokes
        stroke_color="#FFFFFF",     # white ink
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
        update_streamlit=True,
    )

    col1, col2, col3 = st.columns([2, 1, 2])

    with col1:
        predict_clicked = st.button(
            "🔍 Predict", type="primary", use_container_width=True
        )

    with col2:
        clear_clicked = st.button("🗑️ Clear", use_container_width=True)

    if clear_clicked:
        st.rerun()

    if predict_clicked:
        if canvas_result.image_data is None:
            st.warning("Please draw a digit on the canvas first.")
        else:
            with st.spinner("Processing..."):
                # Canvas returns RGBA uint8 array (280, 280, 4)
                img_data = canvas_result.image_data.astype(np.uint8)

                # Convert to grayscale PIL image
                img = Image.fromarray(img_data).convert("L")

                # Resize to 28×28 (what the CNN expects)
                img_28 = img.resize((28, 28), Image.Resampling.LANCZOS)

                # Extract pixel values [0, 255]
                pixels = np.array(img_28, dtype=np.float64).flatten().tolist()

                # Show processed image (zoomed for visibility)
                with col3:
                    st.image(
                        img_28.resize((140, 140), Image.Resampling.NEAREST),
                        caption="Processed (28×28, zoomed)",
                        width=140,
                    )

            # Send to backend
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/predict",
                    json={"pixels": pixels},
                    timeout=5,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    pred = result["prediction"]
                    conf = result["confidence"]

                    st.success(
                        f"### Predicted: **{pred}** "
                        f"(confidence: {conf:.2%})"
                    )

                    # Show all probabilities as a bar chart
                    st.bar_chart(
                        {
                            str(i): p
                            for i, p in enumerate(result["probabilities"])
                        },
                        use_container_width=True,
                    )

                    # Show top-3 predictions
                    probs = result["probabilities"]
                    top3 = sorted(
                        enumerate(probs), key=lambda x: x[1], reverse=True
                    )[:3]
                    st.caption(
                        "Top 3: " + " | ".join(
                            f"**{d}**: {p:.2%}" for d, p in top3
                        )
                    )
                else:
                    st.error(f"Backend error: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to backend. "
                    "Make sure it's running on port 8000."
                )

except ImportError:
    st.warning(
        "streamlit-drawable-canvas not installed.\n\n"
        "Install: `pip install streamlit-drawable-canvas`"
    )

    # Fallback: manual pixel input (28×28 = 784 values)
    st.markdown("---")
    st.markdown("### Fallback: Manual Pixel Input (28×28)")
    st.markdown(
        "Enter 784 comma-separated pixel values (0=black, 255=white):"
    )

    pixels_input = st.text_area(
        "Pixel values:",
        placeholder="0,0,0,...,255,255,0,... (784 values)",
        height=120,
    )

    if st.button("🔍 Predict from Input"):
        try:
            pixels = [
                float(x.strip())
                for x in pixels_input.split(",")
                if x.strip()
            ]
            if len(pixels) != 784:
                st.error(f"Expected 784 values, got {len(pixels)}")
            else:
                resp = requests.post(
                    f"{BACKEND_URL}/predict",
                    json={"pixels": pixels},
                    timeout=5,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(
                        f"### Predicted: **{result['prediction']}** "
                        f"(confidence: {result['confidence']:.2%})"
                    )
                    st.bar_chart(
                        {
                            str(i): p
                            for i, p in enumerate(result["probabilities"])
                        }
                    )
        except Exception as e:
            st.error(f"Error: {e}")

# --- Sidebar ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 🚀 How to Run")

st.sidebar.markdown("**Step 1 — Train the model:**")
st.sidebar.code(
    "cd mnist\n"
    "python train_model.py"
)

st.sidebar.markdown("**Step 2 — Start backend:**")
st.sidebar.code(
    "cd mnist\n"
    "uvicorn backend:app --port 8000 --reload"
)

st.sidebar.markdown("**Step 3 — Start frontend:**")
st.sidebar.code(
    "cd mnist\n"
    "streamlit run frontend.py"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📐 Model Info")
st.sidebar.markdown("| Property | Value |")
st.sidebar.markdown("|----------|-------|")
st.sidebar.markdown("| Input | 28×28 grayscale |")
st.sidebar.markdown("| Architecture | 3-layer CNN + BN |")
st.sidebar.markdown("| Parameters | ~220K |")
st.sidebar.markdown("| Classes | 0-9 digits |")
st.sidebar.markdown("| Augmentation | Rotation, scale, translate |")
st.sidebar.markdown("| Expected accuracy | >99% |")

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Drawing Tips")
st.sidebar.markdown(
    "- Draw **centered** and **large**\n"
    "- Use the full canvas height\n"
    "- Thick strokes work better\n"
    "- The model sees a 28×28 downscaled version"
)
