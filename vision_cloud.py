import streamlit as st
import requests
import numpy as np
import cv2
from PIL import Image

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI Vision Detector", layout="wide")

# ---------------- CSS ----------------
st.markdown("""
<style>
body {background-color: #0E1117;}
h1, h2, h3 {color: #00FFAA;}
.block-container {padding-top: 2rem;}
.card {
    padding: 15px;
    border-radius: 12px;
    background-color: #1c1f26;
}
</style>
""", unsafe_allow_html=True)

# ---------------- AZURE ----------------
VISION_ENDPOINT = ""
VISION_KEY = ""

# ---------------- HEADER ----------------
st.title("🎯 AI Human & Object Detection Dashboard")
st.markdown("Detect people and objects from images using AI")

# ---------------- UPLOAD ----------------
file = st.file_uploader("📤 Upload Image", type=["jpg", "png"])

if file:
    image = Image.open(file)
    img_array = np.array(image)

    col1, col2 = st.columns([1,1])

    # Show image
    with col1:
        st.subheader("🖼 Original Image")
        st.image(image, use_container_width=True)

    if st.button("🔍 Detect Objects & Humans"):
        with st.spinner("Analyzing..."):

            # API Call
            url = VISION_ENDPOINT + "/vision/v3.2/detect"
            headers = {
                "Ocp-Apim-Subscription-Key": VISION_KEY,
                "Content-Type": "application/octet-stream"
            }

            response = requests.post(url, headers=headers, data=file.getvalue())
            result = response.json()

            human_list = []
            object_list = []

            # Detection Loop
            for obj in result.get("objects", []):
                rect = obj["rectangle"]
                x, y, w, h = rect["x"], rect["y"], rect["w"], rect["h"]
                label = obj["object"]
                confidence = obj["confidence"]

                if label.lower() == "person":
                    color = (255, 0, 0)  # RED
                    human_list.append(f"{label} ({confidence:.2f})")
                else:
                    color = (0, 255, 0)  # GREEN
                    object_list.append(f"{label} ({confidence:.2f})")

                # Draw box
                cv2.rectangle(img_array, (x, y), (x+w, y+h), color, 2)
                cv2.putText(img_array, f"{label} {confidence:.2f}",
                            (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ---------------- OUTPUT ----------------
        with col2:
            st.subheader("📊 Detection Results")

            colA, colB = st.columns(2)

            with colA:
                st.markdown("### 🧍 Humans")
                st.metric("Count", len(human_list))
                for h in human_list:
                    st.success(h)

            with colB:
                st.markdown("### 📦 Objects")
                st.metric("Count", len(object_list))
                for o in object_list:
                    st.info(o)

        # Processed image
        st.markdown("### 🎯 Detected Image")
        st.image(img_array, use_container_width=True)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("💡 Powered by Azure AI | Smart Vision System")
