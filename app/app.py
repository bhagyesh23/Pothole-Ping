import os
import numpy as np
import streamlit as st
from datetime import date
from PIL import Image, ImageOps
from tf_keras.models import load_model
from tf_keras.layers import DepthwiseConv2D

HERE = os.path.dirname(__file__)
CONFIDENCE_LIMIT = 0.60

# Prototype lookup tables (verify against official PMC / PCMC listings before real use)
AREAS = {
    "Kothrud": "PMC", "Baner": "PMC", "Hadapsar": "PMC", "Shivajinagar": "PMC",
    "Pimpri": "PCMC", "Chinchwad": "PCMC", "Nigdi": "PCMC", "Akurdi": "PCMC",
}
CORPORATION = {
    "PMC": "Pune Municipal Corporation (PMC)",
    "PCMC": "Pimpri Chinchwad Municipal Corporation (PCMC)",
}
DEPARTMENT = {
    "Pothole": "Road / Engineering Department",
    "Garbage": "Solid Waste Management Department",
}
CLASS_TO_ISSUE = {"pothole": "Pothole", "garbage": "Garbage", "normal_road": "None"}


# Small fix so Teachable Machine models load correctly
class FixedDepthwiseConv2D(DepthwiseConv2D):
    def __init__(self, **kwargs):
        kwargs.pop("groups", None)
        super().__init__(**kwargs)


@st.cache_resource
def load_everything():
    model = load_model(
        os.path.join(HERE, "keras_model.h5"),
        custom_objects={"DepthwiseConv2D": FixedDepthwiseConv2D},
        compile=False,
    )
    with open(os.path.join(HERE, "labels.txt")) as f:
        labels = [line.strip().split(" ", 1)[1] for line in f if line.strip()]
    return model, labels


def predict(image, model, labels):
    img = ImageOps.fit(image.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
    arr = (np.asarray(img).astype(np.float32) / 127.5) - 1
    probs = model.predict(arr[np.newaxis, ...], verbose=0)[0]
    names = [l.lower().replace(" ", "_") for l in labels]
    return dict(zip(names, [float(p) for p in probs]))


model, labels = load_everything()

st.title("Pothole-Ping")
st.write("Upload a photo of a street issue to generate a complaint.")
st.caption("Prototype. Please do not include people or vehicle number plates in your photo.")

photo = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])

if photo:
    image = Image.open(photo)
    st.image(image, caption="Your photo")

    scores = predict(image, model, labels)
    best = max(scores, key=scores.get)
    confidence = scores[best]

    st.subheader("1. AI detection")
    for name, p in scores.items():
        st.write(f"{name}: {p * 100:.1f}%")

    if confidence < CONFIDENCE_LIMIT:
        st.warning("The AI is not confident about this photo. Please upload a clearer photo of the issue.")
        st.stop()
    if CLASS_TO_ISSUE.get(best) == "None":
        st.info("This looks like a normal road with no issue. Please upload a photo showing a pothole or garbage.")
        st.stop()

    st.success(f"Detected: {best} ({confidence * 100:.1f}% confidence)")

    st.subheader("2. Confirm details")
    options = ["Pothole", "Garbage"]
    issue = st.selectbox(
        "Issue type (correct it if the AI is wrong)",
        options,
        index=options.index(CLASS_TO_ISSUE[best]),
    )
    area = st.selectbox("Area", list(AREAS.keys()))
    road = st.selectbox("Road type", ["Main road", "Regular road", "Lane / side road"])
    near_sensitive = st.checkbox("Near a school or hospital")
    hazard = st.checkbox("Blocking traffic or causing a safety hazard")

    # Simple, transparent severity rules (our own prototype rules)
    score = 0
    if road == "Main road":
        score += 1
    if near_sensitive:
        score += 1
    if hazard:
        score += 2

    if score >= 2:
        severity = "High"
    elif score == 1:
        severity = "Medium"
    else:
        severity = "Low"

    corporation = CORPORATION[AREAS[area]]
    department = DEPARTMENT[issue]

    st.subheader("3. Result")
    st.write("**Issue:**", issue)
    st.write("**Severity (suggested):**", severity)
    st.write("**Department:**", department, "-", corporation)

    st.subheader("4. Review your complaint")
    name = st.text_input("Your name (optional)")

    draft = f"""To,
The Ward Officer / Assistant Municipal Commissioner
{department}
{corporation}

Date: {date.today().strftime('%d %B %Y')}

Subject: Complaint regarding {issue.lower()} at {area} ({severity} priority)

Respectfully,

I would like to bring to your notice a {issue.lower()} on a {road.lower()} in the {area} area.
The issue appears to be of {severity.lower()} severity{" and is near a school or hospital" if near_sensitive else ""}{" and is blocking traffic or creating a safety hazard" if hazard else ""}.
A photograph of the issue is attached.

I request you to kindly take the necessary action at the earliest.

Thank you.

Yours faithfully,
{name if name else "[Your name]"}"""

    final_text = st.text_area("Edit the complaint if needed", draft, height=380)

    reviewed = st.checkbox("I have reviewed this complaint and it is correct")
    if reviewed:
        st.success("Ready to send. Copy the text below and submit it through the official PMC / PCMC channel.")
        st.code(final_text)