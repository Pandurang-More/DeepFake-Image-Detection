import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
from transformers import pipeline

st.set_page_config(page_title="Deepfake Detector", layout="centered")

st.title("🔍 Deepfake Image Detector")
st.write("Upload an image to check whether it is REAL or FAKE.")

# ==========================
# 1. Device
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# 2. Image Transform
# ==========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ==========================
# 3. Load CNN Model
# ==========================
@st.cache_resource
def load_model():
    model = models.resnet18()
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

# ==========================
# 4. Load Transformer LLM
# ==========================
@st.cache_resource
def load_llm():
    generator = pipeline("text-generation", model="distilgpt2")
    return generator

llm = load_llm()

# ==========================
# 5. Upload Image
# ==========================
file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if file is not None:

    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    classes = ["FAKE", "REAL"]
    label = classes[predicted.item()]
    confidence = confidence.item() * 100

    st.subheader("Prediction Result")

    if label == "REAL":
        st.success(f"✅ REAL IMAGE ({confidence:.2f}% confidence)")
    else:
        st.error(f"🚨 FAKE IMAGE ({confidence:.2f}% confidence)")

    # ==========================
    # 6. AI Generated Explanation
    # ==========================
    st.subheader("🧠 AI-Generated Explanation")

    prompt = f"""
An AI deepfake detection model classified the uploaded image as {label}
with {confidence:.2f}% confidence.
Explain in simple technical terms why such a model might make this decision.
"""

    with st.spinner("Generating explanation..."):
        response = llm(prompt, max_length=120, num_return_sequences=1)
        explanation = response[0]["generated_text"]

    st.write(explanation)