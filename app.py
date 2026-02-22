import streamlit as st
import torch
from torchvision import models,transforms
from PIL import Image

st.title("Deepfake Image Detector")

# image transform
transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# load model once
@st.cache_resource
def load_model():
    model=models.resnet18()
    model.fc=torch.nn.Linear(model.fc.in_features,2)
    model.load_state_dict(torch.load("model.pth",map_location="cpu"))
    model.eval()
    return model

model=load_model()

# upload image
file=st.file_uploader("Upload image")

if file:
    img=Image.open(file).convert("RGB")
    st.image(img,caption="Uploaded Image",width=300)

    img=transform(img).unsqueeze(0)

    with torch.no_grad():
        out=model(img)
        pred=out.argmax(1).item()

    if pred==0:
        st.success("REAL IMAGE")
    else:
        st.error("FAKE IMAGE")