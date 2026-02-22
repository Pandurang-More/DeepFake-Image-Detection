import torch
from torchvision import models,transforms
from PIL import Image

# image transform
transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# load model
model=models.resnet18()
model.fc=torch.nn.Linear(model.fc.in_features,2)
model.load_state_dict(torch.load("model.pth"))
model.eval()

# load test image (PUT YOUR IMAGE NAME HERE)
img=Image.open("test.jpg").convert("RGB")

img=transform(img).unsqueeze(0)

# predict
with torch.no_grad():
    out=model(img)
    pred=out.argmax(1).item()

if pred==0:
    print("FAKE IMAGE")
else:
    print("REAL IMAGE")