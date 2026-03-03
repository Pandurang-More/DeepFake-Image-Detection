import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F

# ==========================
# 1. Device
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# 2. Same Transform as test_transform
# ==========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ==========================
# 3. Load Model
# ==========================
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("model.pth", map_location=device))
model.to(device)
model.eval()

# ==========================
# 4. Load Image
# ==========================
img = Image.open("test.jpg").convert("RGB")
img = transform(img).unsqueeze(0).to(device)

# ==========================
# 5. Predict
# ==========================
with torch.no_grad():
    output = model(img)
    probabilities = F.softmax(output, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

label = predicted.item()
confidence = confidence.item() * 100

classes = ["FAKE", "REAL"]

print("Prediction:", classes[label])
print("Confidence: {:.2f}%".format(confidence))