from tqdm import tqdm
import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch import nn, optim

# ==============================
# 1. Device Configuration
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==============================
# 2. Data Preprocessing & Augmentation
# ==============================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

print("Loading datasets...")

# Use small dataset
train_data = datasets.ImageFolder("train_small", transform=train_transform)
test_data = datasets.ImageFolder("test_small", transform=test_transform)

print("Train Images:", len(train_data))
print("Test Images:", len(test_data))
print("Class mapping:", train_data.class_to_idx)

# Create DataLoaders
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)
# ==============================
# 3. Load Transfer Learning Model
# ==============================

model = models.resnet18(weights="DEFAULT")

# Freeze all pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, 2)

model = model.to(device)

# ==============================
# 4. Loss, Optimizer & Scheduler
# ==============================

loss_fn = nn.CrossEntropyLoss()

# Train only final layer
optimizer = optim.Adam(model.fc.parameters(), lr=0.0001)

scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ==============================
# 5. Training Loop
# ==============================

epochs = 10

for epoch in range(epochs):

    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    print(f"\nEpoch {epoch+1}/{epochs}")

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):

        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_acc = 100 * correct / total
    print("Train Loss:", running_loss / len(train_loader))
    print("Train Accuracy:", train_acc)

    # ==========================
    # 6. Evaluation
    # ==========================

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100 * correct / total
    print("Test Accuracy:", test_acc)

    # Step learning rate scheduler
    scheduler.step()

# ==============================
# 7. Save Model
# ==============================

torch.save(model.state_dict(), "model.pth")
print("\nModel Saved Successfully ✅")