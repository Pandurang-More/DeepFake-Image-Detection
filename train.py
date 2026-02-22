import torch
from torchvision import datasets,transforms,models
from torch.utils.data import DataLoader
from torch import nn,optim

print("Loading dataset...")

transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

train_data=datasets.ImageFolder("train",transform=transform)

print("Images found:",len(train_data))

train_loader=DataLoader(
    train_data,
    batch_size=32,
    shuffle=True,
    num_workers=0   # VERY IMPORTANT for Windows
)

print("Loading model...")

model=models.resnet18(weights="DEFAULT")
model.fc=nn.Linear(model.fc.in_features,2)

loss_fn=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)

print("Training started...")

for epoch in range(5):
    print("Epoch",epoch+1)

    for i,(img,label) in enumerate(train_loader):

        out=model(img)
        loss=loss_fn(out,label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i%10==0:
            print("batch",i)

torch.save(model.state_dict(),"model.pth")

print("DONE MODEL CREATED")