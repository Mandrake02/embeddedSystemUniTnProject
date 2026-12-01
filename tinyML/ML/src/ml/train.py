from pathlib import Path
from time import time
import torch 
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dscnn import dscnn
from device import get_device
from esc50FilteredDataset import preprocessData, getEsc50Dataloader

# Auxiliary function
def specAugment(spectograms, maxFreqMask = 4, maxTimeMask = 4):
  augmented = spectograms.clone()
  batchSize, _, numMels, timeSteps = augmented.shape

  for i in range(batchSize):
      f = torch.randint(0, maxFreqMask+1, (1,)).item()
      if f > 0:
        f0 = torch.randint(0, numMels-f+1, (1,)).item()
        augmented[i, :, f0:f0 + f, :] = 0.0

      t = torch.randint(0, maxTimeMask+1, (1,)).item()
      if t > 0:
        t0 = torch.randint(0, timeSteps - t + 1, (1,)).item()
        augmented[i, :, :, t0:t0 + t] = 0.0

  return augmented 

# First Step - Import ESC50 trimmed dataset
esc50Dataloader = getEsc50Dataloader()
(x_train, y_train), (x_eval, y_eval), (x_test, y_test) = esc50Dataloader.loadData()

trainDataset = preprocessData(x_train, y_train)
evaluationDataset = preprocessData(x_eval, y_eval)
testDataset = preprocessData(x_test, y_test)

trainLoader = DataLoader(trainDataset, batch_size=16, shuffle=True)
evaluationLoader = DataLoader(evaluationDataset, batch_size=16, shuffle=False)
testLoader = DataLoader(testDataset, batch_size=16, shuffle=False)

# Second step - Train 
device = get_device()
model = dscnn().to(device)
lossFunction = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
# scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
epochs = 30

basePath = Path(__file__).resolve().parent.parent.parent
modelDir = basePath / "model"
modelDir.mkdir(parents=True, exist_ok=True)  # Crea la cartella se non esiste
modelFilepath = modelDir / "dscnn.pth"

print(f"Training on {device} ...")

trainingStartTime = time()
bestEvalAcc = 0.0

for epoch in range(epochs):
  epochStartTime = time()
  model.train()
  epochLoss = 0.0

  for images, labels in trainLoader:
    images, labels = images.to(device), labels.to(device)

    # images = specAugment(images)

    output = model(images)
    loss = lossFunction(output, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    epochLoss += loss.item()

  model.eval()
  evalLoss = 0.0
  correct = 0
  total = 0

  with torch.no_grad():
    for images, labels in evaluationLoader:
      images, labels = images.to(device), labels.to(device)
      
      output = model(images)
      loss = lossFunction(output, labels)
      evalLoss += loss.item()

      _, predicted = torch.max(output, 1)
      total += labels.size(0)
      correct += (predicted == labels).sum().item()

  # avgTrainLoss = epochLoss / len(trainLoader)
  # avgEvalLoss = evalLoss / len(evaluationLoader)
  evalAcc = 100.0 * correct / total

  # scheduler.step(avgEvalLoss)
  # currentLr = optimizer.param_groups[0]["lr"]
  
  epochEndTime = time()
  epochTime = epochEndTime-epochStartTime
  print(
        f"Epoch [{epoch+1}/{epochs}] | "
        f"Train Loss: {epochLoss/len(trainLoader):.4f} | "
        f"Eval Loss: {evalLoss/len(evaluationLoader):.4f} | "
        f"Eval Acc: {evalAcc:.2f}% | "
        f"Time: {epochTime:.2f}s"
    )

  if evalAcc >= bestEvalAcc:
        bestEvalAcc = evalAcc
        torch.save(model.state_dict(), modelFilepath)
        print(f"  --> Nuovo record! Modello salvato in {modelFilepath}")

trainingEndTime = time()
trainingTime = trainingEndTime-trainingStartTime
print(f"Training completed in {trainingTime:.4f} seconds")
print(f"Model saved to {modelFilepath}")