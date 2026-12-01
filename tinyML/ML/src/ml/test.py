from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from dscnn import dscnn
from esc50FilteredDataset import getEsc50Dataloader, preprocessData, CLASS_NAMES 
from device import get_device

esc50DataLoader = getEsc50Dataloader()
_, _, (x_test, y_test) = esc50DataLoader.loadData()
testDataset = preprocessData(x_test, y_test)
testLoader = DataLoader(testDataset, batch_size=16, shuffle=False)

device = get_device()
model = dscnn().to(device)
basePath = Path(__file__).resolve().parent.parent.parent
modelDir = basePath / "model"
modelFile = modelDir / "dscnn.pth"
model.load_state_dict(torch.load(modelFile, map_location=device, weights_only=True))
model.eval()

correct = 0
total = 0
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in testLoader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images) # feed forward!
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # collecting for confusion matrix
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print(f'Accuracy: {100 * correct / total:.2f}%')

cm = confusion_matrix(all_labels, all_preds)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title(f'Confusion Matrix: \nAccuracy: {100 * correct / total:.2f}%')
plt.show()