import random
from pathlib import Path
from typing import Tuple, List

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch 
from torch.utils.data import TensorDataset

CLASS_NAMES = ["0_background", "1_bird_call", "2_mechanical"]

class esc50FilteredDataset(object):
  def __init__ (self, trainDir: Path, evalDir: Path, testDir: Path, sampleRate: int = 16000, windowSec: float = 1.0, nMels: int = 32):
    self.trainDir = trainDir
    self.evalDir = evalDir
    self.testDir = testDir
    self.sampleRate = sampleRate
    self.windowSec = windowSec
    self.nMels = nMels

  def _extractLogMels(self, audioWindow: np.ndarray, nFft = 1024, hopLength = 512) -> np.ndarray:
    melSpec = librosa.feature.melspectrogram(y=audioWindow, sr=self.sampleRate, n_fft=nFft, hop_length=hopLength, n_mels = self.nMels, fmin=100, fmax=self.sampleRate // 2)
    
    logMel = librosa.power_to_db(melSpec, ref=1.0, top_db=80.0)
    logMel = logMel[:, :self.nMels]

    logMel = (logMel + 80.0) / 80.0
    logMel = np.clip(logMel, 0.0, 1.0)
    
    return logMel.astype(np.float32)

  def readSpectogramsLabels(self, splitDir: Path, overlap: bool = False) -> Tuple[List[np.ndarray], List[int]]:
    spectograms = []
    labels = []
    samplesPerWindow = int(self.sampleRate * self.windowSec)
    step = samplesPerWindow // 2 if overlap else samplesPerWindow
    
    classFolders = []
    for d in splitDir.iterdir():
      if d.is_dir():
        classFolders.append(d)

    classFolders = sorted(classFolders)

    for labelIdx, folderPath in enumerate(classFolders):
      wavFiles = sorted(folderPath.glob("*.wav"))

      for filePath in wavFiles:
        signal, _ = librosa.load(filePath, sr=self.sampleRate)

        for start in range(0, len(signal)-samplesPerWindow+1, step):
          window = signal[start:start + samplesPerWindow]
          rms = np.sqrt(np.mean(window ** 2))

          if labelIdx != 0 and rms < 0.005:
            continue

          spec = self._extractLogMels(window)
          spectograms.append(spec)
          labels.append(labelIdx)

    return spectograms, labels

  def loadData(self) -> Tuple[Tuple[List[np.ndarray], List[int]], Tuple[List[np.ndarray], List[int]], Tuple[List[np.ndarray], List[int]]]:
    
    x_train, y_train = self.readSpectogramsLabels(self.trainDir, overlap=True)
    x_eval, y_eval = self.readSpectogramsLabels(self.evalDir, overlap=False)
    x_test, y_test = self.readSpectogramsLabels(self.testDir, overlap=False)
    
    return (x_train, y_train), (x_eval, y_eval), (x_test, y_test)

def showSpectograms(images: List[np.ndarray], titleTexts: List[str]):
  
  cols = 4
  rows = int(np.ceil(len(images)/cols))
  
  plt.figure(figsize=(16, 4*rows))
  for index, (image, titleText) in enumerate(zip(images, titleTexts), start=1):
    plt.subplot(rows, cols, index)
    plt.imshow(image, aspect="auto", origin="lower", cmap="magma")
    plt.colorbar(format="%.2f")
    if titleText != "":
      plt.title(titleText, fontsize = 11, fontweight = "bold")
    plt.xlabel("Frame temporali")
    plt.ylabel("Mel Bins")

  plt.tight_layout(pad=2.0)

def showEsc50Samples(x_train: List[np.ndarray], x_eval: List[np.ndarray], x_test: List[np.ndarray], y_train: List[int], y_eval: List[int], y_test: List[int]):
  images2Show = []
  titles2Show = []

  for _ in range(4):
    r = random.randint(0, len(x_train)-1)
    images2Show.append(x_train[r])
    titles2Show.append(f"Train [{r}] = {CLASS_NAMES[y_train[r]]}")

  for _ in range(2):
    r = random.randint(0, len(x_eval)-1)
    images2Show.append(x_eval[r])
    titles2Show.append(f"Evaluation [{r}] = {CLASS_NAMES[y_eval[r]]}")

  for _ in range(2):
    r = random.randint(0, len(x_test)-1)
    images2Show.append(x_test[r])
    titles2Show.append(f"Test [{r}] = {CLASS_NAMES[y_test[r]]}")

  showSpectograms(images2Show, titles2Show)
  plt.show()

def preprocessData(x: List[np.ndarray], y: List[int]) -> TensorDataset:
  x_tensor = torch.tensor(np.array(x), dtype=torch.float32).unsqueeze(1)
  y_tensor = torch.tensor(np.array(y), dtype=torch.long)
  return TensorDataset(x_tensor, y_tensor)

def getEsc50Dataloader() -> esc50FilteredDataset:
  basePath = Path(__file__).resolve().parent.parent.parent
  dataFolderPath = basePath / "dataset"

  trainDir = dataFolderPath / "train"
  evalDir = dataFolderPath / "eval"
  testDir = dataFolderPath / "test"

  return esc50FilteredDataset(trainDir, evalDir, testDir)

if __name__ == "__main__":
  dataLoader = getEsc50Dataloader()
  (x_train, y_train), (x_eval, y_eval), (x_test, y_test) = dataLoader.loadData()

  print(f"Finestre caricate -> Train: {len(x_train)} | Val: {len(x_eval)} | Test: {len(x_test)}")
  showEsc50Samples(x_train, x_eval, x_test, y_train, y_eval, y_test)