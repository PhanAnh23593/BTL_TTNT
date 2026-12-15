import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Load data
data = np.load("metrics.npz")
metrics_data = np.load("confusion_matrix_data.npz")

# DataFrame metrics
df = pd.DataFrame({
    "train_loss": data["train_losses"],
    "val_loss": data["val_losses"],
    "train_acc": data["train_acc"],
    "val_acc": data["val_acc"],
})

# Plot metrics
df[["train_loss", "val_loss", "train_acc", "val_acc"]].plot()

plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Training Metrics")
plt.grid(True)
plt.show()

print(df.head())
