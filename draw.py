import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Load data
data = np.load("metrics.npz")
metrics_data = np.load("confusion_matrix_data.npz")
