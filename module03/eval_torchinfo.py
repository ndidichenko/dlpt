import numpy as np
import torch
import torch.nn as nn

import matplotlib
import matplotlib.pyplot as plt

import seaborn as sns

from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryConfusionMatrix,
    BinaryPrecision,
    BinaryRecall,
    BinaryF1Score,
    BinaryROC,
    BinaryAUROC
)


from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from LogisticRegression import *
from Trainer import *

matplotlib.style.use('ggplot')
plt.rcParams["figure.figsize"] = (10, 7)

bold = f"\033[1m"
reset = f"\033[0m"

# for reproducible results
seed = 42
rng = np.random.RandomState(seed)
torch.manual_seed(seed)


# generate two class classification problem
X, y = make_classification(
    n_features=2, n_redundant=0, n_informative=2, random_state=seed, n_clusters_per_class=1
)

# add unifom random noise
X += 4 * rng.uniform(size=X.shape)

print(f"Inputs (X) shape: {X.shape}")
print(f"Lables (y) shape: {y.shape}")

plt.scatter(X[:,0],X[:,1],c=y,edgecolor='k')
plt.show()

# Divide data into train (0.75) and test (0.25) set.
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)

# train data from numpy to torch
x_train, y_train = torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()

# create model object
log_regression = LogisticRegression(n_features=2)

# define loss, in this case binary cross-entropy loss
criterion = nn.BCELoss()

# define optimizer, in this case Stochastic Gradient Descent
optimizer = torch.optim.SGD(log_regression.parameters(), lr=0.01)

# create trainer object
trainer = Trainer(log_regression, criterion, optimizer, 200)

# train the model
trainer.fit(x_train, y_train)

# test data from numpy to torch
x_test, y_test = torch.from_numpy(x_test).float(), torch.from_numpy(y_test).float()

# probability of class one prediction
y_predicted = trainer.predict(x_test)


cm_t1 = BinaryConfusionMatrix(threshold=0.5)
cm_t1.update(y_predicted.squeeze(-1), y_test)
cm_t1_final = cm_t1.compute().numpy()

plt.figure(figsize=[12, 5])
sns.heatmap(cm_t1_final, annot=True, fmt='d', annot_kws={"size" : 16})
plt.xlabel(r"$\bf{Prediction}$")
plt.ylabel(r"$\bf{Target}$")
plt.title(r"$\bf{Confusion\ Matrix\ for\ threshold\ probability\ 0.5}$", color="gray")
plt.show()

print("\n")


cm_t2 = BinaryConfusionMatrix(threshold=0.6)
cm_t2.update(y_predicted.squeeze(-1), y_test)
cm_t2_final = cm_t2.compute().numpy()

plt.figure(figsize=[12, 5])
sns.heatmap(cm_t2_final, annot=True, fmt='d', annot_kws={"size" : 16})
plt.xlabel(r"$\bf{Prediction}$")
plt.ylabel(r"$\bf{Target}$")
plt.title(r"$\bf{Confusion\ Matrix\ for\ threshold\ probability\ 0.6}$", color="gray")
plt.show()

print("\n")


cm_norm = BinaryConfusionMatrix(threshold=0.5, normalize="true")
cm_norm.update(y_predicted.squeeze(-1), y_test)
cm_norm_final = cm_norm.compute().numpy()

plt.figure(figsize=[12, 5])
sns.heatmap(cm_norm_final, annot=True, annot_kws={"size": 16})
plt.xlabel(r"$\bf{Prediction}$")
plt.ylabel(r"$\bf{Target}$")
plt.title(r"$\bf{Normalized\ Confusion\ Matrix\ (t\ = \ 0.5)}$", color="gray")
plt.show()

accuracy = BinaryAccuracy(threshold=0.5)
accuracy.update(y_predicted.squeeze(-1), y_test)

print(f"Accuracy for threshold probability 0.5: {bold}{accuracy.compute():.4f}{reset}")

precision = BinaryPrecision(threshold=0.5)
precision.update(y_predicted.squeeze(-1), y_test)

print(f"Precision for threshold probability 0.5: {bold}{precision.compute():.4f}{reset}")

recall = BinaryRecall(threshold=0.5)

recall.update(y_predicted.squeeze(-1), y_test)

print(f"Recall for threshold probability 0.5: {bold}{recall.compute():.4f}{reset}")

f1_score = BinaryF1Score(threshold=0.5)

f1_score.update(y_predicted.squeeze(-1), y_test)

print(f"F1-Score for threshold probability 0.5: {bold}{f1_score.compute():.4f}{reset}")


thresholds = torch.linspace(0.001, 0.999, 1000)

roc = BinaryROC(thresholds=thresholds)

roc.update(y_predicted.squeeze(-1), y_test.int())

fp_rates, tp_rates, _ = roc.compute()

plt.plot(fp_rates, tp_rates, label='ROC curve', color='b')
plt.plot([0, 1], [0, 1], label='Random Classifier (AUC = 0.5)', linestyle='--', lw=2, color='r')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.title('ROC Curve')
plt.show()

thresholds = torch.linspace(0.001, 0.999, 1000)

binary_auroc = BinaryAUROC(thresholds=thresholds)

binary_auroc.update(y_predicted.squeeze(-1), y_test.int())

print(f"AU-ROC Score: {bold}{binary_auroc.compute():.4f}{reset}")