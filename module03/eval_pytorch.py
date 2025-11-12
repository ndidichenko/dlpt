import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

plt.style.use('ggplot')

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from Trainer import *
from ConfusionMatrix import *
from ROCCurve import *
from LogisticRegression import *

import warnings

plt.rcParams["figure.figsize"] = (8, 8)

seed = 42
rng = np.random.RandomState(seed)
torch.manual_seed(seed)

X, y = make_classification(
    n_features=2, n_redundant=0, n_informative=2, random_state=seed, n_clusters_per_class=1
)

X += 4 * rng.uniform(size=X.shape)

plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')
plt.show()


x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)

x_train, y_train = torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()

log_regression = LogisticRegression(n_features=2)

criterion = nn.BCELoss()

optimizer = torch.optim.SGD(log_regression.parameters(), lr=0.01)

trainer = Trainer(log_regression, criterion, optimizer, 200)

y_train.unsqueeze_(1)

trainer.fit(x_train, y_train)

x_test, y_test = torch.from_numpy(x_test).float(), torch.from_numpy(y_test).float()

y_predicted = trainer.predict(x_test)

cm = ConfusionMatrix()

thres_prob = 0.5
predictions = y_predicted > thres_prob

cm.reset()

cm.add(predictions, y_test)

print('Confusion Matrix for threshold probability 0.5:\n{}'.format(cm.confusion_matrix()))

thres_prob = 0.6
predictions = y_predicted > thres_prob

cm.reset()

cm.add(predictions, y_test)

print('Confusion Matrix for threshold probability 0.6:\n{}'.format(cm.confusion_matrix()))


def accuracy(thres_prob, y_predicted, y_true):
    predictions = y_predicted > thres_prob

    cm.reset()
    cm.add(predictions, y_true)

    acc = (cm.TP() + cm.TN()) / (cm.TP() + cm.FP() + cm.FN() + cm.TN())

    return acc

acc = accuracy(0.5, y_predicted, y_test)

print('Accuracy at threshold 0.5: {}'.format(acc))


def precision(thres_prob, y_predicted, y_true):
    predictions = y_predicted >thres_prob
    cm.reset()
    cm.add(predictions, y_true)

    pre = cm.TP() / (cm.TP() + cm.FP())

    return pre


pre = precision(0.5, y_predicted, y_test)

print('Precision at threshold 0.5: {0:.3}'.format(pre))


def recall(thres_prob, y_predicted, y_true):
    predictions = y_predicted >thres_prob
    cm.reset()
    cm.add(predictions, y_true)

    rec = cm.TP() / (cm.TP() + cm.FN())

    return rec


rec = recall(0.5, y_predicted, y_test)

print('Recall at threshold 0.5: {0:.3}'.format(rec))


def f1_score(thres_prob, y_predicted, y_true):
    predictions = y_predicted >thres_prob
    cm.reset()
    cm.add(predictions, y_true)

    score = 2 * cm.TP() / (2 * cm.TP() + cm.FP() + cm.FN())

    return score


f1_score = f1_score(0.5, y_predicted, y_test)

print('F1 score at threshold 0.5: {}'.format(f1_score))


thresholds = np.linspace(0.001, 0.999, 1000)

tp_rates = []
fp_rates = []
cm = ConfusionMatrix()

for threshold in thresholds:
    predictions = y_predicted > threshold

    cm.reset()
    cm.add(predictions, y_test)

    TPR = cm.TP() / (cm.TP() + cm.FN())
    tp_rates.append(TPR)

    FPR = cm.FP() / (cm.FP() + cm.TN())
    fp_rates.append(FPR)


plt.plot(fp_rates, tp_rates, label='ROC curve', color='b')
plt.plot([0, 1], [0, 1], label='Random Classifier (AUC = 0.5)', linestyle='--', lw=2, color='r')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.title('ROC Curve')
plt.show()


roc_auc = ROCCurve(y_test, y_predicted)
roc_auc.plot_roc()

roc_auc_score, fpr, tpr = roc_auc.get_auc_score()
print('ROC AUC Score: {0:.3}'.format(roc_auc_score))