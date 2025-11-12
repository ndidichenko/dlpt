import torch
import matplotlib.pyplot as plt
import numpy as np


class ROCCurve:
    def __init__(self, y_test, y_pred_score):
        self.y_test = y_test
        self.y_pred_score = y_pred_score

    def _get_fpr_tpr(self):
        thresholds = torch.linspace(0.001, 0.999, 1000).unsqueeze(1)

        self.y_pred = self.y_pred_score.T > thresholds

        tp, fp, tn, fn, = self._get_tp_fp_tn_fn()

    def _get_tp_fp_tn_fn(self):
        self.y_pred = self.y_pred.bool()
        self.y_test = self.y_test.bool()

        tp = (self.y_pred & self.y_test).sum(dim=1)

        fp = (self.y_pred & ~self.y_test).sum(dim=1)

        tn = (~self.y_pred & ~self.y_test).sum(dim=1)

        fn = (~self.y_pred & self.y_test).sum(dim=1)

        return tp, fp, tn, fn

    def plot_roc(self):
        plt.plot(*self._get_fpr_tpr(), label='ROC curve', color='g')
        plt.plot([0, 1], [0, 1], label='Random Classifier (AUC = 0.5)', linestyle='--', lw=2, color='r')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc="lower right")
        plt.title('ROC Curve')
        plt.show()

    def get_auc_score(self):
        fpr, tpr = self._get_fpr_tpr()

        return np.trapz(tpr, fpr), fpr, tpr
