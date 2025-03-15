from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
from math import sqrt

def pred_to_classes(predicted, threshold):
    """Mengonversi probabilitas ke kelas biner berdasarkan threshold"""
    return [1 if p >= threshold else 0 for p in predicted]

def get_confusion_matrix(actual, predicted_classes):
    """Menghitung TP, FP, TN, FN dalam satu langkah untuk efisiensi"""
    tp = sum(1 for a, p in zip(actual, predicted_classes) if a == 1 and p == 1)
    tn = sum(1 for a, p in zip(actual, predicted_classes) if a == 0 and p == 0)
    fp = sum(1 for a, p in zip(actual, predicted_classes) if a == 0 and p == 1)
    fn = sum(1 for a, p in zip(actual, predicted_classes) if a == 1 and p == 0)
    return tp, tn, fp, fn

def get_metrics(actual, predicted, threshold=0.5):
    """
    Menghitung Accuracy, Sensitivity (Recall), Specificity, F1-Score, dan AUROC
    """
    predicted_classes = pred_to_classes(predicted, threshold)
    tp, tn, fp, fn = get_confusion_matrix(actual, predicted_classes)

    # Menghindari error pembagian dengan nol
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) != 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0  # Recall
    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
    f1 = f1_score(actual, predicted_classes)  # Menggunakan sklearn untuk F1
    aucroc = roc_auc_score(actual, predicted)

    return {
        "Accuracy": accuracy,
        "Sensitivity (Recall)": sensitivity,
        "Specificity": specificity,
        "F1-Score": f1,
        "AUROC": aucroc
    }

def get_mse(actual, predicted):
    """Menghitung Mean Squared Error (MSE)"""
    return ((actual - predicted) ** 2).mean()

