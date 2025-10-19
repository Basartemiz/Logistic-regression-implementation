import numpy as np

import gradient_descent as gd

#metrics.py
def calculate_accuracy(predictions, targets):
    """
    Calculate the accuracy of predictions.

    Parameters:
    predictions : numpy.ndarray
        Predicted values, shape (m,).
    targets : numpy.ndarray
        True target values, shape (m,).

    Returns:
    float
        Accuracy as a fraction of correct predictions.
    """
    correct_predictions = np.sum(predictions == targets)
    accuracy = correct_predictions / len(targets)
    return accuracy


def calculate_precision(predictions, targets):
    """
    Calculate the precision of predictions.

    Parameters:
    predictions : numpy.ndarray
        Predicted values, shape (m,).
    targets : numpy.ndarray
        True target values, shape (m,).

    Returns:
    float
        Precision as a fraction of true positive predictions over all positive predictions.
    """
    true_positives = np.sum((predictions == 1) & (targets == 1))
    predicted_positives = np.sum(predictions == 1)
    if predicted_positives == 0:
        return 0.0
    precision = true_positives / predicted_positives
    return precision

def calculate_recall(predictions, targets):
    """
    Calculate the recall of predictions.

    Parameters:
    predictions : numpy.ndarray
        Predicted values, shape (m,).
    targets : numpy.ndarray
        True target values, shape (m,).

    Returns:
    float
        Recall as a fraction of true positive predictions over all actual positives.
    """
    true_positives = np.sum((predictions == 1) & (targets == 1))
    actual_positives = np.sum(targets == 1)
    if actual_positives == 0:
        return 0.0
    recall = true_positives / actual_positives
    return recall

def calculate_f1_score(predictions, targets):
    """
    Calculate the F1 score of predictions.

    Parameters:
    predictions : numpy.ndarray
        Predicted values, shape (m,).
    targets : numpy.ndarray
        True target values, shape (m,).

    Returns:
    float
        F1 score as the harmonic mean of precision and recall.
    """
    precision = calculate_precision(predictions, targets)
    recall = calculate_recall(predictions, targets)
    if (precision + recall) == 0:
        return 0.0
    f1_score = 2 * (precision * recall) / (precision + recall)
    return f1_score


def calculate_AUC(Y_test):
    """
    Calculate the Area Under the Curve (AUC) for ROC.

    Parameters:
    X : numpy.ndarray
        Feature matrix, shape (m, n).
        Feature matrix, shape (m, n).
    Y : numpy.ndarray
        True target values, shape (m,).

    Returns:
    float
        AUC value.
    """
    thresholds = np.linspace(0, 1, 100)
    tpr_list = []
    fpr_list = []
    Y_pred = gd.predict(X)
    for threshold in thresholds:
        predictions = (Y_pred >= threshold).astype(int)
        TP = np.sum((predictions == 1) & (Y_test == 1))
        FP = np.sum((predictions == 1) & (Y_test == 0))
        TN = np.sum((predictions == 0) & (Y_test == 0))           
        FN = np.sum((predictions == 0) & (Y_test == 1))

        TPR = TP / (TP + FN) if (TP + FN) > 0 else 0
        FPR = FP / (FP + TN) if (FP + TN) > 0 else 0

        tpr_list.append(TPR)
        fpr_list.append(FPR)
    tpr_array = np.array(tpr_list)
    fpr_array = np.array(fpr_list)
    auc = np.trapezoid(tpr_array, fpr_array)
    return auc

