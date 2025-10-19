#function to implement gradient descent algorithm

import numpy as np


#global variables
learning_rate = 0.01
lambda_ = 0.1
num_iterations = 1000
threshold = 1e-6

weights = 0.0

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_gradient(X, y, weights, lambda_=0.0):
    """
    Compute the gradient of the loss function.

    Parameters:
    X : numpy.ndarray
        Input features, shape (m, n) where m is the number of samples and n is the number of features.
    y : numpy.ndarray
        Target values, shape (m,).
    weights : numpy.ndarray
        Current weights, shape (n,).

    Returns:
    numpy.ndarray
        Gradient of the loss function, shape (n,).
    """
    m = X.shape[0]  # number of samples

    predictions = X.dot(weights)
    
    errors = sigmoid(predictions) - y
    gradient = (1 / m) * (X.T.dot(errors)) + (lambda_ / m) * weights
    return gradient


def update_weights(weights, gradient, learning_rate):
    """
    Update weights using the computed gradient.

    Parameters:
    weights : numpy.ndarray
        Current weights, shape (n,).
    gradient : numpy.ndarray
        Gradient of the loss function, shape (n,).
    learning_rate : float
        Learning rate for weight update.

    Returns:
    numpy.ndarray
        Updated weights, shape (n,).
    """
    return weights - learning_rate * gradient

def check_gradient(gradient, threshold=1e-6):
    """
    Check if the gradient is below a certain threshold.

    Parameters:
    gradient : numpy.ndarray
        Gradient of the loss function, shape (n,).
    threshold : float
        Threshold to determine convergence.

    Returns:
    bool
        True if the gradient norm is below the threshold, False otherwise.
    """
    norm = np.linalg.norm(gradient)
    return norm < threshold

def gradient_descent(X, y, initial_weights, learning_rate=0.01, lambda_=0.0, num_iterations=1000, threshold=1e-6):
    """
    Perform gradient descent optimization.

    Parameters:
    X : numpy.ndarray
        Input features, shape (m, n) where m is the number of samples and n is the number of features.
    y : numpy.ndarray
        Target values, shape (m,).
    initial_weights : numpy.ndarray
        Initial weights, shape (n,).
    learning_rate : float
        Learning rate for weight updates.
    lambda_ : float
        Regularization strength.
    num_iterations : int
        Number of iterations for optimization.
    threshold : float
        Threshold for gradient norm to determine convergence.

    Returns:
    numpy.ndarray
        Optimized weights, shape (n,).
    """
    weights = initial_weights

    for i in range(num_iterations):
        gradient = compute_gradient(X, y, weights, lambda_)
        weights = update_weights(weights, gradient, learning_rate)

        if check_gradient(gradient, threshold):
            print(f"Converged after {i} iterations.")
            break
        print(f"Iteration {i+1}/{num_iterations}, Gradient Norm: {np.linalg.norm(gradient)}")
    return weights


def train(X, y):
    """
    Train the model using gradient descent.

    Parameters:
    X : numpy.ndarray
        Input features, shape (m, n) where m is the number of samples and n is the number of features.
    y : numpy.ndarray
        Target values, shape (m,).

    Returns:
    numpy.ndarray
        Optimized weights, shape (n,).
    """
    n_features = X.shape[1]
    initial_weights = np.zeros(n_features)

    optimized_weights = gradient_descent(X, y, initial_weights, learning_rate, lambda_, num_iterations, threshold)
    return optimized_weights

def predict(X):
    """
    Make predictions using the trained weights.

    Parameters:
    X : numpy.ndarray
        Input features, shape (m, n) where m is the number of samples and n is the number of features.
    weights : numpy.ndarray
        Trained weights, shape (n,).

    Returns:
    numpy.ndarray
        Predicted values, shape (m,).
    """
    predictions = sigmoid(X.dot(weights))
    return predictions 

def calculate_error(X, y):
    """
    Calculate the training error.

    Parameters:
    X : numpy.ndarray
        Input features, shape (m, n) where m is the number of samples and n is the number of features.
    y : numpy.ndarray
        Target values, shape (m,).
    weights : numpy.ndarray
        Trained weights, shape (n,).

    Returns:
    float
        Training error as a fraction of incorrect predictions.
    """
    predictions = predict(X)
    loss_i = - (y * np.log(predictions) + (1 - y) * np.log(1 - predictions))
    error = np.mean(loss_i)
    return error





import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, log_loss, f1_score, confusion_matrix
)

# -------------------------------------------------------------------
# Assumptions:
# - You already have these implemented somewhere:
#     train(X, y)           -> returns optimized_weights (ndarray or similar)
#     predict(X)            -> returns probabilities in [0,1] with shape (n_samples,)
#     calculate_error(X, y) -> returns your error metric (e.g., 1 - accuracy)
# - Your predict() uses a global `weights`; we’ll set it right after training.
# -------------------------------------------------------------------

def evaluate_metrics(y_true, y_prob, threshold=0.5):
    """Return a dict of metrics computed from y_true and predicted probabilities y_prob."""
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "LogLoss": log_loss(y_true, y_prob, labels=[0,1]),
        "F1":      f1_score(y_true, y_pred),
        "ConfusionMatrix": confusion_matrix(y_true, y_pred)
    }
    return metrics

def time_block(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    t1 = time.perf_counter()
    return out, (t1 - t0)

def print_report(title, metrics, runtime_s, extra=None):
    print(f"\n=== {title} ===")
    print(f"Runtime (s): {runtime_s:.6f}")
    for k, v in metrics.items():
        if k == "ConfusionMatrix":
            print("Confusion Matrix:\n", v)
        else:
            print(f"{k}: {v:.6f}")
    if extra is not None:
        print(extra)

if __name__ == "__main__":
    # 1) Dataset (binary classification)
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=10, n_redundant=5,
        n_classes=2, random_state=42, class_sep=1.0
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2) ---- Your implementation ----
    # Train
    optimized_weights, train_time = time_block(train, X_train, y_train)

    # Predict (probabilities)
    # Your predict() expects global `weights`
    weights = optimized_weights
    y_prob_custom, pred_time = time_block(predict, X_test)

    # Evaluate
    custom_metrics = evaluate_metrics(y_test, y_prob_custom)
    # If calculate_error is defined as test error, show it too:
    try:
        err = calculate_error(X_test, y_test)
        extra_msg = f"calculate_error(X_test, y_test): {err}"
    except Exception as e:
        extra_msg = f"calculate_error not run ({e})"

    print_report(
        "Your Logistic (Custom)",
        custom_metrics,
        runtime_s=(train_time + pred_time),
        extra=extra_msg
    )

    # 3) ---- Scikit-learn LogisticRegression ----
    # For a fair comparison, we standardize features and disable regularization.
    # penalty='none' is supported by lbfgs/newton-cg/sag/saga (sklearn >= 0.22).
    sk_pipeline = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(
            penalty="none", solver="lbfgs", max_iter=1000, random_state=42, n_jobs=None
        )
    )

    # Train
    _, sk_train_time = time_block(sk_pipeline.fit, X_train, y_train)

    # Predict probabilities (positive class)
    y_prob_skl, sk_pred_time = time_block(lambda M, Z: M.predict_proba(Z)[:, 1], sk_pipeline, X_test)

    # Evaluate
    skl_metrics = evaluate_metrics(y_test, y_prob_skl)
    print_report(
        "Scikit-learn LogisticRegression (no regularization, with standardization)",
        skl_metrics,
        runtime_s=(sk_train_time + sk_pred_time)
    )

    # 4) Side-by-side delta (optional quick comparison)
    print("\n--- Delta (Your - Sklearn) ---")
    for k in ["Accuracy", "ROC_AUC", "LogLoss", "F1"]:
        print(f"{k} Δ: {custom_metrics[k] - skl_metrics[k]:+.6f}")
