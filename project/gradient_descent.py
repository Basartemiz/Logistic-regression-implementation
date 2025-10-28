#function to implement gradient descent algorithm

import numpy as np


#global variables
learning_rate = 0.01
lambda_ = 0.1
num_iterations = 1000
threshold = 1e-3
initial_bias = 0.0

weights = 0.0
bias = initial_bias

#adam optimizer parameters
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
m, v, t = 0.0, 0.0, 0
mb, vb, tb = 0.0, 0.0, 0

def sigmoid(z):
    #clipping to avoid overflow
    z = np.clip(z, -35, 35)
    return 1 / (1 + np.exp(-z))

def compute_gradient(X, y, weights, bias, lambda_=0.0):
    m = X.shape[0]
    p = sigmoid(X.dot(weights) + bias)
    err = p - y
    # L2 on weights only, not bias
    grad_w = (X.T @ err) / m + (lambda_ / m) * weights
    grad_b = np.sum(err) / m
    return grad_w, grad_b

def adam_optimizer(gradient, g_bias):
    global weights, bias

    global m, v, t
    t += 1
    m = beta1 * m + (1 - beta1) * gradient
    v = beta2 * v + (1 - beta2) * (gradient ** 2)
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    weights -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon) #update weights
    
    global mb, vb, tb
    tb += 1
    mb = beta1 * mb + (1 - beta1) * g_bias
    vb = beta2 * vb + (1 - beta2) * (g_bias ** 2)
    mb_hat = mb / (1 - beta1 ** tb)
    vb_hat = vb / (1 - beta2 ** tb)
    bias -= learning_rate * mb_hat / (np.sqrt(vb_hat) + epsilon) #update bias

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

def gradient_descent(X, y, initial_weights, initial_bias=0.0, learning_rate=0.01, lambda_=0.0, num_iterations=1000, threshold=1e-6):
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
    global weights, bias

    for i in range(int(num_iterations)):
        gradient, g_bias = compute_gradient(X, y, weights, bias, lambda_)
        adam_optimizer(gradient, g_bias)
        if check_gradient(gradient, threshold):
            print(f"Converged after {i} iterations.")
            break
        print(f"Iteration {i+1}/{num_iterations}, Gradient Norm: {np.linalg.norm(gradient)}")
    return weights, bias

def gradient_descent_batch(
    X, y, initial_weights, initial_bias=0.0,
    learning_rate=0.01, lambda_=0.0,
    num_iterations=5,  # epochs
    threshold=1e-6, batch_size=256
):
    

    global weights, bias
    m = X.shape[0]

    for epoch in range(int(num_iterations)):
        indices = np.random.permutation(m)
        X_shuf, y_shuf = X[indices], y[indices]

        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            Xb = X_shuf[start:end]
            yb = y_shuf[start:end]

            grad_w, grad_b = compute_gradient(Xb, yb, weights, bias, lambda_)
            adam_optimizer(grad_w, grad_b) # update weights and bias using Adam optimizer

        # early stop on full-batch gradient norm
        full_gw, full_gb = compute_gradient(X, y, weights, bias, lambda_)
        gnorm = np.sqrt(np.linalg.norm(full_gw)**2 + full_gb**2)
        print(f"epoch {epoch+ 1}/{num_iterations}, grad_norm={gnorm:.3e}")
        if gnorm < threshold:
            print(f"Converged after {epoch+1} epochs.")
            break

    return weights, bias


def train(X, y, batch_size=None):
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
    global weights, bias
    n_features = X.shape[1]
    initial_weights = np.zeros(n_features)
    weights = np.zeros(n_features)
    if batch_size is not None:
        optimized_weights, bias = gradient_descent_batch(
            X, y, initial_weights,
            initial_bias=initial_bias,
            learning_rate=learning_rate,
            lambda_=lambda_,
            num_iterations=3,
            threshold=1e-6,
            batch_size=batch_size
        )
    else:
        optimized_weights, bias = gradient_descent(X, y, initial_weights, initial_bias, learning_rate, lambda_, num_iterations, threshold)
    return optimized_weights, bias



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
    predictions = sigmoid(X.dot(weights)+bias)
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
# Main script to train and evaluate logistic regression models and compare it to sklearn implementation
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
        n_samples=1000000, n_features=20, n_informative=10, n_redundant=5,
        n_classes=2, random_state=42, class_sep=1.0
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2) ---- My implementation ----
    # Train
    optimized_weights, train_time = time_block(train, X_train, y_train)

    # Predict (probabilities)
    weights, bias = optimized_weights
    y_prob_custom, pred_time = time_block(predict, X_test)

    # Evaluate
    custom_metrics = evaluate_metrics(y_test, y_prob_custom)
    extra_msg = ""

    print_report(
        "Your Logistic (Custom)",
        custom_metrics,
        runtime_s=(train_time + pred_time),
        extra=extra_msg
    )

    
    model=LogisticRegression()
    optimized_weights, train_time = time_block(model.fit, X_train, y_train)
    y_pred=model.predict(X_test)
    custom_metrics = evaluate_metrics(y_test, y_prob_custom)
    extra_msg = ""

    print_report(
        "sk learn implementation",
        custom_metrics,
        runtime_s=(train_time + pred_time),
        extra=extra_msg
    )
    