import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
import seaborn as sns
from preprocessing import MIN_SIZE

def evaluate_model(model_name, X_test, y_test, y_pred, y_pred_logits=None):
    # Compute evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)  # Overall accuracy
    precision = round(precision_score(y_test, y_pred, average="macro"), 2)  # Average precision across classes
    recall = round(recall_score(y_test, y_pred, average="macro"), 2)  # Average recall across classes

    conf_fig = visualise_confusion(y_test, y_pred)
    pred_fig = visualise_predictions(X_test, y_test, y_pred, y_pred_logits)
    conf_fig.savefig(f"{model_name}_confusion_matrix.png")
    pred_fig.savefig(f"{model_name}_confusion_matrix.png")
    
    return accuracy, precision, recall

def visualise_confusion(y_test, y_pred):
    matrix = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")  # Plot confusion matrix as a heatmap
    ax.set_title(f"Confusion Matrix - CNN", fontsize=10)  # Set the title
    ax.set_xlabel("Predicted Label")  # X-axis label
    ax.set_ylabel("Actual Label")  # Y-axis label
    return fig

def visualise_predictions(X_test, y_pred, y_pred_logits=None):
    fig, axes = plt.subplots(3, 5, figsize=(10, 5))
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(X_test[i+1].reshape(MIN_SIZE, MIN_SIZE), cmap="gray")
        if y_pred[i+1]:
            label = "Dog"
        else:
            label = "Cat"
        if y_pred_logits is not None:
            label += f" {abs((1-y_pred[i+1])-float(y_pred_logits[i+1]))*100}%" # CNN's "confidence" in its prediction
        ax.set_title(label)
        ax.axis("off")
    return fig