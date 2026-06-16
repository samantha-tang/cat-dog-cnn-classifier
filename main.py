from sklearn.model_selection import train_test_split
from sklearn import config_context
from torch.nn import BCELoss
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from torch import is_tensor
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
from preprocessing import initialise_tensors
from hyperparameter import tune_learning_rate, tune_test_split, tune_DT_depth, tune_NB_distribution
from net import Net, train_net
from evaluate import evaluate_model

def main() -> int:
    X_tensor, y_tensor = initialise_tensors()

    # Tune and train CNN model with optimal hyperparameters found
    net = Net()
    criterion=BCELoss()
    epoch_count = 100

    learning_rate, learning_acc = tune_learning_rate(net, X_tensor, y_tensor, criterion)[0]
    test_split, split_acc = tune_test_split(net, X_tensor, y_tensor, criterion, learning_rate)[0]
    optimiser = Adam(net.parameters(), lr=learning_rate)
    print(f"CNN hyperparameters tuned.\nOptimal learning rate is {learning_rate} with accuracy {learning_acc}.\nOptimal test split fraction is {test_split} with accuracy {split_acc}.")

    with config_context(array_api_dispatch=True):
        X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42, stratify=y_tensor)
    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    net, y_pred, y_pred_logits = train_net(net, optimiser, train_loader, X_test, epoch_count, criterion)

    results = []
    # Evaluate tuned CNN
    accuracy, precision, recall = evaluate_model("CNN", X_test, y_test, y_pred, y_pred_logits)
    results.append({"Model": "CNN", "Accuracy": accuracy, "Precision": precision, "Recall": recall})

    if is_tensor(X_tensor):
        X = X_tensor.numpy()
    elif is_tensor(y_tensor):
        y = y_tensor.numpy()

    # Tune and evaluate benchmark models
    benchmarks = {
        "Decision Tree": DecisionTreeClassifier(max_depth=tune_DT_depth(X, y)[0]),
        "Naive Bayes": tune_NB_distribution(X, y)[0],
    }

    for name, model in benchmarks.items():
        # Train the model using the training set
        model.fit(X_train, y_train)
        # Make predictions on the test set
        y_pred = model.predict(X_test)
        
        accuracy, precision, recall = evaluate_model(name, X_test, y_test, y_pred)
        results.append({"Model": name, "Accuracy": accuracy, "Precision": precision, "Recall": recall})
    results_df = pd.DataFrame(results)

    # Print the performance results of all models
    print("Model Comparison Results:")
    print(results_df.to_string(index=False))

    return 0

main()