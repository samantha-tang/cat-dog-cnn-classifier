from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn import config_context
from torch.optim import Adam
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset
import math
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from net import train_net

def tune_learning_rate(net, X_tensor, y_tensor, criterion, test_split=0.3, rate_range=[0.001, 0.01, 0.1]):
    with config_context(array_api_dispatch=True):
        X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=test_split, stratify=y_tensor)
    rkf = KFold(n_splits=10, shuffle=True, random_state=42)
    samples = []

    for learning_rate in rate_range:
        optimiser = Adam(net.parameters(), lr=learning_rate)
        for i, (train_index, test_index) in enumerate(rkf.split(X_train, y_train)):
            total_score = 0

            X_train_fold = X_train[train_index]
            y_train_fold = y_train[train_index]
            train_ds = TensorDataset(X_train_fold, y_train_fold)
            train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

            epoch_count = 5
            net, y_pred, y_pred_logits = train_net(net, optimiser, train_loader, X_test, epoch_count, criterion)
            
            total_score += accuracy_score(y_test, y_pred)
        kfold_score = total_score/rkf.get_n_splits()
        samples.append((learning_rate, kfold_score))
    return max(samples, key=lambda x: x[1]) # return learning rate with highest accuracy

def tune_test_split(net, X_tensor, y_tensor, criterion, learning_rate=0.01, test_splits=[0.1, 0.2, 0.3, 0.4, 0.5]):
    optimiser = Adam(net.parameters(), lr=learning_rate)
    samples = []

    for test_split in test_splits:
        with config_context(array_api_dispatch=True):
            X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=test_split, stratify=y_tensor)

        train_ds = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

        epoch_count = 10
        net, y_pred, y_pred_logits = train_net(net, optimiser, train_loader, X_test, epoch_count, criterion)

        samples.append((test_split, accuracy_score(y_test, y_pred)))
    return max(samples, key=lambda x: x[1]) # return test size with highest accuracy

def tune_DT_depth(X, y, test_split=0.3, depth_range=range(4, 7)):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_split, stratify=y)
    samples = []

    # Decision tree: depth hyperparameter tuning using k-fold cross-validation
    depth_range = range(4, 7)
    for depth in depth_range:
        model = DecisionTreeClassifier(max_depth=depth)
        cv_score = cross_val_score(model, X_train, y_train, cv=10, n_jobs=4)
        samples.append((depth, cv_score.mean()))
    return max(samples, key=lambda x: x[1]) # return depth with highest accuracy

def tune_NB_distribution(X, y, test_split=0.3, dists=[GaussianNB(), MultinomialNB(), BernoulliNB()]):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_split, stratify=y)
    samples = []

    for dist in dists:
        cv_score = cross_val_score(dist, X_train, y_train, cv=10, n_jobs=4)
        samples.append((dist, cv_score.mean()))
    return max(samples, key=lambda x: x[1]) # return NB model/distribution with highest accuracy

def sample_std_dev(samples: list) -> float:
    sample_size = len(samples)
    sample_mean = math.fsum(samples)/sample_size

    sum = 0
    for x in samples:
        sum += (x - sample_mean)**2
    std_dev = math.sqrt((1/(sample_size - 1))*sum)
    return std_dev