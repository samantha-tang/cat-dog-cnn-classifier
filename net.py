import torch.nn as nn
import torch

# CNN model: convolutional layers, ReLU activation, pooling layers, fully-connected layer, and then sigmoid to convert to binary labels
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(32*3*3, 1), # Fully-connected layer
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.model(x)
        return x
    
def train_net(net, optimiser, train_loader, X_test, epoch_count, criterion):
    for epoch in range(epoch_count):
        net.train()
        for X_batch, y_batch in train_loader:
            optimiser.zero_grad()
            X_batch = X_batch.unsqueeze(1)
            output = net(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimiser.step()
    # Predict test labels and evaluation accuracy
    net.eval()
    with torch.no_grad():
        X_test = X_test.unsqueeze(1)
        y_pred_logits = net(X_test)
        threshold = 0.5
        y_pred = (y_pred_logits > threshold)
    return net, y_pred, y_pred_logits