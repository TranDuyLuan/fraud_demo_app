import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


os.makedirs("models", exist_ok=True)




class FraudDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)


    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

class VGG1D(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),


            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear((input_dim//4)*64, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1), nn.Sigmoid()
        )


    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.net(x)
        x = x.flatten(1)
        return self.fc(x)
    
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Sequential(
        nn.Conv1d(c, c, 3, padding=1), nn.ReLU(),
        nn.Conv1d(c, c, 3, padding=1)
    )


    def forward(self, x):
        return torch.relu(self.conv(x) + x)
    
class ResNet1D(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.block1 = nn.Sequential(
        nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
        ResBlock(32), nn.MaxPool1d(2)
        )
        self.block2 = nn.Sequential(
        nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
        ResBlock(64), nn.MaxPool1d(2)
        )
        self.fc = nn.Sequential(
        nn.Linear((input_dim//4)*64, 1), nn.Sigmoid()
        )


    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = x.flatten(1)
        return self.fc(x)
    
def train_cnn(path, model_name):
    df = pd.read_csv(path)


    X = df.drop("Class", axis=1)
    y = df["Class"].values


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, "models/preprocessor.joblib")


    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )


    train_loader = DataLoader(FraudDataset(X_train, y_train), batch_size=1024, shuffle=True)
    test_loader = DataLoader(FraudDataset(X_test, y_test), batch_size=1024)


    input_dim = X_train.shape[1]


    model = VGG1D(input_dim) if model_name == "vgg" else ResNet1D(input_dim)
    model = model.cuda() if torch.cuda.is_available() else model


    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


    # ----- Training -----
    for epoch in range(10):
        model.train()
        for Xb, yb in train_loader:
            Xb = Xb.cuda() if torch.cuda.is_available() else Xb
            yb = yb.cuda() if torch.cuda.is_available() else yb


            pred = model(Xb).squeeze()
            loss = criterion(pred, yb)


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


        print(f"Epoch {epoch+1}/10 - Loss: {loss.item():.4f}")


    torch.save(model.state_dict(), f"models/{model_name}.pt")




    if __name__ == '__main__':
        parser = argparse.ArgumentParser()
        parser.add_argument('--data', required=True)
        parser.add_argument('--model', choices=['vgg', 'res'], default='vgg')
        args = parser.parse_args()


        train_cnn(args.data, args.model)