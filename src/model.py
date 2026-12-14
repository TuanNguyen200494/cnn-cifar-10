from src import config

import torch
import torch.nn as nn

class CifarCnn(nn.Module):
    def __init__(self, in_channel , n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=in_channel, out_channels=32, padding=1, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),    
            nn.MaxPool2d(2),
            nn.Conv2d(in_channels=32, out_channels = 64, padding = 1, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ##model V2 after apply augmentation
            nn.Conv2d(in_channels=64, out_channels = 128, padding = 1, kernel_size=3),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
               
        )
        tensor_temp = torch.zeros(1, in_channel, config.IMG_SIZE, config.IMG_SIZE)
        with torch.no_grad():
            count_features = self.features(tensor_temp).flatten(1).size(1)


        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.1),
            nn.Linear(count_features, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def predict(self, x):
        with torch.no_grad():
            logits = self(x)
            y_pred = logits.argmax(dim=1)
        return y_pred
    
    def ext_features(self,x):
        with torch.no_grad():
            x = self.features(x)
            x = self.classifier[:4](x)
        return x


if __name__ == "__main__":
    model = CifarCnn(in_channel=config.IN_CHANNELS, n_classes=config.N_CLASSES)
    dummy = torch.zeros(2, 3, 32, 32)
    print(model(dummy).shape)
    print(sum(p.numel() for p in model.parameters()))

    features = model.ext_features(dummy)
    print(features.shape)