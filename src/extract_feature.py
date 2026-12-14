from src import config
from src.data import get_dataloadersV2


import torch
import numpy as np
from src.model import CifarCnn

from pathlib import Path


def extract_feature(model, loader):
    model.eval()
    X, y = [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(config.DEVICE)
        y_batch = y_batch.to(config.DEVICE)
        X_features = model.ext_features(X_batch)
        X.append(X_features)
        y.append(y_batch)   
    all_X = torch.cat(X).cpu().numpy()
    all_y = torch.cat(y).cpu().numpy()

    assert len(all_X) == len(all_y), "Not match samples number"
    return all_X, all_y

if __name__ == "__main__":
    model = CifarCnn(in_channel=config.IN_CHANNELS, n_classes=config.N_CLASSES)

    train_loader, val_loader, test_loader = get_dataloadersV2(False)

    state_dict = torch.load(config.MODEL_PATH,weights_only=True)
    model.load_state_dict(state_dict)
    X_train, y_train = extract_feature(model, train_loader)
    X_val, y_val = extract_feature(model, val_loader)
    X_test, y_test = extract_feature(model, test_loader)
    np.savez(
        config.FEATURE_DIR/config.FEATURE_FILENAME,
        X_train =  X_train, y_train = y_train,
        X_val = X_val, y_val = y_val,
        X_test = X_test, y_test = y_test
    )

    extract_path = config.FEATURE_DIR/config.FEATURE_FILENAME

    if extract_path.exists():
        data = np.load(extract_path)
        X_train = data['X_train']
        y_train = data['y_train']
        X_val = data['X_val']
        y_val = data['y_val']
        X_test = data['X_test']
        y_test = data['y_test']
        print(f"X_train shape: {X_train.shape} || X_val shape: {X_val.shape} || X_test shape: {X_test.shape}")
        print(f"y_train shape: {y_train.shape} || y_val shape: {y_val.shape} || y_test shape: {y_test.shape}")
        print(X_train.min(), X_train.max())
        print(np.bincount(y_val))
        print(np.sum(X_train == 0)/(X_train.shape[0]*X_train.shape[1]))

        ## đếm xem có Dying Relu trong X_train không.
        print(np.sum(np.max(X_train, axis = 0) ==0))

    else:
        print("Không tìm thấy file feature")



    

