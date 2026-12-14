import copy

from src import config
from src.data import get_dataloadersV2
from src.engine import train_one_epoch, evaluate_loader
from src.model import CifarCnn

import torch
import torch.nn as nn

def main():
    torch.manual_seed(config.SEED)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = CifarCnn(in_channel=config.IN_CHANNELS, n_classes=config.N_CLASSES).to(config.DEVICE)
    best_model = CifarCnn(in_channel=config.IN_CHANNELS, n_classes=config.N_CLASSES).to(config.DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = config.LR)

    train_loader, val_loader, test_loader = get_dataloadersV2(use_aug=config.USE_AUGMENTATION)

    val_loss_max = float("inf")
    val_fail_improve_counter = 0
    best_weights = None
    best_model_epoch = None
    early_stopping = False

    for epoch in range(config.EPOCHS):
        train_loss = train_one_epoch(model, dataloader=train_loader, loss_fn = loss_fn, optimizer=optimizer)

        val_metric = evaluate_loader(model, val_loader, loss_fn)

        if (val_metric['loss'] < val_loss_max):
            val_loss_max = val_metric['loss']
            val_fail_improve_counter = 0
            best_weights = copy.deepcopy(model.state_dict())
            print(f"Found better model at epoch : {epoch} || accuracy: {val_metric['accuracy']} || train_loss : {train_loss:.4f} || val_loss : {val_metric['loss']}")
            best_model_epoch = epoch
        else:
            val_fail_improve_counter +=1
        
        if val_fail_improve_counter >= config.PATIENCE:
            early_stopping = True
            best_model_epoch = epoch - config.PATIENCE
            print(f"Early Stopping at epoch : {epoch}, the best model found at epoch: {best_model_epoch}")
            break

        print(f"EPOCH: {epoch} || accuracy: {val_metric['accuracy']} ||train_loss : {train_loss:.4f} || val_loss : {val_metric['loss']}")
        print(val_metric['label_metric_infor'])
    if not early_stopping:
            print(f"No early Stopping, best model found at epoch: {epoch}")
    best_model.load_state_dict(best_weights)
    best_val_metric = evaluate_loader(best_model, val_loader, loss_fn)
    print("BEST MODEL METRIC INFORMATION")
    print(f"ACCURACY: {best_val_metric['accuracy']} || VAL_LOSS : {best_val_metric['loss']}")
    print(best_val_metric['label_metric_infor'])

    torch.save(best_weights, config.MODEL_PATH)
    print(f"Model save successully at : {config.OUTPUT_DIR}")

    print("-----------Running Test data:------------- ")
    test_metrics = evaluate_loader(best_model, test_loader, loss_fn)
    print("Metric for test packages data:")
    print(test_metrics)

if __name__ == "__main__":
    main()