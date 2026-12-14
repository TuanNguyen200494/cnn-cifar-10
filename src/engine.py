from src import config
import torch
import torch.nn as nn

def train_one_epoch(model, dataloader, loss_fn, optimizer, device=config.DEVICE):
    model.train()
    epoch_total_loss = 0
    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_total_loss +=  loss.item() * len(y_batch)
    return epoch_total_loss / len(dataloader.dataset)

def evaluate_loader(model, dataloader, loss_fn, device=config.DEVICE, n_classes = config.N_CLASSES):
    model.eval()
    total_val_loss = 0
    all_preds, all_true = [], []
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)

            all_preds.append(logits.argmax(dim=1))
            all_true.append(y_batch)

            total_val_loss += loss_fn(logits, y_batch).item() * len(y_batch)
        
        total_val_loss = total_val_loss / len(dataloader.dataset)
        y_preds = torch.cat(all_preds).cpu()
        y_true = torch.cat(all_true).cpu()

        acc = (y_preds == y_true).sum().item() / len(y_true)
        confuse_matrix = torch.zeros(config.N_CLASSES, config.N_CLASSES)

        for true_label in range(config.N_CLASSES):
            for pred_label in range(config.N_CLASSES):
                confuse_matrix[true_label, pred_label] = ((y_true == true_label) & (y_preds == pred_label)).sum().item()

        metric_infor = {}
        metric_infor['accuracy'] = acc
        metric_infor['loss'] = total_val_loss
        metric_infor['confuse_matrix'] = confuse_matrix
        metric_infor['label_metric_infor'] = []

        for i in range(n_classes):
            label_metric_infor = {}
            tp = ((y_preds == i) & (y_true == i)).sum().item()
            fp = ((y_preds == i) & (y_true != i)).sum().item()
            fn = ((y_preds != i) & (y_true == i)).sum().item()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            label_metric_infor['label'] = i
            label_metric_infor['precision'] = round(precision,4)
            label_metric_infor['recall'] = round(recall,4)
            label_metric_infor['f1'] = round(f1,4)
            metric_infor['label_metric_infor'].append(label_metric_infor)
        
        return metric_infor

if __name__ == "__main__":
    from torch.utils.data import Subset, DataLoader
    from src.data import get_dataloadersV2
    from src.model import CifarCnn

    train_loader, val_loader, _ = get_dataloadersV2()
    small_train = DataLoader(Subset(train_loader.dataset, range(512)), batch_size=64, shuffle=True)
    small_val   = DataLoader(Subset(val_loader.dataset, range(256)), batch_size=64)
    # tạo model, loss_fn, optimizer; chạy train_one_epoch một lần; in loss và kết quả evaluate_loader
    model = CifarCnn(config.IN_CHANNELS, config.N_CLASSES)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = config.LR)

    print(train_one_epoch(model, small_train, loss_fn, optimizer))
    print(evaluate_loader(model, small_val, loss_fn))





