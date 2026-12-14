from src import config
from src.engine import evaluate_loader
from src.data import get_dataloadersV2
from src.model import CifarCnn

import torch
import torch.nn as nn


test_model = CifarCnn(in_channel=config.IN_CHANNELS, n_classes=config.N_CLASSES).to(config.DEVICE)
model_path = config.MODEL_PATH

state_dict = torch.load(model_path, weights_only=True)
test_model.load_state_dict(state_dict)

train_loader, _, test_loader = get_dataloadersV2(False)
loss_fn = nn.CrossEntropyLoss()

test_metric = evaluate_loader(test_loader, train_loader, loss_fn)

print(test_metric)