from pathlib import Path
import numpy as np
from src import config

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss

import joblib
def main():
    alphas = [100000, 10000, 1000, 100, 1, 0.1, 0.01]
    feature_path = config.FEATURE_DIR / config.FEATURE_FILENAME
    best_val_score = float('-inf')

    assert feature_path.exists(), "Feature file không tồn tại"
    data = np.load(config.FEATURE_DIR / config.FEATURE_FILENAME)
    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']
    X_test = data['X_test']
    y_test = data['y_test']

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('modelLR', LogisticRegression(max_iter=1000))
    ])

    for i in alphas:
        pipe.set_params(modelLR__alpha = i)
        pipe.fit(X_train, y_train)
        train_score = pipe.score(X_train, y_train)
        current_val_score = pipe.score(X_val, y_val)
        print(f"Alpha : {i} || iter: {pipe.named_steps['modelLR'].n_iter_} || train_score: {train_score:.4f} || val_score: {current_val_score:.4f}")

        if(current_val_score > best_val_score):
            best_val_score = current_val_score
            joblib.dump(pipe, config.ML_LOGISTIC_PATH)

    ##Print Best model
    #load joblib
    pipe_loaded_model = joblib.load(config.ML_LOGISTIC_PATH)
    print("best Logistic Model information")
    print(f"Alpha: {pipe_loaded_model.named_steps['modelLR'].alpha}  || n_iter: {pipe_loaded_model.named_steps['modelLR'].n_iter_}")
    
    probs = pipe_loaded_model.predict_proba(X_test) 
    best_idx = np.argmax(probs, axis=1)
    acc = accuracy_score(y_test, best_idx)
    loss = log_loss(y_test, probs)
    print(f"Test_score: {acc}")
    print(f"Log_loss: {loss}")
    count_critical_wrong = 0

    highest_confidence = np.max(probs, axis=1)
    result_labels = pipe_loaded_model.predict(X_test[:50])

    for i, (truth, preds, conf) in enumerate(zip(y_test, best_idx, highest_confidence)):
        if(truth != preds and conf > 0.6):
            count_critical_wrong += 1
            print(f"sample: {i+1} || true_label: {truth} || predict_label: {preds} || conf: {conf}")
    print(f"total critical wrong: {count_critical_wrong} in {len(y_test)}")

if __name__ == "__main__":
    main()


    # logistic_model = LogisticRegression(max_iter=1000, alpha = i).fit(X_train, y_train)
    # print(f"Alpha hiện tại: {i}")
    # print(f"Score bộ train:{logistic_model.score(X_train, y_train)}")
    # print(f"Score bộ val:{logistic_model.score(X_val, y_val)}")
    # print(f"Score bộ test:{logistic_model.score(X_test, y_test)}")
    # print(F"need step: {logistic_model.n_iter_}")
