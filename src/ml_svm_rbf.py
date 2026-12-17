import numpy as np
import joblib

from time import perf_counter
from src import config

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid



def main():
    data = np.load(config.FEATURE_DIR / config.FEATURE_FILENAME)
    X_train = data["X_train"]
    y_train = data['y_train']
    X_val = data["X_val"]
    y_val = data['y_val']
    X_test = data["X_test"]
    y_test = data['y_test']

    best_val_acc = float("-inf")

    param_grid = {
        "svmRBF__C": [1, 10, 100],
        "svmRBF__gamma": [0.001, 0.003, 0.01]
    }

    params = ParameterGrid(param_grid)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svmRBF', SVC(kernel='rbf'))
    ])

    for param in params:
        pipe.set_params(**param)
        train_start = perf_counter()
        pipe.fit(X_train, y_train)
        train_end = perf_counter()
        train_time = train_end - train_start

        val_acc = accuracy_score(y_val, pipe.predict(X_val))
        val_end = perf_counter()
        val_time = val_end - train_end
        sv = pipe.named_steps['svmRBF'].n_support_.sum()
        print(f"C: {param['svmRBF__C']} || gamma: {param['svmRBF__gamma']} || val_acc:{val_acc:.4f} || train_time: {train_time:.4f} || val_time: {val_time:.4f} || Support Vector: {sv}")

        if(best_val_acc < val_acc):
            best_val_acc = val_acc
            joblib.dump(pipe, config.ML_SVM_RBF_PATH)

    #Load best model
    print("--------- BEST MODEL INFORMATION ----------")
    best_svmrbf_model = joblib.load(config.ML_SVM_RBF_PATH)
    test_start = perf_counter()
    test_acc = accuracy_score(y_test, best_svmrbf_model.predict(X_test))
    test_end = perf_counter()

    test_time = test_end - test_start
    print(f"C: {best_svmrbf_model.named_steps['svmRBF'].C} || gamma: {best_svmrbf_model.named_steps['svmRBF'].gamma} || test_acc: {test_acc:.4f} || test time : {test_time:.4f}")

if __name__ == "__main__":
    main()
        





