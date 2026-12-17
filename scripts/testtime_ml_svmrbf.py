"""Module này chỉ sử dụng để đo lường thời gian train và predict với SVM kernel rbf.
SVM rbf hoạt động bằng cách tính tích vô hướng giữa 2 dữ liệu với nhau.
Dữ liệu càng lớn, thời gian train càng lâu.
Predict thì lại phụ thuộc vào số lượng Support Vector.
Số lượng Support Vector lại phụ thuộc vào các siêu tham số C, gamma.
Nếu thời gian training khả quan, module SVM rbf chính thức sẽ được triển khai
"""

import numpy as np

from time import perf_counter
from src import config
from sklearn.svm import SVC
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def main():
    data = np.load(config.FEATURE_DIR/config.FEATURE_FILENAME)
    X_train = data['X_train']
    y_train = data['y_train']

    X_val = data['X_val']
    y_val = data['y_val']

    data_capacity = [1000, 2000, 5000, 8000, 10000]
    param_grid = {
        "SVMrbf__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "SVMrbf__gamma": [0.001, 0.003, 0.01, 0.03, 0.1]
    }

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('SVMrbf', SVC(kernel='rbf'))
    ])

    params = ParameterGrid(param_grid)

    final_report = {
        "Best Train Time": "",
        "Best Val Time": "",
        "Best Val Accuracy": "",
        "Best Percentage SV": ""
    }
    best_train_time, best_val_time, best_val_accuracy, best_per_sv =  float("inf"),float("inf"),float("-inf"),float("inf")

    print("Time calculator information:")
    for t in data_capacity:
        for param in params:
            pipe.set_params(**param)
            train_start = perf_counter()
            pipe.fit(X_train[:t], y_train[:t])
            train_end = perf_counter()
            val_pred = pipe.predict(X_val)
            val_acc = accuracy_score(y_val, val_pred)
            val_end = perf_counter()
            sv = pipe.named_steps['SVMrbf'].n_support_.sum()
            sv_per = round((sv / t)*100,2)
            train_time = train_end - train_start
            val_time = val_end - train_end
            message = f"size data: {t} || C :{pipe.named_steps['SVMrbf'].C} || gamma: {pipe.named_steps['SVMrbf'].gamma} || val_acc: {val_acc} || Train time: {train_time:.4f} || Val time : {val_time:.4f} || sv: {sv} || sv_per: {sv_per}"
            print(message)
            if(best_train_time > train_time):
                best_train_time = train_time
                final_report['Best Train Time'] = message
            if(best_val_time > val_time):
                best_val_time = val_time
                final_report['Best Val Time'] = message
            if(best_val_accuracy < val_acc):
                best_val_accuracy = val_acc
                final_report['Best Val Accuracy'] = message
            if(best_per_sv > sv_per):
                best_per_sv = sv_per
                final_report['Best Percentage SV'] = message   
    print("---------FINAL REPORT---------")
    print(final_report)

if __name__ == "__main__":
    main()
