import numpy as np
import joblib

from src import config
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid
from time import perf_counter



def main():
    data = np.load(config.FEATURE_DIR / config.FEATURE_FILENAME)
    X_train = data["X_train"]
    y_train = data['y_train']
    X_val = data["X_val"]
    y_val = data['y_val']
    X_test = data["X_test"]
    y_test = data['y_test']

    SVM_linear_param = {
        'C' : [0.0001 ,0.001, 0.01, 0.1, 1, 10, 100]
    }

    best_val_acc = float("-inf")

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('SVMLin', LinearSVC(loss="squared_hinge", dual=False, multi_class='ovr'))
    ])

    grid_param = ParameterGrid(SVM_linear_param)

    for i in range(len(grid_param)):
        train_start = perf_counter()
        pipe.set_params(SVMLin__C = grid_param[i]['C'])
        pipe.fit(X_train, y_train)
        train_end = perf_counter()

        y_train_pred = pipe.predict(X_train)
        train_acc = accuracy_score(y_train, y_train_pred)

        y_val_pred = pipe.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)
        n_iter = pipe.named_steps['SVMLin'].n_iter_
        if(val_acc > best_val_acc):
            best_val_acc = val_acc
            joblib.dump(pipe,config.ML_SVM_LINEAR_PATH)
        
        print(f"C param: {grid_param[i]['C']} || train_acc: {train_acc} || val_acc: {val_acc} || train_time: {train_end - train_start} || n_iter_ : {n_iter}")
    
    #load best model
    svmlin_best_model = joblib.load(config.ML_SVM_LINEAR_PATH)
    print (f"Best model with C: {svmlin_best_model.named_steps['SVMLin'].C}")
    predict_test_start = perf_counter()
    y_test_predict = svmlin_best_model.predict(X_test)
    predict_test_end = perf_counter()
    test_acc = accuracy_score(y_test, y_test_predict)
    print("TEST INFOMRATION: ")
    print(f"Test_accuracy: {test_acc} || predict_test_time: {predict_test_end - predict_test_start}")



if __name__ == "__main__":
    main()