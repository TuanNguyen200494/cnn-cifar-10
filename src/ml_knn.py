import numpy as np

from src import config
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import ParameterGrid

from time import perf_counter

import joblib



def main():
    pass
    # get feature from data/features
    feature_path = config.FEATURE_DIR / config.FEATURE_FILENAME
    assert feature_path.exists(), "Feature file không tồn tại"
    data = np.load(feature_path)
    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']
    X_test = data['X_test']
    y_test = data['y_test']
    

    param_grid = {
        'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15, 17, 31, 51],
        'weights': ['uniform', 'distance']
    }

    best_val_acc = float('-inf')

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('knnmodel', KNeighborsClassifier(n_jobs=-1))
    ])

    param_scannes = ParameterGrid(param_grid)

    time_train_start = perf_counter()
    for i in range(len(param_scannes)):
        n_neighbor = param_scannes[i]['n_neighbors']
        weight = param_scannes[i]['weights']
        pipe.set_params(knnmodel__n_neighbors = n_neighbor)
        pipe.set_params(knnmodel__weights = weight)
        pipe.fit(X_train, y_train)

        acc_val = pipe.score(X_val, y_val)
        acc_train = pipe.score(X_train, y_train)
        print(f"N_NEIGHBOR: {n_neighbor} || WEIGHTS: {weight} || TRAIN_ACCURACY: {acc_train} || VAL_ACCURACY: {acc_val}")

        if acc_val > best_val_acc:
            best_val_acc =  acc_val
            joblib.dump(pipe, config.ML_KNN_PATH)
    
    time_train_end = perf_counter()
    print(f"TIME DURING TRAINING SESSION: {time_train_end - time_train_start}")

    time_test_start = perf_counter()
    #Load best model:
    pipe_loaded_model = joblib.load(config.ML_KNN_PATH)
    #Print best knn model paramter:
    print("KNN BEST MODEL INFORMATION")
    print(f"N_NEIGHBOR: {pipe_loaded_model.named_steps['knnmodel'].n_neighbors} || WEIGHT : {pipe_loaded_model.named_steps['knnmodel'].weights}")
    #Run test data:
    probs = pipe_loaded_model.predict_proba(X_test)
    time_test_end = perf_counter()
    best_idx = np.argmax(probs, axis=1)
    test_acc = accuracy_score(y_test, best_idx)
    print(f"Test Accuracy: {test_acc} || TIME DURING TEST : {time_test_end - time_test_start}")

    

        
        
 


    

if __name__ == "__main__":
    main()
