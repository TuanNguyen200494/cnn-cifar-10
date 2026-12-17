"""PROJECT CONSTANTS
"""
from pathlib import Path

# SEED
SEED = 42

# DIRECTORY
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
MODEL_NAME = "cifar_10_cnn_modelV3_E.pth"
OUTPUT_DIR = PROJECT_ROOT / 'outputs'
MODEL_PATH = OUTPUT_DIR / MODEL_NAME
FEATURE_DIR = DATA_DIR / 'features'
FEATURE_FILENAME = 'features.npz'

ML_LOGISTIC_NAME = "ML_Logistic_v1.joblib"
ML_LOGISTIC_PATH = OUTPUT_DIR / ML_LOGISTIC_NAME

ML_KNN_NAME = "ML_KNN_v1.joblib"
ML_KNN_PATH = OUTPUT_DIR / ML_KNN_NAME

ML_SVM_LINEAR_NAME = "ML_SVM_LINEAR_v1.joblib"
ML_SVM_LINEAR_PATH = OUTPUT_DIR / ML_SVM_LINEAR_NAME

ML_SVM_RBF_NAME = "ML_SVM_RBF_v1.joblib"
ML_SVM_RBF_PATH = OUTPUT_DIR / ML_SVM_RBF_NAME

# DATA
N_CLASSES = 10
IN_CHANNELS = 3
IMG_SIZE = 32
VAL_RATIO = 0.2
USE_AUGMENTATION = True
BATCH_SIZE = 64
CLASS_NAMES = {
    0 : "airplane",
    1 : "automobile",
    2 : "bird",
    3 : "cat",
    4 : "deer",
    5 : "dog",
    6 : "frog",
    7 : "horse",
    8 : "ship",
    9 : "truck"
}


# TRAIN
DEVICE = 'cpu'
LR = 0.001
EPOCHS = 80
PATIENCE = 15
