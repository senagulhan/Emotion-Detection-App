import torch
import random
import numpy as np

class Config:
    SEED = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MAX_LEN = 128
    BATCH_SIZE = 64 # Daha büyük batch boyutu, GPU kullanımını artırabilir ve eğitimi hızlandırabilir
    EPOCHS = 10     # Erken durdurma ile birlikte daha yüksek bir değer verilebilir
    LR = 2e-5
    MODEL_NAME = "roberta-base"
    DATASET_NAME = "go_emotions"
    DATASET_CONFIG = "raw"
    PATIENCE = 1    # Erken durdurma için: Val AUC X epoch boyunca iyileşmezse eğitimi durdur

    CLASS_NAMES = [
        'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring', 
        'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval', 
        'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief', 
        'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization', 
        'relief', 'remorse', 'sadness', 'surprise', 'neutral'
    ]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False # Genellikle benchmark=True daha hızlı olabilir, ancak deterministikliği bozar
                                               # Hızlı denemeler için True yapılabilir, son model için False bırakılır.

set_seed(Config.SEED)