import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from tqdm import tqdm
import torch
from config import Config

def calculate_optimal_thresholds(model, loader, device):
    model.eval()
    y_true, y_probs = [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Calculating thresholds"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].cpu().numpy()
            
            outputs = model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs).cpu().numpy()
            
            y_true.append(labels)
            y_probs.append(probs)
    
    y_true = np.concatenate(y_true)
    y_probs = np.concatenate(y_probs)
    
    thresholds = {}
    for i, emotion in enumerate(Config.CLASS_NAMES):
        precision, recall, thresh = precision_recall_curve(y_true[:, i], y_probs[:, i])
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
        if len(thresh) > 0: # Ensure there are thresholds to pick from
            thresholds[emotion] = thresh[np.argmax(f1_scores)]
        else:
            thresholds[emotion] = 0.5 # Default to 0.5 if no valid thresholds
    
    return thresholds

def evaluate_model(model, loader, thresholds, device):
    model.eval()
    y_true, y_pred, y_probs = [], [], []
    
    # Create a threshold array matching the order of Config.CLASS_NAMES
    threshold_array = np.array([thresholds.get(cls, 0.5) for cls in Config.CLASS_NAMES])
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].cpu().numpy()
            
            outputs = model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > threshold_array).astype(int)
            
            y_true.append(labels)
            y_pred.append(preds)
            y_probs.append(probs)
    
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_probs = np.concatenate(y_probs)
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=Config.CLASS_NAMES, zero_division=0))
    
    print("\nClass-wise AUC Scores:")
    for i, emotion in enumerate(Config.CLASS_NAMES):
        try:
            auc = roc_auc_score(y_true[:, i], y_probs[:, i])
            print(f"{emotion:<15}: {auc:.4f}")
        except ValueError:
            print(f"{emotion:<15}: N/A (single class present in y_true)")