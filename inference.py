import torch
from transformers import RobertaTokenizer
from config import Config
from model import GoEmotionClassifier
import json

class EmotionClassifier:
    def __init__(self, model_path='best_model.pt', thresholds_path='optimal_thresholds.json'):
        self.model = GoEmotionClassifier().to(Config.DEVICE)
        
        state_dict = torch.load(model_path, map_location=Config.DEVICE)
        
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        self.tokenizer = RobertaTokenizer.from_pretrained(Config.MODEL_NAME)

        try:
            with open(thresholds_path, 'r') as f:
                self.thresholds = json.load(f)
            print(f"✅ Loaded optimal thresholds from {thresholds_path}")
        except FileNotFoundError:
            print(f"⚠️ Optimal thresholds file not found at {thresholds_path}. Using default 0.5 for all emotions.")
            self.thresholds = {cls: 0.5 for cls in Config.CLASS_NAMES}
        except json.JSONDecodeError:
            print(f"⚠️ Error decoding optimal thresholds from {thresholds_path}. Using default 0.5 for all emotions.")
            self.thresholds = {cls: 0.5 for cls in Config.CLASS_NAMES}

    def predict(self, text):
        inputs = self.tokenizer(
            text,
            max_length=Config.MAX_LEN,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        ).to(Config.DEVICE)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.sigmoid(outputs).cpu().numpy()[0]

        results = []
        for i, emotion in enumerate(Config.CLASS_NAMES):
            if probs[i] > self.thresholds.get(emotion, 0.5): # Use .get() with default for safety
                results.append({
                    'emotion': emotion,
                    'score': probs[i]
                })
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return results