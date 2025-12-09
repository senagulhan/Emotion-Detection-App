import torch
import torch.nn as nn
from transformers import RobertaModel
from config import Config

class GoEmotionClassifier(nn.Module):
    def __init__(self, dropout_rate=0.2):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(Config.MODEL_NAME)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.roberta.config.hidden_size, len(Config.CLASS_NAMES))

    def forward(self, input_ids, attention_mask):
        output = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(output.last_hidden_state[:, 0])
        return self.classifier(pooled)