from datasets import load_dataset
from sklearn.model_selection import train_test_split
from transformers import RobertaTokenizer
from torch.utils.data import Dataset, DataLoader
import torch
import pandas as pd
from config import Config

class GoEmotionsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        labels = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.FloatTensor(labels)
        }

def load_and_split_data():
    dataset = load_dataset(Config.DATASET_NAME, Config.DATASET_CONFIG)
    df = pd.DataFrame(dataset["train"])

    emotion_columns = Config.CLASS_NAMES
    
    # Sadece en az bir duyguya sahip örnekleri filtrele
    df = df[df[emotion_columns].sum(axis=1) > 0].reset_index(drop=True)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=Config.SEED)
    valid_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=Config.SEED)

    return train_df, valid_df, test_df


def create_data_loaders(train_df, valid_df, test_df):
    tokenizer = RobertaTokenizer.from_pretrained(Config.MODEL_NAME)

    def create_dataset(df):
        return GoEmotionsDataset(df["text"].tolist(), df[Config.CLASS_NAMES].values.tolist(), tokenizer, Config.MAX_LEN)

    # DataLoader'lara num_workers ve pin_memory eklendi
    # num_workers: Veri yüklemeyi paralelleştirir (CPU çekirdek sayınıza göre ayarlayın)
    # pin_memory: GPU'ya veri aktarımını hızlandırır
    train_loader = DataLoader(
        create_dataset(train_df), 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=4 if Config.DEVICE.type == 'cuda' else 0, # GPU varsa 4 worker, yoksa 0 (main process)
        pin_memory=True if Config.DEVICE.type == 'cuda' else False
    )
    valid_loader = DataLoader(
        create_dataset(valid_df), 
        batch_size=Config.BATCH_SIZE, 
        num_workers=4 if Config.DEVICE.type == 'cuda' else 0,
        pin_memory=True if Config.DEVICE.type == 'cuda' else False
    )
    test_loader = DataLoader(
        create_dataset(test_df), 
        batch_size=Config.BATCH_SIZE, 
        num_workers=4 if Config.DEVICE.type == 'cuda' else 0,
        pin_memory=True if Config.DEVICE.type == 'cuda' else False
    )

    return train_loader, valid_loader, test_loader


def calculate_class_weights(train_df):
    label_counts = train_df[Config.CLASS_NAMES].sum().values
    total_samples = len(train_df)
    
    # Sınıf ağırlıklarını hesapla, 0 olan sınıflar için 1.0 (veya başka bir küçük değer) ata
    # Bu, çok nadir sınıfların sonsuz ağırlık almasını engeller
    class_weights = torch.tensor([total_samples / (count if count > 0 else 1.0) for count in label_counts], dtype=torch.float)
    # Ağırlıkları normalize edebilir veya olduğu gibi kullanabilirsiniz.
    # class_weights = class_weights / class_weights.sum() * len(Config.CLASS_NAMES)
    
    print("\nCalculated Class Weights (raw):")
    for i, emotion in enumerate(Config.CLASS_NAMES):
        print(f"- {emotion}: {class_weights[i]:.2f}")
        
    return class_weights