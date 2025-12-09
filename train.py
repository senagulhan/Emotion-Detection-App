import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import roc_auc_score
from tqdm import tqdm 
import json 
import os # optimal_thresholds.json dosyasının varlığını kontrol etmek için

# Mixed Precision Training için
from torch.cuda.amp import autocast, GradScaler

from config import Config
from model import GoEmotionClassifier
from data import load_and_split_data, create_data_loaders, calculate_class_weights
from evaluate import calculate_optimal_thresholds, evaluate_model 


def train_epoch(model, loader, optimizer, scheduler, loss_fn, device, scaler):
    model.train()
    total_loss = 0.0

    loop = tqdm(loader, desc="🟢 Training", leave=True, ascii=True, dynamic_ncols=True)
    for batch in loop:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        
        # Mixed precision ile forward pass
        with autocast():
            outputs = model(input_ids, attention_mask)
            loss = loss_fn(outputs, labels) 
        
        # Backward pass ve optimizer step mixed precision ile
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update() # Scaler'ı bir sonraki iterasyon için güncelle
        
        scheduler.step()
        total_loss += loss.item()

        loop.set_postfix(loss=loss.item())

    return total_loss / len(loader)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    y_true_all = []
    y_probs_all = []

    loop = tqdm(loader, desc="🔵 Evaluating", leave=True, ascii=True, dynamic_ncols=True)
    with torch.no_grad():
        for batch in loop:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Mixed precision ile forward pass (eval'da çok gerekli değil ama tutarlılık için)
            with autocast():
                outputs = model(input_ids, attention_mask)
                loss = loss_fn(outputs, labels)

            total_loss += loss.item()
            y_true_all.extend(labels.cpu().numpy())
            y_probs_all.extend(torch.sigmoid(outputs).cpu().numpy())
            
            loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader)
    
    # AUC score hesaplama
    # Roc-auc-score çoklu etiket için doğru boyutta y_true ve y_score ister.
    # Burada her etiket için ayrı ayrı hesaplayıp ortalamasını alıyoruz
    try:
        y_true_all = np.array(y_true_all)
        y_probs_all = np.array(y_probs_all)
        
        # Check if any column has only one class, which would cause ValueError in roc_auc_score
        # Only include columns with more than one unique class for AUC calculation
        valid_cols = [i for i in range(y_true_all.shape[1]) if len(np.unique(y_true_all[:, i])) > 1]
        
        if len(valid_cols) > 0:
            avg_roc_auc = roc_auc_score(y_true_all[:, valid_cols], y_probs_all[:, valid_cols], average='macro')
        else:
            avg_roc_auc = 0.0 # No valid columns to calculate AUC
            print("⚠️ Warning: No valid classes (with more than one unique label) to calculate AUC.")

    except ValueError as e:
        print(f"⚠️ Error calculating ROC AUC: {e}. Setting AUC to 0.0")
        avg_roc_auc = 0.0
    
    return avg_loss, avg_roc_auc


def train_model():
    print(f"Using device: {Config.DEVICE}")
    train_df, valid_df, test_df = load_and_split_data()
    train_loader, valid_loader, test_loader = create_data_loaders(train_df, valid_df, test_df)

    class_weights = calculate_class_weights(train_df)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=class_weights.to(Config.DEVICE))

    model = GoEmotionClassifier().to(Config.DEVICE)
    optimizer = AdamW(model.parameters(), lr=Config.LR)

    total_steps = len(train_loader) * Config.EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0, # Warmup adımı 0 olarak ayarlandı
        num_training_steps=total_steps
    )
    
    scaler = GradScaler() # Mixed precision için scaler başlat

    best_val_auc = -float('inf')
    epochs_no_improve = 0 # Erken durdurma için sayaç

    print("\nStarting training...")
    for epoch in range(Config.EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{Config.EPOCHS} ---")
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, loss_fn, Config.DEVICE, scaler)
        val_loss, val_auc = evaluate(model, valid_loader, loss_fn, Config.DEVICE)
        
        print(f"Epoch {epoch + 1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}, Val AUC = {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), "best_model.pt")
            print(f"✅ New best model saved with Val AUC: {best_val_auc:.4f}")
            epochs_no_improve = 0 # İyileşme oldu, sayacı sıfırla
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epochs. Best Val AUC: {best_val_auc:.4f}")
            if epochs_no_improve >= Config.PATIENCE:
                print(f"🛑 Early stopping triggered after {Config.PATIENCE} epochs without improvement.")
                break # Eğitimi durdur

    print("\nTraining complete. Loading best model for final evaluation...")
    model.load_state_dict(torch.load("best_model.pt", map_location=Config.DEVICE))
    
    optimal_thresholds_path = "optimal_thresholds.json"

    # Optimal eşikleri yükle veya hesapla
    # Eğer en iyi modelin kaydedildiği epoch'ta eşikler de kaydedilseydi daha tutarlı olurdu.
    # Ancak mevcut yapıda, en iyi model yüklendikten sonra validasyon seti üzerinden yeniden hesaplamak da geçerli.
    if os.path.exists(optimal_thresholds_path):
        try:
            with open(optimal_thresholds_path, 'r') as f:
                optimal_thresholds = json.load(f)
            print("\nLoaded Optimal Thresholds for Final Evaluation:")
            for emotion, threshold in optimal_thresholds.items():
                print(f"- {emotion}: {threshold:.4f}")
        except json.JSONDecodeError:
            print("\n⚠️ Error decoding optimal_thresholds.json. Recalculating thresholds on the validation set for final evaluation.")
            optimal_thresholds = calculate_optimal_thresholds(model, valid_loader, Config.DEVICE)
            with open(optimal_thresholds_path, "w") as f:
                json.dump(optimal_thresholds, f)
            print("✅ Optimal thresholds recalculated and saved for final evaluation.")
    else:
        print("\n⚠️ optimal_thresholds.json not found. Calculating thresholds on the validation set for final evaluation.")
        optimal_thresholds = calculate_optimal_thresholds(model, valid_loader, Config.DEVICE)
        with open(optimal_thresholds_path, "w") as f:
            json.dump(optimal_thresholds, f)
        print("✅ Optimal thresholds calculated and saved for final evaluation.")
        
    print("\nFinal evaluation on the test set:")
    evaluate_model(model, test_loader, optimal_thresholds, Config.DEVICE)
    print("\n--- Training Process Finished ---")

if __name__ == "__main__":
    train_model()