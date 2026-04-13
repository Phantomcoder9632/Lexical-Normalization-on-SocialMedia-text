import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os
from utils import Vocabulary, NormalizationDataset, MyCollate
from models import Encoder, PointerDecoder, Attention, PointerSeq2Seq
from trainer import train, evaluate_metrics

# ==========================================
# CONFIGURATION
# ==========================================

CONFIG = {
    "BATCH_SIZE": 16,
    "EMB_DIM": 256,
    "HID_DIM": 512,
    "DROPOUT": 0.3,
    "LEARNING_RATE": 0.0005,
    "N_EPOCHS": 50,
    "CLIP": 1,
    "DATA_DIR": "d:/NLP Project/Dataset",
    "MODEL_SAVE_PATH": "v3_pointer_best.pt",
    "TRAIN_CSV": "d:/NLP Project/Dataset/master_train.csv",
    "TEST_CSV": "d:/NLP Project/Dataset/master_test.csv"
}

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running V3 (Pointer-GRU) on: {device}")
    
    # 1. Load Data
    train_df = pd.read_csv(CONFIG["TRAIN_CSV"])
    test_df = pd.read_csv(CONFIG["TEST_CSV"])
    
    # 2. Build Vocabulary (Jointly for Pointer-Generator stability)
    shared_vocab = Vocabulary()
    shared_vocab.build_vocabulary(train_df['noisy_text'].tolist(), train_df['clean_text'].tolist())
    source_vocab = shared_vocab
    target_vocab = shared_vocab
    print(f"Joint Vocab Size: {len(shared_vocab)}")
    
    # 3. Dataloader
    dataset = NormalizationDataset(train_df, source_vocab, target_vocab, augment=True)
    train_loader = DataLoader(dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, 
                               collate_fn=MyCollate(source_vocab.stoi["<PAD>"]))
    
    # 4. Initialize Model
    attn = Attention(CONFIG["HID_DIM"])
    enc = Encoder(len(source_vocab), CONFIG["EMB_DIM"], CONFIG["HID_DIM"], CONFIG["DROPOUT"])
    dec = PointerDecoder(len(target_vocab), CONFIG["EMB_DIM"], CONFIG["HID_DIM"], CONFIG["DROPOUT"], attn)
    model = PointerSeq2Seq(enc, dec, device).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-5)
    ignore_idx = target_vocab.stoi["<PAD>"]
    
    # 5. Training Loop
    best_loss = float('inf')
    patience = 10
    counter = 0
    
    print("Starting V3 Pointer-Generator Training...")
    for epoch in range(CONFIG["N_EPOCHS"]):
        # Smoother Teacher Forcing Decay (0.75 -> 0 over 30 epochs)
        tf_ratio = max(0.0, 0.75 - (epoch / 40.0))
        
        train_loss = train(model, train_loader, optimizer, ignore_idx, CONFIG["CLIP"], device, tf_ratio)
        scheduler.step()
        
        print(f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.4f} | TF Ratio: {tf_ratio:.2f}')
        
        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
            counter = 0
            print(f" -> Best v3 Model Saved (Loss: {best_loss:.4f})")
        else:
            counter += 1
            if counter >= patience:
                print(f"\n[EARLY STOPPING] v3 Training stabilized.")
                break
                
    print("\nTraining Complete. Evaluating V3 Model...")
    model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"]))
    acc, bleu, wer, f1 = evaluate_metrics(test_df, source_vocab, target_vocab, model, device)
    
    print(f"V3 Pointer-Generator Results:")
    print(f"Exact Match Acc: {acc:.2f}%")
    print(f"Token-Level F1 : {f1:.2f}%")
    print(f"Average BLEU   : {bleu:.2f}%")
    print(f"Word Error Rate: {wer:.2f}%")

if __name__ == "__main__":
    main()
