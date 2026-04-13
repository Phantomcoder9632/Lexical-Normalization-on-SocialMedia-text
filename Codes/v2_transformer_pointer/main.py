import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os
import math
from utils import Vocabulary, NormalizationDataset, MyCollate
from models import TransformerPointerNetwork
from trainer import train, evaluate_metrics

# ==========================================
# CONFIGURATION
# ==========================================

CONFIG = {
    "BATCH_SIZE": 16,
    "D_MODEL": 256,
    "NHEAD": 8,
    "NUM_ENC_LAYERS": 3,
    "NUM_DEC_LAYERS": 3,
    "DIM_FWD": 512,
    "DROPOUT": 0.1,
    "LEARNING_RATE": 0.0005,
    "N_EPOCHS": 100,
    "CLIP": 1,
    "DATA_DIR": "d:/NLP Project/Dataset",
    "MODEL_SAVE_PATH": "v2_transformer_best.pt",
    "TRAIN_CSV": "d:/NLP Project/Dataset/master_train.csv",
    "TEST_CSV": "d:/NLP Project/Dataset/master_test.csv"
}

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running V2 (Transformer) on: {device}")
    
    # 1. Load Data
    train_df = pd.read_csv(CONFIG["TRAIN_CSV"])
    test_df = pd.read_csv(CONFIG["TEST_CSV"])
    
    # 2. Build Vocab
    source_vocab = Vocabulary()
    target_vocab = Vocabulary()
    source_vocab.build_vocabulary(train_df['noisy_text'].tolist())
    target_vocab.build_vocabulary(train_df['clean_text'].tolist())
    print(f"Vocab Sizes - Source: {len(source_vocab)}, Target: {len(target_vocab)}")
    
    # 3. Dataloader
    dataset = NormalizationDataset(train_df, source_vocab, target_vocab, augment=True)
    train_loader = DataLoader(dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, 
                               collate_fn=MyCollate(source_vocab.stoi["<PAD>"]))
    
    # 4. Initialize Model
    model = TransformerPointerNetwork(
        input_dim=len(source_vocab),
        output_dim=len(target_vocab),
        d_model=CONFIG["D_MODEL"],
        nhead=CONFIG["NHEAD"],
        num_encoder_layers=CONFIG["NUM_ENC_LAYERS"],
        num_decoder_layers=CONFIG["NUM_DEC_LAYERS"],
        dim_feedforward=CONFIG["DIM_FWD"],
        dropout=CONFIG["DROPOUT"],
        device=device
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    criterion = nn.CrossEntropyLoss(ignore_index=target_vocab.stoi["<PAD>"])
    
    # 5. Training Loop
    best_loss = float('inf')
    patience = 10
    counter = 0
    
    print("Starting V2 Transformer Training...")
    for epoch in range(CONFIG["N_EPOCHS"]):
        train_loss = train(model, train_loader, optimizer, criterion, CONFIG["CLIP"], device)
        scheduler.step(train_loss)
        
        print(f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.4f}')
        
        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
            counter = 0
            print(f" -> Best v2 Model Saved (Loss: {best_loss:.4f})")
        else:
            counter += 1
            if counter >= patience:
                print(f"\n[EARLY STOPPING] v2 Training stabilized.")
                break
                
    print("\nTraining Complete. Evaluating V2 Model...")
    model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"]))
    acc, bleu, wer, f1 = evaluate_metrics(test_df, source_vocab, target_vocab, model, device)
    print(f"V2 Results:")
    print(f"Exact Match Acc: {acc:.2f}%")
    print(f"Token-Level F1 : {f1:.2f}%")
    print(f"Average BLEU   : {bleu:.2f}%")
    print(f"Word Error Rate: {wer:.2f}%")

if __name__ == "__main__":
    main()
