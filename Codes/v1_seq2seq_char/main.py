import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os
from utils import Vocabulary, NormalizationDataset, MyCollate
from models import Encoder, Decoder, Attention, Seq2Seq
from loss import LabelSmoothingLoss
from trainer import train, evaluate_metrics

# ==========================================
# CONFIGURATION & HYPERPARAMETERS
# ==========================================

CONFIG = {
    "BATCH_SIZE": 8,
    "ENC_EMB_DIM": 256,
    "DEC_EMB_DIM": 256,
    "HID_DIM": 512,
    "ENC_DROPOUT": 0.3,
    "DEC_DROPOUT": 0.3,
    "LEARNING_RATE": 0.001,
    "N_EPOCHS": 50,
    "CLIP": 1,
    "DATA_DIR": "d:/NLP Project/Dataset",
    "MODEL_SAVE_PATH": "optimized_best_model.pt",
    "TRAIN_CSV": "d:/NLP Project/Dataset/master_train.csv",
    "TEST_CSV": "d:/NLP Project/Dataset/master_test.csv"
}

def load_and_prepare_data(data_dir):
    jfleg_path = os.path.join(data_dir, "academic_jfleg_dataset.csv")
    qwerty_path = os.path.join(data_dir, "qwerty_synthetic_dataset.csv")
    
    if os.path.exists(jfleg_path) and os.path.exists(qwerty_path):
        df_jfleg = pd.read_csv(jfleg_path)
        df_qwerty = pd.read_csv(qwerty_path)
        master_df = pd.concat([df_jfleg, df_qwerty], ignore_index=True)
        # Shuffle
        master_df = master_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Split 80/20
        train_size = int(0.8 * len(master_df))
        train_df = master_df[:train_size]
        test_df = master_df[train_size:]
        
        # Save to disk
        train_df.to_csv(CONFIG["TRAIN_CSV"], index=False)
        test_df.to_csv(CONFIG["TEST_CSV"], index=False)
        
        print(f"Master Dataset Prepared & Saved:")
        print(f" - Train: {len(train_df)} rows -> {CONFIG['TRAIN_CSV']}")
        print(f" - Test : {len(test_df)} rows -> {CONFIG['TEST_CSV']}")
        
        return train_df, test_df
    else:
        raise FileNotFoundError(f"Source datasets not found in {data_dir}")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")
    
    # 1. Load & Split Data
    try:
        train_df, test_df = load_and_prepare_data(CONFIG["DATA_DIR"])
    except Exception as e:
        print(f"Error: {e}")
        return

    # 2. Build Vocabularies (Using Training data only to be rigorous)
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
    attn = Attention(CONFIG["HID_DIM"])
    enc = Encoder(len(source_vocab), CONFIG["ENC_EMB_DIM"], CONFIG["HID_DIM"], CONFIG["ENC_DROPOUT"])
    dec = Decoder(len(target_vocab), CONFIG["DEC_EMB_DIM"], CONFIG["HID_DIM"], CONFIG["DEC_DROPOUT"], attn)
    model = Seq2Seq(enc, dec, device).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    criterion = LabelSmoothingLoss(len(target_vocab), target_vocab.stoi["<PAD>"], smoothing=0.1)
    
    # 5. Training Loop
    best_loss = float('inf')
    patience = 5
    counter = 0
    
    print("Starting Optimized Modular Training (Char-Level)...")
    for epoch in range(CONFIG["N_EPOCHS"]):
        # Smoother Teacher Forcing Decay (Over 40 epochs)
        tf_ratio = max(0.0, 1.0 - (epoch / 40.0))
        
        train_loss = train(model, train_loader, optimizer, criterion, CONFIG["CLIP"], tf_ratio)
        scheduler.step(train_loss)
        
        print(f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.4f} | TF Ratio: {tf_ratio:.2f}')
        
        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
            counter = 0
            print(f" -> Best Model Saved (Loss: {best_loss:.4f})")
        else:
            counter += 1
            if counter >= patience:
                print(f"\n[EARLY STOPPING] Loss didn't improve for {patience} consecutive epochs.")
                break
            
    print("\nTraining Complete. Evaluating on Held-Out Test Set with Beam Search...")
    # Load best model for evaluation
    model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"]))
    acc, bleu, wer, f1 = evaluate_metrics(test_df, source_vocab, target_vocab, model, device, use_beam=True)
    print(f"Final Metrics (Beam Search):")
    print(f"Exact Match Acc: {acc:.2f}%")
    print(f"Token-Level F1 : {f1:.2f}%")
    print(f"Average BLEU   : {bleu:.2f}%")
    print(f"Word Error Rate: {wer:.2f}%")

if __name__ == "__main__":
    main()
