import torch
import pandas as pd
import sys
import os

# Add the v3 folder to path so we can import its modules
v3_path = os.path.abspath(os.path.join(os.getcwd(), 'Codes', 'v3_pointer_gru'))
sys.path.append(v3_path)

try:
    from utils import Vocabulary
    from models import Encoder, PointerDecoder, Attention, PointerSeq2Seq
    from trainer import normalize_sentence, evaluate_metrics
except ImportError as e:
    print(f"Error importing v3 modules: {e}")
    sys.exit(1)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Testing Pointer-Generator Model (v3) on {device} ---")
    
    # 1. Load Data
    test_csv = "Dataset/master_test.csv"
    train_csv = "Dataset/master_train.csv"
    
    if not os.path.exists(test_csv):
        print(f"Error: {test_csv} not found.")
        return
        
    test_df = pd.read_csv(test_csv)
    train_df = pd.read_csv(train_csv)
    
    # 2. Build Joint Vocabulary (Must match training)
    shared_vocab = Vocabulary()
    shared_vocab.build_vocabulary(train_df['noisy_text'].tolist(), train_df['clean_text'].tolist())
    print(f"Vocab Size: {len(shared_vocab)}")
    
    # 3. Initialize Model Architecture
    attn = Attention(512)
    enc = Encoder(len(shared_vocab), 256, 512, 0.3)
    dec = PointerDecoder(len(shared_vocab), 256, 512, 0.3, attn)
    model = PointerSeq2Seq(enc, dec, device).to(device)
    
    # 4. Load Best Weights
    model_path = "v3_pointer_best.pt"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please train the model first.")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 5. Calculate Metrics
    print("\nCalculating metrics on test set (this may take a minute)...")
    acc, bleu, wer, f1 = evaluate_metrics(test_df, shared_vocab, shared_vocab, model, device, num_samples=100)
    
    print("-" * 30)
    print(f"FINAL SCORES (v3 Pointer-Generator):")
    print(f"Exact Match Accuracy: {acc:.2f}%")
    print(f"Average BLEU Score  : {bleu:.2f}%")
    print(f"Word Error Rate (WER): {wer:.2f}%")
    print(f"Token-Level F1 Score: {f1:.2f}%")
    print("-" * 30)
    
    # 6. Show qualitative samples
    print("\nSample Predictions:")
    samples = test_df.sample(min(5, len(test_df)))
    for _, row in samples.iterrows():
        noisy = str(row['noisy_text'])
        true = str(row['clean_text'])
        pred = normalize_sentence(noisy, shared_vocab, shared_vocab, model, device)
        print(f"Noisy: {noisy}")
        print(f"Truth: {true}")
        print(f"Pred : {pred}")
        print("-" * 15)

if __name__ == "__main__":
    main()
