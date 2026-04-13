import torch
import pandas as pd
from utils import Vocabulary
from models import Encoder, PointerDecoder, Attention, PointerSeq2Seq
from trainer import normalize_sentence, evaluate_metrics

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating V3 Model (Pointer-GRU) on: {device}")
    
    # 1. Load Data
    test_df = pd.read_csv("d:/NLP Project/Dataset/master_test.csv")
    train_df = pd.read_csv("d:/NLP Project/Dataset/master_train.csv")
    
    # 2. Build Joint Vocab
    shared_vocab = Vocabulary()
    shared_vocab.build_vocabulary(train_df['noisy_text'].tolist(), train_df['clean_text'].tolist())
    
    # 3. Load Model
    attn = Attention(512)
    enc = Encoder(len(shared_vocab), 256, 512, 0.3)
    dec = PointerDecoder(len(shared_vocab), 256, 512, 0.3, attn)
    model = PointerSeq2Seq(enc, dec, device).to(device)
    
    model.load_state_dict(torch.load("d:/NLP Project/Models/v3_pointer_best.pt", map_location=device))
    
    # 4. Evaluate
    print("Starting Metrics Evaluation (100 samples)...")
    acc, bleu, wer, f1 = evaluate_metrics(test_df, shared_vocab, shared_vocab, model, device, num_samples=100)
    
    print(f"\nFinal V3 Metrics:")
    print(f"Exact Match Acc: {acc:.2f}%")
    print(f"Token-Level F1 : {f1:.2f}%")
    print(f"Average BLEU   : {bleu:.2f}%")
    print(f"Word Error Rate: {wer:.2f}%")
    
    # 5. Show samples
    print("\nSample Predictions:")
    samples = test_df.sample(5)
    for _, row in samples.iterrows():
        noisy = str(row['noisy_text'])
        true = str(row['clean_text'])
        pred = normalize_sentence(noisy, shared_vocab, shared_vocab, model, device)
        print(f"Noisy: {noisy}")
        print(f"True : {true}")
        print(f"Pred : {pred}")
        print("-" * 20)

if __name__ == "__main__":
    main()
