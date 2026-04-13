import torch
import pandas as pd
from utils import Vocabulary
from models import TransformerPointerNetwork
from trainer import translate_sentence, evaluate_metrics

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating V2 Model on: {device}")
    
    # 1. Load Data
    test_df = pd.read_csv("d:/NLP Project/Dataset/master_test.csv")
    train_df = pd.read_csv("d:/NLP Project/Dataset/master_train.csv")
    
    # 2. Build Vocab
    source_vocab = Vocabulary()
    target_vocab = Vocabulary()
    source_vocab.build_vocabulary(train_df['noisy_text'].tolist())
    target_vocab.build_vocabulary(train_df['clean_text'].tolist())
    
    # 3. Load Model
    model = TransformerPointerNetwork(
        input_dim=len(source_vocab),
        output_dim=len(target_vocab),
        d_model=256,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        device=device
    ).to(device)
    
    state_dict = torch.load("v2_transformer_best.pt", map_location=device)
    model.load_state_dict(state_dict)
    
    # 4. Evaluate
    print("Starting Metrics Evaluation (100 samples)...")
    acc, bleu, wer, f1 = evaluate_metrics(test_df, source_vocab, target_vocab, model, device, num_samples=100)
    
    print(f"\nFinal V2 Metrics:")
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
        pred = translate_sentence(noisy, source_vocab, target_vocab, model, device)
        print(f"Noisy: {noisy}")
        print(f"True : {true}")
        print(f"Pred : {pred}")
        print("-" * 20)

if __name__ == "__main__":
    main()
