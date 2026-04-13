import torch
import torch.nn as nn
import pandas as pd
import jiwer
import os
import sys
from tqdm import tqdm
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# 1. SETUP V3 POINTER REFS
sys.path.append(os.path.abspath("Codes/v3_pointer_gru"))
from utils import Vocabulary
import models

def test_v3_pointer():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing v3_pointer_best.pt on Real-World Noise (Master Set)...")
    
    # Data
    train_df = pd.read_csv("Dataset/master_train.csv")
    test_df = pd.read_csv("Dataset/master_test.csv")
    
    # Vocab
    vocab = Vocabulary()
    vocab.build_vocabulary(train_df['noisy_text'].tolist(), train_df['clean_text'].tolist())
    
    # Arch
    attn = models.Attention(512)
    enc = models.Encoder(len(vocab), 256, 512, 0)
    dec = models.PointerDecoder(len(vocab), 256, 512, 0, attn)
    model = models.PointerSeq2Seq(enc, dec, device).to(device)
    
    # Weights
    model.load_state_dict(torch.load("Models/v3_pointer_best.pt", map_location=device))
    model.eval()
    
    # Eval
    exact = 0
    bleu_total = 0
    chencherry = SmoothingFunction()
    
    print(f"Evaluating all {len(test_df)} test samples...")
    for i in tqdm(range(len(test_df))):
        noisy = str(test_df.iloc[i]['noisy_text'])
        true = str(test_df.iloc[i]['clean_text'])
        
        # Use the built-in Beam Search (Better and more stable)
        pred = model.beam_search_decode(noisy, vocab, vocab, beam_width=3, max_len=50)
        
        if pred.strip().lower() == true.strip().lower(): 
            exact += 1
        
        ref = [true.split()]
        hyp = pred.split()
        bleu_total += sentence_bleu(ref, hyp, smoothing_function=chencherry.method1)
        
    print(f"\n" + "="*40)
    print(f"FINAL AUDIT RESULTS (v3_pointer_best.pt)")
    print(f"Accuracy (Exact Match): {(exact/len(test_df))*100:.2f}%")
    print(f"Average BLEU Score: {(bleu_total/len(test_df))*100:.2f}%")
    print("="*40)

if __name__ == "__main__":
    test_v3_pointer()
