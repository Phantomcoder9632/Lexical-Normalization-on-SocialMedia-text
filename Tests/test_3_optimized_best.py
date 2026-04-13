import torch
import torch.nn as nn
import pandas as pd
import jiwer
import os
import sys
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# ARCHITECTURE FOR OPTIMIZED CHAR-LEVEL (V1/V3 VARIANT)
class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn_e = nn.Linear(hid_dim * 2, hid_dim)
        self.attn_h = nn.Linear(hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)
    def forward(self, hidden, encoder_outputs):
        e_proj = self.attn_e(encoder_outputs)
        h_proj = self.attn_h(hidden).unsqueeze(1)
        energy = torch.tanh(e_proj + h_proj)
        return torch.softmax(self.v(energy).squeeze(2), dim=1)

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hid_dim * 2, hid_dim)
    def forward(self, src):
        outputs, hidden = self.rnn(self.embedding(src))
        h = torch.tanh(self.fc(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)))
        return outputs, h

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, attention):
        super().__init__()
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU((hid_dim * 2) + emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear((hid_dim * 2) + hid_dim + emb_dim, output_dim)
    def forward(self, input, hidden, encoder_outputs):
        input = input.unsqueeze(1)
        a = self.attention(hidden, encoder_outputs).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)
        output, hidden = self.rnn(torch.cat((self.embedding(input), weighted), dim=2), hidden.unsqueeze(0))
        return self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1), self.embedding(input).squeeze(1)), dim=1)), hidden.squeeze(0)

class GenericSeq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder, self.decoder, self.device = encoder, decoder, device

def test_optimized_best():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing optimized_best_model.pt (Char-Level) on Real-World Noise...")
    
    # Data: Real-world
    train_df = pd.read_csv("Dataset/master_train.csv")
    test_df = pd.read_csv("Dataset/master_test.csv")
    
    # Vocab: (Char-level, size 83)
    stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
    itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
    idx = 4
    for sent in train_df['noisy_text'].tolist() + train_df['clean_text'].tolist():
        for char in list(str(sent)):
            if char not in stoi: stoi[char] = idx; itos[idx] = char; idx += 1
    
    # Arch
    attn = Attention(512)
    enc = Encoder(83, 256, 512)
    dec = Decoder(83, 256, 512, attn)
    model = GenericSeq2Seq(enc, dec, device).to(device)
    
    # Weights
    model.load_state_dict(torch.load("Models/optimized_best_model.pt", map_location=device))
    model.eval()
    
    # Eval (Sample of 10 for speed)
    exact = 0
    bleu_total = 0
    chencherry = SmoothingFunction()
    for i in range(min(10, len(test_df))):
        noisy = test_df.iloc[i]['noisy_text']
        true = test_df.iloc[i]['clean_text']
        
        token_ids = [1] + [stoi.get(c, 3) for c in list(noisy)] + [2]
        tensor = torch.LongTensor(token_ids).unsqueeze(0).to(device)
        with torch.no_grad():
            encoder_outputs, hidden = model.encoder(tensor)
        trg_indexes = [1]
        for _ in range(50):
            trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(device)
            with torch.no_grad():
                output, hidden = model.decoder(trg_tensor, hidden, encoder_outputs)
            trg_indexes.append(output.argmax(1).item())
            if trg_indexes[-1] == 2: break
        pred = "".join([itos.get(idx, "") for idx in trg_indexes[1:-1]])
        
        if pred.strip() == true.strip(): exact += 1
        bleu_total += sentence_bleu([true.split()], pred.split(), smoothing_function=chencherry.method1)
        
    print(f"--- RESULTS ---")
    print(f"Accuracy: {(exact/10)*100:.2f}%")
    print(f"BLEU: {(bleu_total/10)*100:.2f}%")

if __name__ == "__main__":
    test_optimized_best()
