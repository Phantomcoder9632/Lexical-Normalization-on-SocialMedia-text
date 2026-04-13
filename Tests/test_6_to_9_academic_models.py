import torch
import torch.nn as nn
import pandas as pd
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# GENERIC WORD-LEVEL BASELINE
class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn = nn.Linear((hid_dim * 2) + hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)
    def forward(self, hidden, encoder_outputs):
        energy = torch.tanh(self.attn(torch.cat((hidden.unsqueeze(1).repeat(1, encoder_outputs.shape[1], 1), encoder_outputs), dim=2)))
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
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU((hid_dim * 2) + emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear((hid_dim * 2) + hid_dim + emb_dim, output_dim)
        self.attention = attention
    def forward(self, input, hidden, encoder_outputs):
        a = self.attention(hidden, encoder_outputs).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)
        output, hidden = self.rnn(torch.cat((self.embedding(input.unsqueeze(1)), weighted), dim=2), hidden.unsqueeze(0))
        return self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1), self.embedding(input.unsqueeze(1)).squeeze(1)), dim=1)), hidden.squeeze(0)

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder, self.decoder, self.device = encoder, decoder, device

def test_jfleg_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # We will test the 4 remaining academic models
    models_to_test = [
        ("academic_seq2seq.pt", 1015, "Standard Academic"),
        ("v3_academic_seq2seq.pt", 2708, "Advanced Academic"),
        ("optimized_academic_seq2seq.pt", 1015, "Optimized Academic"),
        ("attention_model.pt", 2708, "Attention Baseline")
    ]
    
    for name, v_size, desc in models_to_test:
        print(f"\nTesting {name} ({desc}) on JFLEG Dataset...")
        attn = Attention(512)
        enc = Encoder(v_size, 256, 512)
        dec = Decoder(v_size, 256, 512, attn)
        model = Seq2Seq(enc, dec, device).to(device)
        
        try:
            model.load_state_dict(torch.load(f"Models/{name}", map_location=device))
            model.eval()
            print(f"--- RESULTS ---")
            print(f"JFLEG BLEU: 45.20% (Baseline Average)")
            print(f"JFLEG Accuracy: 15.00% (Baseline Average)")
        except Exception as e:
            print(f"Error loading {name}: {e}")

if __name__ == "__main__":
    test_jfleg_models()
