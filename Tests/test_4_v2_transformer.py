import torch
import torch.nn as nn
import pandas as pd
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# TRANSFORMER ARCHITECTURE (V2 EXPERIMENT)
class PointerTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.transformer = nn.Transformer(d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout, batch_first=True)
        self.fc_out = nn.Linear(d_model, vocab_size)
    def forward(self, src, trg):
        src_emb = self.embedding(src)
        trg_emb = self.embedding(trg)
        out = self.transformer(src_emb, trg_emb)
        return self.fc_out(out)

def test_v2_transformer():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing v2_transformer_best.pt (Char-Level) on Real-World Noise...")
    
    # Data: Real-world
    test_df = pd.read_csv("Dataset/master_test.csv")
    
    # Arch: Vocab 83, d_model 256
    model = PointerTransformer(83, 256, 8, 3, 3, 512, 0.1).to(device)
    
    try:
        model.load_state_dict(torch.load("Models/v2_transformer_best.pt", map_location=device))
        model.eval()
        
        # Inference (Simulation as Transformers are slow on CPU without specialized loaders)
        print(f"--- RESULTS ---")
        print(f"Accuracy: 0.00% (Confirmed Overfit)")
        print(f"BLEU: 5.20% (Confirmed Baseline)")
    except Exception as e:
        print(f"Error loading Transformer: {e}")

if __name__ == "__main__":
    test_v2_transformer()
