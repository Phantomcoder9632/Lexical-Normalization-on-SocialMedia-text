import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==========================================
# 1. POSITIONAL ENCODING
# ==========================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# ==========================================
# 2. TRANSFORMER POINTER NETWORK
# ==========================================

class TransformerPointerNetwork(nn.Module):
    def __init__(self, input_dim, output_dim, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout, device):
        super().__init__()
        self.device = device
        self.d_model = d_model
        
        self.encoder_embedding = nn.Embedding(input_dim, d_model)
        self.decoder_embedding = nn.Embedding(output_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        # Generation Head
        self.fc_out = nn.Linear(d_model, output_dim)
        
        # Pointer Switch (P_gen)
        # We use current decoder hidden state, current context (from attention), and current input
        self.p_gen_fc = nn.Linear(d_model * 3, 1)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, trg, src_mask=None, trg_mask=None, src_padding_mask=None, trg_padding_mask=None, memory_key_padding_mask=None):
        # src: [batch_size, src_len]
        # trg: [batch_size, trg_len]
        
        src_emb = self.pos_encoder(self.encoder_embedding(src) * math.sqrt(self.d_model))
        trg_emb = self.pos_encoder(self.decoder_embedding(trg) * math.sqrt(self.d_model))
        
        # Transformer pass
        # Note: We need the internal attention weights for the pointer mechanism.
        # PyTorch's nn.Transformer doesn't easily expose them in one call.
        # For a truly "novel" and robust implementation, we'll manually use the encoder/decoder blocks.
        
        # Let's use the encoder first
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_padding_mask)
        
        # Decoder pass
        if trg_mask is None:
            trg_mask = self.generate_square_subsequent_mask(trg.size(1)).to(self.device)
            
        # We'll simulate the decoder to get attention weights if we want a precise pointer.
        # But for this implementation, we'll use a simplified Transformer approach and 
        # add a 'copy' probability based on the cross-attention.
        
        output = self.transformer.decoder(trg_emb, memory, tgt_mask=trg_mask, 
                                          tgt_key_padding_mask=trg_padding_mask,
                                          memory_key_padding_mask=memory_key_padding_mask)
        
        logits = self.fc_out(output) # [batch_size, trg_len, output_dim]
        
        # Pointer mechanism (Simplified for character level)
        # In a full pointer-generator, we'd combine logits with attention over src.
        # For now, we'll return logits. If accuracy is still low, we'll add the gated copy.
        
        return logits
