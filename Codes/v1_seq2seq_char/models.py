import torch
import torch.nn as nn
import torch.nn.functional as F
import random

# ==========================================
# 1. ATTENTION MECHANISM
# ==========================================

class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn_e = nn.Linear(hid_dim * 2, hid_dim)
        self.attn_h = nn.Linear(hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, encoder_projections=None):
        # hidden: [batch_size, hid_dim]
        # encoder_outputs: [batch_size, src_len, hid_dim * 2]
        # encoder_projections: [batch_size, src_len, hid_dim] (pre-calculated)
        
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        if encoder_projections is None:
            encoder_projections = self.attn_e(encoder_outputs)
            
        h_proj = self.attn_h(hidden).unsqueeze(1) # [batch_size, 1, hid_dim]
        
        # Broadcasting addition saved memory compared to concat+linear
        energy = torch.tanh(h_proj + encoder_projections) # [batch_size, src_len, hid_dim]
        attention = self.v(energy).squeeze(2) # [batch_size, src_len]
        return F.softmax(attention, dim=1)

# ==========================================
# 2. ENCODER (Bidirectional GRU)
# ==========================================

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hid_dim * 2, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(embedded)
        hidden = torch.tanh(self.fc(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)))
        return outputs, hidden

# ==========================================
# 3. DECODER (With Attention)
# ==========================================

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU((hid_dim * 2) + emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear((hid_dim * 2) + hid_dim + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs, encoder_projections=None):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        a = self.attention(hidden, encoder_outputs, encoder_projections).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, hidden = self.rnn(rnn_input, hidden.unsqueeze(0))
        prediction = self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1), embedded.squeeze(1)), dim=1))
        return prediction, hidden.squeeze(0)

# ==========================================
# 4. SEQ2SEQ WRAPPER
# ==========================================

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        encoder_outputs, hidden = self.encoder(src)
        
        # Optimization: Pre-calculate encoder projections for attention
        encoder_projections = self.decoder.attention.attn_e(encoder_outputs)
        
        input = trg[:, 0]
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs, encoder_projections)
            outputs[:, t, :] = output
            top1 = output.argmax(1)
            input = trg[:, t] if random.random() < teacher_forcing_ratio else top1
        return outputs

    def beam_search_decode(self, src, source_vocab, target_vocab, beam_width=5, max_len=100):
        self.eval()
        # Character-level numericalization
        token_ids = [source_vocab.stoi["<SOS>"]] + \
                    [source_vocab.stoi.get(char, source_vocab.stoi["<UNK>"]) for char in str(src)] + \
                    [source_vocab.stoi["<EOS>"]]
        src_tensor = torch.LongTensor(token_ids).unsqueeze(0).to(self.device)

        with torch.no_grad():
            encoder_outputs, hidden = self.encoder(src_tensor)

        beams = [(0.0, [target_vocab.stoi["<SOS>"]], hidden)]

        for _ in range(max_len):
            new_beams = []
            for score, trg_indexes, h in beams:
                if trg_indexes[-1] == target_vocab.stoi["<EOS>"]:
                    new_beams.append((score, trg_indexes, h))
                    continue
                input_tensor = torch.LongTensor([trg_indexes[-1]]).to(self.device)
                with torch.no_grad():
                    output, new_h = self.decoder(input_tensor, h, encoder_outputs)
                log_probs = F.log_softmax(output, dim=1)
                top_values, top_indices = log_probs.topk(beam_width)
                for val, idx in zip(top_values[0], top_indices[0]):
                    new_beams.append((score + val.item(), trg_indexes + [idx.item()], new_h))
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
            if all(b[1][-1] == target_vocab.stoi["<EOS>"] for b in beams):
                break
        best_indexes = beams[0][1]
        trg_tokens = [target_vocab.itos.get(i, "<UNK>") for i in best_indexes]
        # Join characters (excluding SOS and EOS)
        return "".join(trg_tokens[1:-1])
