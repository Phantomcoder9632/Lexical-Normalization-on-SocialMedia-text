import torch
import torch.nn as nn
import torch.nn.functional as F
import random

# ==========================================
# 1. ATTENTION (Bahdanau)
# ==========================================

class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn_e = nn.Linear(hid_dim * 2, hid_dim)
        self.attn_h = nn.Linear(hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, encoder_projections=None):
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        if encoder_projections is None:
            encoder_projections = self.attn_e(encoder_outputs)
            
        h_proj = self.attn_h(hidden).unsqueeze(1)
        energy = torch.tanh(h_proj + encoder_projections)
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
# 3. POINTER-DECODER
# ==========================================

class PointerDecoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU((hid_dim * 2) + emb_dim, hid_dim, batch_first=True)
        
        # Generator head (P_vocab)
        self.fc_out = nn.Linear((hid_dim * 2) + hid_dim + emb_dim, output_dim)
        
        # Pointer switch (P_gen)
        # Inputs: context, decoder state, and decoder input
        self.p_gen_fc = nn.Linear((hid_dim * 2) + hid_dim + emb_dim, 1)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs, encoder_projections=None):
        input_idx = input # Save for pointer calculation
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        
        # Attention
        a = self.attention(hidden, encoder_outputs, encoder_projections)
        a_reshaped = a.unsqueeze(1)
        context = torch.bmm(a_reshaped, encoder_outputs) # [batch_size, 1, hid_dim * 2]
        
        # RNN Step
        rnn_input = torch.cat((embedded, context), dim=2)
        output, hidden = self.rnn(rnn_input, hidden.unsqueeze(0))
        
        # Features for P_gen and generation
        combined = torch.cat((output.squeeze(1), context.squeeze(1), embedded.squeeze(1)), dim=1)
        
        # 1. P_gen (Pointer Switch)
        p_gen = torch.sigmoid(self.p_gen_fc(combined)) # [batch_size, 1]
        
        # 2. P_vocab (Generation Distribution)
        # Using log_softmax here for stability during training if used alone, 
        # but we need softmax for combined prob.
        p_vocab = F.softmax(self.fc_out(combined), dim=1) # [batch_size, output_dim]
        
        return p_vocab, p_gen, a, hidden.squeeze(0)

# ==========================================
# 4. POINTER-SEQ2SEQ WRAPPER
# ==========================================

class PointerSeq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        # We store the combined probabilities
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        encoder_outputs, hidden = self.encoder(src)
        encoder_projections = self.decoder.attention.attn_e(encoder_outputs)
        
        input = trg[:, 0]
        for t in range(1, trg_len):
            p_vocab, p_gen, a, hidden = self.decoder(input, hidden, encoder_outputs, encoder_projections)
            
            # Combine P_vocab and Attention (Pointer)
            # P_final = p_gen * p_vocab + (1 - p_gen) * p_copy
            # where p_copy is 'a' mapped to target vocab indexes present in 'src'
            
            p_final = p_gen * p_vocab
            
            # Scatter attention weights into the final distribution
            # src is [batch_size, src_len]
            # a (attention) is [batch_size, src_len]
            # We want to add a_i to p_final[src_i]
            
            # Efficient scatter_add for pointer mechanism
            p_final.scatter_add_(1, src, (1.0 - p_gen) * a)
            
            outputs[:, t, :] = p_final
            
            top1 = p_final.argmax(1)
            input = trg[:, t] if random.random() < teacher_forcing_ratio else top1
            
        return outputs

    def beam_search_decode(self, src, source_vocab, target_vocab, beam_width=5, max_len=100):
        self.eval()
        token_ids = [source_vocab.stoi["<SOS>"]] + \
                    [source_vocab.stoi.get(char, source_vocab.stoi["<UNK>"]) for char in str(src)] + \
                    [source_vocab.stoi["<EOS>"]]
        src_tensor = torch.LongTensor(token_ids).unsqueeze(0).to(self.device)

        with torch.no_grad():
            encoder_outputs, hidden = self.encoder(src_tensor)
            encoder_projections = self.decoder.attention.attn_e(encoder_outputs)

        beams = [(0.0, [target_vocab.stoi["<SOS>"]], hidden)]

        for _ in range(max_len):
            new_beams = []
            for score, trg_indexes, h in beams:
                if trg_indexes[-1] == target_vocab.stoi["<EOS>"]:
                    new_beams.append((score, trg_indexes, h))
                    continue
                input_tensor = torch.LongTensor([trg_indexes[-1]]).to(self.device)
                with torch.no_grad():
                    p_vocab, p_gen, a, new_h = self.decoder(input_tensor, h, encoder_outputs, encoder_projections)
                    
                    p_final = p_gen * p_vocab
                    p_final.scatter_add_(1, src_tensor, (1.0 - p_gen) * a)
                    
                log_probs = torch.log(p_final + 1e-12)
                top_values, top_indices = log_probs.topk(beam_width)
                for val, idx in zip(top_values[0], top_indices[0]):
                    new_beams.append((score + val.item(), trg_indexes + [idx.item()], new_h))
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
            if all(b[1][-1] == target_vocab.stoi["<EOS>"] for b in beams):
                break
        best_indexes = beams[0][1]
        trg_tokens = [target_vocab.itos.get(i, "<UNK>") for i in best_indexes]
        return "".join(trg_tokens[1:-1])
