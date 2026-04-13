import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import numpy as np
import random
import re
import heapq
import time
import os
from collections import Counter
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import jiwer
import emoji

# ==========================================
# 1. VOCABULARY & DATASET
# ==========================================

class Vocabulary:
    def __init__(self, freq_threshold=1):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4
        for sentence in sentence_list:
            for word in str(sentence).split():
                frequencies[word] += 1
                if frequencies[word] >= self.freq_threshold:
                    if word not in self.stoi:
                        self.stoi[word] = idx
                        self.itos[idx] = word
                        idx += 1

    def numericalize(self, text):
        return [self.stoi.get(token, self.stoi["<UNK>"]) for token in str(text).split()]

class NormalizationDataset(Dataset):
    def __init__(self, df, source_vocab, target_vocab):
        self.df = df
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        source_text = self.df.iloc[index]['noisy_text']
        target_text = self.df.iloc[index]['clean_text']

        numericalized_source = [self.source_vocab.stoi["<SOS>"]] + \
                                self.source_vocab.numericalize(source_text) + \
                                [self.source_vocab.stoi["<EOS>"]]
        numericalized_target = [self.target_vocab.stoi["<SOS>"]] + \
                                self.target_vocab.numericalize(target_text) + \
                                [self.target_vocab.stoi["<EOS>"]]

        return torch.tensor(numericalized_source), torch.tensor(numericalized_target)

class MyCollate:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        sources = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        sources = pad_sequence(sources, batch_first=True, padding_value=self.pad_idx)
        targets = pad_sequence(targets, batch_first=True, padding_value=self.pad_idx)
        return sources, targets

# ==========================================
# 2. MODELS (GRU + ATTENTION)
# ==========================================

class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        # hid_dim * 2 (bidirectional encoder) + hid_dim (decoder hidden)
        self.attn = nn.Linear((hid_dim * 2) + hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        # hidden: [batch_size, hid_dim]
        # encoder_outputs: [batch_size, src_len, hid_dim * 2]
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2) # [batch_size, src_len]
        return F.softmax(attention, dim=1)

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
        # Combine forward and backward hidden states
        hidden = torch.tanh(self.fc(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)))
        return outputs, hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU((hid_dim * 2) + emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear((hid_dim * 2) + hid_dim + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs):
        # input: [batch_size]
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input)) # [batch_size, 1, emb_dim]

        a = self.attention(hidden, encoder_outputs).unsqueeze(1) # [batch_size, 1, src_len]
        weighted = torch.bmm(a, encoder_outputs) # [batch_size, 1, hid_dim * 2]

        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, hidden = self.rnn(rnn_input, hidden.unsqueeze(0))

        prediction = self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1), embedded.squeeze(1)), dim=1))
        return prediction, hidden.squeeze(0)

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
        input = trg[:, 0]

        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs)
            outputs[:, t, :] = output
            top1 = output.argmax(1)
            input = trg[:, t] if random.random() < teacher_forcing_ratio else top1
        return outputs

    def beam_search_decode(self, src, source_vocab, target_vocab, beam_width=5, max_len=50):
        self.eval()
        tokens = str(src).lower().split()
        token_ids = [source_vocab.stoi["<SOS>"]] + \
                    [source_vocab.stoi.get(token, source_vocab.stoi["<UNK>"]) for token in tokens] + \
                    [source_vocab.stoi["<EOS>"]]
        src_tensor = torch.LongTensor(token_ids).unsqueeze(0).to(self.device)

        with torch.no_grad():
            encoder_outputs, hidden = self.encoder(src_tensor)

        # Beam: (score, trg_indexes, hidden_state)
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

            # Select top beam_width beams
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
            
            # If all top beams ended with EOS, stop
            if all(b[1][-1] == target_vocab.stoi["<EOS>"] for b in beams):
                break

        # Return top sequence
        best_indexes = beams[0][1]
        trg_tokens = [target_vocab.itos.get(i, "<UNK>") for i in best_indexes]
        return " ".join(trg_tokens[1:-1])

# ==========================================
# 3. ADVANCED LOSS: LABEL SMOOTHING
# ==========================================

class LabelSmoothingLoss(nn.Module):
    def __init__(self, size, padding_idx, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.criterion = nn.KLDivLoss(reduction='batchmean')
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None

    def forward(self, x, target):
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach())

# ==========================================
# 3. NOISE INJECTION & UTILS
# ==========================================

def qwerty_noise_injector(text, error_rate=0.15):
    qwerty_map = {
        'q': ['w', 'a', 's'], 'w': ['q', 'e', 'a', 's', 'd'], 'e': ['w', 'r', 's', 'd', 'f'],
        'r': ['e', 't', 'd', 'f', 'g'], 't': ['r', 'y', 'f', 'g', 'h'], 'y': ['t', 'u', 'g', 'h', 'j'],
        'u': ['y', 'i', 'h', 'j', 'k'], 'i': ['u', 'o', 'j', 'k', 'l'], 'o': ['i', 'p', 'k', 'l'],
        'p': ['o', 'l'], 'a': ['q', 'w', 's', 'z', 'x'], 's': ['q', 'w', 'e', 'a', 'd', 'z', 'x', 'c'],
        'd': ['w', 'e', 'r', 's', 'f', 'x', 'c', 'v'], 'f': ['e', 'r', 't', 'd', 'g', 'c', 'v', 'b'],
        'g': ['r', 't', 'y', 'f', 'h', 'v', 'b', 'n'], 'h': ['t', 'y', 'u', 'g', 'j', 'b', 'n', 'm'],
        'j': ['y', 'u', 'i', 'h', 'k', 'n', 'm'], 'k': ['u', 'i', 'o', 'j', 'l', 'm'],
        'l': ['i', 'o', 'p', 'k'], 'z': ['a', 's', 'x'], 'x': ['z', 'a', 's', 'd', 'c'],
        'c': ['x', 's', 'd', 'f', 'v'], 'v': ['c', 'd', 'f', 'g', 'b'], 'b': ['v', 'f', 'g', 'h', 'n'],
        'n': ['b', 'g', 'h', 'j', 'm'], 'm': ['n', 'h', 'j', 'k']
    }
    noisy_chars = []
    for char in str(text):
        char_lower = char.lower()
        if char_lower in qwerty_map and random.random() < error_rate:
            mistake = random.choice(qwerty_map[char_lower])
            noisy_chars.append(mistake.upper() if char.isupper() else mistake)
        else:
            noisy_chars.append(char)
    return "".join(noisy_chars)

def normalize_sentence(sentence, source_vocab, target_vocab, model, device, max_len=50):
    model.eval()
    tokens = str(sentence).lower().split()
    token_ids = [source_vocab.stoi["<SOS>"]] + \
                [source_vocab.stoi.get(token, source_vocab.stoi["<UNK>"]) for token in tokens] + \
                [source_vocab.stoi["<EOS>"]]
    tensor = torch.LongTensor(token_ids).unsqueeze(0).to(device)
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(tensor)
    trg_indexes = [target_vocab.stoi["<SOS>"]]
    for _ in range(max_len):
        trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(device)
        with torch.no_grad():
            output, hidden = model.decoder(trg_tensor, hidden, encoder_outputs)
        pred_token = output.argmax(1).item()
        trg_indexes.append(pred_token)
        if pred_token == target_vocab.stoi["<EOS>"]:
            break
    trg_tokens = [target_vocab.itos.get(i, "<UNK>") for i in trg_indexes]
    return " ".join(trg_tokens[1:-1])

# ==========================================
# 4. TRAINING & EVALUATION LOGIC
# ==========================================

def train(model, iterator, optimizer, criterion, clip, teacher_forcing_ratio):
    model.train()
    epoch_loss = 0
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(model.device), trg.to(model.device)
        optimizer.zero_grad()
        
        output = model(src, trg, teacher_forcing_ratio)
        
        # output: [batch_size, trg_len, trg_vocab_size]
        output_dim = output.shape[-1]
        
        # If using LabelSmoothingLoss, we need log_softmax and reshaped dimensions
        if isinstance(criterion, LabelSmoothingLoss):
            output = F.log_softmax(output[:, 1:], dim=-1).reshape(-1, output_dim)
        else:
            output = output[:, 1:].reshape(-1, output_dim)
            
        trg = trg[:, 1:].reshape(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(iterator)

def evaluate_metrics(df, source_vocab, target_vocab, model, device, num_samples=100, use_beam=False):
    model.eval()
    exact_matches = 0
    total_bleu = 0
    true_sentences = []
    predicted_sentences = []
    chencherry = SmoothingFunction()
    
    samples = df.sample(min(num_samples, len(df)))
    for _, row in samples.iterrows():
        noisy = row['noisy_text']
        true = row['clean_text']
        
        if use_beam:
            pred = model.beam_search_decode(noisy, source_vocab, target_vocab)
        else:
            pred = normalize_sentence(noisy, source_vocab, target_vocab, model, device)
        
        true_sentences.append(true)
        predicted_sentences.append(pred)
        
        if pred.strip() == true.strip():
            exact_matches += 1
        
        ref = [str(true).split()]
        hyp = str(pred).split()
        total_bleu += sentence_bleu(ref, hyp, smoothing_function=chencherry.method1)
        
    accuracy = (exact_matches / len(samples)) * 100
    avg_bleu = (total_bleu / len(samples)) * 100
    wer = jiwer.wer(true_sentences, predicted_sentences) * 100
    return accuracy, avg_bleu, wer

# ==========================================
# 5. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # Hyperparameters
    BATCH_SIZE = 32
    ENC_EMB_DIM = 256
    DEC_EMB_DIM = 256
    HID_DIM = 512
    ENC_DROPOUT = 0.3
    DEC_DROPOUT = 0.3
    LEARNING_RATE = 0.001
    N_EPOCHS = 50
    CLIP = 1
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")
    
    # Load Datasets (Using paths from user's environment)
    # Note: Using absolute paths based on user_information
    DATA_DIR = "d:/NLP Project/Dataset"
    jfleg_path = os.path.join(DATA_DIR, "academic_jfleg_dataset.csv")
    qwerty_path = os.path.join(DATA_DIR, "qwerty_synthetic_dataset.csv")
    
    if os.path.exists(jfleg_path) and os.path.exists(qwerty_path):
        df_jfleg = pd.read_csv(jfleg_path)
        df_qwerty = pd.read_csv(qwerty_path)
        master_df = pd.concat([df_jfleg, df_qwerty], ignore_index=True)
        print(f"Loaded Master Dataset: {len(master_df)} rows")
    else:
        print("Dataset files not found. Please ensure they are in d:/NLP Project/Dataset/")
        exit()

    # Build Vocab
    source_vocab = Vocabulary()
    target_vocab = Vocabulary()
    source_vocab.build_vocabulary(master_df['noisy_text'].tolist())
    target_vocab.build_vocabulary(master_df['clean_text'].tolist())
    
    print(f"Vocab Sizes - Source: {len(source_vocab)}, Target: {len(target_vocab)}")
    
    # Dataloader
    dataset = NormalizationDataset(master_df, source_vocab, target_vocab)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=MyCollate(source_vocab.stoi["<PAD>"]))
    
    # Model Init
    attn = Attention(HID_DIM)
    enc = Encoder(len(source_vocab), ENC_EMB_DIM, HID_DIM, ENC_DROPOUT)
    dec = Decoder(len(target_vocab), DEC_EMB_DIM, HID_DIM, DEC_DROPOUT, attn)
    model = Seq2Seq(enc, dec, device).to(device)
    
    # Use LabelSmoothingLoss instead of standard CrossEntropyLoss
    criterion = LabelSmoothingLoss(len(target_vocab), target_vocab.stoi["<PAD>"], smoothing=0.1)
    
    # Training Loop
    best_valid_loss = float('inf')
    print("Starting Optimized Training...")
    for epoch in range(N_EPOCHS):
        tf_ratio = max(0.0, 1.0 - (epoch / 30.0))
        train_loss = train(model, train_loader, optimizer, criterion, CLIP, tf_ratio)
        
        print(f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.4f} | TF Ratio: {tf_ratio:.2f}')
        
        if train_loss < best_valid_loss:
            best_valid_loss = train_loss
            torch.save(model.state_dict(), 'optimized_best_model.pt')
            
    print("\nTraining Complete. Evaluating with Beam Search...")
    acc, bleu, wer = evaluate_metrics(master_df, source_vocab, target_vocab, model, device, use_beam=True)
    print(f"Final Metrics (Beam Search): Acc: {acc:.2f}%, BLEU: {bleu:.2f}%, WER: {wer:.2f}%")
