import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import jiwer
from sklearn.metrics import f1_score
import math

# ==========================================
# 1. TRAINING LOOP
# ==========================================

def train(model, iterator, optimizer, criterion, clip, device):
    model.train()
    epoch_loss = 0
    total_batches = len(iterator)
    
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        
        # In Transformer, we don't pass teacher_forcing_ratio. 
        # Instead, we pass the entire shifted target for self-attention.
        # trg: [batch_size, trg_len]
        # input: trg[:, :-1], expected: trg[:, 1:]
        
        trg_input = trg[:, :-1]
        trg_real = trg[:, 1:]
        
        # Create masks
        trg_mask = model.generate_square_subsequent_mask(trg_input.size(1)).to(device)
        src_padding_mask = (src == 0) # [batch_size, src_len]
        trg_padding_mask = (trg_input == 0) # [batch_size, trg_len-1]
        
        output = model(src, trg_input, trg_mask=trg_mask, 
                       src_padding_mask=src_padding_mask, 
                       trg_padding_mask=trg_padding_mask,
                       memory_key_padding_mask=src_padding_mask)
        
        # output: [batch_size, trg_len-1, output_dim]
        output_dim = output.shape[-1]
        output = output.reshape(-1, output_dim)
        trg_real = trg_real.reshape(-1)
        
        loss = criterion(output, trg_real)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
        
        if (i + 1) % 20 == 0 or (i + 1) == total_batches:
            print(f"   - Batch {i+1}/{total_batches} | Loss: {loss.item():.4f}", flush=True)

    return epoch_loss / len(iterator)

# ==========================================
# 2. INFERENCE & EVALUATION
# ==========================================

def translate_sentence(sentence, source_vocab, target_vocab, model, device, max_len=100):
    model.eval()
    if isinstance(sentence, str):
        token_ids = [source_vocab.stoi["<SOS>"]] + \
                    [source_vocab.stoi.get(char, source_vocab.stoi["<UNK>"]) for char in sentence] + \
                    [source_vocab.stoi["<EOS>"]]
    else:
        token_ids = sentence

    src_tensor = torch.LongTensor(token_ids).unsqueeze(0).to(device)
    src_padding_mask = (src_tensor == 0)
    
    with torch.no_grad():
        # Encode
        memory = model.transformer.encoder(model.pos_encoder(model.encoder_embedding(src_tensor) * math.sqrt(model.d_model)), 
                                          src_key_padding_mask=src_padding_mask)
        
    trg_indexes = [target_vocab.stoi["<SOS>"]]
    
    for i in range(max_len):
        trg_tensor = torch.LongTensor(trg_indexes).unsqueeze(0).to(device)
        trg_mask = model.generate_square_subsequent_mask(trg_tensor.size(1)).to(device)
        
        with torch.no_grad():
            output = model.transformer.decoder(model.pos_encoder(model.decoder_embedding(trg_tensor) * math.sqrt(model.d_model)), 
                                              memory, 
                                              tgt_mask=trg_mask,
                                              memory_key_padding_mask=src_padding_mask)
            logits = model.fc_out(output)
            
        pred_token = logits.argmax(2)[:, -1].item()
        trg_indexes.append(pred_token)
        
        if pred_token == target_vocab.stoi["<EOS>"]:
            break
            
    trg_tokens = [target_vocab.itos.get(i, "<UNK>") for i in trg_indexes]
    return "".join(trg_tokens[1:-1])

def evaluate_metrics(df, source_vocab, target_vocab, model, device, num_samples=100):
    model.eval()
    exact_matches = 0
    total_bleu = 0
    true_sentences = []
    predicted_sentences = []
    all_true_tokens = []
    all_pred_tokens = []
    chencherry = SmoothingFunction()
    
    samples = df.sample(min(num_samples, len(df)))
    for _, row in samples.iterrows():
        noisy = str(row['noisy_text'])
        true = str(row['clean_text'])
        
        pred = translate_sentence(noisy, source_vocab, target_vocab, model, device)
        
        true_sentences.append(true)
        predicted_sentences.append(pred)
        
        if pred.strip() == true.strip():
            exact_matches += 1
            
        true_tok = true.split()
        pred_tok = pred.split()
        max_l = max(len(true_tok), len(pred_tok))
        true_tok += ["<PAD>"] * (max_l - len(true_tok))
        pred_tok += ["<PAD>"] * (max_l - len(pred_tok))
        all_true_tokens.extend(true_tok)
        all_pred_tokens.extend(pred_tok)
        
        ref = [true.split()]
        hyp = pred.split()
        total_bleu += sentence_bleu(ref, hyp, smoothing_function=chencherry.method1)
        
    accuracy = (exact_matches / len(samples)) * 100
    avg_bleu = (total_bleu / len(samples)) * 100
    wer = jiwer.wer(true_sentences, predicted_sentences) * 100
    f1 = f1_score(all_true_tokens, all_pred_tokens, average='macro', zero_division=0) * 100
    
    return accuracy, avg_bleu, wer, f1
