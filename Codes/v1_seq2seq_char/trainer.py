import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import jiwer
from sklearn.metrics import f1_score
from loss import LabelSmoothingLoss

# ==========================================
# 1. TRAINING LOOP
# ==========================================

def train(model, iterator, optimizer, criterion, clip, teacher_forcing_ratio):
    model.train()
    epoch_loss = 0
    total_batches = len(iterator)
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(model.device), trg.to(model.device)
        optimizer.zero_grad()
        
        output = model(src, trg, teacher_forcing_ratio)
        # print(f"   -> Model forward done.", flush=True)
        output_dim = output.shape[-1]
        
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
        
        if (i + 1) % 10 == 0 or (i + 1) == total_batches:
            print(f"   - Batch {i+1}/{total_batches} | Loss: {loss.item():.4f}", flush=True)
            
    return epoch_loss / len(iterator)

# ==========================================
# 2. EVALUATION LOGIC
# ==========================================

def normalize_sentence(sentence, source_vocab, target_vocab, model, device, max_len=100):
    model.eval()
    token_ids = [source_vocab.stoi["<SOS>"]] + \
                [source_vocab.stoi.get(char, source_vocab.stoi["<UNK>"]) for char in str(sentence)] + \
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
    return "".join(trg_tokens[1:-1])

def evaluate_metrics(df, source_vocab, target_vocab, model, device, num_samples=100, use_beam=False):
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
        
        if use_beam:
            pred = model.beam_search_decode(noisy, source_vocab, target_vocab)
        else:
            pred = normalize_sentence(noisy, source_vocab, target_vocab, model, device)
        
        true_sentences.append(true)
        predicted_sentences.append(pred)
        
        # Exact Match Accuracy
        if pred.strip() == true.strip():
            exact_matches += 1
        
        # Token-level F1 (Word-based for evaluation)
        true_tok = true.split()
        pred_tok = pred.split()
        
        max_l = max(len(true_tok), len(pred_tok))
        true_tok += ["<PAD>"] * (max_l - len(true_tok))
        pred_tok += ["<PAD>"] * (max_l - len(pred_tok))
        
        all_true_tokens.extend(true_tok)
        all_pred_tokens.extend(pred_tok)
        
        # BLEU (Word-level)
        ref = [true.split()]
        hyp = pred.split()
        total_bleu += sentence_bleu(ref, hyp, smoothing_function=chencherry.method1)
        
    accuracy = (exact_matches / len(samples)) * 100
    avg_bleu = (total_bleu / len(samples)) * 100
    wer = jiwer.wer(true_sentences, predicted_sentences) * 100
    
    # Macro F1-Score
    f1 = f1_score(all_true_tokens, all_pred_tokens, average='macro', zero_division=0) * 100
    
    return accuracy, avg_bleu, wer, f1
