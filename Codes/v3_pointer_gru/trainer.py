import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import jiwer
from sklearn.metrics import f1_score

# ==========================================
# 1. TRAINING LOOP
# ==========================================

def label_smoothed_nll_loss(log_probs, target, epsilon=0.1, ignore_index=0):
    nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
    smooth_loss = -log_probs.mean(dim=-1)
    loss = (1.0 - epsilon) * nll_loss + epsilon * smooth_loss
    mask = (target != ignore_index).float()
    loss = loss * mask
    return loss.sum() / mask.sum()

def train(model, iterator, optimizer, ignore_idx, clip, device, teacher_forcing_ratio):
    model.train()
    epoch_loss = 0
    total_batches = len(iterator)
    
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        
        # [batch_size, trg_len, trg_vocab_size]
        outputs = model(src, trg, teacher_forcing_ratio)
        
        output_dim = outputs.shape[-1]
        
        # Combine probabilities already includes softmax in PointerSeq2Seq
        # So we use log for NLLLoss
        outputs = torch.log(outputs[:, 1:] + 1e-12).reshape(-1, output_dim)
        trg_real = trg[:, 1:].reshape(-1)
        
        loss = label_smoothed_nll_loss(outputs, trg_real, epsilon=0.1, ignore_index=ignore_idx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
        
        if (i + 1) % 20 == 0 or (i + 1) == total_batches:
            print(f"   - Batch {i+1}/{total_batches} | Loss: {loss.item():.4f}", flush=True)

    return epoch_loss / len(iterator)

# ==========================================
# 2. EVALUATION
# ==========================================

def normalize_sentence(sentence, source_vocab, target_vocab, model, device, max_len=100):
    model.eval()
    pred = model.beam_search_decode(sentence, source_vocab, target_vocab, beam_width=10, max_len=max_len)
    return pred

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
        
        pred = normalize_sentence(noisy, source_vocab, target_vocab, model, device)
        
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
