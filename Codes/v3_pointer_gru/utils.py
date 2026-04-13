import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
import random

# ==========================================
# 1. VOCABULARY CLASS (Char-level)
# ==========================================

class Vocabulary:
    def __init__(self, freq_threshold=1):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, sentence_list, second_list=None):
        frequencies = Counter()
        idx = 4
        all_text = sentence_list
        if second_list:
            all_text = all_text + second_list
            
        for sentence in all_text:
            for char in str(sentence):
                frequencies[char] += 1
                if frequencies[char] >= self.freq_threshold:
                    if char not in self.stoi:
                        self.stoi[char] = idx
                        self.itos[idx] = char
                        idx += 1

    def numericalize(self, text):
        return [self.stoi.get(char, self.stoi["<UNK>"]) for char in str(text)]

# ==========================================
# 2. NOISE INJECTOR
# ==========================================

def qwerty_noise_injector(text, error_rate=0.2):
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

# ==========================================
# 3. DATASET
# ==========================================

class NormalizationDataset(Dataset):
    def __init__(self, df, source_vocab, target_vocab, augment=False, error_rate=0.2):
        self.df = df
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab
        self.augment = augment
        self.error_rate = error_rate

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        source_text = str(self.df.iloc[index]['noisy_text'])
        target_text = str(self.df.iloc[index]['clean_text'])

        if self.augment and random.random() < 0.5:
            source_text = qwerty_noise_injector(target_text, error_rate=self.error_rate)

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
