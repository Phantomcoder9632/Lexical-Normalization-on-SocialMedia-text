import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from glossary_retriever import GlossaryRetriever
import os

class RANDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_len=128):
        self.df = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.retriever = GlossaryRetriever("d:/NLP Project/Codes/v4_ran_transformer/slang_dict.json")
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        noisy = str(row['noisy_text'])
        clean = str(row['clean_text'])
        
        # Retrieval Augmented Injection!
        prompted_input = self.retriever.retrieve_context(noisy)
        
        source = self.tokenizer.encode_plus(
            prompted_input,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        target = self.tokenizer.encode_plus(
            clean,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        source_ids = source["input_ids"].squeeze()
        source_mask = source["attention_mask"].squeeze()
        target_ids = target["input_ids"].squeeze()
        
        # Replace padding idx with -100 for T5 loss calculation
        target_ids[target_ids == self.tokenizer.pad_token_id] = -100
        
        return {
            "source_ids": source_ids,
            "source_mask": source_mask,
            "target_ids": target_ids
        }

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training T5-Small RAN on {device}")
    
    tokenizer = T5Tokenizer.from_pretrained("d:/NLP Project/Models/v4_ran")
    model = T5ForConditionalGeneration.from_pretrained("d:/NLP Project/Models/v4_ran").to(device)
    
    train_dataset = RANDataset("d:/NLP Project/Dataset/master_train.csv", tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4) # Higher LR for faster convergence
    epochs = 15
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()
            
            input_ids = batch["source_ids"].to(device)
            attention_mask = batch["source_mask"].to(device)
            labels = batch["target_ids"].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
                
        print(f"--- Epoch {epoch+1} Average Loss: {total_loss / len(train_loader):.4f}")
        
    os.makedirs("d:/NLP Project/Models/v4_ran", exist_ok=True)
    model.save_pretrained("d:/NLP Project/Models/v4_ran")
    tokenizer.save_pretrained("d:/NLP Project/Models/v4_ran")
    print("Saved RAN model!")

if __name__ == "__main__":
    train()
