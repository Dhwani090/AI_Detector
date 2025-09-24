import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from sentence_transformers import SentenceTransformer
import nltk
from nltk.tokenize import sent_tokenize
import numpy as np
import pandas as pd


class AttentionClassifier(nn.Module):
    def __init__(self, embedding_dim=384, hidden_dim=256, dropout_rate=0.3):
        """
        Attention classifier initialization
        """
        super(AttentionClassifier, self).__init__()
        
        self.attention_layer = nn.Linear(embedding_dim, 1)
        
        self.fc = nn.Linear(embedding_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x, mask):
        
        attn_scores = self.attention_layer(x).squeeze(-1)  #shape: (batch_size, max_sentences)       

        attn_scores = attn_scores.masked_fill(~mask, -1e9)
        
        attn_weights = torch.softmax(attn_scores, dim=1)  # shape:(batch_size, max_sentences)
        

        attended = torch.sum(x * attn_weights.unsqueeze(-1), dim=1)  # shape:(batch_size, embedding_dim)
        

        x = self.dropout(attended)
        x = torch.relu(self.fc(x))
        x = self.dropout(x)
        logits = self.out(x)  # shape:(batch_size, 1)
        
        return logits.squeeze(-1)  # shape:(batch_size)


class EssayDataset(Dataset):
    """
    PyTorch Dataset for handling essay data with sentence-level embeddings.
    """
    
    def __init__(self, dataframe, transformer_model, cache_embeddings=True):
        """
        Initialize the dataset.
        
        """
        self.dataframe = dataframe.reset_index(drop=True)
        self.transformer = transformer_model
        self.cache_embeddings = cache_embeddings
        
        if cache_embeddings:
            self.embeddings = self.precompute_embeddings()
        else:
            self.embeddings = None
    
    def __len__(self):
        """Return the number of essays in the dataset."""
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        """Get a single essay and its label."""
        if self.cache_embeddings:
            embeddings = torch.from_numpy(self.embeddings[idx]).float()
        else:
            text = self.dataframe.loc[idx, 'text']
            sentences = sent_tokenize(text)
            embeddings = self.transformer.encode(sentences, convert_to_tensor=True)
        
        label = self.dataframe.loc[idx, 'generated']
        return embeddings, torch.tensor(label, dtype=torch.float)
    
    def precompute_embeddings(self):
        """
        Precomputes sentence embeddings for all essays in the dataset
        
        Returns:
            list: List of numpy arrays with sentence embeddings for each essay
        """
        print("Precomputing embeddings...")
        all_embeddings = []
        all_texts = self.dataframe['text'].tolist()
        
        essays_sentences = [sent_tokenize(text) for text in all_texts]
        
        flattened_sentences = []
        essay_sentence_counts = []
        
        for sentences in essays_sentences:
            essay_sentence_counts.append(len(sentences))
            flattened_sentences.extend(sentences)
        
        print(f"Total sentences to encode: {len(flattened_sentences)}")
        
        embeddings = self.transformer.encode(
            flattened_sentences,
            convert_to_tensor=True,
            batch_size=128,
            show_progress_bar=True
        )
        
        pointer = 0
        for count in essay_sentence_counts:
            essay_emb_np = embeddings[pointer:pointer+count].cpu().numpy().astype(np.float16)
            all_embeddings.append(essay_emb_np)
            pointer += count
        
        print("Embeddings precomputed successfully!")
        return all_embeddings


def collate_fn(batch):
    """
    Collate function for DataLoader to handle variable-length essays through padding and attention mask.
    
    Args:
        batch: List of tuples (embeddings, label)  
            - embeddings: Tensor of shape (num_sentences, emb_dim)
            - label: Tensor of shape (batch_size)
        
    Returns:
        tuple: (padded_embeddings, mask, labels)
            - padded_embeddings: Tensor of shape (batch_size, max_sentences, embedding_dim)
            - mask: Tensor of shape (batch_size, max_sentences)
            - labels: Tensor of shape (batch_size)
    """
    embeddings_list, labels = zip(*batch)
    
    lengths = [emb.shape[0] for emb in embeddings_list]
    
    padded_embeddings = pad_sequence(embeddings_list, batch_first=True)
    
    mask = torch.zeros(padded_embeddings.size(0), padded_embeddings.size(1), dtype=torch.bool)
    for i, length in enumerate(lengths):
        mask[i, :length] = 1
    
    labels = torch.stack(labels)
    
    return padded_embeddings, mask, labels
