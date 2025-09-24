#!/usr/bin/env python3

import argparse
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sentence_transformers import SentenceTransformer
import nltk

from models import AttentionClassifier, EssayDataset, collate_fn


def train_model(model, train_loader, criterion, optimizer, device, num_epochs, verbose=True):
    """
    Model training
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        num_epochs: Number of training epochs
        verbose: Whether to print training progress
        
    Returns:
        list: Training losses per epoch
    """
    model.train()
    training_losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        current_lr = optimizer.param_groups[0]['lr']
        
        for batch_idx, batch in enumerate(train_loader):
            padded_embeddings, mask, labels = batch
            padded_embeddings = padded_embeddings.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            
            # Zeroes gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(padded_embeddings, mask)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if verbose and batch_idx % 100 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        avg_loss = epoch_loss / len(train_loader)
        training_losses.append(avg_loss)
        
        if verbose:
            print(f"Epoch {epoch+1}/{num_epochs} - Average Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
    
    return training_losses


def main():
    """Main training function (notebook-style)."""
    parser = argparse.ArgumentParser(description='Train AI Text Detector (notebook-style)')
    parser.add_argument('--data_path', type=str, required=True, help='Path to CSV with columns text, generated')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--save_path', type=str, default=None, help='Optional path to save model weights (.pth)')
    args = parser.parse_args()

    nltk.download('punkt')
    nltk.download('punkt_tab')

    df = pd.read_csv(args.data_path)
    df = df.dropna(subset=['text', 'generated'])

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

    train_dataset = EssayDataset(train_df, sentence_model)
    test_dataset = EssayDataset(test_df, sentence_model)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    embedding_dim = 384
    hidden_dim = 256
    model = AttentionClassifier(embedding_dim, hidden_dim, dropout_rate=0.3).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    print("Starting training...")
    train_model(model, train_loader, criterion, optimizer, device, args.epochs, verbose=True)

    print("Evaluating on test set...")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for padded_embeddings, mask, labels in test_loader:
            padded_embeddings = padded_embeddings.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            logits = model(padded_embeddings, mask)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(all_labels, all_preds))

    # Optional save
    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path), exist_ok=True) if os.path.dirname(args.save_path) else None
        torch.save(model.state_dict(), args.save_path)
        print(f"Model weights saved to {args.save_path}")

    return model


if __name__ == "__main__":
    main()
