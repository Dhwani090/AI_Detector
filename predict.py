#!/usr/bin/env python3

import argparse
import torch
from sentence_transformers import SentenceTransformer
import nltk

from models import AttentionClassifier


def predict_essay(essay, model, sentence_model, device, threshold=0.5):
    """
    Predicts whether an input essay is AI-generated (1) or human-written (0).

    """
    model.eval()
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(essay)

    embeddings = sentence_model.encode(
        sentences,
        convert_to_tensor=True,
        batch_size=128,
        show_progress_bar=False
    )

    embeddings = embeddings.unsqueeze(0).to(device)

    seq_length = embeddings.size(1)
    mask = torch.ones((1, seq_length), dtype=torch.bool).to(device)

    with torch.no_grad():
        logits = model(embeddings, mask)
        probability = torch.sigmoid(logits).item()
        prediction = int(probability > threshold)
    return prediction, probability


def main():
    """Main prediction function (notebook-style)"""
    parser = argparse.ArgumentParser(description='AI Text Detector - prediction')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model weights (.pth)')
    parser.add_argument('--text', type=str, default=None, help='Text to classify, read from stdin if omitted')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold')
    args = parser.parse_args()

    nltk.download('punkt')
    nltk.download('punkt_tab')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

    model = AttentionClassifier(embedding_dim=384, hidden_dim=256, dropout_rate=0.3).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    text = args.text if args.text is not None else input().strip()
    if not text:
        print("No text provided.")
        return

    pred, prob = predict_essay(text, model, sentence_model, device, threshold=args.threshold)
    print(f"Prediction: {pred} (Probability: {prob:.4f})")


if __name__ == "__main__":
    main()
