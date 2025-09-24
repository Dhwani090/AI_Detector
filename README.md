# AI Text Detector

A deep learning model for detecting AI-generated text using attention-based neural networks. This project implements a classifier that can distinguish between human-written and AI-generated essays with high accuracy.

## Features

- **Attention-based Architecture**: Uses attention mechanisms to focus on important sentences in essays
- **Sentence-level Analysis**: Processes text at the sentence level for better understanding
- **High Accuracy**: Achieves ~95% accuracy on test datasets
- **Simple Usage**: Command-line interface matching the original notebook workflow

## Project Structure

```
AI_Detector/
├── models.py          # Core model classes (AttentionClassifier, EssayDataset, collate_fn)
├── train.py           # Training script (notebook-aligned)
├── predict.py         # Prediction script (notebook-aligned)
├── requirements.txt   # Python dependencies
└── README.md         # This file
```

## Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data** (handled automatically by the scripts):
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('punkt_tab')
   ```

## Usage

### Training a Model

Train the AI text detector on your dataset:

```bash
python train.py --data_path /path/to/your/dataset.csv
```

**Command-line options for training**:
- `--data_path`: Path to your CSV dataset (required)
- `--epochs`: Number of training epochs (default: 10)
- `--batch_size`: Batch size for training (default: 8)
- `--learning_rate`: Learning rate (default: 1e-5)
- `--weight_decay`: Weight decay (default: 1e-5)
- `--save_path`: Optional path to save the trained model weights (.pth)

**Example training commands**:
```bash
# Basic training with default settings
python train.py --data_path data/training_data.csv

# Custom parameters
python train.py --data_path data/training_data.csv --epochs 15 --batch_size 16 --learning_rate 2e-5 --save_path models/my_model.pth
```

### Making Predictions

Use the trained model to classify new text:

```bash
python predict.py --model_path models/attention_classifier_weights.pth --text "Your text here"
```

**Command-line options for prediction**:
- `--model_path`: Path to trained model weights (required)
- `--text`: Text to classify (if omitted, reads from stdin)
- `--threshold`: Classification threshold (default: 0.5)

**Example prediction commands**:
```bash
# Classify a single text
python predict.py --model_path models/attention_classifier_weights.pth --text "This is a sample essay..."

# Read text from stdin
echo "Your essay text here" | python predict.py --model_path models/attention_classifier_weights.pth

# Custom threshold
python predict.py --model_path models/attention_classifier_weights.pth --text "Sample text" --threshold 0.7
```

## Dataset Format

Your training dataset should be a CSV file with the following columns:
- `text`: The essay text content
- `generated`: Binary label (0 for human-written, 1 for AI-generated)

Example CSV format:
```csv
text,generated
"This is a human-written essay about...",0
"This is an AI-generated essay about...",1
```


## Model Architecture

The AI Text Detector uses:

1. **Sentence Transformer**: Converts sentences to embeddings using `all-MiniLM-L6-v2`
2. **Attention Mechanism**: Focuses on important sentences in the essay
3. **Neural Classifier**: Binary classification with dropout regularization

**Key Features**:
- Handles variable-length essays
- Attention-based sentence aggregation
- Robust to different writing styles
- High accuracy on diverse text types

## Performance

The model typically achieves:
- **Accuracy**: ~95%
- **Precision**: ~96%
- **Recall**: ~96%
- **F1-Score**: ~96%

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA support (optional, for GPU acceleration)
- 8GB+ RAM recommended
- 2GB+ disk space for models

## Troubleshooting

**Common Issues**:

1. **CUDA out of memory**: Reduce batch size or use CPU
2. **NLTK data missing**: The scripts automatically download required NLTK data
3. **Model loading errors**: Ensure model path is correct and model exists
4. **Dataset format errors**: Check CSV column names match expected format (`text`, `generated`)

**Performance Tips**:
- Use GPU for faster training
- Adjust batch size based on available memory
- Reduce epochs for quick testing

## Contributing

Feel free to contribute to this project by:
- Reporting bugs
- Suggesting new features
- Improving documentation
- Adding new model architectures

## License

This project is open source. Please check the license file for details.

## Acknowledgments

- Built using PyTorch and Sentence Transformers
- Uses NLTK for text processing
- Inspired by attention mechanisms in neural networks
