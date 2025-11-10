import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from data.imdb_csv_loader import load_imdb_csv_file, preprocess_imdb_csv_data, create_csv_data_loaders, create_csv_hf_datasets
from models.rnn_model import RNN
from models.transformer_model import TransformerSentiment
from utils.rnn_training import train_rnn_model
from utils.transformer_training import train_transformer_with_trainer
from visualisation.plot_results import (
    plot_training_metrics, plot_confusion_matrix, compare_models,
    plot_detailed_metrics, plot_roc_curves, plot_precision_recall_curves,
    plot_training_analysis, plot_dataset_statistics, plot_prediction_confidence,
    plot_error_analysis, plot_training_time_comparison, plot_word_frequency_analysis
)

def setup_device():
    """Setup and return the device for training"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    return device

def initialize_rnn_model(vocab_size, pad_idx, device):
    """Initialize and return RNN model with optimizer and criterion"""
    EMBEDDING_DIM = 100
    HIDDEN_DIM = 256
    OUTPUT_DIM = 1
    N_LAYERS = 2
    BIDIRECTIONAL = True
    DROPOUT = 0.5
    
    model = RNN(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS,
                BIDIRECTIONAL, DROPOUT, pad_idx).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss().to(device)
    
    return model, optimizer, criterion

def evaluate_rnn_model(model, test_loader, device):
    """Evaluate RNN model and return predictions and metrics"""
    model.eval()
    y_true = []
    y_pred = []
    y_pred_raw = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Calculate text lengths for packing
            text_lengths = torch.sum(attention_mask, dim=1)
            
            predictions = model(input_ids, text_lengths).squeeze(1)
            rounded_preds = torch.round(torch.sigmoid(predictions))
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(rounded_preds.cpu().numpy())
            y_pred_raw.extend(torch.sigmoid(predictions).cpu().numpy())
    
    # Calculate metrics
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    return y_true, y_pred, y_pred_raw, metrics

def evaluate_transformer_model(trainer, test_dataset):
    """Evaluate Transformer model and return predictions and metrics"""
    # Evaluate on test set
    test_results = trainer.evaluate(test_dataset)
    
    # Get predictions
    predictions = trainer.predict(test_dataset)
    y_pred = torch.round(torch.sigmoid(torch.tensor(predictions.predictions))).numpy()
    y_true = predictions.label_ids
    y_pred_raw = torch.sigmoid(torch.tensor(predictions.predictions)).numpy()
    
    # Calculate metrics
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    return y_true, y_pred, y_pred_raw, metrics

def print_metrics(metrics, model_name):
    """Print model metrics in a formatted way"""
    print(f"\n{model_name} Test Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

def train_and_evaluate_models(reviews_df, device, sample_size=None, resume_rnn=False, resume_transformer=False):
    """Train and evaluate both RNN and Transformer models"""
    # Training parameters
    batch_size = 64
    max_length = 256
    num_workers = 4
    
    # Generate dataset statistics
    print("Generating dataset statistics...")
    plot_dataset_statistics(reviews_df)
    plot_word_frequency_analysis(reviews_df)
    
    # Create data loaders for RNN
    train_loader, valid_loader, test_loader, tokenizer = create_csv_data_loaders(
        reviews_df, tokenizer_name="bert-base-uncased", batch_size=batch_size,
        max_length=max_length, device=device, num_workers=num_workers
    )
    
    # Initialize RNN model
    rnn_model, optimizer, criterion = initialize_rnn_model(
        tokenizer.vocab_size, tokenizer.pad_token_id, device
    )
    
    # Train RNN model
    print("Training RNN Model...")
    rnn_train_losses, rnn_valid_losses, rnn_train_accs, rnn_valid_accs, rnn_training_time = train_rnn_model(
        rnn_model, train_loader, valid_loader, optimizer, criterion, n_epochs=15,
        resume=resume_rnn, device=device, use_amp=False, gradient_accumulation_steps=1
    )
    
    # Plot RNN training metrics
    plot_training_metrics(rnn_train_losses, rnn_valid_losses, rnn_train_accs,
                         rnn_valid_accs, "RNN")
    plot_training_analysis(rnn_train_losses, rnn_valid_losses, rnn_train_accs,
                          rnn_valid_accs, "RNN")
    
    # Evaluate RNN model
    rnn_model.load_state_dict(torch.load('results/rnn/best-rnn-model.pt'))
    y_true_rnn, y_pred_rnn, y_pred_rnn_raw, rnn_metrics = evaluate_rnn_model(
        rnn_model, test_loader, device
    )
    
    print_metrics(rnn_metrics, "RNN")
    plot_confusion_matrix(y_true_rnn, y_pred_rnn, "RNN")
    
    train_dataset, valid_dataset, test_dataset, tokenizer = create_csv_hf_datasets(
        reviews_df, tokenizer_name="bert-base-uncased", max_length=256
    )
    
    # Initialize and train Transformer model
    print("\nTraining Transformer Model...")
    transformer_model = TransformerSentiment("bert-base-uncased").to(device)
    
    trainer, transformer_training_time = train_transformer_with_trainer(
        transformer_model, train_dataset, valid_dataset, output_dir="./results/transformer",
        num_epochs=5, resume=resume_transformer, use_amp=False,
        gradient_accumulation_steps=1
    )
    
    # Evaluate Transformer model
    y_true_transformer, y_pred_transformer, y_pred_transformer_raw, transformer_metrics = evaluate_transformer_model(
        trainer, test_dataset
    )
    
    print_metrics(transformer_metrics, "Transformer")
    plot_confusion_matrix(y_true_transformer, y_pred_transformer, "Transformer")
    
    # Generate comparison plots
    plot_detailed_metrics(rnn_metrics, transformer_metrics)
    plot_roc_curves(y_true_rnn, y_pred_rnn_raw, y_true_transformer, y_pred_transformer_raw)
    plot_precision_recall_curves(y_true_rnn, y_pred_rnn_raw, y_true_transformer, y_pred_transformer_raw)
    compare_models(rnn_metrics, transformer_metrics)
    
    # Generate additional analysis plots
    print("Generating additional analysis plots...")
    plot_prediction_confidence(y_true_rnn, y_pred_rnn_raw, y_true_transformer, y_pred_transformer_raw)
    plot_error_analysis(reviews_df, y_true_rnn, y_pred_rnn, y_true_transformer, y_pred_transformer)
    plot_training_time_comparison(rnn_training_time, transformer_training_time)
    
    return rnn_metrics, transformer_metrics

def main(sample_size=None, resume_rnn=False, resume_transformer=False):
    """Main function to run the sentiment analysis pipeline"""
    reviews_df = load_imdb_csv_file(csv_path="IMDB Dataset.csv", sample_size=sample_size)
    
    if len(reviews_df) == 0:
        print("Error: Could not load IMDb CSV dataset.")
        return None, None
    
    reviews_df = preprocess_imdb_csv_data(reviews_df)
    
    # Setup device
    device = setup_device()
    
    # Train and evaluate models
    return train_and_evaluate_models(
        reviews_df, device, sample_size, resume_rnn, resume_transformer
    )

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train sentiment analysis models')
    parser.add_argument('--sample_size', type=int, default=None, help='Sample size for training data')
    parser.add_argument('--resume_rnn', action='store_true', help='Resume RNN training from checkpoint')
    parser.add_argument('--resume_transformer', action='store_true', help='Resume Transformer training from checkpoint')
    
    args = parser.parse_args()
    
    rnn_metrics, transformer_metrics = main(
        sample_size=args.sample_size,
        resume_rnn=args.resume_rnn,
        resume_transformer=args.resume_transformer
    )