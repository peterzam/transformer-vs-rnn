import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset
from data.common import clean_text, BaseTextDataset

def load_imdb_csv_file(csv_path="IMDB Dataset.csv", sample_size=None):
    cache_dir = os.path.join(os.path.dirname(csv_path), "cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    cache_filename = os.path.basename(csv_path).replace('.csv', '')
    if sample_size is not None:
        cache_filename += f"_sample_{sample_size}"
    cache_filename += ".pkl"
    cache_path = os.path.join(cache_dir, cache_filename)
    
    if os.path.exists(cache_path):
        cache_mtime = os.path.getmtime(cache_path)
        source_mtime = os.path.getmtime(csv_path)
        
        if source_mtime <= cache_mtime:
            print(f"Loading cached data from {cache_path}...")
            try:
                cached_df = pd.read_pickle(cache_path)
                print(f"Loaded cached dataset with {len(cached_df)} reviews")
                print(f"Positive reviews: {cached_df['sentiment'].sum()}")
                print(f"Negative reviews: {len(cached_df) - cached_df['sentiment'].sum()}")
                return cached_df
            except Exception as e:
                print(f"Error loading cached data: {e}. Will regenerate from source file.")
    
    if not os.path.exists(csv_path):
        print(f"Error: Missing required file: {csv_path}")
        return pd.DataFrame()
    
    try:
        # Load CSV file
        print(f"Loading {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Validate required columns
        required_columns = ['review', 'sentiment']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"Error: CSV file is missing required columns: {missing_columns}")
            return pd.DataFrame()
        
        # Preprocess data
        df = df.rename(columns={'review': 'text'})
        df['sentiment'] = df['sentiment'].map({'negative': 0, 'positive': 1})
        df = df.dropna(subset=['text', 'sentiment'])
        df = df[df['text'].str.len() > 10]
        
        # Apply sampling if requested
        if sample_size is not None and sample_size > 0 and sample_size < len(df):
            df = _balanced_sampling(df, sample_size)
        
        # Print dataset statistics
        _print_dataset_stats(df)
        
        # Save to cache
        _save_to_cache(df, cache_path)
        
        return df
        
    except Exception as e:
        print(f"Error loading IMDb CSV file: {e}")
        return pd.DataFrame()

def _balanced_sampling(df, sample_size):
    """Perform balanced sampling maintaining sentiment ratio"""
    positive_samples = df[df['sentiment'] == 1]
    negative_samples = df[df['sentiment'] == 0]
    
    positive_ratio = len(positive_samples) / len(df)
    n_positive = int(sample_size * positive_ratio)
    n_negative = sample_size - n_positive
    
    positive_subset = positive_samples.sample(n=n_positive, random_state=42)
    negative_subset = negative_samples.sample(n=n_negative, random_state=42)
    
    result_df = pd.concat([positive_subset, negative_subset]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Sampled {len(result_df)} reviews ({n_positive} positive, {n_negative} negative)")
    return result_df

def _print_dataset_stats(df):
    print(f"Final sentiment dataset with {len(df)} reviews")
    print(f"Positive reviews: {df['sentiment'].sum()}")
    print(f"Negative reviews: {len(df) - df['sentiment'].sum()}")

def _save_to_cache(df, cache_path):
    try:
        print(f"Saving processed data to cache: {cache_path}")
        df.to_pickle(cache_path)
        print("Cache saved successfully.")
    except Exception as e:
        print(f"Error saving to cache: {e}")

def preprocess_imdb_csv_data(reviews_df):
    reviews_df['cleaned_text'] = reviews_df['text'].apply(clean_text)
    
    reviews_df = reviews_df[reviews_df['cleaned_text'].str.len() > 10]
    
    return reviews_df

class IMDBCSVDataset(BaseTextDataset):
    pass

def create_csv_data_loaders(reviews_df, tokenizer_name, batch_size=64, max_length=256, 
                          sample_size=None, device=None, num_workers=4):
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Split data
    train_df, test_df = train_test_split(reviews_df, test_size=0.2, random_state=42)
    train_df, valid_df = train_test_split(train_df, test_size=0.2, random_state=42)
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    device_for_dataset = None
    
    datasets = _create_pytorch_datasets(
        [train_df, valid_df, test_df], 
        ['cleaned_text', 'sentiment'],
        tokenizer, max_length, device_for_dataset, IMDBCSVDataset
    )
    
    # Use pin_memory if CUDA is available for faster data transfer
    pin_memory = device is not None and device.type == 'cuda'
    
    data_loaders = _create_data_loaders(
        datasets, batch_size, num_workers, pin_memory
    )
    
    return data_loaders + [tokenizer]

def _create_pytorch_datasets(dataframes, columns, tokenizer, max_length, device, dataset_class):
    datasets = []
    for df in dataframes:
        dataset = dataset_class(
            texts=df[columns[0]].values,
            labels=df[columns[1]].values,
            tokenizer=tokenizer,
            max_length=max_length,
            device=device
        )
        datasets.append(dataset)
    return datasets

def _create_data_loaders(datasets, batch_size, num_workers, pin_memory):
    train_loader = DataLoader(
        datasets[0], batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False
    )
    
    valid_loader = DataLoader(
        datasets[1], batch_size=batch_size,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False
    )
    
    test_loader = DataLoader(
        datasets[2], batch_size=batch_size,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False
    )
    
    return [train_loader, valid_loader, test_loader]

def create_csv_hf_datasets(reviews_df, tokenizer_name="bert-base-uncased", max_length=256, sample_size=None):
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Split data
    train_df, test_df = train_test_split(reviews_df, test_size=0.2, random_state=42)
    train_df, valid_df = train_test_split(train_df, test_size=0.2, random_state=42)
    
    # Convert to Hugging Face Datasets
    datasets = _create_hf_datasets(
        [train_df, valid_df, test_df],
        ['cleaned_text', 'sentiment']
    )
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # Tokenize datasets
    tokenized_datasets = _tokenize_hf_datasets(
        datasets, tokenizer, max_length
    )
    
    return tokenized_datasets + [tokenizer]

def _create_hf_datasets(dataframes, columns):
    """Create Hugging Face datasets from dataframes"""
    datasets = []
    for df in dataframes:
        dataset = HFDataset.from_pandas(df[columns])
        datasets.append(dataset)
    return datasets

def _tokenize_hf_datasets(datasets, tokenizer, max_length):
    """Tokenize Hugging Face datasets"""
    tokenized_datasets = []
    
    # Tokenization function
    def tokenize_function(examples):
        return tokenizer(
            examples["cleaned_text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
    
    for dataset in datasets:
        tokenized_dataset = dataset.map(tokenize_function, batched=True, batch_size=1000)
        tokenized_dataset = tokenized_dataset.rename_column("sentiment", "labels")
        tokenized_dataset.set_format("torch")
        tokenized_datasets.append(tokenized_dataset)
    
    return tokenized_datasets