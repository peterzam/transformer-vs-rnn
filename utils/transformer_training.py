import torch
import torch.optim as optim
import os
from tqdm import tqdm
from transformers import Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils.common import binary_accuracy



def compute_metrics(eval_pred):
    """Compute metrics for Hugging Face Trainer"""
    predictions, labels = eval_pred
    predictions = torch.sigmoid(torch.tensor(predictions))
    predictions = torch.round(predictions).numpy()
    
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def train_transformer_with_trainer(model, train_dataset, valid_dataset, output_dir="./results/transformer", num_epochs=5, resume=False, use_amp=True, gradient_accumulation_steps=1):
    # Use standardized checkpoints directory
    checkpoint_dir = "results/transformer"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Enable cuDNN benchmark for optimized performance
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    
    # Track training time
    import time
    training_start_time = time.time()
    
    # Determine batch size based on GPU memory
    if torch.cuda.is_available():
        # Use larger batch sizes for powerful GPUs
        per_device_train_batch_size = 32
        per_device_eval_batch_size = 64
    else:
        # Smaller batch sizes for CPU
        per_device_train_batch_size = 8
        per_device_eval_batch_size = 16
    
    # Calculate effective batch size
    effective_batch_size = per_device_train_batch_size * gradient_accumulation_steps
    print(f"Using per-device batch size: {per_device_train_batch_size}")
    print(f"Using gradient accumulation steps: {gradient_accumulation_steps}")
    print(f"Effective batch size: {effective_batch_size}")
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=500,
        weight_decay=0.01,
        learning_rate=3e-5,  # Slightly higher learning rate for faster convergence
        logging_dir="./logs",
        logging_steps=50,  # Less frequent logging to reduce overhead
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,  # Keep more checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",  # Use F1 score for best model comparison
        greater_is_better=True,
        resume_from_checkpoint=checkpoint_dir if resume else None,
        fp16=use_amp,  # Enable mixed precision training
        dataloader_num_workers=4,  # More workers for data loading
        dataloader_pin_memory=True,  # Pin memory for faster data transfer
        remove_unused_columns=False,  # Keep all columns
        report_to=None,
        seed=42,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train the model and find the latest checkpoint if resuming
    if resume:
        import glob
        checkpoint_dirs = glob.glob(os.path.join(checkpoint_dir, "checkpoint-*"))
        if checkpoint_dirs:
            latest_checkpoint = max(checkpoint_dirs, key=os.path.getctime)
            trainer.train(resume_from_checkpoint=latest_checkpoint)
        else:
            print(f"No checkpoints found in {checkpoint_dir}, starting from scratch")
            trainer.train()
    else:
        trainer.train()
    
    # Save the best model
    trainer.save_model("results/transformer/best-transformer-model")
    
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f'Total Transformer training time: {total_training_time:.2f} seconds')
    
    return trainer, total_training_time
