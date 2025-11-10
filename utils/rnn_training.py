import torch
import torch.optim as optim
import time
import os
import json
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils.common import binary_accuracy, epoch_time
from torch.cuda.amp import GradScaler, autocast

def train_rnn(model, iterator, optimizer, criterion, device, use_amp=True, scaler=None):
    epoch_loss = 0
    epoch_acc = 0
    
    model.train()
    
    # Initialize GradScaler if using AMP and not provided
    if use_amp and scaler is None and device.type == 'cuda':
        scaler = GradScaler()
    
    for batch in tqdm(iterator, desc="Training RNN"):
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)
        
        # Calculate text lengths for packing
        text_lengths = torch.sum(attention_mask, dim=1)
        
        # Use mixed precision if enabled and CUDA is available
        if use_amp and device.type == 'cuda':
            with autocast():
                predictions = model(input_ids, text_lengths).squeeze(1)
                loss = criterion(predictions, labels)
            
            # Scale gradients and call optimizer
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            predictions = model(input_ids, text_lengths).squeeze(1)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()
        
        acc = binary_accuracy(predictions, labels)
        epoch_loss += loss.item()
        epoch_acc += acc.item()
        
    return epoch_loss / len(iterator), epoch_acc / len(iterator), scaler

def evaluate_rnn(model, iterator, criterion, device, use_amp=True):
    epoch_loss = 0
    epoch_acc = 0
    
    model.eval()
    
    with torch.no_grad():
        for batch in tqdm(iterator, desc="Evaluating RNN"):
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            
            # Calculate text lengths for packing
            text_lengths = torch.sum(attention_mask, dim=1)
            
            # Check for out-of-vocabulary tokens
            vocab_size = model.embedding.num_embeddings
            max_token_id = torch.max(input_ids)
            if max_token_id >= vocab_size:
                input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
            
            # Ensure minimum length of 1 for all sequences to prevent packing issues
            text_lengths = torch.clamp(text_lengths, min=1)
            
            # Use mixed precision if enabled and CUDA is available
            if use_amp and device.type == 'cuda':
                with autocast():
                    predictions = model(input_ids, text_lengths).squeeze(1)
                    loss = criterion(predictions, labels)
            else:
                predictions = model(input_ids, text_lengths).squeeze(1)
                loss = criterion(predictions, labels)
            
            acc = binary_accuracy(predictions, labels)
            epoch_loss += loss.item()
            epoch_acc += acc.item()
        
    return epoch_loss / len(iterator), epoch_acc / len(iterator)


def save_checkpoint(model, optimizer, epoch, train_losses, valid_losses, train_accs, valid_accs, best_valid_loss, checkpoint_dir='results/rnn'):
    """Save training checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, 'rnn_checkpoint.pt')
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'valid_losses': valid_losses,
        'train_accs': train_accs,
        'valid_accs': valid_accs,
        'best_valid_loss': best_valid_loss
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved at epoch {epoch+1}")

def load_checkpoint(model, optimizer, checkpoint_dir='results/rnn'):
    """Load training checkpoint"""
    checkpoint_path = os.path.join(checkpoint_dir, 'rnn_checkpoint.pt')
    
    if not os.path.exists(checkpoint_path):
        return 0, [], [], [], [], float('inf')
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Resuming training from epoch {checkpoint['epoch']+1}")
    return (checkpoint['epoch'] + 1,
            checkpoint['train_losses'],
            checkpoint['valid_losses'],
            checkpoint['train_accs'],
            checkpoint['valid_accs'],
            checkpoint['best_valid_loss'])

def train_rnn_model(model, train_iterator, valid_iterator, optimizer, criterion, n_epochs=10, resume=False, device=None, use_amp=True, gradient_accumulation_steps=1):
    checkpoint_dir = 'results/rnn'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    scaler = GradScaler() if use_amp and device.type == 'cuda' else None
    
    # Track training time
    training_start_time = time.time()
    
    # Initialize or load checkpoint
    if resume:
        start_epoch, train_losses, valid_losses, train_accs, valid_accs, best_valid_loss = load_checkpoint(model, optimizer, checkpoint_dir)
    else:
        start_epoch = 0
        best_valid_loss = float('inf')
        train_losses = []
        valid_losses = []
        train_accs = []
        valid_accs = []
    
    for epoch in range(start_epoch, n_epochs):
        start_time = time.time()
        
        # Initialize gradient accumulation
        optimizer.zero_grad()
        epoch_loss = 0
        epoch_acc = 0
        accumulation_count = 0
        
        # Training with gradient accumulation
        model.train()
        for batch in tqdm(train_iterator, desc="Training RNN"):
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            
            text_lengths = torch.sum(attention_mask, dim=1)
            
            if torch.sum(text_lengths > 0) == 0:
                continue
            
            text_lengths = torch.clamp(text_lengths, min=1)
            
            # Use mixed precision if enabled and CUDA is available
            if use_amp and device.type == 'cuda':
                with autocast():
                    predictions = model(input_ids, text_lengths).squeeze(1)
                    loss = criterion(predictions, labels)
                    loss = loss / gradient_accumulation_steps
                
                # Scale gradients
                scaler.scale(loss).backward()
            else:
                predictions = model(input_ids, text_lengths).squeeze(1)
                loss = criterion(predictions, labels)
                loss = loss / gradient_accumulation_steps
                loss.backward()
            
            acc = binary_accuracy(predictions, labels)
            epoch_loss += loss.item() * gradient_accumulation_steps
            epoch_acc += acc.item()
            accumulation_count += 1
            
            # Update weights after accumulating gradients
            if accumulation_count % gradient_accumulation_steps == 0:
                if use_amp and device.type == 'cuda':
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
        
        train_loss = epoch_loss / len(train_iterator)
        train_acc = epoch_acc / len(train_iterator)
        
        # Evaluation
        valid_loss, valid_acc = evaluate_rnn(model, valid_iterator, criterion, device, use_amp)
        
        end_time = time.time()
        
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)
        
        train_losses.append(train_loss)
        valid_losses.append(valid_loss)
        train_accs.append(train_acc)
        valid_accs.append(valid_acc)
        
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), 'results/rnn/best-rnn-model.pt')
        
        save_checkpoint(model, optimizer, epoch, train_losses, valid_losses, train_accs, valid_accs, best_valid_loss, checkpoint_dir)
        
        print(f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%')
        print(f'\t Val. Loss: {valid_loss:.3f} |  Val. Acc: {valid_acc*100:.2f}%')
    
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f'Total RNN training time: {total_training_time:.2f} seconds')
    
    return train_losses, valid_losses, train_accs, valid_accs, total_training_time