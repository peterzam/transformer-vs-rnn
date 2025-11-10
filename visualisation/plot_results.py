import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
import pandas as pd
import os

os.makedirs('results/plots', exist_ok=True)

def plot_training_metrics(train_losses, valid_losses, train_accs, valid_accs, model_name):
    # Plot loss
    plt.figure(figsize=(8, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(valid_losses, label='Validation Loss')
    plt.title(f'{model_name} - Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_training_loss.png')
    plt.show()
    
    # Plot accuracy
    plt.figure(figsize=(8, 6))
    plt.plot(train_accs, label='Training Accuracy')
    plt.plot(valid_accs, label='Validation Accuracy')
    plt.title(f'{model_name} - Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_training_accuracy.png')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'results/plots/{model_name.lower()}_confusion_matrix.png')
    plt.show()

def compare_models(rnn_metrics, transformer_metrics):
    models = ['RNN', 'Transformer']
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    rnn_values = [rnn_metrics[m] for m in metrics]
    transformer_values = [transformer_metrics[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, rnn_values, width, label='RNN')
    ax.bar(x + width/2, transformer_values, width, label='Transformer')
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Values')
    ax.set_title('Model Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('results/plots/model_comparison.png')
    plt.show()

def plot_detailed_metrics(rnn_metrics, transformer_metrics):
    models = ['RNN', 'Transformer']
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    model_data = []
    for model in models:
        metrics_dict = rnn_metrics if model == 'RNN' else transformer_metrics
        for metric in metrics:
            model_data.append({
                'Model': model,
                'Metric': metric,
                'Value': metrics_dict[metric]
            })
    df = pd.DataFrame(model_data)
    
    # Bar chart comparison
    plt.figure(figsize=(8, 6))
    sns.barplot(x='Metric', y='Value', hue='Model', data=df)
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/model_performance_comparison.png')
    plt.show()
    
    # Radar chart
    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, projection='polar')
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    rnn_values = [rnn_metrics[m] for m in metrics] + [rnn_metrics[metrics[0]]]
    transformer_values = [transformer_metrics[m] for m in metrics] + [transformer_metrics[metrics[0]]]
    
    plt.plot(angles, rnn_values, 'o-', linewidth=2, label='RNN')
    plt.plot(angles, transformer_values, 'o-', linewidth=2, label='Transformer')
    plt.fill(angles, rnn_values, alpha=0.25)
    plt.fill(angles, transformer_values, alpha=0.25)
    plt.xticks(angles[:-1], metrics)
    plt.title('Model Performance Radar Chart')
    plt.legend()
    plt.tight_layout()
    plt.savefig('results/plots/model_performance_radar.png')
    plt.show()
    
    # Performance difference
    plt.figure(figsize=(8, 6))
    differences = [transformer_metrics[m] - rnn_metrics[m] for m in metrics]
    colors = ['green' if d > 0 else 'red' for d in differences]
    sns.barplot(x=metrics, y=differences, palette=colors)
    plt.title('Performance Difference (Transformer - RNN)')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.ylabel('Difference')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/model_performance_difference.png')
    plt.show()
    
    # Summary table
    plt.figure(figsize=(10, 6))
    plt.axis('tight')
    plt.axis('off')
    table_data = [
        ['Metric', 'RNN', 'Transformer', 'Improvement'],
        *[[m, f"{rnn_metrics[m]:.4f}", f"{transformer_metrics[m]:.4f}",
           f"{transformer_metrics[m] - rnn_metrics[m]:+.4f}"] for m in metrics]
    ]
    table = plt.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    plt.title('Performance Summary Table')
    plt.tight_layout()
    plt.savefig('results/plots/model_performance_table.png')
    plt.show()

def plot_roc_curves(y_true_rnn, y_pred_rnn, y_true_transformer, y_pred_transformer):
    plt.figure(figsize=(10, 8))
    
    # RNN ROC curve
    fpr_rnn, tpr_rnn, _ = roc_curve(y_true_rnn, y_pred_rnn)
    roc_auc_rnn = auc(fpr_rnn, tpr_rnn)
    plt.plot(fpr_rnn, tpr_rnn, lw=2, label=f'RNN (AUC = {roc_auc_rnn:.2f})')
    
    # Transformer ROC curve
    fpr_transformer, tpr_transformer, _ = roc_curve(y_true_transformer, y_pred_transformer)
    roc_auc_transformer = auc(fpr_transformer, tpr_transformer)
    plt.plot(fpr_transformer, tpr_transformer, lw=2, label=f'Transformer (AUC = {roc_auc_transformer:.2f})')
    
    # Random classifier line
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig('results/plots/roc_curves.png')
    plt.show()

def plot_precision_recall_curves(y_true_rnn, y_pred_rnn, y_true_transformer, y_pred_transformer):
    plt.figure(figsize=(10, 8))
    
    # RNN Precision-Recall curve
    precision_rnn, recall_rnn, _ = precision_recall_curve(y_true_rnn, y_pred_rnn)
    pr_auc_rnn = auc(recall_rnn, precision_rnn)
    plt.plot(recall_rnn, precision_rnn, lw=2, label=f'RNN (AUC = {pr_auc_rnn:.2f})')
    
    # Transformer Precision-Recall curve
    precision_transformer, recall_transformer, _ = precision_recall_curve(y_true_transformer, y_pred_transformer)
    pr_auc_transformer = auc(recall_transformer, precision_transformer)
    plt.plot(recall_transformer, precision_transformer, lw=2, label=f'Transformer (AUC = {pr_auc_transformer:.2f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.savefig('results/plots/precision_recall_curves.png')
    plt.show()

def plot_training_analysis(train_losses, valid_losses, train_accs, valid_accs, model_name):
    
    # Loss curves
    plt.figure(figsize=(8, 6))
    plt.plot(train_losses, label='Training Loss', marker='o')
    plt.plot(valid_losses, label='Validation Loss', marker='s')
    plt.title(f'{model_name} - Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_loss_curves.png')
    plt.show()
    
    # Accuracy curves
    plt.figure(figsize=(8, 6))
    plt.plot(train_accs, label='Training Accuracy', marker='o')
    plt.plot(valid_accs, label='Validation Accuracy', marker='s')
    plt.title(f'{model_name} - Accuracy Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_accuracy_curves.png')
    plt.show()
    
    # Loss difference
    plt.figure(figsize=(8, 6))
    loss_diff = np.array(valid_losses) - np.array(train_losses)
    plt.plot(loss_diff, marker='o', color='red')
    plt.title(f'{model_name} - Validation-Training Loss Gap')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Difference')
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_loss_gap.png')
    plt.show()
    
    # Accuracy difference
    plt.figure(figsize=(8, 6))
    acc_diff = np.array(valid_accs) - np.array(train_accs)
    plt.plot(acc_diff, marker='o', color='blue')
    plt.title(f'{model_name} - Validation-Training Accuracy Gap')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy Difference')
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_accuracy_gap.png')
    plt.show()
    
    # Learning rate efficiency
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.bar(epochs, train_losses, alpha=0.7, label='Training Loss')
    plt.title(f'{model_name} - Training Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_training_loss_per_epoch.png')
    plt.show()
    
    # Final metrics summary
    plt.figure(figsize=(8, 6))
    final_train_loss = train_losses[-1]
    final_valid_loss = valid_losses[-1]
    final_train_acc = train_accs[-1]
    final_valid_acc = valid_accs[-1]
    
    metrics_text = f"""Final Metrics:
    
    Training Loss: {final_train_loss:.4f}
    Validation Loss: {final_valid_loss:.4f}
    Training Accuracy: {final_train_acc:.4f}
    Validation Accuracy: {final_valid_acc:.4f}
    
    Best Validation Accuracy: {max(valid_accs):.4f}
    Best Validation Loss: {min(valid_losses):.4f}
    """
    
    plt.text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment='center')
    plt.title(f'{model_name} - Training Summary')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'results/plots/{model_name.lower()}_training_summary.png')
    plt.show()

def plot_dataset_statistics(reviews_df):
    
    # Sentiment distribution
    plt.figure(figsize=(8, 6))
    sentiment_counts = reviews_df['sentiment'].value_counts()
    labels = ['Negative', 'Positive']
    colors = ['#ff9999', '#66b3ff']
    plt.pie(sentiment_counts, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.title('Sentiment Distribution')
    plt.tight_layout()
    plt.savefig('results/plots/sentiment_distribution.png')
    plt.show()
    
    # Review length distribution
    plt.figure(figsize=(8, 6))
    review_lengths = reviews_df['text'].str.len()
    plt.hist(review_lengths, bins=50, alpha=0.7, color='skyblue')
    plt.title('Review Length Distribution')
    plt.xlabel('Number of Characters')
    plt.ylabel('Frequency')
    plt.axvline(review_lengths.mean(), color='red', linestyle='--', label=f'Mean: {review_lengths.mean():.0f}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/review_length_distribution.png')
    plt.show()
    
    # Word count distribution
    plt.figure(figsize=(8, 6))
    word_counts = reviews_df['text'].str.split().str.len()
    plt.hist(word_counts, bins=50, alpha=0.7, color='lightgreen')
    plt.title('Word Count Distribution')
    plt.xlabel('Number of Words')
    plt.ylabel('Frequency')
    plt.axvline(word_counts.mean(), color='red', linestyle='--', label=f'Mean: {word_counts.mean():.0f}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/word_count_distribution.png')
    plt.show()
    
    # Review length by sentiment
    plt.figure(figsize=(8, 6))
    positive_lengths = reviews_df[reviews_df['sentiment'] == 1]['text'].str.len()
    negative_lengths = reviews_df[reviews_df['sentiment'] == 0]['text'].str.len()
    plt.hist([positive_lengths, negative_lengths], bins=30, alpha=0.7,
             label=['Positive', 'Negative'], color=['#66b3ff', '#ff9999'])
    plt.title('Review Length by Sentiment')
    plt.xlabel('Number of Characters')
    plt.ylabel('Frequency')
    plt.axvline(positive_lengths.mean(), color='#66b3ff', linestyle='--', label=f'Positive Mean: {positive_lengths.mean():.0f}')
    plt.axvline(negative_lengths.mean(), color='#ff9999', linestyle='--', label=f'Negative Mean: {negative_lengths.mean():.0f}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/review_length_by_sentiment.png')
    plt.show()
    
    # Word count by sentiment
    plt.figure(figsize=(8, 6))
    positive_words = reviews_df[reviews_df['sentiment'] == 1]['text'].str.split().str.len()
    negative_words = reviews_df[reviews_df['sentiment'] == 0]['text'].str.split().str.len()
    plt.hist([positive_words, negative_words], bins=30, alpha=0.7,
             label=['Positive', 'Negative'], color=['#66b3ff', '#ff9999'])
    plt.title('Word Count by Sentiment')
    plt.xlabel('Number of Words')
    plt.ylabel('Frequency')
    plt.axvline(positive_words.mean(), color='#66b3ff', linestyle='--', label=f'Positive Mean: {positive_words.mean():.0f}')
    plt.axvline(negative_words.mean(), color='#ff9999', linestyle='--', label=f'Negative Mean: {negative_words.mean():.0f}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/word_count_by_sentiment.png')
    plt.show()
    
    # Dataset summary table
    plt.figure(figsize=(10, 6))
    plt.axis('tight')
    plt.axis('off')
    
    total_reviews = len(reviews_df)
    positive_reviews = sentiment_counts.get(1, 0)
    negative_reviews = sentiment_counts.get(0, 0)
    avg_length = review_lengths.mean()
    avg_words = word_counts.mean()
    
    summary_text = f"""Dataset Summary:
    
    Total Reviews: {total_reviews:,}
    Positive Reviews: {positive_reviews:,} ({positive_reviews/total_reviews*100:.1f}%)
    Negative Reviews: {negative_reviews:,} ({negative_reviews/total_reviews*100:.1f}%)
    
    Avg. Review Length: {avg_length:.0f} characters
    Avg. Word Count: {avg_words:.0f} words
    
    Min. Length: {review_lengths.min():.0f} chars
    Max. Length: {review_lengths.max():.0f} chars
    """
    
    plt.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center', family='monospace')
    plt.title('Dataset Statistics Summary')
    plt.tight_layout()
    plt.savefig('results/plots/dataset_summary.png')
    plt.show()

def plot_prediction_confidence(y_true_rnn, y_pred_rnn_raw, y_true_transformer, y_pred_transformer_raw):
    
    y_true_rnn_array = np.array(y_true_rnn)
    y_pred_rnn_array = np.array(y_pred_rnn_raw)
    y_true_transformer_array = np.array(y_true_transformer)
    y_pred_transformer_array = np.array(y_pred_transformer_raw)
    
    # RNN confidence distribution
    plt.figure(figsize=(8, 6))
    y_pred_rnn_rounded = np.round(y_pred_rnn_array)
    correct_indices = np.where(y_true_rnn_array == y_pred_rnn_rounded)[0]
    incorrect_indices = np.where(y_true_rnn_array != y_pred_rnn_rounded)[0]
    correct_rnn = y_pred_rnn_array[correct_indices].flatten()
    incorrect_rnn = y_pred_rnn_array[incorrect_indices].flatten()
    
    plt.hist([correct_rnn, incorrect_rnn], bins=20, alpha=0.7,
             label=['Correct', 'Incorrect'], color=['green', 'red'])
    plt.title('RNN Prediction Confidence')
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Frequency')
    plt.legend()
    plt.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/rnn_prediction_confidence.png')
    plt.show()
    
    # Transformer confidence distribution
    plt.figure(figsize=(8, 6))
    y_pred_transformer_rounded = np.round(y_pred_transformer_array)
    correct_indices = np.where(y_true_transformer_array == y_pred_transformer_rounded)[0]
    incorrect_indices = np.where(y_true_transformer_array != y_pred_transformer_rounded)[0]
    correct_transformer = y_pred_transformer_array[correct_indices].flatten()
    incorrect_transformer = y_pred_transformer_array[incorrect_indices].flatten()
    
    plt.hist([correct_transformer, incorrect_transformer], bins=20, alpha=0.7,
             label=['Correct', 'Incorrect'], color=['green', 'red'])
    plt.title('Transformer Prediction Confidence')
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Frequency')
    plt.legend()
    plt.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/transformer_prediction_confidence.png')
    plt.show()

def plot_error_analysis(reviews_df, y_true_rnn, y_pred_rnn, y_true_transformer, y_pred_transformer, num_examples=5):
    
    y_true_rnn = np.array(y_true_rnn)
    y_pred_rnn = np.array(y_pred_rnn)
    y_true_transformer = np.array(y_true_transformer)
    y_pred_transformer = np.array(y_pred_transformer)
    
    # Find misclassified examples
    rnn_errors = np.where(y_true_rnn != y_pred_rnn)[0]
    transformer_errors = np.where(y_true_transformer != y_pred_transformer)[0]
    both_correct = np.where((y_true_rnn == y_pred_rnn) & (y_true_transformer == y_pred_transformer))[0]
    
    # Error overlap analysis
    plt.figure(figsize=(8, 6))
    venn_data = {
        'RNN Errors': len(rnn_errors),
        'Transformer Errors': len(transformer_errors),
        'Both Errors': len(set(rnn_errors).intersection(set(transformer_errors))),
        'Both Correct': len(both_correct)
    }
    
    categories = ['Both Correct', 'RNN Only\nError', 'Transformer Only\nError', 'Both Error']
    values = [
        len(both_correct),
        len(set(rnn_errors) - set(transformer_errors)),
        len(set(transformer_errors) - set(rnn_errors)),
        len(set(rnn_errors).intersection(set(transformer_errors)))
    ]
    colors = ['green', 'orange', 'blue', 'red']
    
    plt.bar(categories, values, color=colors, alpha=0.7)
    plt.title('Error Analysis Overlap')
    plt.ylabel('Number of Samples')
    plt.grid(alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(values):
        plt.text(i, v + 0.5, str(v), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('results/plots/error_overlap_analysis.png')
    plt.show()
    
    # Error rate by confidence level
    plt.figure(figsize=(8, 6))

    plt.text(0.5, 0.5, 'Error Rate by Confidence Level\n(Raw predictions needed)',
             ha='center', va='center', transform=plt.gca().transAxes)
    plt.title('Error Rate by Confidence')
    plt.tight_layout()
    plt.savefig('results/plots/error_rate_by_confidence.png')
    plt.show()
    
    # Sample misclassified reviews (RNN)
    plt.figure(figsize=(10, 8))
    plt.axis('tight')
    plt.axis('off')
    
    if len(rnn_errors) > 0:
        sample_indices = np.random.choice(rnn_errors, min(num_examples, len(rnn_errors)), replace=False)
        error_text = "RNN Misclassified Examples:\n\n"
        for i, idx in enumerate(sample_indices):
            actual = "Positive" if y_true_rnn[idx] == 1 else "Negative"
            predicted = "Positive" if y_pred_rnn[idx] == 1 else "Negative"
            text = reviews_df.iloc[idx]['text'][:100] + "..." if len(reviews_df.iloc[idx]['text']) > 100 else reviews_df.iloc[idx]['text']
            error_text += f"{i+1}. Actual: {actual}, Predicted: {predicted}\n"
            error_text += f"   Text: {text}\n\n"
        
        plt.text(0.05, 0.95, error_text, fontsize=8, verticalalignment='top', family='monospace', wrap=True)
    else:
        plt.text(0.5, 0.5, 'No RNN errors found!', ha='center', va='center')
    
    plt.title('RNN Error Examples')
    plt.tight_layout()
    plt.savefig('results/plots/rnn_error_examples.png')
    plt.show()
    
    # Sample misclassified reviews (Transformer)
    plt.figure(figsize=(10, 8))
    plt.axis('tight')
    plt.axis('off')
    
    if len(transformer_errors) > 0:
        sample_indices = np.random.choice(transformer_errors, min(num_examples, len(transformer_errors)), replace=False)
        error_text = "Transformer Misclassified Examples:\n\n"
        for i, idx in enumerate(sample_indices):
            actual = "Positive" if y_true_transformer[idx] == 1 else "Negative"
            predicted = "Positive" if y_pred_transformer[idx] == 1 else "Negative"
            text = reviews_df.iloc[idx]['text'][:100] + "..." if len(reviews_df.iloc[idx]['text']) > 100 else reviews_df.iloc[idx]['text']
            error_text += f"{i+1}. Actual: {actual}, Predicted: {predicted}\n"
            error_text += f"   Text: {text}\n\n"
        
        plt.text(0.05, 0.95, error_text, fontsize=8, verticalalignment='top', family='monospace', wrap=True)
    else:
        plt.text(0.5, 0.5, 'No Transformer errors found!', ha='center', va='center')
    
    plt.title('Transformer Error Examples')
    plt.tight_layout()
    plt.savefig('results/plots/transformer_error_examples.png')
    plt.show()

def plot_training_time_comparison(rnn_time, transformer_time):
    plt.figure(figsize=(10, 6))
    
    models = ['RNN', 'Transformer']
    times = [rnn_time, transformer_time]
    colors = ['#3498db', '#e74c3c']
    
    bars = plt.bar(models, times, color=colors, alpha=0.7)
    
    # Add value labels on bars
    for bar, time in zip(bars, times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:.2f}s', ha='center', va='bottom')
    
    plt.title('Training Time Comparison')
    plt.ylabel('Training Time (seconds)')
    plt.xlabel('Model')
    
    # Add efficiency comparison
    if rnn_time > 0 and transformer_time > 0:
        efficiency = rnn_time / transformer_time if transformer_time < rnn_time else transformer_time / rnn_time
        faster_model = "Transformer" if transformer_time < rnn_time else "RNN"
        plt.text(0.5, 0.95, f'{faster_model} is {efficiency:.2f}x faster',
                ha='center', va='top', transform=plt.gca().transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('results/plots/training_time_comparison.png')
    plt.show()

def plot_word_frequency_analysis(reviews_df, top_n=20):
    from collections import Counter
    import re
    
    # Preprocess text for word analysis
    positive_texts = reviews_df[reviews_df['sentiment'] == 1]['text'].str.lower()
    negative_texts = reviews_df[reviews_df['sentiment'] == 0]['text'].str.lower()
    
    # Extract words (simple tokenization)
    def extract_words(texts):
        words = []
        for text in texts:
            words.extend(re.findall(r'\b[a-z]+\b', text))
        return words
    
    positive_words = extract_words(positive_texts)
    negative_words = extract_words(negative_texts)
    
    # Get common words to exclude
    all_words = positive_words + negative_words
    word_counts = Counter(all_words)
    common_words = set([word for word, count in word_counts.most_common(50)])
    
    # Filter out common words and get top words for each sentiment
    positive_filtered = [word for word in positive_words if word not in common_words]
    negative_filtered = [word for word in negative_words if word not in common_words]
    
    positive_top = Counter(positive_filtered).most_common(top_n)
    negative_top = Counter(negative_filtered).most_common(top_n)
    
    # Top positive words
    plt.figure(figsize=(8, 6))
    pos_words, pos_counts = zip(*positive_top)
    plt.barh(range(len(pos_words)), pos_counts, color='green', alpha=0.7)
    plt.yticks(range(len(pos_words)), pos_words)
    plt.title(f'Top {top_n} Words in Positive Reviews')
    plt.xlabel('Frequency')
    plt.gca().invert_yaxis()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/top_positive_words.png')
    plt.show()
    
    # Top negative words
    plt.figure(figsize=(8, 6))
    neg_words, neg_counts = zip(*negative_top)
    plt.barh(range(len(neg_words)), neg_counts, color='red', alpha=0.7)
    plt.yticks(range(len(neg_words)), neg_words)
    plt.title(f'Top {top_n} Words in Negative Reviews')
    plt.xlabel('Frequency')
    plt.gca().invert_yaxis()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/top_negative_words.png')
    plt.show()
    
    # Word frequency comparison
    plt.figure(figsize=(10, 6))
    positive_counter = Counter(positive_filtered)
    negative_counter = Counter(negative_filtered)
    
    common_sentiment_words = set(positive_counter.keys()).intersection(set(negative_counter.keys()))
    common_sentiment_words = sorted(common_sentiment_words,
                                 key=lambda x: positive_counter[x] + negative_counter[x],
                                 reverse=True)[:top_n]
    
    comparison_words = list(common_sentiment_words)
    pos_freqs = [positive_counter[word] for word in comparison_words]
    neg_freqs = [negative_counter[word] for word in comparison_words]
    
    x = range(len(comparison_words))
    width = 0.35
    
    plt.bar([i - width/2 for i in x], pos_freqs, width, label='Positive', color='green', alpha=0.7)
    plt.bar([i + width/2 for i in x], neg_freqs, width, label='Negative', color='red', alpha=0.7)
    plt.xticks(x, comparison_words, rotation=45, ha='right')
    plt.title('Word Frequency Comparison')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/word_frequency_comparison.png')
    plt.show()
    
    # Sentiment-specific words
    plt.figure(figsize=(8, 6))
    
    sentiment_specific = []
    for word in list(positive_counter.keys())[:100]:
        pos_count = positive_counter[word]
        neg_count = negative_counter.get(word, 0)
        if pos_count > 5 and neg_count > 0: 
            ratio = pos_count / neg_count
            if ratio > 3: 
                sentiment_specific.append((word, ratio, 'positive'))
    
    for word in list(negative_counter.keys())[:100]:
        pos_count = positive_counter.get(word, 0)
        neg_count = negative_counter[word]
        if neg_count > 5 and pos_count > 0:
            ratio = neg_count / pos_count
            if ratio > 3:
                sentiment_specific.append((word, ratio, 'negative'))
    
    sentiment_specific.sort(key=lambda x: x[1], reverse=True)
    top_specific = sentiment_specific[:top_n]
    
    if top_specific:
        words, ratios, sentiments = zip(*top_specific)
        colors = ['green' if s == 'positive' else 'red' for s in sentiments]
        plt.barh(range(len(words)), ratios, color=colors, alpha=0.7)
        plt.yticks(range(len(words)), words)
        plt.title(f'Top {top_n} Sentiment-Specific Words')
        plt.xlabel('Frequency Ratio')
        plt.gca().invert_yaxis()
        plt.grid(alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No sentiment-specific words found', ha='center', va='center')
        plt.title('Sentiment-Specific Words')
    
    plt.tight_layout()
    plt.savefig('results/plots/sentiment_specific_words.png')
    plt.show()