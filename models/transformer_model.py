import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, PreTrainedModel

class TransformerSentiment(PreTrainedModel):
    def __init__(self, model_name, num_labels=1, dropout=0.3):
        config = AutoConfig.from_pretrained(model_name)
        super().__init__(config)
        
        self.transformer = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        
        hidden_size = self.transformer.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels)
        )
        
        self.attention_pooling = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Tanh()
        )
        
        self.num_labels = num_labels
        
    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        
        attention_weights = self.attention_pooling(last_hidden_state)
        attention_weights = torch.softmax(attention_weights, dim=1)
        
        pooled_output = torch.sum(last_hidden_state * attention_weights, dim=1)
        
        cls_output = last_hidden_state[:, 0]
        
        combined_output = pooled_output + cls_output
        
        output = self.dropout(combined_output)
        logits = self.classifier(output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            if labels.dtype == torch.long:
                labels = labels.float()
            loss = loss_fct(logits.view(-1), labels.view(-1))
        
        return {"loss": loss, "logits": logits}
