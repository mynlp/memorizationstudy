"""Token-level memorization predictors.

Both models read the LM's hidden states for a full sequence (context + continuation)
plus the per-token entropy of the continuation, and output for every continuation
token the log-probability of {unmemorized, memorized}.
"""
import torch
import torch.nn as nn

# Hidden size of each Pythia model.
EMBEDDING_SIZE = {"70m": 512, "160m": 768, "410m": 1024, "1b": 2048, "2.8b": 2560, "6.9b": 4096, "12b": 5120}


class LSTMPredictor(nn.Module):
    def __init__(self, embedding_size, hidden_size, context_size=32, num_layers=3, drop_prob=0.5):
        super(LSTMPredictor, self).__init__()
        self.lstm = nn.LSTM(embedding_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=drop_prob)
        self.context_size = context_size
        self.dropout = nn.Dropout(drop_prob)
        self.linear1 = nn.Linear(hidden_size, hidden_size)
        self.relu = nn.ReLU()
        self.linear3 = nn.Linear(hidden_size + 1, 2)

    def forward(self, embeddings, entropy):
        output, _ = self.lstm(embeddings)
        output = self.linear1(output)
        output = self.relu(output)
        selected_output = output[:, self.context_size - 1:, :]
        selected_output = torch.cat((selected_output, entropy.unsqueeze(2)), dim=2)
        classes = self.linear3(selected_output)
        classes = torch.nn.functional.log_softmax(classes, dim=2)
        return classes


class TransformerPredictor(nn.Module):
    def __init__(self, embedding_size, hidden_size, context_size=32, num_layers=4, drop_prob=0.5):
        super(TransformerPredictor, self).__init__()
        transformer_layer = nn.TransformerEncoderLayer(d_model=embedding_size, nhead=8)
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=num_layers)
        self.context_size = context_size
        self.dropout = nn.Dropout(drop_prob)
        self.linear1 = nn.Linear(embedding_size, hidden_size)
        self.relu = nn.ReLU()
        self.linear3 = nn.Linear(hidden_size + 1, 2)

    def forward(self, embeddings, entropy):
        output = self.transformer(embeddings)
        output = self.linear1(output)
        output = self.relu(output)
        selected_output = output[:, self.context_size - 1:, :]
        selected_output = torch.cat((selected_output, entropy.unsqueeze(2)), dim=2)
        classes = self.linear3(selected_output)
        classes = torch.nn.functional.log_softmax(classes, dim=2)
        return classes


def build_predictor(model_type, model_size, hidden_size):
    embedding_size = EMBEDDING_SIZE[model_size]
    if model_type == "lstm":
        return LSTMPredictor(embedding_size, hidden_size)
    elif model_type == "transformer":
        return TransformerPredictor(embedding_size, hidden_size)
    raise ValueError(f"unknown model_type: {model_type}")
