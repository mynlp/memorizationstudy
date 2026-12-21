"""Train a token-level memorization predictor.

Input: the LM's hidden states over context + continuation and the entropy at each
continuation token. Target: for every continuation token, whether the LM reproduced
the true token (1) or not (0).

Reads the per-score-bucket tensors in ``cross_remembered/`` (see README) and writes the
train/test split to ``train_cache/`` / ``test_cache/``, the best model to
``saved_models/`` and the metrics to ``prediction_result/``.
"""
import argparse
import os
import random

import torch
import torch.nn as nn
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm

from memstudy.models import build_predictor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def format_example(example):
    tokens, labels, embeddings, prediction, entropy = (example['token'], example['label'], example["embedding"],
                                                       example["prediction"], example["entropy"])
    return {'input_ids': tokens, 'labels': labels, 'embedding': embeddings, 'prediction': prediction,
            'entropy': entropy}


def collate(data):
    """Rebuild batch tensors from the column-wise lists a datasets-backed DataLoader yields."""
    embedding = torch.stack([torch.stack(x, dim=1) for x in data["embedding"]], dim=1)
    entropy = torch.stack([x for x in data["entropy"]], dim=1)
    prediction = torch.stack([x for x in data["prediction"]], dim=1)
    return embedding, entropy, prediction


def evaluate(predictor, dataloader, loss_fn):
    """Returns (mean loss, token-level accuracy, full-sequence accuracy)."""
    predictor.eval()
    total_loss = 0
    token_data_size = 0
    row_data_size = 0
    counter = 0
    full_acc_counter = 0
    with torch.no_grad():
        for data in dataloader:
            embedding, entropy, prediction = collate(data)
            classes = predictor(embedding.float().to(device), entropy.float().to(device))
            target = prediction.type(torch.int64).to(device)
            loss = loss_fn(classes.squeeze().view(-1, 2), target.view(-1))
            row_data_size += prediction.shape[0]
            token_data_size += prediction.shape[0] * prediction.shape[1]
            classification_results = classes.squeeze().argmax(dim=2) == target
            full_acc_counter += torch.all(classification_results, dim=1).float().sum()
            counter += classification_results.float().sum()
            total_loss += loss.item()
    return total_loss / len(dataloader), counter / token_data_size, full_acc_counter / row_data_size


def cache_paths(args):
    name = f"{args.model_size}_{args.context_size}_{args.continuation_size}.arrow"
    return f"train_cache/{name}", f"test_cache/{name}"


def build_datasets(args):
    """Concatenate the per-score-bucket tensors and split them 80/20 into train/test."""
    dataset = {"token": torch.empty((0,)), "label": torch.empty((0,)), "embedding": torch.empty((0,)),
               "prediction": torch.empty((0,)), "entropy": torch.empty((0,))}
    for i in tqdm(range(args.continuation_size)):
        suffix = f"{args.context_size}_{args.continuation_size}_{i}_{args.model_size}.pt"
        local_data = torch.load(f"cross_remembered/context_tokens_{suffix}", map_location="cpu")
        local_embedding = torch.load(f"cross_remembered/embeddings_{suffix}", map_location="cpu")
        local_entropy = torch.load(f"cross_remembered/entropy_{suffix}", map_location="cpu")
        local_memorized = torch.load(f"cross_remembered/memorized_idx_{suffix}", map_location="cpu")
        dataset["token"] = torch.cat((dataset["token"], local_data))
        dataset["label"] = torch.cat((dataset["label"], torch.zeros(local_data.shape[0]) + i / args.continuation_size))
        dataset["embedding"] = torch.cat((dataset["embedding"], local_embedding))
        dataset["prediction"] = torch.cat((dataset["prediction"], local_memorized))
        dataset["entropy"] = torch.cat((dataset["entropy"], local_entropy))
    print("data load finished")
    splited_dataset = Dataset.from_dict(dataset).train_test_split(test_size=0.2)
    print("split finished")
    train_cache, test_cache = cache_paths(args)
    os.makedirs("train_cache", exist_ok=True)
    os.makedirs("test_cache", exist_ok=True)
    train_dataset = splited_dataset['train'].map(format_example, batched=True, cache_file_name=train_cache)
    test_dataset = splited_dataset['test'].map(format_example, batched=True, cache_file_name=test_cache)
    return train_dataset, test_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_size", type=str, default="70m")
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=16)
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epoch", type=int, default=30)
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--load_cache", action="store_true",
                        help="reuse the train/test split cached by a previous run")
    parser.add_argument("--model_type", type=str, default="transformer", choices=["transformer", "lstm"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    print(args)

    random.seed(args.seed)
    num_gpus = torch.cuda.device_count()
    print("Number of available GPUs: ", num_gpus)

    if args.load_cache:
        train_cache, test_cache = cache_paths(args)
        train_dataset = Dataset.from_file(train_cache)
        test_dataset = Dataset.from_file(test_cache)
    else:
        train_dataset, test_dataset = build_datasets(args)
    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=args.batch_size)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size)

    predictor = build_predictor(args.model_type, args.model_size, args.hidden_size)
    if num_gpus > 1:
        predictor = nn.DataParallel(predictor)
    predictor.to(device)
    loss_fn = nn.NLLLoss()
    optimizer = torch.optim.Adam(predictor.parameters(), lr=args.lr)

    os.makedirs("prediction_result", exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)
    best_accuracy = 0
    best_full_accuracy = 0
    best_model_state = None
    accumulated_loss = 0
    early_stop_counter = 0
    prev_accuracy = 0
    with open(f"prediction_result/{args.model_size}_{args.context_size}_{args.continuation_size}.txt", "w") as f:
        for _ in range(args.epoch):
            if early_stop_counter >= 5:  # Stop training if accuracy has decreased 5 times in a row
                print("Early stopping")
                break
            predictor.train()
            for i, data in tqdm(enumerate(train_dataloader)):
                predictor.zero_grad()
                embedding, entropy, prediction = collate(data)
                classes = predictor(embedding.float().to(device), entropy.float().to(device))
                loss = loss_fn(classes.squeeze().view(-1, 2), prediction.type(torch.int64).view(-1).to(device))
                loss.backward()
                accumulated_loss += loss.item()
                optimizer.step()
                if i % 100 == 0:
                    print(f'Loss: {accumulated_loss / 100:.4f}')
                    accumulated_loss = 0
            validation_loss, accuracy, full_acc = evaluate(predictor, test_dataloader, loss_fn)
            for line in (f'Validation Loss: {validation_loss:.4f}', f'Accuracy: {accuracy:.4f}',
                         f'Full Accuracy: {full_acc:.4f}'):
                print(line)
                f.write(line + '\n')
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_full_accuracy = full_acc
                best_model_state = predictor.state_dict()
                early_stop_counter = 0
            elif accuracy < prev_accuracy:
                early_stop_counter += 1  # Increase counter if accuracy decreased
            prev_accuracy = accuracy
        for line in (f'Best Accuracy: {best_accuracy:.4f}', f'Best Full Accuracy: {best_full_accuracy:.4f}'):
            print(line)
            f.write(line + '\n')
    torch.save(best_model_state,
               f"saved_models/predictor_{args.model_size}_{args.model_type}_{args.context_size}_{args.continuation_size}.pt")


if __name__ == '__main__':
    main()
