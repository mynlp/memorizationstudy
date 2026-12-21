"""Inspect the predictions of a trained memorization predictor on the test split.

For every test sequence whose continuation tokens are all classified correctly (and
for those exactly half correct), writes the per-token predicted probability together
with the decoded text, and counts the fully-correct sequences per memorization score.
Requires the test cache and the saved model produced by prediction/train.py.
"""
import argparse
import os
import random

import torch
import torch.nn as nn
from datasets import Dataset
from torch.utils.data import DataLoader

from memstudy.models import build_predictor
from memstudy.utils import tokenizer_load

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(f, text):
    print(text)
    f.write(text + "\n")


def output_probability(idx, tokens, probs, tokenizer, classification_results, predicted, context_size, f):
    log(f, "\n###Begining of Sentence###\n")
    sent_token = [tokenizer.decode(token_id) for token_id in tokens[idx]]
    for sent_idx, token in enumerate(sent_token[context_size:]):
        if predicted[idx][sent_idx] == 1:
            log(f, f"Memorized Probability of token {token} at {idx}:{probs[idx][sent_idx][1]}")
            if classification_results[idx][sent_idx] == 0:
                log(f, "The actual label should be unmemorized")
        else:
            log(f, f"Unmemorized Probability of token {token} at {idx}:{probs[idx][sent_idx][0]}")
            if classification_results[idx][sent_idx] == 0:
                log(f, "The actual label should be memorized")
    log(f, tokenizer.decode(tokens[idx]))
    print("\n###End of Sentence###\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_size", type=str, default="6.9b")
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=16)
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--model_type", type=str, default="transformer", choices=["transformer", "lstm"])
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()
    print(args)

    random.seed(args.seed)
    tokenizer = tokenizer_load(args.model_size, args.checkpoint)
    print("Number of available GPUs: ", torch.cuda.device_count())

    test_dataset = Dataset.from_file(
        f"test_cache/{args.model_size}_{args.context_size}_{args.continuation_size}.arrow")
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size)

    predictor = build_predictor(args.model_type, args.model_size, args.hidden_size)
    if torch.cuda.device_count() >= 1:
        predictor = nn.DataParallel(predictor)
    predictor.load_state_dict(torch.load(
        f"saved_models/predictor_{args.model_size}_{args.model_type}_{args.context_size}_{args.continuation_size}.pt",
        map_location=device))
    predictor = predictor.to(device)
    predictor.eval()

    # memorization score -> number of sequences whose tokens were all classified correctly
    memorized_dict = {}
    os.makedirs("prediction_result", exist_ok=True)
    with open(f"prediction_result/visualization_{args.model_size}.txt", "w") as f, torch.no_grad():
        for data in test_dataloader:
            embedding = torch.stack([torch.stack(x, dim=1) for x in data["embedding"]], dim=1)
            tokens = torch.stack([x for x in data["token"]], dim=1)
            entropy = torch.stack([x for x in data["entropy"]], dim=1)
            prediction = torch.stack([x for x in data["prediction"]], dim=1)
            classes = predictor(embedding.float().to(device), entropy.float().to(device))
            probs = torch.exp(classes)
            predicted = classes.squeeze().argmax(dim=2)
            classification_results = predicted == prediction.type(torch.int64).to(device)
            mem_score = prediction.sum(dim=1) / args.continuation_size
            for idx, score in enumerate(classification_results.sum(dim=1) / args.continuation_size):
                if score == 1:
                    log(f, "Prediction Score: 1")
                    log(f, f"Memorization Score:{mem_score[idx]}")
                    key = mem_score[idx].item()
                    memorized_dict[key] = memorized_dict.get(key, 0) + 1
                    output_probability(idx, tokens, probs, tokenizer, classification_results, predicted,
                                       args.context_size, f)
                elif score == 0.5:
                    log(f, "Prediction Score: 0.5")
                    log(f, f"Memorization Score:{mem_score[idx]}")
                    output_probability(idx, tokens, probs, tokenizer, classification_results, predicted,
                                       args.context_size, f)
    print(memorized_dict)


if __name__ == '__main__':
    main()
