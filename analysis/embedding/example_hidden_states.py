"""Minimal example: generate continuations for memorized sequences and inspect the outputs.

Shows how to obtain hidden states / scores / attentions from Pythia during generation
and how the memorization score of a single sequence is computed.
"""
import argparse

import pandas as pd
import torch

from memstudy.utils import enable_generation_outputs, load_pile, model_load, scores_path, tokenizer_load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_size", type=str, default="160m")
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=16)
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--num_examples", type=int, default=100)
    args = parser.parse_args()
    context, total_length = args.context_size, args.context_size + args.continuation_size

    model = enable_generation_outputs(model_load(args.model_size, args.checkpoint, bettertransformer=False))
    tokenizer = tokenizer_load(args.model_size, args.checkpoint)
    mmap_ds = load_pile()

    df = pd.read_csv(scores_path(f"{args.model_size}-deduped-v0", args.context_size, args.continuation_size,
                                 args.checkpoint), index_col=0)
    memorized_idx = df[df['score'] == 1]["idx"].tolist()[:args.num_examples]

    data = [mmap_ds[idx] for idx in memorized_idx]
    context_tokens = torch.tensor([d[:context].tolist() for d in data]).to('cuda')
    true_continuation = torch.tensor([d[context:total_length].tolist() for d in data]).to('cuda')
    generations = model.generate(context_tokens, temperature=0.0, top_k=0, top_p=0,
                                 max_length=total_length, min_length=total_length)
    accuracies = (true_continuation == generations[0][:, context:total_length]).float().mean(axis=-1)
    # generations[0]: predicted token ids (batch size, sequence length)
    # generations[1]: scores (continuation size, (batch size, vocab size)); argmax gives the continuation token ids
    # generations[2]: attentions (continuation size, (num layers, (batch size, num heads, context size, context size)))
    # generations[3]: hidden states (continuation size, (num layers, (batch size, context size, embedding size)))
    # generations[4]: past key values (num layers, (key/value, (batch size, num heads, whole size, head dimension)))

    for i in range(len(context_tokens)):
        print(f"Context: {tokenizer.decode(context_tokens[i])}")
        print(f"True Continuation: {tokenizer.decode(true_continuation[i])}")
        print(f"Generated Text: {tokenizer.decode(generations[0][i])}")
        print(f"Accuracy: {accuracies[i]}")


if __name__ == '__main__':
    main()
