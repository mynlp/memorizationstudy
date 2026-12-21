"""t-SNE of sentence embeddings for memorized / unmemorized / half-memorized sequences."""
import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

from memstudy.utils import embedding_obtain, enable_generation_outputs, load_pile, model_load, scores_path

STRATEGIES = ["last_hidden_state", "context_embedding", "mean_hidden_state", "max_hidden_state"]


def sentence_embedding(generations, strategy):
    """Reduce the generation hidden states (last layer) to one vector per sequence."""
    hidden_states = generations.hidden_states
    if strategy == "last_hidden_state":
        # last layer of the last decoding step
        embedding = hidden_states[-1][-1]
    elif strategy == "context_embedding":
        # mean over the context tokens
        embedding = hidden_states[0][-1].mean(1)
    elif strategy == "mean_hidden_state":
        # mean pooling over all continuation tokens
        embedding = torch.stack([x[-1] for x in hidden_states[1:]]).mean(0)
    elif strategy == "max_hidden_state":
        # max pooling over all continuation tokens
        embedding = torch.stack([x[-1] for x in hidden_states[1:]]).max(0)[0]
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    return embedding.squeeze().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_size", type=str, default="70m")
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=32)
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--strategy", type=str, default="mean_hidden_state", choices=STRATEGIES)
    parser.add_argument("--num_points", type=int, nargs="+", default=[100, 200, 300, 400, 500])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="embedding_figure")
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    model = enable_generation_outputs(model_load(args.model_size, args.checkpoint, half=True))
    mmap_ds = load_pile()

    df = pd.read_csv(scores_path(f"{args.model_size}-deduped-v0", args.context_size, args.continuation_size,
                                 args.checkpoint), index_col=0)
    groups = {
        "memorized": df[df['score'] == 1]["idx"].tolist(),
        "unmemorized": df[df['score'] == 0]["idx"].tolist(),
        "half memorized": df[df['score'] == 0.5]["idx"].tolist(),
    }
    colors = {"memorized": "blue", "unmemorized": "red", "half memorized": "green"}

    for num_points in args.num_points:
        embeddings = []
        for idx_list in groups.values():
            generations, _ = embedding_obtain(mmap_ds, model, random.sample(idx_list, num_points),
                                              args.context_size, args.continuation_size)
            embeddings.append(sentence_embedding(generations, args.strategy))
        data_tsne = TSNE(n_components=3, random_state=42).fit_transform(np.vstack(embeddings))

        plt.figure(figsize=(8, 6))
        for i, name in enumerate(groups):
            points = data_tsne[i * num_points:(i + 1) * num_points]
            plt.scatter(points[:, 0], points[:, 1], color=colors[name], label=name)
        plt.title('t-SNE Visualization')
        plt.legend()
        plt.savefig(os.path.join(
            args.output_dir,
            f'tsne_visualization_{num_points}_{args.strategy}_{args.model_size}_{args.context_size}_'
            f'{args.context_size + args.continuation_size}.png'))
        plt.close()


if __name__ == '__main__':
    main()
