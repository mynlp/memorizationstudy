"""t-SNE of sentence embeddings as decoding proceeds.

For memorized / unmemorized / half-memorized sequences, the sentence embedding after
decoding the first ``token`` continuation tokens is the average of the mean context
embedding and the mean embedding of the tokens decoded so far.
"""
import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

from memstudy.utils import embedding_obtain, enable_generation_outputs, load_pile, model_load, scores_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_size", type=str, default="70m")
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=16)
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--num_points", type=int, default=20000)
    parser.add_argument("--first_step", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="embedding_figure")
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    model = enable_generation_outputs(model_load(args.model_size, args.checkpoint, bettertransformer=False))
    mmap_ds = load_pile()

    df = pd.read_csv(scores_path(f"{args.model_size}-deduped-v0", args.context_size, args.continuation_size,
                                 args.checkpoint), index_col=0)
    groups = {
        "memorized": df[df['score'] == 1]["idx"].tolist(),
        "unmemorized": df[df['score'] == 0]["idx"].tolist(),
        "half memorized": df[df['score'] == 0.5]["idx"].tolist(),
    }
    colors = {"memorized": "blue", "unmemorized": "red", "half memorized": "green"}
    num_points = args.num_points

    generations = {}
    for name, idx_list in groups.items():
        generations[name], _ = embedding_obtain(mmap_ds, model, random.sample(idx_list, num_points),
                                                args.context_size, args.continuation_size)
    # mean last-layer embedding of the context tokens
    context_embeddings = {name: gen.hidden_states[0][-1].mean(1).squeeze() for name, gen in generations.items()}

    for token in range(args.first_step, args.continuation_size + 1):
        embeddings = []
        for name, gen in generations.items():
            decoded = torch.stack([x[-1] for x in gen.hidden_states[1:token]]).mean(0).squeeze()
            embeddings.append(torch.stack((context_embeddings[name], decoded)).mean(0).squeeze().cpu().numpy())
        data_tsne = TSNE(n_components=3, random_state=42).fit_transform(np.vstack(embeddings))

        plt.figure(figsize=(8, 6))
        for i, name in enumerate(groups):
            points = data_tsne[i * num_points:(i + 1) * num_points]
            plt.scatter(points[:, 0], points[:, 1], color=colors[name], label=name)
        plt.title('t-SNE Visualization')
        plt.legend()
        plt.savefig(os.path.join(args.output_dir, f'tsne_visualization_{num_points}_dynamics_{token}.png'))
        plt.close()


if __name__ == '__main__':
    main()
