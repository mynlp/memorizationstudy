"""Embedding drift across memorization scores during decoding.

Sequences are grouped by memorization score k/continuation_size (k = 0..continuation_size).
At each decoding step, the mean embedding of every group is compared with the others
(cosine similarity, Euclidean distance, UMAP projection), and the distance of each
group's sentence embedding to the half-memorized group is tracked across steps.
"""
import argparse
import os
import random

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from tqdm import tqdm
from umap import UMAP

from memstudy.utils import embedding_obtain, enable_generation_outputs, load_pile, model_load, scores_path


def pairwise_table(embeddings, names, fn):
    table = pd.DataFrame(index=names, columns=names)
    for i in range(len(embeddings)):
        for j in range(i, len(embeddings)):
            value = fn(embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0))
            table.loc[names[i], names[j]] = value
            table.loc[names[j], names[i]] = value
    return table.astype(float)


def analyse_model(model_size, mmap_ds, args):
    context, continuation = args.context_size, args.continuation_size
    model = enable_generation_outputs(model_load(model_size, args.checkpoint, half=True))
    colors = cm.rainbow(np.linspace(0, 1, continuation + 1))

    df = pd.read_csv(scores_path(f"{model_size}-deduped-v0", context, continuation, args.checkpoint), index_col=0)
    # one group of sequence indices per memorization score k / continuation
    idx = [df[df['score'] == key / continuation]["idx"].tolist() for key in range(continuation + 1)]

    generations = []
    for memorized_idx in tqdm(idx):
        generation, _ = embedding_obtain(mmap_ds, model, random.sample(memorized_idx, args.num_points),
                                         context, continuation)
        generations.append(generation)

    # last-layer hidden states of the context tokens
    context_embeddings = [generation["hidden_states"][0][-1] for generation in generations]

    names = [f"{i}" for i in range(continuation + 1)]
    distance_list = {i: [] for i in range(continuation + 1)}
    for token in range(2, continuation + 1):
        # last-layer hidden states of the continuation tokens decoded so far: (batch, token - 1, hidden)
        predicted_embeddings = []
        for generation in generations:
            stacked = torch.stack([x[-1] for x in generation["hidden_states"][1:token]]).squeeze()
            predicted_embeddings.append(stacked.transpose(0, 1) if token != 2 else stacked.unsqueeze(dim=1))

        # distance of each group's sentence embedding to the half-memorized group
        averaged_embedding = [torch.concat((context_embedding, predicted_embedding), dim=1).mean(0).mean(0)
                              for context_embedding, predicted_embedding in zip(context_embeddings, predicted_embeddings)]
        for i in range(continuation + 1):
            distance = torch.dist(averaged_embedding[int(continuation / 2)], averaged_embedding[i])
            distance_list[i].append(float(distance))

        # mean embedding of the most recently decoded token, per group
        embeddings = [embedding.mean(0)[token - 2] for embedding in predicted_embeddings]

        fig, axs = plt.subplots(1, 2, figsize=(18, 9))
        similarities = pairwise_table(embeddings, names, lambda a, b: F.cosine_similarity(a, b).item())
        sns.heatmap(similarities, annot=True, fmt=".3f", annot_kws={"size": 7},
                    square=True, cmap='hot', xticklabels=True, yticklabels=True, ax=axs[0])
        axs[0].set_title(f'Embedding Similarities_{token}')

        distances = pairwise_table(embeddings, names, lambda a, b: torch.dist(a, b, p=2).item())
        sns.heatmap(distances, annot=True, fmt=".2f", annot_kws={"size": 9}, square=True,
                    cmap=sns.diverging_palette(230, 20, as_cmap=True), xticklabels=True, yticklabels=True, ax=axs[1])
        axs[1].set_title(f'Embedding Distances_{token}')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f'embedding_{model_size}_{token}.png'),
                    bbox_inches='tight', pad_inches=0)
        plt.close()

        plt.figure(figsize=(10, 8))
        all_embeddings = np.stack([embedding.cpu().numpy() for embedding in embeddings], axis=0)
        projected = UMAP(n_components=2, random_state=42).fit_transform(all_embeddings)
        plt.xlim(-20, 20)
        plt.ylim(-20, 20)
        for i in range(continuation + 1):
            plt.scatter(projected[i, 0], projected[i, 1], color=colors[i], label=f'{i}')
        plt.title('UMAP Visualization')
        plt.legend()
        plt.savefig(os.path.join(args.output_dir, f'embedding_drift_{model_size}_step_{token}_UMAP.png'))
        plt.close()

    print("distance across steps:")
    for i in range(continuation + 1):
        print(f"Distance between half and {i}: {distance_list[i]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_sizes", nargs="+", default=["410m", "2.8b", "12b"])
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=16)
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--num_points", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="embedding_figure")
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    mmap_ds = load_pile()
    for model_size in args.model_sizes:
        print(model_size)
        analyse_model(model_size, mmap_ds, args)


if __name__ == '__main__':
    main()
