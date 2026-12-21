"""Merge the per-rank score CSVs written by distributed_generate.py into one file.

Only merges once every rank has reported "done" in experiment_cache/.
"""
from argparse import ArgumentParser

import pandas as pd

from memstudy.utils import scores_path


def main():
    parser = ArgumentParser()
    parser.add_argument("--model_name", type=str, default="160m-deduped-v0")
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--rank_size", type=int, default=64)
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=48)
    args = parser.parse_args()

    finished = {rank: False for rank in range(args.rank_size)}
    done_file = (f"experiment_cache/memorization_evals_{args.model_name}_{args.context_size}_"
                 f"{args.context_size + args.continuation_size}_{args.checkpoint}.txt")
    with open(done_file, "r") as f:
        for line in f:
            rank_idx, _ = line.split()
            finished[int(rank_idx)] = True
    if not all(finished.values()):
        missing = [rank for rank, done in finished.items() if not done]
        print(f"Ranks not finished yet, nothing merged: {missing}")
        return

    result = []
    for rank in range(args.rank_size):
        print(f"Loading csv file idx {rank}...")
        df = pd.read_csv(scores_path(args.model_name, args.context_size, args.continuation_size,
                                     args.checkpoint, rank=rank), index_col=0)
        print(len(df))
        result.append(df)
    result = pd.concat(result, ignore_index=True)
    result.to_csv(scores_path(args.model_name, args.context_size, args.continuation_size, args.checkpoint))


if __name__ == '__main__':
    main()
