"""How memorization scores of the same sequences move between model sizes.

Scores are bucketed into five levels and, for each pair of models, the conditional
distribution P(level in model B | level in model A) is computed in both directions
(small -> large and large -> small). The matrices are printed and saved as CSV.
"""
import argparse
import os

import pandas as pd

from memstudy.utils import scores_path

SCORE_LABELS = ['very low', 'low', 'medium', 'high', 'very high']


def redefine_score(score):
    if score <= 0.2:
        return 'very low'
    elif score <= 0.4:
        return 'low'
    elif score <= 0.6:
        return 'medium'
    elif score <= 0.8:
        return 'high'
    else:
        return 'very high'


def load_levels(model_size, context, continuation, checkpoint):
    df = pd.read_csv(scores_path(f"{model_size}-deduped-v0", context, continuation, checkpoint), index_col=0)
    df['score'] = df['score'].apply(redefine_score)
    return df[['idx', 'score']]


def transition_probabilities(df_from, df_to):
    """P(level in df_to | level in df_from); rows are the source model's levels."""
    merged = pd.merge(df_from, df_to, on='idx', suffixes=('_from', '_to'))
    counts = pd.crosstab(merged['score_from'], merged['score_to'])
    counts = counts.reindex(index=SCORE_LABELS, columns=SCORE_LABELS, fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0).fillna(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_sizes", nargs="+", default=["410m", "2.8b", "12b"],
                        help="model sizes ordered from small to large; adjacent pairs are compared")
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=16)
    parser.add_argument("--checkpoint", type=int, default=143000)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    levels = {size: load_levels(size, args.context_size, args.continuation_size, args.checkpoint)
              for size in args.model_sizes}
    for small, large in zip(args.model_sizes[:-1], args.model_sizes[1:]):
        for src, dst in [(small, large), (large, small)]:
            matrix = transition_probabilities(levels[src], levels[dst])
            print(f"\nTransition matrix {src} -> {dst} (rows: {src}, columns: {dst})")
            print(matrix.round(3))
            matrix.to_csv(os.path.join(args.output_dir, f"transition_matrix_{src}_to_{dst}.csv"))


if __name__ == '__main__':
    main()
