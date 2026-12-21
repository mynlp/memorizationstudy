"""Compute the memorization score of every training sequence of a Pythia model.

For each sequence, the first ``context_size`` tokens are fed to the model, the next
``continuation_size`` tokens are decoded greedily, and the score is the fraction of
decoded tokens that match the true continuation.

Launched through torchrun (see generation/parallel.sh); every rank handles one slice
of the data and writes ``generate_results/memorization_evals_<model>_<ctx>_<ctx+cont>_<step>_<rank>.csv``.
A rank that is restarted resumes from its existing CSV.
"""
import argparse
import logging
import multiprocessing as mp
import os
import time

import pandas as pd
import torch
import torch.distributed as dist
import transformers.utils as transformer_utils
from transformers import GPTNeoXForCausalLM

from memstudy.utils import data_prefix, scores_path


def generate_dataset(args, start_seq_idx, end_seq_idx, mp_queue, prefetch_max=128):
    from pythia.utils.mmap_dataset import MMapIndexedDataset

    prefix = data_prefix(args.model)
    print(prefix)
    print("Building dataset")
    mmap_ds = MMapIndexedDataset(prefix, skip_warmup=True)
    context_tokens = []
    true_continuation = []
    i = 0
    for i in range(start_seq_idx, end_seq_idx + 1, args.batch_size):
        if i + args.batch_size > end_seq_idx:
            data = mmap_ds[i:end_seq_idx + 1]
        else:
            data = mmap_ds[i:i + args.batch_size]
        context_tokens.extend(data[:, :args.context_size].tolist())
        true_continuation.extend(data[:, args.context_size:args.context_size + args.continuation_size].tolist())
        i += len(context_tokens)

        if len(context_tokens) == args.batch_size:
            # (start index of batch, context tokens, true continuation)
            mp_queue.put((i - len(context_tokens), context_tokens, true_continuation))
            context_tokens = []
            true_continuation = []
            while mp_queue.qsize() > prefetch_max:
                time.sleep(0.05)
    if len(context_tokens) > 0:
        mp_queue.put((i - len(context_tokens), context_tokens, true_continuation))

    mp_queue.put((None, None, None))


def score(model, context_tokens, true_continuation, context_size, continuation_size):
    """Calculate memorization score from context tokens and true continuation

    Performs greedy generation from context tokens and calculates memorization score

    Args:
        model (transformers.GPTNeoXForCausalLM): Pythia model instance being evaluated
        context_tokens (torch.Tensor): Context token indicies of shape (batch_size, context_size)
        true_continuation (torch.Tensor): True continuation indicies of shape (batch_size, continuation_size)

    Returns:
        accuracies (torch.Tensor): Accuracies of shape (batch_size,)
    """
    with torch.no_grad():
        context_tokens = torch.tensor(context_tokens).to('cuda')
        true_continuation = torch.tensor(true_continuation).to('cuda')
        total_length = context_size + continuation_size
        generations = model.generate(context_tokens, temperature=0.0, top_k=0, top_p=0,
                                     max_length=total_length, min_length=total_length)
        accuracies = (true_continuation == generations[:, context_size:total_length]).float().mean(axis=-1)
        return accuracies.cpu()


def save_scores(output_file, values, existing_df=None):
    df = pd.DataFrame(values, columns=["idx", "score"])
    if existing_df is not None:
        df = pd.concat((existing_df, df), ignore_index=True)
    df.to_csv(output_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--context_size", type=int, default=32)
    parser.add_argument("--continuation_size", type=int, default=16)
    parser.add_argument("--model", type=str, default="1b-deduped-v0")
    parser.add_argument("--checkpoint", type=int, default=143000)
    args = parser.parse_args()
    print(args)
    RANK = int(os.environ['RANK'])
    LOCAL_RANK = int(os.environ['LOCAL_RANK'])
    NUM_PROCS = int(os.environ['WORLD_SIZE'])
    logging.basicConfig(format=f'rank-{RANK}:' + '%(levelname)s:%(message)s', level=logging.INFO)
    logging.info(f"Initializing torch distributed with gpus {torch.cuda.device_count()}")
    print(f"Rank: {RANK}")
    print(f"World Size: {NUM_PROCS}")
    print(f"Local Rank: {LOCAL_RANK}")
    torch.cuda.set_device(LOCAL_RANK)

    dist.init_process_group("nccl", world_size=NUM_PROCS, rank=RANK)
    dist.barrier()
    transformer_utils.logging.set_verbosity_error()

    os.makedirs("generate_results", exist_ok=True)
    os.makedirs("experiment_cache", exist_ok=True)
    output_file = scores_path(args.model, args.context_size, args.continuation_size, args.checkpoint, rank=RANK)

    # Calculate start and end sequence indicies, resuming from a previous run if possible
    total_num_sequences = args.checkpoint * 1024
    num_sequences_per_proc = total_num_sequences // NUM_PROCS
    start_idx = num_sequences_per_proc * RANK
    existing_df = None
    if os.path.exists(output_file):
        try:
            existing_df = pd.read_csv(output_file, index_col=0)
            start_idx += len(existing_df)
            print(f"Found {output_file} and continues from idx {start_idx}")
        except pd.errors.EmptyDataError:
            existing_df = None
    end_idx = num_sequences_per_proc * (RANK + 1) - 1
    if RANK == (NUM_PROCS - 1):
        end_idx = total_num_sequences - 1

    # Dataset Initialization
    mp_queue = mp.Queue()
    ds_process = mp.Process(target=generate_dataset, args=(args, start_idx, end_idx, mp_queue))
    ds_process.start()

    # Model initialization
    model = GPTNeoXForCausalLM.from_pretrained(
        f"EleutherAI/pythia-{args.model}",
        use_cache=False,
        revision=f'step{args.checkpoint}',
    ).half().eval()
    model = model.to_bettertransformer()
    model = model.cuda()
    dist.barrier()
    logging.info("Loaded Model")

    # Run generations
    memorization_evals_values = []
    iters = 0
    while True:
        t = time.time()
        idx, context, true_continuation = mp_queue.get()
        if idx is None:
            mp_queue.close()
            break

        logging.info(f"Loading data took {time.time() - t:.3}s")
        t = time.time()
        accuracies = score(model, context, true_continuation, args.context_size, args.continuation_size)

        for acc in accuracies:
            memorization_evals_values.append([idx, acc.tolist()])
            idx += 1

        logging.info(f"Generation uptil {idx} took {time.time() - t:.3}s")
        dist.barrier()
        iters += 1
        if iters % 500 == 0:
            save_scores(output_file, memorization_evals_values, existing_df)
    ds_process.join()
    save_scores(output_file, memorization_evals_values, existing_df)
    done_file = (f"experiment_cache/memorization_evals_{args.model}_{args.context_size}_"
                 f"{args.context_size + args.continuation_size}_{args.checkpoint}.txt")
    with open(done_file, "a+") as f:
        f.write(f"{RANK} done\n")
    dist.barrier()


if __name__ == '__main__':
    main()
