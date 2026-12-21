"""Shared helpers: model/data loading and generation with hidden states or entropy."""
import pandas as pd
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

DEDUPED_DATA = "deduped_merge/document.bin"
UNDEDUPED_DATA = "undeduped_merge/document.bin"


def data_prefix(model_name):
    """Path of the merged Pile memmap that matches a Pythia model name."""
    return DEDUPED_DATA if "deduped" in model_name else UNDEDUPED_DATA


def load_pile(model_name="deduped"):
    """Open the tokenized Pile training data as a memory-mapped dataset."""
    # Imported lazily so that scripts which do not touch the data can run
    # without the pythia repository being present.
    from pythia.utils.mmap_dataset import MMapIndexedDataset

    prefix = data_prefix(model_name)
    print(f"Building dataset from {prefix}")
    return MMapIndexedDataset(prefix, skip_warmup=True)


def scores_path(model, context_size, continuation_size, checkpoint=143000, rank=None):
    """Path of a memorization-score CSV written by generation/distributed_generate.py.

    ``model`` is the full Pythia suffix, e.g. ``70m-deduped-v0``.
    """
    name = f"memorization_evals_{model}_{context_size}_{context_size + continuation_size}_{checkpoint}"
    if rank is not None:
        name += f"_{rank}"
    return f"generate_results/{name}.csv"


def model_load(model_size, checkpoint=143000, half=False, bettertransformer=True):
    """Load a deduped Pythia checkpoint on GPU in eval mode."""
    model = GPTNeoXForCausalLM.from_pretrained(
        f"EleutherAI/pythia-{model_size}-deduped-v0",
        revision=f"step{checkpoint}",
        cache_dir=f"./pythia-{model_size}-deduped/step{checkpoint}",
    )
    if half:
        model = model.half()
    model = model.eval()
    if bettertransformer:
        model = model.to_bettertransformer()
    return model.cuda()


def tokenizer_load(model_size, checkpoint=143000):
    return AutoTokenizer.from_pretrained(
        f"EleutherAI/pythia-{model_size}-deduped-v0",
        revision=f"step{checkpoint}",
        cache_dir=f"./pythia-{model_size}-deduped/step{checkpoint}",
    )


def enable_generation_outputs(model):
    """Make ``model.generate`` return hidden states, attentions and scores."""
    model.generation_config.pad_token_id = model.generation_config.eos_token_id
    model.generation_config.output_hidden_states = True
    model.generation_config.output_attentions = True
    model.generation_config.output_scores = True
    model.generation_config.return_dict_in_generate = True
    return model


def read_csv(addr):
    return pd.read_csv(addr)


def to_cpu(data):
    if isinstance(data, dict):
        return {k: to_cpu(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [to_cpu(v) for v in data]
    elif isinstance(data, tuple):
        return tuple(to_cpu(v) for v in data)
    elif isinstance(data, torch.Tensor):
        return data.cpu()
    else:
        return data


def _split_batch(dataset, idx_list, context_size, continuation_size):
    """Collect (context, true continuation) token lists for the given sequence indices."""
    batched_context_tokens = []
    batched_true_continuation = []
    for idx in idx_list:
        data = dataset[idx]
        batched_context_tokens.append(data[:context_size].tolist())
        batched_true_continuation.append(data[context_size:context_size + continuation_size].tolist())
    return batched_context_tokens, batched_true_continuation


def embedding_obtain(dataset, model, idx_list, context_size, continuation_size):
    """Greedy-decode the continuation of each sequence and return the generation outputs.

    ``model`` must have been prepared with :func:`enable_generation_outputs`.

    Returns:
        [generations, accuracies]: the ``generate`` output (moved to CPU, including
        hidden states) and the per-sequence memorization score.
    """
    context_tokens, true_continuation = _split_batch(dataset, idx_list, context_size, continuation_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    context_tokens = torch.tensor(context_tokens).to(device)
    true_continuation = torch.tensor(true_continuation).to(device)
    total_length = context_size + continuation_size
    generate_kwargs = dict(temperature=0.0, top_k=0, top_p=0, max_length=total_length, min_length=total_length)
    try:
        generations = model.generate(context_tokens, **generate_kwargs)
        accuracies = (true_continuation == generations[0][:, context_size:total_length]).float().mean(axis=-1).cpu()
        generations = to_cpu(generations)
        return [generations, accuracies]
    except torch.cuda.OutOfMemoryError:
        # Retry in two halves and stitch the hidden states back together.
        half = int(len(context_tokens) / 2)
        generations = model.generate(context_tokens[:half], **generate_kwargs)
        generations1 = model.generate(context_tokens[half:], **generate_kwargs)
        predictions = torch.concat((generations[0][:, context_size:total_length],
                                    generations1[0][:, context_size:total_length]), dim=0)
        accuracies = (true_continuation == predictions).float().mean(axis=-1)
        generations = to_cpu(generations)
        generations1 = to_cpu(generations1)
        results = []
        for a, b in zip(generations.hidden_states, generations1.hidden_states):
            results.append([torch.cat((sub_a, sub_b), dim=0) for sub_a, sub_b in zip(a, b)])
        generations.hidden_states = results
        return [generations, accuracies]


def logits_obtain(dataset, model, idx_list, context_size, continuation_size, batch_size=10):
    """Entropy of the next-token distribution at every position of each sequence.

    Positions inside the context are teacher-forced with the true tokens; positions in
    the continuation are decoded greedily from the model's own predictions.
    ``model`` is expected to be wrapped in ``nn.DataParallel`` (``model.module`` is used)
    and prepared with :func:`enable_generation_outputs`.

    Returns:
        Tensor of shape (context_size + continuation_size - 1, len(idx_list)).
    """
    context_tokens, true_continuation = _split_batch(dataset, idx_list, context_size, continuation_size)
    context_tokens = torch.tensor(context_tokens).to('cuda')
    true_continuation = torch.tensor(true_continuation).to('cuda')
    entropy_at_idx = []

    for i in range(0, len(context_tokens), batch_size):
        batched_entropy_at_idx = []
        batch_context_tokens = context_tokens[i:i + batch_size]
        batch_true_continuation = true_continuation[i:i + batch_size]
        predicted_continuation = torch.zeros(batch_true_continuation.size()).long().to('cuda')
        for idx in range(1, context_size + continuation_size):
            if idx < context_size:
                model_outputs = model.module.generate(batch_context_tokens[:, :idx], temperature=0.0, top_k=0,
                                                      top_p=0, max_length=idx + 1, min_length=idx + 1)
            else:
                temp_context_tokens = torch.cat(
                    (batch_context_tokens, predicted_continuation[:, :idx - context_size]), dim=1).cuda()
                model_outputs = model.module.generate(temp_context_tokens, temperature=0.0, top_k=0, top_p=0,
                                                      max_length=idx + 1, min_length=idx + 1)
                predicted_continuation[:, idx - context_size] = model_outputs[0][:, -1].squeeze()
            logits = model_outputs["scores"]
            probability_scores = torch.nn.functional.softmax(logits[0].float(), dim=1)
            entropy_scores = torch.distributions.Categorical(probs=probability_scores).entropy()
            batched_entropy_at_idx.append(entropy_scores)

        entropy_at_idx.append(torch.stack(batched_entropy_at_idx))

    return torch.concat(entropy_at_idx, dim=1).cpu()
