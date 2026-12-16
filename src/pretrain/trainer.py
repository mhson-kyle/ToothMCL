from itertools import islice
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .losses import compute_loss, gather
from .models.toothmcl import ToothMCL


def model_config(a):
    # Match the model configuration expected by CBCT fine-tuning.
    return {'roi': a.roi, 'out_channels': 34, 'feature_size': a.feature_size,
            'dropout_path_rate': a.dropout_path_rate, 'gradient_checkpointing': not a.no_gradient_checkpointing,
            'use_v2': True}


def setup_distributed():
    if int(os.environ.get('WORLD_SIZE', 1)) > 1:
        dist.init_process_group(backend='nccl')
        local = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local)
        return dist.get_rank(), dist.get_world_size(), torch.device('cuda', local)
    return 0, 1, torch.device('cuda')


def forward_features(model, batch, device):
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        output = model(**{k: v.to(device) for k, v in batch.items()})
    return {k: v.float() for k, v in output.items()}


def validation_on_primary(args, global_batch):
    return args.validation_pairs % global_batch != 0


@torch.no_grad()
def validate_pairs(core, loader, args, device):
    core.eval()
    world = dist.get_world_size() if dist.is_initialized() else 1
    global_batch = world * args.batch_size * args.cache_rounds
    # An uneven holdout runs on rank zero so no padded or dropped pairs affect retrieval.
    local_eval = validation_on_primary(args, global_batch)
    names = {'total': 'loss'}
    if args.cross_weight:
        names.update(cross='cross', acc1='retrieval_top1', acc5='retrieval_top5')
    if args.cbct_weight:
        names['image_intra'] = 'image_intra'
    if args.ios_weight:
        names['ios_intra'] = 'ios_intra'
    totals = torch.zeros(len(names) + 1, dtype=torch.float64, device=device)
    if not local_eval or world == 1 or dist.get_rank() == 0:
        if local_eval:
            groups = math.ceil(args.validation_pairs / global_batch)
            # Balanced evaluation groups (e.g. 25 + 25) avoid tiny retrieval pools.
            group_sizes = [args.validation_pairs // groups + int(i < args.validation_pairs % groups)
                           for i in range(groups)]
            collect = lambda x: x.detach()
        else:
            group_sizes = [args.cache_rounds] * (len(loader) // args.cache_rounds)
            collect = gather
        reader = iter(loader)
        for size in group_sizes:
            parts = [forward_features(core, batch, device) for batch in islice(reader, size)]
            merged = {key: parts[0][key] if key.startswith('logit_') else
                      torch.cat([part[key] for part in parts]) for key in parts[0]}
            _, metrics = compute_loss(merged, args, collect)
            count = merged['image_feature'].shape[0]
            totals += totals.new_tensor([metrics[k] for k in names] + [1]) * count
    if dist.is_initialized():
        dist.all_reduce(totals)
    scored = int(totals[-1].item())
    if scored != args.validation_pairs:
        raise ValueError(f'Expected {args.validation_pairs} validation cases, scored {scored}')
    values = (totals[:-1] / scored).tolist()
    if not all(math.isfinite(v) for v in values):
        raise FloatingPointError('Non-finite validation result')
    return {'validation/pairs': scored, **{f'validation/{k}': v for k, v in zip(names.values(), values)}}


def cached_backward(model, core, batches, device, args):
    # Only replay updates running statistics. Keep the original augmented CPU inputs.
    saved_buffers = [(buf, buf.clone()) for name, buf in core.named_buffers()
                     if name.rsplit('.', 1)[-1] in ('running_mean', 'running_var', 'num_batches_tracked')]
    cached, states = [], []
    with torch.no_grad():
        for batch in batches:
            states.append((torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
            cached.append(forward_features(core, batch, device))
        for buf, initial in saved_buffers:
            buf.copy_(initial)

    features = tuple(k for k in cached[0] if k.endswith('_feature'))
    scalars = ('logit_scale', 'logit_bias')
    output = {k: torch.cat([part[k] for part in cached]) for k in cached[0] if k not in scalars}
    output.update({k: cached[0][k].detach() for k in scalars})
    for k in (*features, *scalars):
        output[k].requires_grad_()
    loss, metrics = compute_loss(output, args)
    gradients = torch.autograd.grad(loss, [output[k] for k in (*features, *scalars)])
    sizes = [part[features[0]].shape[0] for part in cached]
    chunks = [g.split(sizes) for g in gradients[:-2]]
    for i, (batch, (cpu_rng, gpu_rng)) in enumerate(zip(batches, states)):
        with torch.random.fork_rng(devices=[device] if gpu_rng is not None else []):
            torch.set_rng_state(cpu_rng)
            if gpu_rng is not None:
                torch.cuda.set_rng_state(gpu_rng, device)
            replay = forward_features(model, batch, device)
            # Shared scalars receive their full-batch derivative once. Keep them
            # in every backward graph for DDP's static reducer.
            scalar_grads = [g if i == 0 else torch.zeros_like(g) for g in gradients[-2:]]
            torch.autograd.backward([replay[k] for k in (*features, *scalars)],
                                    [chunk[i] for chunk in chunks] + scalar_grads)
    return metrics


# ---------------------------------------------------------------- main

def train(args):
    from monai import data
    from .dataset import PairedDataset, load_cases

    pairs, holdout = load_cases(args)
    args.validation_pairs = len(holdout)
    rank, world, device = setup_distributed()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    args.precision = 'bf16'

    out = Path(args.output_dir)
    if args.resume is None and rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    global_batch = args.batch_size * world * args.cache_rounds
    if len(pairs) < global_batch:
        raise ValueError('Fewer pairs than one global batch.')
    split = json.dumps({'train': pairs, 'validation': holdout}, indent=2)
    if rank == 0 and not args.resume:
        (out / 'split.json').write_text(split)
    validation = PairedDataset(holdout, args, train=False)
    local_eval = validation_on_primary(args, global_batch)
    val_loader = data.DataLoader(validation, batch_size=1 if local_eval else args.batch_size,
                                 sampler=range(len(holdout)) if local_eval else range(rank, len(holdout), world),
                                 num_workers=args.workers, pin_memory=True)
    dataset = PairedDataset(pairs, args, train=True)
    sampler = torch.utils.data.DistributedSampler(dataset, shuffle=True, seed=args.seed) if world > 1 else None
    loader = data.DataLoader(dataset, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                             num_workers=args.workers, pin_memory=True, drop_last=True)
    updates_per_epoch = len(loader) // args.cache_rounds
    if updates_per_epoch == 0:
        raise ValueError('Fewer pairs than one global batch.')

    model = ToothMCL(args).to(device)
    core = model
    if world > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        # Static graphs support unused encoder blocks with gradient checkpointing.
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], static_graph=True)
        core = model.module
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.optim_lr, weight_decay=args.weight_decay, amsgrad=True)
    total_steps = args.max_epochs * updates_per_epoch
    warmup_steps = min(args.warmup_epochs * updates_per_epoch, total_steps)

    def factor(step):  # linear warmup, cosine to 0
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    config = {'args': {k: v for k, v in vars(args).items() if k != 'resume'}, 'model_config': model_config(args),
              'method': 'toothmcl_contrastive', 'cross_gradient': 'full_pairwise' if args.cross_weight else None,
              'pairs': len(pairs), 'world_size': world, 'global_batch': args.batch_size * world * args.cache_rounds}
    best_val_loss = math.inf
    start, step = 0, 0
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        saved = state['config']['args']
        saved_reduction = saved.get('loss_reduction', 'pair')
        if saved_reduction != args.loss_reduction:
            raise ValueError(f'Resume requires --loss-reduction {saved_reduction} and the original loss weights.')
        if (saved['cross_weight'], saved['cbct_weight'], saved['ios_weight']) != (
                args.cross_weight, args.cbct_weight, args.ios_weight):
            raise ValueError('Resume requires the original loss weights.')
        if state['config']['global_batch'] != config['global_batch']:
            raise ValueError('Resume requires the original contrastive batch size.')
        best_val_loss = state.get('best_val_loss', math.inf)
        core.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, step = state['epoch'] + 1, state['step']
    if rank == 0:
        if not args.resume:
            (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        print(f'{len(pairs)} cases, {updates_per_epoch} updates per epoch, global batch {config["global_batch"]}, '
              f'CBCT + IOS, loss per {args.loss_reduction}, weights {args.cross_weight}, {args.cbct_weight}, {args.ios_weight}',
              flush=True)
    for epoch in range(start, args.max_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        began, sums, count = time.monotonic(), {}, 0
        waited, ready = 0.0, time.monotonic()
        reader = iter(loader)
        for _ in range(updates_per_epoch):
            batches = list(islice(reader, args.cache_rounds))
            waited += time.monotonic() - ready
            optimizer.zero_grad(set_to_none=True)
            if args.cache_rounds == 1:
                output = forward_features(model, batches[0], device)
                loss, metrics = compute_loss(output, args)
                loss.backward()
            else:
                metrics = cached_backward(model, core, batches, device, args)
            del batches
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            count += 1
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + v
            if rank == 0 and step % args.log_every == 0:
                print(json.dumps({'step': step, 'lr': optimizer.param_groups[0]['lr'],
                                  **{k: round(v, 5) for k, v in metrics.items()}}), flush=True)
            if not math.isfinite(metrics['total']):
                raise FloatingPointError(f'Loss is not finite at step {step}: {metrics}')
            if args.max_steps and step >= args.max_steps:
                break
            ready = time.monotonic()
        validation_metrics = validate_pairs(core, val_loader, args, device)
        improved = validation_metrics['validation/loss'] < best_val_loss
        best_val_loss = min(best_val_loss, validation_metrics['validation/loss'])
        if rank == 0:
            values = {'epoch': epoch, 'step': step, 'lr': optimizer.param_groups[0]['lr'],
                      'epoch_seconds': round(time.monotonic() - began, 1), 'data_wait_seconds': round(waited, 1),
                      'steps_this_epoch': count, **validation_metrics,
                      'max_memory_gb': round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2),
                      **{f'train/{k}': round(v / count, 5) for k, v in sums.items()}}
            print(json.dumps(values), flush=True)
        if rank == 0:
            state = {'epoch': epoch, 'step': step, 'model': core.state_dict(), 'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(), 'config': config}
            state['best_val_loss'] = best_val_loss
            if improved:
                torch.save(state, out / 'best_validation.pt')
            torch.save(state, out / 'latest.pt')
            torch.save({'epoch': epoch, 'encoder': core.image_encoder.swinViT.state_dict(),
                        'encoder10': core.image_encoder.encoder10.state_dict(), 'config': config},
                       out / 'cbct_encoder.pt')
            torch.save({'epoch': epoch, 'encoder': core.pcd_lower_encoder.state_dict(), 'config': config},
                       out / 'ios_encoder.pt')
        if args.max_steps and step >= args.max_steps:
            break
    if world > 1:
        dist.destroy_process_group()
