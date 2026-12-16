#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

if '--checkpoint-conv' in sys.argv:
    # Set before torch allocates: this reduces fragmentation and peak reserved memory.
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch
from torch.utils.checkpoint import checkpoint
from monai.losses import DiceCELoss
from monai.utils import set_determinism

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
DATA_ROOT = Path(__file__).resolve().parents[3] / 'data'
from finetune.cbct.utils.metrics import validate
from finetune.cbct.datasets.loaders import get_loaders          # noqa: E402
from finetune.cbct.networks.swin_unetr import build_model


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', required=True)
    p.add_argument('--data-dir', default=str(DATA_ROOT))
    p.add_argument('--split-csv', required=True)
    p.add_argument('--no-use-v2', action='store_true', help='Use Swin UNETR v1 instead of v2')
    p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--val-every', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--accumulation-steps', type=int, default=1)
    p.add_argument('--samples-per-volume', type=int, default=1)
    p.add_argument('--sw-batch-size', type=int, default=1)
    p.add_argument('--optim-lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--eta-min', type=float, default=1e-6)
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--roi', type=int, nargs=3, default=[256, 256, 64])
    p.add_argument('--spacing', type=float, nargs=3, default=[0.3, 0.3, 0.3])
    p.add_argument('--intensity-min', type=float, default=0.0)
    p.add_argument('--intensity-max', type=float, default=2500.0)
    p.add_argument('--rotation-range', type=float, default=0.5)
    p.add_argument('--rotation-prob', type=float, default=0.7)
    p.add_argument('--noise-prob', type=float, default=0.5)
    p.add_argument('--noise-std', type=float, default=0.1)
    p.add_argument('--shift-prob', type=float, default=0.1)
    p.add_argument('--infer-overlap', type=float, default=0.75)
    p.add_argument('--feature-size', type=int, default=48, help='CBCT encoder feature size (default: %(default)s)')
    p.add_argument('--out-channels', type=int, default=34)
    p.add_argument('--depths', type=int, nargs=4, default=None, help='Swin blocks per stage; default (2, 2, 2, 2)')
    p.add_argument('--dropout-path-rate', type=float, default=0.1)
    p.add_argument('--no-gradient-checkpointing', action='store_true')
    p.add_argument('--checkpoint-conv', action='store_true',
                   help='Also checkpoint the convolution blocks; changes memory and time, not the weights or outputs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--cache-num', type=int, default=24)
    p.add_argument('--cache-dir', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='disabled')
    p.add_argument('--wandb-project', default=os.environ.get('WANDB_PROJECT', 'toothmcl-cbct'))
    p.add_argument('--wandb-entity', default=os.environ.get('WANDB_ENTITY'))
    p.add_argument('--wandb-name', default=None)
    p.add_argument('--resume', default=None, help='latest.pt of an interrupted run in --output-dir')
    p.add_argument('--pretrained', help='Load the pretrained CBCT encoder from ToothMCL cbct_encoder.pt')
    return p


def validate_args(a):
    if a.max_epochs < 1 or a.val_every < 1 or a.batch_size < 1 or a.accumulation_steps < 1:
        raise ValueError('Epochs, validation frequency and batch sizes must be positive.')
    if any(x <= 0 or x % 32 for x in a.roi):
        raise ValueError('Each ROI dimension must be a positive multiple of 32.')
    if a.feature_size < 12 or a.feature_size % 12 or a.out_channels < 2:
        raise ValueError('feature-size must be a positive multiple of 12; out-channels must include background.')


def model_config(a):
    config = {'roi': a.roi, 'out_channels': a.out_channels, 'feature_size': a.feature_size,
              'dropout_path_rate': a.dropout_path_rate, 'gradient_checkpointing': not a.no_gradient_checkpointing,
              'use_v2': not a.no_use_v2}
    if a.depths:
        config['depths'] = a.depths
    return config


def add_conv_checkpointing(model):
    """Patch forward only, so state dict keys stay the same and eval.py loads the checkpoint unchanged."""
    vit = model.swinViT
    blocks = [model.encoder1, model.encoder2, model.encoder3, model.encoder4, model.encoder10,
              model.decoder5, model.decoder4, model.decoder3, model.decoder2, model.decoder1]
    if model_uses_v2(vit):
        blocks += [*vit.layers1c, *vit.layers2c, *vit.layers3c, *vit.layers4c]
    for block in blocks:
        block.forward = checkpointed(block.forward)


def model_uses_v2(vit):
    return getattr(vit, 'use_v2', False)


def checkpointed(forward):
    return lambda *inputs: checkpoint(forward, *inputs, use_reentrant=False)


def atomic_save(obj, path):
    tmp = str(path) + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')
    os.replace(tmp, path)


def optimizer_step(scaler, optimizer, scheduler):
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    new_scale = scaler.get_scale()
    if scaler.is_enabled() and (not math.isfinite(new_scale) or new_scale <= 0):
        raise RuntimeError('GradScaler scale became non-finite or zero; training cannot safely continue.')
    skipped = scaler.is_enabled() and new_scale < old_scale
    if not skipped:
        scheduler.step()
    return skipped


def train_epoch(model, loader, args, device, loss_fn, optimizer, scheduler, scaler):
    model.train()
    total_loss, count, skipped_steps, updates = 0.0, 0, 0, 0
    window_count, window_steps = 0, 0
    optimizer.zero_grad(set_to_none=True)
    for batch_idx, batch in enumerate(loader):
        image, label = batch['image'].to(device), batch['label'].to(device)
        batch_count = image.shape[0]
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            loss = loss_fn(model(image), label)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss.')
        scaler.scale(loss * (batch_count / args.accumulation_steps)).backward()
        total_loss += float(loss.detach()) * batch_count
        count += batch_count
        window_count += batch_count
        window_steps += 1
        if window_steps == args.accumulation_steps or batch_idx + 1 == len(loader):
            factor = args.accumulation_steps / window_count
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(factor)
            skipped = optimizer_step(scaler, optimizer, scheduler)
            skipped_steps += skipped
            updates += not skipped
            optimizer.zero_grad(set_to_none=True)
            window_count, window_steps = 0, 0
    return {'train/loss': total_loss / count, 'train/lr': optimizer.param_groups[0]['lr'],
            'train/skipped_steps': skipped_steps, 'train/optimizer_updates': updates,
            'train/grad_scale': scaler.get_scale()}


def init_wandb(args, config, run_id=None):
    if args.wandb_mode == "disabled":
        return None

    import wandb

    # Offline runs always write a new local log.
    if args.wandb_mode == "offline":
        run_id = None
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        name=args.wandb_name or None,
        mode=args.wandb_mode,
        id=run_id,
        resume="must" if run_id else None,
        config=config,
        dir=str(Path(args.output_dir).expanduser().resolve()),
    )


def train(args, out):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable.')
    args.precision = 'fp16' if device.type == 'cuda' else 'fp32'
    set_determinism(seed=args.seed)
    config = vars(args).copy()
    config.pop('resume')
    config['arch'] = 'swin'  # Keep the config compatible with existing Swin checkpoints.
    config['model_config'] = model_config(args)
    config['initialization'] = 'scratch'
    config['pretrained_info'] = None
    train_loader, val_loader = get_loaders(args)
    model = build_model(config['model_config']).to(device)
    if args.checkpoint_conv:
        add_conv_checkpointing(model)
    if args.pretrained:
        state = torch.load(args.pretrained, map_location='cpu', weights_only=False)
        source = state['config']['model_config']
        config['pretrained_info'] = {'path': str(Path(args.pretrained).resolve()), 'epoch': state['epoch']}
        changed = [k for k in ('feature_size', 'use_v2', 'depths')
                   if source.get(k) != config['model_config'].get(k)]
        if changed:
            raise ValueError(f'Pretrained encoder does not match this model: {changed}')
        if 'encoder10' not in state:
            raise ValueError(f'{args.pretrained} is missing CBCT encoder weights. Use a complete ToothMCL cbct_encoder.pt.')
        model.swinViT.load_state_dict(state['encoder'], strict=True)
        model.encoder10.load_state_dict(state['encoder10'], strict=True)
        config['initialization'] = 'pretrained_encoder_encoder10'
        print(f'Loaded the pretrained CBCT encoder from {args.pretrained} (epoch {state["epoch"]}). '
              'The remaining layers start from scratch.', flush=True)
    else:
        print('Initializing all model weights from scratch.', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.optim_lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.accumulation_steps)
    total_steps = args.max_epochs * updates_per_epoch
    warmup_steps = min(args.warmup_epochs * updates_per_epoch, total_steps)

    def factor(step):
        if warmup_steps and step < warmup_steps:
            return step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.eta_min / args.optim_lr + (1 - args.eta_min / args.optim_lr) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    best, best_epoch = -1.0, 0
    start_epoch = 1
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        changed = [k for k, v in state['config'].items() if config.get(k) != v]
        if changed:
            raise ValueError(f'Resume settings differ from the checkpoint: {changed}')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        best, best_epoch = state['best_mean_dice'], state['best_epoch']
        start_epoch = state['epoch'] + 1
        print(f'Resuming after epoch {state["epoch"]}; best {best:.6f} at epoch {best_epoch}.', flush=True)
    run = init_wandb(args, config, state.get("wandb_run_id") if args.resume else None)
    try:
        for epoch in range(start_epoch, args.max_epochs + 1):
            began = time.monotonic()
            values = train_epoch(model, train_loader, args, device, loss_fn,
                                 optimizer, scheduler, scaler)
            values['train/epoch_seconds'] = time.monotonic() - began
            improved = False
            if epoch % args.val_every == 0 or epoch == args.max_epochs:
                last, validation_details = validate(model, val_loader, args, device)
                values.update(validation_details)
                values['validation/mean_dice'] = last
                if last > best:
                    best, best_epoch, improved = last, epoch, True
                values['validation/best_mean_dice'] = best
            values['epoch'] = epoch
            print(json.dumps(values), flush=True)
            if run is not None:
                run.log(values, step=epoch)
            state = {'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                     'config': config, 'best_mean_dice': best,
                     'best_epoch': best_epoch, 'wandb_run_id': run.id if run is not None else None}
            atomic_save(state, out / 'latest.pt')
            if improved:
                atomic_save(state, out / 'best.pt')
            if best_epoch:
                write_json({'best_mean_dice': best, 'best_epoch': best_epoch,
                            'best_checkpoint': str(out / 'best.pt'),
                            'latest_checkpoint': str(out / 'latest.pt')}, out / 'summary.json')
    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    if run is not None:
        run.finish(exit_code=0)


def main():
    args = parser().parse_args()
    validate_args(args)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((out / name).exists() for name in ('latest.pt', 'best.pt', 'summary.json')):
        raise FileExistsError('Output directory already contains a run; use --resume or a new directory.')

    train(args, out)

    summary = json.loads((out / 'summary.json').read_text())
    print(f'Training done. Best Dice {summary["best_mean_dice"]:.6f} at epoch {summary["best_epoch"]}.', flush=True)


if __name__ == '__main__':
    main()
