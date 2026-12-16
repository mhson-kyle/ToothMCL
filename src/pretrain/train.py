import argparse
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
DATA_ROOT = SRC.parent / 'data'

CBCT_ROOT = str(DATA_ROOT / 'CBCT-IOS3.8K/cbct')
IOS_ROOT = str(DATA_ROOT / 'CBCT-IOS3.8K/ios')


def parser():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--split-csv', required=True, help='Paired CBCT-IOS3.8K split CSV')
    p.add_argument('--cbct-root', default=CBCT_ROOT, help='Root for cbct_image and cbct_label paths')
    p.add_argument('--ios-root', default=IOS_ROOT, help='Root for ios_lower and ios_upper paths (.npy, N x 7 or N x 6 with zero IOS loss)')
    p.add_argument('--loss-reduction', choices=('anchor', 'pair'), default='anchor',
                   help='Average BCE per anchor (default) or per pair (legacy checkpoints)')
    p.add_argument('--cross-weight', type=float, default=1.0, help='Global matching, default 1 for paired inputs')
    p.add_argument('--cbct-weight', type=float, default=0.5, help='CBCT tooth/background loss (default: %(default)s)')
    p.add_argument('--ios-weight', type=float, default=0.5, help='IOS tooth/background loss (default: %(default)s)')
    p.add_argument('--max-epochs', type=int, default=50)
    p.add_argument('--max-steps', type=int, default=0, help='Stop after this many steps, for a test run')
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=4, help='Pairs per GPU per step')
    p.add_argument('--cache-rounds', type=int, default=1,
                   help='Microbatches per GPU in one contrastive loss and optimizer update')
    p.add_argument('--roi', type=int, nargs=3, default=[256, 256, 64])
    p.add_argument('--spacing', type=float, nargs=3, default=[0.3, 0.3, 0.3])
    p.add_argument('--intensity-min', type=float, default=0.0)
    p.add_argument('--intensity-max', type=float, default=2500.0)
    p.add_argument('--ios-points', type=int, default=24000, help='Points per jaw; larger clouds are subsampled')
    p.add_argument('--ios-scale', type=float, nargs=2, default=[0.8, 1.2])
    p.add_argument('--ios-rotate-deg', type=float, default=10.0)
    p.add_argument('--ios-translate', type=float, default=0.1, help='In normalized [-1, 1] units')
    p.add_argument('--optim-lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--feature-size', type=int, default=48, help='CBCT encoder feature size (default: %(default)s)')
    p.add_argument('--dropout-path-rate', type=float, default=0.0)
    p.add_argument('--no-gradient-checkpointing', action='store_true')
    p.add_argument('--limit-pairs', type=int, default=0, help='Use only this many pairs, for a test run')
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--resume', default=None, help='latest.pt of an interrupted run')
    return p


def validate_args(a):
    weights = (a.cross_weight, a.cbct_weight, a.ios_weight)
    if not all(math.isfinite(x) and x >= 0 for x in weights) or not any(weights):
        raise ValueError('Weights must be finite and nonnegative with at least one positive term.')
    if not a.cross_weight and not (a.cbct_weight and a.ios_weight):
        raise ValueError('Both within-modality weights must be positive when cross-weight is zero.')
    if min(a.batch_size, a.max_epochs, a.log_every) < 1:
        raise ValueError('Batch size, epochs and logging interval must be positive.')
    if a.cache_rounds < 1:
        raise ValueError('cache-rounds must be positive.')
    if any(x <= 0 or x % 32 for x in a.roi):
        raise ValueError('Each ROI dimension must be a positive multiple of 32.')
    if Path(a.output_dir).resolve().is_relative_to(SRC.resolve()):
        raise ValueError('output-dir must be outside the source folder.')
    if a.ios_translate > 1:
        raise ValueError('ios-translate is in normalized units; a value above 1 moves the arch out of its frame.')


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        validate_args(args)
    except ValueError as exc:
        cli.error(str(exc))
    from pretrain.trainer import train
    train(args)


if __name__ == '__main__':
    main()
