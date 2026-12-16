import inspect

from monai.networks.nets import SwinUNETR


def build_model(config):
    if config.get('arch', 'swin') != 'swin':
        raise ValueError('CBCT segmentation requires a Swin UNETR checkpoint.')
    kwargs = dict(in_channels=1, out_channels=config['out_channels'], feature_size=config['feature_size'],
                  drop_rate=0.0, attn_drop_rate=0.0, dropout_path_rate=config['dropout_path_rate'],
                  use_checkpoint=config['gradient_checkpointing'])
    if 'depths' in config:
        kwargs['depths'] = tuple(config['depths'])
    params = inspect.signature(SwinUNETR.__init__).parameters
    if 'img_size' in params:
        kwargs['img_size'] = tuple(config['roi'])
    if 'spatial_dims' in params:
        kwargs['spatial_dims'] = 3
    if 'use_v2' not in params:
        raise RuntimeError('This implementation requires a MONAI SwinUNETR with use_v2 support.')
    kwargs['use_v2'] = config['use_v2']
    return SwinUNETR(**kwargs)

