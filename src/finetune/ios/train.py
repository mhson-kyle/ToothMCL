import os
import logging
import argparse
import sys
from pathlib import Path

from tqdm import tqdm
import torch
from torch.optim.lr_scheduler import ExponentialLR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finetune.ios.utils.utils import LossMeter
from finetune.ios.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from finetune.ios.utils.config import Config
from finetune.ios.utils.utils import seed
from finetune.ios.networks.point_transformer import PointTransformerModule, restore_checkpoint
from finetune.ios.datasets.loaders import get_loaders
from finetune.ios.utils.metrics import ValidationDice


class Trainer:
    def __init__(self, config=None, model=None, train_dataloader=None, val_dataloader=None):
        logging.info("Training environment: python=%s torch=%s cuda=%s",
                     sys.executable, torch.__version__, torch.version.cuda)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.model = model
        
        self.track_val_dice = self.config.get('val_tooth_dice', False)
        self.model.cuda()
        self.log_freq = self.config.get('log_freq', 100)
        self.start_epoch = 0
        self.max_epochs = self.config.get('max_epochs', 100)
        
        self.best_val_loss = float('inf')
        self.early_stop_counter = 0
        self.patience = self.config.get('patience', 5)
        
        self.set_optimizer()
        self.set_scheduler()
        
        if self.config.get('resume', None) is not None:
            self.load_checkpoint()
        
        self.wandb_on = self.config.get('wandb_on', False)
        if self.wandb_on:
            import wandb
            self.run = wandb.init(
                entity=self.config.get('entity'),
                project=self.config.get('project'),
                name=self.config["run_name"],
                config=self.config,
            )

    def log_batch_info(self, epoch, iter_num, loss_dict):
        loss_info = ", ".join([f"{k}: {v:.4f}" for k, v in loss_dict.items()])
        lr = self.optimizer.param_groups[0]['lr']
        logging.info(
            f"Epoch [{epoch}/{self.max_epochs}], "
            f"Batch [{iter_num}/{len(self.train_dataloader)}], "
            f"LR: {lr:.6f}, "
            f"{loss_info}"
        )

    def log_epoch_info(self, epoch, loss_dict, wandb_on=False):
        loss_info = ", ".join([f"{k}: {v:.4f}" for k, v in loss_dict.items()])
        lr = self.optimizer.param_groups[0]['lr']
        logging.info(
            f"Epoch [{epoch + 1}/{self.max_epochs}], "
            f"LR: {lr:.6f}, "
            f"{loss_info}, "
        )

        if wandb_on:
            loss_dict['lr'] = lr
            self.run.log(loss_dict, step=epoch)
                
    def train(self):
        total_loss_meter = LossMeter()
        for self.epoch in tqdm(range(self.start_epoch, self.max_epochs)):
            self.model.train()
            for batch_idx, batch_item in enumerate(self.train_dataloader):
                loss = self.model.step(batch_item)
                
                accum = self.config.get('grad_accum', 1)  # scans differ in point count, so batch>1 cannot stack: accumulate instead
                loss_sum = loss.get_sum() / accum
                if batch_idx % accum == 0:
                    self.optimizer.zero_grad()
                loss_sum.backward()
                if (batch_idx + 1) % accum == 0 or batch_idx == len(self.train_dataloader) - 1:
                    self.optimizer.step()
                self.scheduler.step()

                total_loss_meter.aggr(loss.get_loss_dict_for_print("train"))
                
                if batch_idx % self.log_freq == 0:
                    self.log_batch_info(
                        epoch=self.epoch,
                        iter_num=batch_idx,
                        loss_dict=loss.get_loss_dict_for_print("step")
                    )
                ## End of Batch
            
            # Logging
            self.log_epoch_info(
                epoch=self.epoch,
                loss_dict=total_loss_meter.get_avg_results(),
                wandb_on=self.wandb_on,
            )
            self.save_checkpoint("latest.pt")
            ## End of Epoch
            
            if self.epoch + 1 in self.config.get('ckpt_epochs', [self.max_epochs]):
                self.save_checkpoint(f"epoch{self.epoch + 1}.pt")  # kept permanently
            if self.test():
                break  # early stopping
        ## End of Training

        self.save_checkpoint("latest.pt")

    def _val_pass(self, bn_mode, track_dice=False):
        """bn_mode 'eval' = saved BatchNorm running statistics.
        'batch' = per-scan batch statistics (for checkpoints trained with batch size 1)."""
        meter = LossMeter()
        dice = ValidationDice() if track_dice else None
        self.model.eval()
        bns = [m for m in self.model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        if bn_mode == 'batch':
            saved = [m.momentum for m in bns]
            for m in bns:
                m.train()
                m.momentum = 0.0  # this pass must not change the saved averages
        with torch.no_grad():
            for batch_item in self.val_dataloader:
                if dice is None:
                    loss = self.model.step(batch_item)
                else:
                    loss, logits = self.model.step(batch_item, return_logits=True)
                    dice.update(logits, batch_item)
                meter.aggr(loss.get_loss_dict_for_print("val"))
        if bn_mode == 'batch':
            for m, mo in zip(bns, saved):
                m.momentum = mo
        results = meter.get_avg_results()
        if dice is not None:
            results.update(dice.summary())
        return results

    def test(self):
        primary = self.config.get('val_bn') or ('eval' if self.config.get('train_batch_size', 1) > 1 else 'batch')
        avg_total_loss = self._val_pass(primary, track_dice=self.track_val_dice)
        self.log_epoch_info(
            epoch=self.epoch,
            loss_dict=avg_total_loss,
            wandb_on=self.wandb_on,
        )

        # Save best model; early stopping counts epochs without a new best validation loss
        if self.best_val_loss > avg_total_loss["total_val"]:
            self.best_val_loss = avg_total_loss["total_val"]
            self.save_checkpoint("best.pt")
            self.early_stop_counter = 0
        else:
            self.early_stop_counter += 1
            logging.info(f'No new best validation loss for {self.early_stop_counter} epochs.')
            if self.early_stop_counter >= self.patience:
                logging.info('Early stopping triggered. Stopping training.')
                return True
        return False

    def set_optimizer(self):
        optimizer_name = self.config.get('optimizer', 'adam').lower()
        self.base_lr = self.config.get('base_lr', 1.0e-3)
        self.weight_decay = self.config.get('weight_decay', 1.0e-4)
        self.momentum = self.config.get('momentum', 0.9)
        if optimizer_name == "sgd":
            self.optimizer = torch.optim.SGD(
                params=self.model.parameters(), 
                lr=self.base_lr, 
                momentum=self.momentum, 
                weight_decay=self.weight_decay
            )
        elif optimizer_name == "adam":
            self.optimizer = torch.optim.Adam(
                params=self.model.parameters(), 
                lr=self.base_lr, 
                weight_decay=self.weight_decay
            )
        elif optimizer_name == "adamw":
            self.optimizer = torch.optim.AdamW(
                params=self.model.parameters(), 
                lr=self.base_lr, 
                weight_decay=self.weight_decay
            )

    def set_scheduler(self):
        warmup_steps = self.config.get('warmup_epochs', 10) * len(self.train_dataloader)
        max_steps = self.max_epochs * len(self.train_dataloader)
        if self.config.get('scheduler') == "exp":
            self.scheduler = ExponentialLR(
                optimizer=self.optimizer, 
                gamma=self.config["tr_set"]["scheduler"]["step_decay"]
            )
        elif self.config.get('scheduler') == "warmup_cosine":
            self.scheduler = LinearWarmupCosineAnnealingLR(
                self.optimizer, warmup_epochs=warmup_steps, max_epochs=max_steps
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.config.get('scheduler')}")

    def load_checkpoint(self):
        ckpt = torch.load(self.config.get('resume'))
        self.start_epoch = ckpt['epoch'] + 1
        self.best_val_loss = ckpt['best_val_loss']
        restore_checkpoint(self.model, ckpt, self.optimizer)
        if self.scheduler:
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])

    def save_checkpoint(self, savename):
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss if hasattr(self, 'best_val_loss') else None
        }
        
        savename = os.path.join(self.config["ckpt_dir"], savename)
        torch.save(checkpoint, savename + '.tmp')
        os.replace(savename + '.tmp', savename)  # atomic: a crash never leaves a half-written file
        logging.info(f"Save checkpoint: {savename}")
        
def load_ios_encoder(model, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if 'encoder' not in checkpoint:
        raise ValueError(f'{path} is missing IOS encoder weights. Use a ToothMCL ios_encoder.pt file.')
    state = checkpoint['encoder']
    encoder = torch.nn.ModuleDict({
        f'enc{i}': getattr(model.first_ins_cent_model, f'enc{i}') for i in range(1, 6)
    })
    encoder.load_state_dict({k: v for k, v in state.items() if k.startswith('enc')}, strict=True)


def parse_args():
    parser = argparse.ArgumentParser(description='Train PointTransformer for IOS segmentation')
    parser.add_argument('--config', type=Path, default=Path(__file__).parent / 'configs/pointtransformer.yaml',
                        help='Optional PointTransformer configuration')
    parser.add_argument('--data-dir', type=Path, help='Root for paths in the IOS CSVs')
    parser.add_argument('--split-csv', nargs='+', required=True, help='One or more IOS split CSVs')
    parser.add_argument('--jaw', choices=('upper', 'lower', 'both'), help='Required unless set in the config')
    parser.add_argument('--pretrained', type=Path, help='Load the pretrained IOS encoder from ToothMCL ios_encoder.pt')
    parser.add_argument('--val-bn', choices=('batch', 'eval'),
                        help='BatchNorm mode during validation (overrides config val_bn)')
    args = parser.parse_args()
    settings = Config(args.config, test=True, data_dir=args.data_dir)
    config = settings.config
    config['split_csv'] = args.split_csv
    if args.val_bn:
        config['val_bn'] = args.val_bn
    if config.get('jaw') is None:
        if not args.jaw:
            parser.error('Choose --jaw upper, --jaw lower, or --jaw both.')
        config['jaw'] = args.jaw
        config['run_name'] += '_' + args.jaw
    elif config['jaw'] not in ('upper', 'lower', 'both') or (args.jaw and args.jaw != config['jaw']):
        parser.error('The configured jaw must match --jaw.')
    return args, settings


def main():
    args, settings = parse_args()
    config = settings.config
    if args.pretrained and config.get('resume'):
        raise ValueError('Use --pretrained only for a fresh PointTransformer run.')
    if not config.get('resume'):
        config['pretrained'] = str(args.pretrained.resolve()) if args.pretrained else None
    seed(config.get('seed', 42))

    model = PointTransformerModule(config)
    if args.pretrained:
        load_ios_encoder(model, args.pretrained)
    settings.setup_run()
    train_dataloader, val_dataloader = get_loaders(config)

    # Trainer
    trainer = Trainer(
        config=config, 
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader
    )
    trainer.train()

if __name__ == '__main__':
    main()
    