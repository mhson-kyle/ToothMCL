import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.nn.functional import all_gather as all_gather_with_grad


def gather(x):
    """Concatenate x from every rank without gradient, as ToothMCL (all_gather, sync_grads=False)."""
    if not (dist.is_available() and dist.is_initialized()):
        return x.detach()
    out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(out, x.detach().contiguous())
    return torch.cat(out, dim=0)


def _pairwise_bce(logits, target, reduction):
    if reduction == 'anchor':
        # Rows are local anchors, columns are global candidates. DDP averages
        # equal-sized row blocks, so dividing by the local row count is sufficient.
        return F.binary_cross_entropy_with_logits(logits, target, reduction='sum') / logits.size(0)
    if reduction == 'pair':
        return F.binary_cross_entropy_with_logits(logits, target, reduction='mean')
    raise ValueError(f'Unknown loss reduction: {reduction}')


def cross_modal(image, ios, scale, bias, collect, reduction='anchor'):
    """Match each pooled CBCT to its paired IOS in both retrieval directions."""
    def candidates(x):
        if torch.is_grad_enabled():
            # Gradients through remote candidates as well as local queries.
            return torch.cat(all_gather_with_grad(x.contiguous())) if dist.is_initialized() else x
        return collect(x)

    image = F.normalize(image.mean(2), dim=1)
    ios = F.normalize(ios.mean(2), dim=1)
    logits = (scale * (image @ candidates(ios).T) + bias,
              scale * (ios @ candidates(image).T) + bias)
    rank = dist.get_rank() if dist.is_initialized() else 0
    labels = torch.arange(len(image), device=image.device) + rank * len(image)
    target = torch.zeros_like(logits[0]).scatter_(1, labels[:, None], 1)
    loss = sum(_pairwise_bce(x, target, reduction) for x in logits) / 2
    with torch.no_grad():
        top = torch.stack([x.topk(min(5, x.size(1)), dim=1).indices for x in logits])
        hit = top == labels[None, :, None]
        acc1 = hit[:, :, 0].float().mean() * 100
        acc5 = hit.any(dim=2).float().mean() * 100
    return loss, acc1, acc5


def intra_modal(features, mask, scale, bias, collect, reduction='anchor'):
    """Pool per scan. Tooth matches tooth across cases, background matches background."""
    def pool(weights):
        mean = (features * weights[:, None]).sum(2) / weights.sum(1, keepdim=True).clamp_min(1e-6)
        return F.normalize(mean, dim=1, eps=1e-6)

    tooth, background = pool(mask), pool(1 - mask)
    # Gathering pooled vectors avoids communicating every point and voxel token.
    bank = torch.cat([collect(tooth), collect(background)])
    split = len(bank) // 2
    logits = scale * (torch.cat([tooth, background]) @ bank.T) + bias
    target = torch.zeros_like(logits)
    target[:len(features), :split] = 1
    target[len(features):, split:] = 1
    loss = _pairwise_bce(logits, target, reduction)
    pred_tooth, pred_bg = logits.detach().argmax(1).chunk(2)
    return loss, (pred_tooth < split).float().mean(), (pred_bg >= split).float().mean()


def compute_loss(output, args, collect=gather):
    scale, bias = output['logit_scale'], output['logit_bias']
    reduction = getattr(args, 'loss_reduction', 'anchor')
    metrics = {'logit_scale': scale, 'logit_bias': bias}
    terms = []
    if args.cross_weight:
        cross, acc1, acc5 = cross_modal(output['image_feature'], output['pcd_feature'],
                                        scale, bias, collect, reduction)
        metrics.update(cross=cross, acc1=acc1, acc5=acc5)
        terms.append(args.cross_weight * cross)
    for weight, key, name, fraction in (
        (args.cbct_weight, 'image', 'image', 'image_tooth_tokens'),
        (args.ios_weight, 'pcd', 'ios', 'ios_tooth_points'),
    ):
        if weight:
            mask = output[key + '_mask']
            feature = output[key + '_feature']
            loss, fg_acc, bg_acc = intra_modal(feature, mask, scale, bias, collect, reduction)
            metrics.update({name + '_intra': loss, name + '_fg_acc': fg_acc, name + '_bg_acc': bg_acc,
                            fraction: mask.mean()})
            terms.append(weight * loss)
    total = sum(terms)
    metrics['total'] = total
    return total, {k: v.detach().item() for k, v in metrics.items()}
