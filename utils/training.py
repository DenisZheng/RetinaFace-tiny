from copy import deepcopy
import math
import random

import numpy as np
import torch
from torch import nn


def build_b2_optimizer(model, learning_rate, momentum, weight_decay):
    decay, no_decay = [], []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if param.requires_grad:
                (no_decay if name == 'bias' or isinstance(module, nn.BatchNorm2d) else decay).append(param)
    return torch.optim.SGD(
        [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=learning_rate, momentum=momentum, nesterov=True,
    )


def build_batch_scheduler(optimizer, min_lr, steps_per_epoch, epochs, warmup_epochs):
    total = steps_per_epoch * epochs
    warmup = steps_per_epoch * warmup_epochs
    if not 0 <= warmup < total or (warmup and total < 3):
        raise ValueError('Linear warmup must leave room for the peak and final learning rates')
    floor = min_lr / optimizer.param_groups[0]['lr']
    peak = max(1, warmup - 1) if warmup else 0

    def factor(step):
        if warmup and step <= peak:
            return floor + (1 - floor) * step / peak
        progress = min(max(step - peak, 0) / max(total - 1 - peak, 1), 1.0)
        return 1 - (1 - floor) * progress

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class ModelEMA:
    def __init__(self, model, decay=0.9999, tau=2000):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.decay, self.tau = decay, tau
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        weight = 1 - self.decay * (1 - math.exp(-self.updates / self.tau))
        source = model.state_dict()
        for name, shadow in self.model.state_dict().items():
            if shadow.is_floating_point():
                shadow.lerp_(source[name], weight)
            else:
                # BatchNorm 的整数计数等状态直接复制。
                shadow.copy_(source[name])

    def state_dict(self):
        return {'model': self.model.state_dict(), 'updates': self.updates}

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'])
        self.updates = state['updates']


def rng_state(cuda):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (name, keys.tolist(), pos, has_gauss, cached),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if cuda else []}


def restore_rng_state(state):
    random.setstate(state['python'])
    name, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
