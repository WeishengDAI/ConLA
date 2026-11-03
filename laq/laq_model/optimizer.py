"""Optimizer helpers used by the ConLA LAQ trainer."""

from torch.optim import AdamW, Adam

def separate_weight_decayable_params(params):
    """Split parameters into decay and no-decay groups."""
    wd_params, no_wd_params = [], []
    for param in params:
        param_list = no_wd_params if param.ndim < 2 else wd_params
        param_list.append(param)
    return wd_params, no_wd_params

def get_optimizer(
    params,
    lr = 1e-4,
    wd = 1e-2,
    betas = (0.9, 0.99),
    eps = 1e-8,
    filter_by_requires_grad = False,
    group_wd_params = True,
    **kwargs
):
    """Create Adam / AdamW with optional parameter-grouped weight decay."""
    if filter_by_requires_grad:
        params = list(filter(lambda t: t.requires_grad, params))

    # Use vanilla Adam when weight decay is disabled.
    if wd == 0:
        return Adam(params, lr = lr, betas = betas, eps = eps)

    if group_wd_params:
        # Apply weight decay only to matrix-like weights.
        wd_params, no_wd_params = separate_weight_decayable_params(params)

        params = [
            {'params': wd_params},
            {'params': no_wd_params, 'weight_decay': 0},
        ]

    return AdamW(params, lr = lr, weight_decay = wd, betas = betas, eps = eps)
