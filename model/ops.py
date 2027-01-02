"""Native PyTorch segment reductions for the upstream backbone implementations."""
import torch


def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
    dim = dim % src.ndim
    size = int(index.max()) + 1 if index.numel() else 0
    size = size if dim_size is None else dim_size
    shape = list(src.shape)
    shape[dim] = size
    view = [1] * src.ndim
    view[dim] = index.numel()
    expanded = index.reshape(view).expand_as(src)
    if reduce in ("sum", "add", "mean"):
        result = src.new_zeros(shape).scatter_add_(dim, expanded, src)
        if reduce == "mean":
            count = src.new_zeros(size).scatter_add_(0, index, src.new_ones(index.numel()))
            count_shape = [1] * src.ndim
            count_shape[dim] = size
            result = result / count.clamp_min(1).reshape(count_shape)
        return result
    if reduce == "max":
        result = src.new_full(shape, -float("inf")).scatter_reduce_(dim, expanded, src, reduce="amax")
        return torch.where(torch.isneginf(result), torch.zeros_like(result), result)
    raise ValueError(f"Unsupported reduction: {reduce}")


def softmax(src, index, num_nodes):
    max_by_group = scatter(src.detach(), index, dim_size=num_nodes, reduce="max")
    ex = (src - max_by_group[index]).exp()
    return ex / scatter(ex, index, dim_size=num_nodes)[index].clamp_min(torch.finfo(src.dtype).tiny)
