"""Chapter 19: shared scales, outliers in activations, and a quantized KV cache."""

from statistics import NormalDist

import torch
from torch import Tensor, nn

from ch19_quantization import awq, fake_quantize, linear_layers, output_error
from llmeng import results
from llmeng.model import GPT, KVCache
from llmeng.train import load_base, sample_batch, split_corpus, val_loss

FP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
FP4_LEVELS = torch.cat((-FP4.flip(0), FP4[1:]))


# region shared-scale
def nearest(values: Tensor, levels: Tensor) -> Tensor:
    return levels[(values[..., None] - levels).abs().argmin(-1)]


def mxfp4(x: Tensor) -> Tensor:
    """32 values share a power of two."""
    blocks = x.reshape(-1, 32)
    top = blocks.abs().amax(1, keepdim=True)
    top = top.masked_fill(top == 0, 1)
    scale = 2.0 ** (top.log2().floor() - 2)  # the largest value lands in [4, 8)
    return (nearest(blocks / scale, FP4_LEVELS) * scale).reshape(x.shape)


def nvfp4(x: Tensor) -> Tensor:
    """16 values share an FP8 scale, which has 3 mantissa bits."""
    blocks = x.reshape(-1, 16)
    exact = blocks.abs().amax(1, keepdim=True) / 6  # the largest value becomes 6
    exact = exact.masked_fill(exact == 0, 1)
    unit = 2.0 ** (exact.log2().floor() - 3)
    scale = (exact / unit).round() * unit
    return (nearest(blocks / scale, FP4_LEVELS) * scale).reshape(x.shape)


# endregion


# region nf4
def nf4_levels() -> Tensor:
    """16 levels at the quantiles of a normal distribution, scaled to [-1, 1]."""
    top, quantile = 0.9677083, NormalDist().inv_cdf
    positive = [quantile(top + (0.5 - top) * i / 8) for i in range(8)]
    negative = [-quantile(top + (0.5 - top) * i / 7) for i in range(7)]
    levels = torch.tensor(sorted([0.0, *positive, *negative]))
    return levels / levels.max()


def nf4(x: Tensor) -> Tensor:
    blocks = x.reshape(-1, 64)
    scale = blocks.abs().amax(1, keepdim=True)
    scale = scale.masked_fill(scale == 0, 1)
    return (nearest(blocks / scale, nf4_levels()) * scale).reshape(x.shape)


# endregion

FORMATS = {
    "INT4": lambda x: fake_quantize(x, 4, 32),
    "MXFP4": mxfp4,
    "NVFP4": nvfp4,
    "NF4": nf4,
}


def format_errors(low: float, trials: int = 500) -> dict[str, tuple[float, float]]:
    """64 values: 63 are normal with std 1, one is between low and 2 * low.

    Returns the RMS error of the normal values and the relative error of the large
    one. Eight sizes between low and 2 * low remove the effect of a lucky scale.
    """
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(8, trials, 64, generator=rng)
    if low:
        x[:, :, 0] = low * 2 ** (torch.arange(8) / 8)[:, None]
    errors = {}
    for name, quantize in FORMATS.items():
        gap = (quantize(x) - x).abs()
        normal = gap[..., 1:].pow(2).mean().sqrt().item()
        errors[name] = (normal, (gap[..., 0] / x[..., 0].abs()).mean().item())
    return errors


# region rotation
def hadamard(size: int) -> Tensor:
    """An orthogonal matrix of +1 and -1, divided by the square root of its size."""
    h = torch.ones(1, 1)
    while len(h) < size:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h / size**0.5


def smooth(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """SmoothQuant: divide each input channel by s and multiply its weights by s."""
    x_peak, w_peak = x.abs().amax(0), w.abs().amax(0)
    s = (x_peak / w_peak.masked_fill(w_peak == 0, 1)).sqrt()
    s = s.masked_fill((x_peak == 0) | (w_peak == 0), 1)
    return x / s, w * s


def rotate(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """W x = (W Q)(Q^T x): each channel now carries a part of every channel."""
    q = hadamard(w.shape[1])
    return x @ q, w @ q


# endregion


@torch.no_grad()
def layer_inputs(model: GPT, name: str, ids: Tensor) -> Tensor:
    captured = []
    layer = linear_layers(model)[name]
    hook = layer.register_forward_pre_hook(lambda _m, args: captured.append(args[0]))
    tokens, _ = sample_batch(ids, 8, 256, torch.Generator().manual_seed(6))
    model(tokens.to(next(model.parameters()).device))
    hook.remove()
    return captured[0].flatten(0, 1).cpu()


def int_product(x: Tensor, w: Tensor, bits: int) -> Tensor:
    """Use one scale for all inputs and one for each row of the weights."""
    q_x = fake_quantize(x, bits, x.numel())
    q_w = fake_quantize(w, bits, w.shape[1])
    return q_x @ q_w.T


def print_rounding(x: Tensor, w: Tensor, widths: tuple[int, ...]) -> None:
    pairs = [(x, w), smooth(x, w), rotate(x, w)]
    exact = x @ w.T
    print("bits    plain   SmoothQuant   rotation")
    for bits in widths:
        outputs = [int_product(*pair, bits) for pair in pairs]
        errors = [
            100 * ((y - exact).norm() / exact.norm()).item() ** 2 for y in outputs
        ]
        print(f"{bits:>4} {errors[0]:>8.2f} {errors[1]:>13.2f} {errors[2]:>10.2f}")
        if bits == 4:
            plain = outputs[0]
            print(f"plain INT4: {plain.count_nonzero():,} of {plain.numel():,} nonzero")


def print_activations(model: GPT, ids: Tensor) -> None:
    name = "2.ffn.up"
    x, w = layer_inputs(model, name, ids), linear_layers(model)[name].weight.data.cpu()
    peak = x.abs().amax(0)
    print(f"\ninputs of layer {name}: largest channel / median channel")
    print(f"as trained: {(peak.max() / peak.median()).item():.1f}")
    fixed_x, fixed_w = x.clone(), w.clone()
    fixed_x[:, 7] *= 60  # the same function: only the split between x and W changes
    fixed_w[:, 7] /= 60
    assert torch.allclose(fixed_x @ fixed_w.T, x @ w.T, atol=1e-3)
    peak = fixed_x.abs().amax(0)
    print(f"with one planted channel: {(peak.max() / peak.median()).item():.1f}")
    print("output error in percent, inputs and weights both rounded")
    print_rounding(fixed_x, fixed_w, (8, 6, 4))

    moving = x.clone()
    rng = torch.Generator().manual_seed(0)
    channel = torch.randint(x.shape[1], (len(x),), generator=rng)
    moving[torch.arange(len(x)), channel] *= 60
    print("the large value moves: another channel in each token")
    print_rounding(moving, w, (8,))

    moment = (fixed_x.T @ fixed_x / len(x)).double()
    plain, careful = fake_quantize(fixed_w, 4, 32), awq(fixed_w, moment, 4, 32)
    print("only weights in INT4, group 32, inputs exact, one planted channel")
    print(f"plain rounding {100 * output_error(fixed_w, plain, moment):.2f}")
    print(f"AWQ            {100 * output_error(fixed_w, careful, moment):.2f}")


# region kv-axis
class RoundedKVCache(KVCache):
    """Round keys and values when the model reads them back."""

    def __init__(self, *args, k_bits: int, v_bits: int, k_axis: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.k_bits, self.v_bits, self.k_axis = k_bits, v_bits, k_axis

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        k, v = super().update(layer, k, v)  # [batch, heads, time, head_dim]
        if self.k_axis == "channel":  # one scale for a channel over all tokens
            k = fake_quantize(k.transpose(2, 3).contiguous(), self.k_bits, k.shape[2])
            k = k.transpose(2, 3)
        else:  # one scale for the vector of each token
            k = fake_quantize(k.contiguous(), self.k_bits, k.shape[3])
        return k, fake_quantize(v.contiguous(), self.v_bits, v.shape[3])


# endregion


class RoundedCacheModel(nn.Module):
    """The same model, but keys and values pass through a rounded cache."""

    def __init__(self, model: GPT, **options):
        super().__init__()
        self.model, self.options = model, options

    def forward(self, tokens: Tensor) -> Tensor:
        options = self.options | {"device": tokens.device}
        cache = RoundedKVCache(self.model.spec, *tokens.shape, **options)
        # Use the same steps for both axes. A scale must not see future keys.
        steps = [self.model(token, cache) for token in tokens.split(1, dim=1)]
        return torch.cat(steps, dim=1)


def main() -> None:
    print("one large value between 63 normal values (std 1)")
    print("RMS error of the normal values")
    print("large value " + "".join(f"{name:>8}" for name in FORMATS))
    sizes = {low: format_errors(low) for low in (0, 4, 8, 16, 32)}
    for low, errors in sizes.items():
        label = f"{low} to {2 * low}" if low else "none"
        print(f"{label:>11} " + "".join(f"{e[0]:>8.3f}" for e in errors.values()))
    print("relative error of the large value itself")
    clipped = "".join(f"{100 * e[1]:>7.1f}%" for e in sizes[16].values())
    print(f"{'16 to 32':>11} {clipped}")
    sweep = [[low, *(e[0] for e in errors.values())] for low, errors in sizes.items()]
    print("\nNF4 levels:", " ".join(f"{v:.2f}" for v in nf4_levels().tolist()))

    model = load_base()
    _, val_ids = split_corpus()
    print_activations(model, val_ids)

    def kv_loss(k_bits: int, v_bits: int, k_axis: str = "token") -> float:
        rounded = RoundedCacheModel(model, k_bits=k_bits, v_bits=v_bits, k_axis=k_axis)
        return val_loss(rounded, val_ids)

    exact = kv_loss(16, 16)
    print(f"\nKV cache of nokhodi: loss {exact:.3f} with 16 bits; increase below")
    print("bits   keys per token   keys per channel   only values")
    kv_rows = []
    for bits in (8, 4, 3, 2):
        rise = [
            kv_loss(*options) - exact
            for options in ((bits, 16), (bits, 16, "channel"), (16, bits))
        ]
        kv_rows.append([bits, *rise])
        print(f"{bits:>4} {rise[0]:>+16.3f} {rise[1]:>+18.3f} {rise[2]:>+13.3f}")
    data = {"formats": list(FORMATS), "sweep": sweep, "kv": kv_rows}
    results.save("ch19_formats", data)


if __name__ == "__main__":
    main()
