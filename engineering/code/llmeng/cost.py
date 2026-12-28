"""The cost model of the book: bytes, FLOPs, and the time that they need.

Each function gives a ceiling from the device datasheet. Real systems are slower;
the efficiency arguments make that gap explicit instead of hiding it.
"""

from dataclasses import dataclass

from llmeng.specs import GIB, ModelSpec


# region device
@dataclass(frozen=True)
class Device:
    name: str
    memory_gib: float
    bandwidth: float  # bytes per second
    flops: float  # dense BF16/FP16 operations per second

    @property
    def ridge(self) -> float:
        """Intensity (FLOP per byte) where the bottleneck changes."""
        return self.flops / self.bandwidth


# endregion

# Tensor Core peak, dense, BF16 with FP32 accumulate.
# Sources: the hardware appendix of the book.
RTX_4090 = Device("RTX 4090", 24, 1_008e9, 165.2e12)
H100 = Device("H100 SXM", 80, 3_350e9, 989e12)

M4_PRO_BANDWIDTH = 273e9  # datasheet of the laptop of the book, bytes per second
DOLLARS_PER_HOUR = 3.0  # an assumption for renting one H100


def weight_bytes(spec: ModelSpec, bits: float = 16) -> float:
    """Memory that the weights occupy."""
    return spec.params * bits / 8


def weight_traffic(spec: ModelSpec, bits: float = 16) -> float:
    """Weight bytes that one forward pass reads, whatever the batch size."""
    return spec.multiplied_params * bits / 8


# region real-size
def bits_per_weight(bits: int, group: int) -> float:
    """Codes plus one FP16 scale and one zero point for each group."""
    return bits + (16 + bits) / group


def checkpoint_gib(spec: ModelSpec, bits: int, group: int) -> dict[str, float]:
    """Size of each part when the two token tables stay in BF16."""
    tables = 2 * spec.vocab * spec.d_model
    matrices = spec.layers * (spec.attention_params + spec.ffn_params)
    overhead = bits_per_weight(bits, group) - bits
    return {
        "tables": tables * 2 / GIB,
        "codes": matrices * bits / 8 / GIB,
        "scales": matrices * overhead / 8 / GIB,
    }


# endregion


def mean_bits(spec: ModelSpec, bits: int, group: int, tables: int = 2) -> float:
    """Bits for each weight. The file has two BF16 tables; a step reads only one.

    Tied tables are one table, and a step reads it.
    """
    tables = 1 if spec.tied else tables
    part = checkpoint_gib(spec, bits, group)
    weights = spec.params if tables == 2 else spec.multiplied_params
    total = part["tables"] * tables / 2 + part["codes"] + part["scales"]
    return total * GIB * 8 / weights


# region kv
def kv_bytes_per_token(spec: ModelSpec, bytes_per_value: float = 2) -> float:
    """One key and one value vector per layer and per KV head."""
    return 2 * spec.layers * spec.kv_heads * spec.head_dim * bytes_per_value


# endregion


def train_state_bytes(spec: ModelSpec, bytes_per_param: float = 16) -> float:
    """BF16 weight 2 + BF16 gradient 2 + FP32 master 4 + two Adam moments 8."""
    return spec.params * bytes_per_param


# region forward-flops
def forward_flops(spec: ModelSpec, new_tokens: int, context: int) -> float:
    """Matrix weights cost 2 FLOP per parameter and token; attention adds pairs.

    context is the mean number of visible positions for each new token.
    """
    linear = 2 * spec.multiplied_params * new_tokens
    attention = 4 * spec.layers * spec.heads * spec.head_dim * context * new_tokens
    return linear + attention


# endregion


@dataclass(frozen=True)
class StepTime:
    compute_s: float
    memory_s: float

    @property
    def seconds(self) -> float:
        """Compute and memory traffic overlap, so the slower one decides."""
        return max(self.compute_s, self.memory_s)

    @property
    def bound(self) -> str:
        return "compute" if self.compute_s > self.memory_s else "memory"


# region step-time
def step_time(
    spec: ModelSpec,
    device: Device,
    batch: int,
    new_tokens: int,
    context: int,
    weight_bits: float = 16,
    compute_eff: float = 1.0,
    memory_eff: float = 1.0,
    kv_bytes_per_value: float = 2,
) -> StepTime:
    """Time of one forward pass: decode has new_tokens=1, prefill has many.

    Full overlap of compute and memory is the best case. Without overlap the
    time is the sum of both, and near the ridge point a real step is slower.
    """
    flops = batch * forward_flops(spec, new_tokens, context)
    kv_read = batch * context * kv_bytes_per_token(spec, kv_bytes_per_value)
    traffic = weight_traffic(spec, weight_bits) + kv_read
    return StepTime(
        compute_s=flops / (device.flops * compute_eff),
        memory_s=traffic / (device.bandwidth * memory_eff),
    )


# endregion


# region capacity
def max_sequences(
    spec: ModelSpec,
    device: Device,
    context: int,
    weight_bits: float = 16,
    reserve_gib: float = 2.0,
    kv_bytes_per_value: float = 2,
) -> int:
    """How many sequences of this length fit next to the weights."""
    free = (device.memory_gib - reserve_gib) * GIB - weight_bytes(spec, weight_bits)
    kv = context * kv_bytes_per_token(spec, kv_bytes_per_value)
    return max(0, int(free // kv))


# endregion
