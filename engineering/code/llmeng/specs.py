"""The two models that the book reuses in every part, and one small student.

NOKHODI is small enough to train on a laptop in about half a minute. REF_8B has
the shape of a common open-weight 8B model, and is only used in calculations.
"""

from dataclasses import dataclass, replace

GIB = 1024**3
MIB = 1024**2
KIB = 1024
GB = 10**9


@dataclass(frozen=True)
class ModelSpec:
    """Shape of a dense decoder-only Transformer with a gated FFN."""

    name: str
    vocab: int
    layers: int
    d_model: int
    heads: int
    kv_heads: int
    head_dim: int
    d_ff: int
    tied: bool

    def __post_init__(self) -> None:
        if self.heads % self.kv_heads:
            raise ValueError("heads must be divisible by kv_heads")

    # region param-count
    @property
    def attention_params(self) -> int:
        """Q and O are full width; K and V shrink with the number of KV heads."""
        q_and_o = 2 * self.d_model * self.heads * self.head_dim
        k_and_v = 2 * self.d_model * self.kv_heads * self.head_dim
        return q_and_o + k_and_v

    @property
    def ffn_params(self) -> int:
        return 3 * self.d_model * self.d_ff  # up, gate, down

    @property
    def layer_params(self) -> int:
        return self.attention_params + self.ffn_params + 2 * self.d_model

    @property
    def params(self) -> int:
        tables = self.vocab * self.d_model * (1 if self.tied else 2)
        return tables + self.layers * self.layer_params + self.d_model

    # endregion

    @property
    def multiplied_params(self) -> int:
        """Parameters that every token is multiplied with.

        A separate input embedding table is only a lookup: one row per token.
        """
        lookup_only = 0 if self.tied else self.vocab * self.d_model
        return self.params - lookup_only

    def with_(self, **changes) -> "ModelSpec":
        """Return a copy with some fields changed."""
        return replace(self, **changes)


NOKHODI = ModelSpec(
    name="nokhodi",
    vocab=2_048,
    layers=4,
    d_model=256,
    heads=4,
    kv_heads=4,
    head_dim=64,
    d_ff=768,
    tied=True,
)

REF_8B = ModelSpec(
    name="ref-8b",
    vocab=128_000,
    layers=32,
    d_model=4_096,
    heads=32,
    kv_heads=8,
    head_dim=128,
    d_ff=14_336,
    tied=False,
)

# The shape of a common open-weight 3B model: the tables share their weights.
REF_3B = REF_8B.with_(
    name="ref-3b", layers=28, d_model=3_072, heads=24, d_ff=8_192, tied=True
)
