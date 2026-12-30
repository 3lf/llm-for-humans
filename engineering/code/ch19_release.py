"""Chapter 19: accept or reject a smaller file: ticket topics first, then speed."""

from torch import Tensor

from ch19_quantization import fake_quantize, quantized_copy
from llmeng import results
from llmeng.cost import H100, mean_bits, step_time
from llmeng.data import Ticket, make_tickets
from llmeng.evaluate import WordCounter, macro_f1, paired_interval
from llmeng.model import GPT
from llmeng.serving import EFFICIENCY, OUTPUT, PROMPT
from llmeng.specs import REF_8B
from llmeng.tasks import encode_chat, predict_topics, sft
from llmeng.train import load_base

TRAIN, TEST, RARE = 1_000, 4_000, "لغو"


def tuned_model(tickets: list[Ticket], seed: int) -> GPT:
    """Another seed gives another base model and another order of the tickets."""
    model = load_base(seed=seed)
    data = [encode_chat(t.prompt, t.answer) for t in tickets]
    sft(model, data, steps=200, lr=3e-4, seed=seed)
    return model


def round_topics(
    model: GPT, tickets: list[Ticket], bits: int, group: int | None
) -> list[str]:
    """The answers after rounding. group None: one scale for each matrix."""

    def quantizer(_name: str, w: Tensor) -> Tensor:
        return fake_quantize(w, bits, group or w.numel())

    return predict_topics(quantized_copy(model, quantizer), tickets)


# region damage
def damage(before: list[str], after: list[str], truth: list[str]) -> dict:
    """What rounding did to the answers of one model on the same tickets."""
    pairs = list(zip(before, after, strict=True))
    right = [
        [float(p == t) for p, t in zip(answers, truth, strict=True)]
        for answers in (before, after)
    ]
    rare = [
        (b == t, a == t) for (b, a), t in zip(pairs, truth, strict=True) if t == RARE
    ]
    return {
        "f1": macro_f1(truth, after),
        "changed": sum(b != a for b, a in pairs) / len(pairs),
        "difference": paired_interval(*right),
        "rare": sum(a for _, a in rare) / len(rare) if rare else None,
        "rare_lost": sum(before > after for before, after in rare),
        "rare_won": sum(before < after for before, after in rare),
    }


# endregion


def print_damage(test: list[Ticket], tickets: list[Ticket]) -> dict:
    model, truth = tuned_model(tickets, seed=0), [t.label for t in test]
    words = macro_f1(truth, [WordCounter(tickets).predict(t) for t in test])
    before = predict_topics(model, test)
    count = "1 new ticket" if len(test) == 1 else f"{len(test):,} new tickets"
    print(f"ticket topics, {count}, macro F1; word counter {words:.3f}")
    n = truth.count(RARE)
    subject = "1 ticket belongs" if n == 1 else f"{n} tickets belong"
    print(f"{subject} to the smallest topic")
    print(
        "weights          macro F1   changed   accuracy change (95%)   smallest topic"
    )
    record = {}

    def show(name: str, after: list[str]) -> None:
        row = damage(before, after, truth)
        mean, low, high = (100 * v for v in row["difference"])
        change = f"{mean:+.1f} ({low:+.1f} to {high:+.1f})"
        rare = "داده نداریم" if row["rare"] is None else f"{row['rare']:.1%}"
        print(
            f"{name:<16} {row['f1']:>8.3f} {100 * row['changed']:>8.1f}%"
            f" {change:>23} {rare:>16}",
            flush=True,
        )
        record[name] = row

    show("FP32", before)
    for bits in (8, 4, 3, 2):
        for name, group in (("group 32", 32), ("one scale", None)):
            show(f"INT{bits}, {name}", round_topics(model, test, bits, group))
    return record


def print_other_models(
    test: list[Ticket], tickets: list[Ticket], first: dict
) -> dict[str, list[dict]]:
    """The same test for two more tuned models. first: the rows of model 0."""
    settings = {
        "INT3, group 32": (3, 32),
        "INT2, group 32": (2, 32),
        "INT2, one scale": (2, None),
    }
    rows = {name: [first[name]] for name in ("FP32", *settings)}
    truth = [t.label for t in test]
    for seed in (1, 2):
        model = tuned_model(tickets, seed)
        before = predict_topics(model, test)
        rows["FP32"].append(damage(before, before, truth))
        for name, (bits, group) in settings.items():
            after = round_topics(model, test, bits, group)
            rows[name].append(damage(before, after, truth))
    print("\nthree tuned models: macro F1, and tickets of the smallest topic")
    print("that became wrong / became right after rounding")
    for name, runs in rows.items():
        cells = [
            f"{r['f1']:.3f} داده نداریم"
            if r["rare"] is None
            else f"{r['f1']:.3f} {r['rare_lost']:>4} /{r['rare_won']:>2}"
            for r in runs
        ]
        print(f"{name:<16} " + "   ".join(cells))
    return rows


def print_speed() -> None:
    context = PROMPT + OUTPUT // 2
    print("\none decode step of the 8B model on H100, in ms")
    print("batch     BF16     INT8     INT4   INT4 + 8-bit KV   gain of INT4")
    for batch in (1, 16, 64, 128):
        cells = []
        for bits, group, kv in ((16, 0, 2), (8, 128, 2), (4, 32, 2), (4, 32, 1)):
            stored = mean_bits(REF_8B, bits, group, tables=1) if group else bits
            options = EFFICIENCY | {"weight_bits": stored, "kv_bytes_per_value": kv}
            step = step_time(REF_8B, H100, batch, 1, context, **options)
            cells.append(1e3 * step.seconds)
        print(
            f"{batch:>5} {cells[0]:>8.1f} {cells[1]:>8.1f} {cells[2]:>8.1f}"
            f" {cells[3]:>17.1f} {cells[0] / cells[2]:>13.1f}x"
        )


def main() -> None:
    test, tickets = make_tickets(TEST, seed=2), make_tickets(TRAIN, seed=1)
    record = print_damage(test, tickets)
    record["three models"] = print_other_models(test, tickets, record)
    results.save("ch19_release", record)
    print_speed()


if __name__ == "__main__":
    main()
