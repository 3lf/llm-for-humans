import torch

from ch14_distributed_training import Ring, bubble
from ch14_memory import SHARDED, state_per_gpu
from figlib import DASH, Axes, Fig, fa, figure, on
from llmeng import results
from llmeng.cost import H100
from llmeng.specs import GIB, REF_8B


@figure("ch14-ring")
def ring() -> Fig:
    """The reader sees that each GPU finishes one piece, and then pieces travel."""
    size, cell = 4, 46
    devices = Ring(size)
    ones = [torch.ones(size) for _ in range(size)]
    totals = devices.all_reduce(ones)
    states = [[v.int().tolist() for v in ones], devices.trace[0], devices.trace[-1]]
    states.append([t.int().tolist() for t in totals])
    names = ["شروع", "بعد از نوبت ۱", "بعد از نوبت ۳", "بعد از نوبت ۶"]
    fig = Fig(900, 340)
    for i, (state, name) in enumerate(zip(states, names, strict=True)):
        x = 900 - 25 - (i + 1) * size * cell - i * 38
        fig.text(x + size * cell / 2, 46, name, 22, "gray", 600)
        fig.grid(x, 80, state, cell, high=size, fmt=fa)
        if i:
            fig.arrow(x + size * cell + 32, 172, x + size * cell + 6, 172, "gray")
    note = "هر ردیف یک GPU، هر ستون یک تکه، هر عدد: سهم چند GPU جمع شده"
    fig.text(450, 305, note, 22, "gray")
    return fig


@figure("ch14-who-holds-what")
def who_holds_what() -> Fig:
    """The reader sees that ZeRO-1 already brings the 8B model under 80 GiB."""
    gpus, scale = 8, 125.0
    parts = [(2, 0, "main", "وزن"), (2, 14, "violet", "گرادیان")]
    parts += [(12, 12, "gray", "بهینه‌ساز")]
    fig = Fig(900, 470)
    x, width = 150, 720
    for row, stage in enumerate(SHARDED):
        y = 90 + row * 78
        fig.text(x - 14, y + 26, stage, 24, "gray", 700, "right")
        order = list(SHARDED).index(stage)
        divided = {"وزن": order >= 3, "گرادیان": order >= 2, "بهینه‌ساز": order >= 1}
        bars = []
        for count, _, color, name in parts:
            share = gpus if divided[name] else 1
            size = REF_8B.params * count / share / GIB
            bars.append((size, color, ""))
        end = fig.stack(x, y, width, 52, bars, scale)
        total = state_per_gpu(REF_8B, stage, gpus) / GIB
        if stage == "DDP":  # the bar fills the row, so its number goes inside
            label = f"{fa(total, 1)} GiB"
            fig.text(end - 14, y + 26, label, 22, on("gray"), 700, "right")
        else:
            label = f"{fa(total, 1)} GiB"
            fig.text(end + 14, y + 26, label, 22, "gray", 700, "left", halo=True)
    limit = x + width * H100.memory_gib / scale
    fig.line(limit, 70, limit, 410, "red", 2.5, "8 7")
    size = f"بودجه فرضی {fa(H100.memory_gib)} GiB"
    fig.text(limit, 44, size, 22, "red", 600)
    fig.text(x, 44, f"حافظه هر کارت در گروه {fa(gpus)}تایی", 22, "gray", 600, "left")
    names = [("وزن", "main"), ("گرادیان", "violet"), ("نسخه FP32 و Adam", "gray")]
    for place, item in zip((870, 750, 580), names, strict=True):
        fig.legend(place, 440, [item])
    return fig


@figure("ch14-pipeline-bubble")
def pipeline() -> Fig:
    """The reader sees that 43 percent of the GPU time is empty."""
    stages, micro = 4, 4
    slots = 2 * (stages + micro - 1)
    fig, unit, x0 = Fig(900, 500), 55, 105
    for stage in range(stages):
        y = 80 + stage * 70
        fig.text(x0 - 12, y + 26, f"GPU {fa(stage + 1)}", 22, "gray", 600, "right")
        fig.rect(x0, y, unit * slots, 52, "red", r=2, width=0, hatch=True)
        for m in range(micro):
            forward = stage + m
            backward = slots // 2 + (stages - 1 - stage) + m
            for slot, color in ((forward, "main"), (backward, "teal")):
                x = x0 + slot * unit
                fig.rect(x, y, unit - 3, 52, color, r=4, width=1.5)
                fig.text(x + unit / 2 - 1.5, y + 26, fa(m + 1), 22, color, 700)
    half, end = x0 + unit * slots / 2, x0 + unit * slots
    fig.brace(x0, half - 3, 362, "رفت", "main")
    fig.brace(half, end, 362, "برگشت", "teal")
    fig.arrow(x0, 455, end, 455, "gray")
    fig.text(x0 - 12, 455, "زمان", 22, "gray", 600, "right")
    idle = round(100 * bubble(stages, micro))
    fig.text(end, 40, f"هاشور: بیکاری، {fa(idle)} درصد زمان", 22, "red", 700, "right")
    return fig


@figure("ch14-scaling")
def scaling() -> Fig:
    """The reader sees that a slow link turns more GPUs into no gain, or a loss."""
    data = results.load("ch14_distributed_training")["scaling"]
    fig = Fig(900, 600)
    ax = Axes(fig, 90, 90, 620, 390, (1, 32), (0.4, 32), True, True)
    ax.frame(
        data["gpus"],
        [0.5, 1, 2, 4, 8, 16, 32],
        "تعداد GPU",
        "چند برابر سریع‌تر از یک GPU",
    )
    ax.plot([1, 32], [1, 32], "gray", 2, "8 7")
    ax.end_label(32, "ایده‌آل", "gray")
    looks = {"NVLink 4": "teal", "400 Gb/s": "main", "25 Gb/s": "red"}
    for name, curve in data["speedup"].items():
        color = looks[name]
        xs = data["gpus"][: len(curve)]
        ax.plot(xs, curve, color, dash=DASH[color], dots=True)
        if name == "NVLink 4":
            ax.point(xs[-1], curve[-1], name, color, dx=-16, dy=-24, align="right")
        else:
            ax.end_label(curve[-1], name, color)
    return fig
