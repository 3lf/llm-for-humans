import numpy as np

from ch06_scaling_laws import REFIT, budget
from figlib import DASH, MIN_SIZE, RAMP, Axes, Fig, fa, figure
from llmeng import results

BILLION = {1e9: "۱", 1e10: "۱۰", 1e11: "۱۰۰", 1e12: "۱٬۰۰۰"}
SIZE_AXIS = "تعداد پارامتر مدل (میلیارد)"


def billions(value: float) -> str:
    return BILLION.get(value, fa(round(value / 1e9)))


@figure("ch06-valley")
def valley() -> Fig:
    """The reader sees a flat bottom for each budget, moving right as it grows."""
    fig = Fig(900, 600)
    ax = Axes(fig, 90, 90, 560, 400, (1e9, 1e12), (1.9, 2.2), xlog=True)
    ax.frame(
        [1e9, 1e10, 1e11, 1e12],
        [1.9, 2.0, 2.1, 2.2],
        SIZE_AXIS,
        "Loss پیش‌بینی‌شده",
        xfmt=billions,
        yfmt=lambda v: fa(v, 1),
    )
    sizes = np.logspace(9, 12, 241)
    plans = ((64, 14, "۶۴ کارت، دو هفته"), (256, 30, "۲۵۶ کارت، یک ماه"))
    plans += ((1_024, 90, "۱٬۰۲۴ کارت، سه ماه"),)
    for (gpus, days, name), color in zip(plans, RAMP[3:], strict=True):
        flops = budget(gpus, days)
        loss = REFIT.loss(sizes, flops / (6 * sizes))
        keep = loss <= 2.2
        ax.plot(sizes[keep], loss[keep], color, width=4)
        n, d = REFIT.optimum(flops)
        ax.point(n, REFIT.loss(n, d), "", color)
        ax.end_label(loss[keep][-1], name, color)
    return fig


@figure("ch06-fit")
def fit() -> Fig:
    """The reader sees a tight fit among the small runs and a wide fan far away."""
    data = results.load("ch06_fit")
    axis, (low, high) = np.array(data["axis"]), np.array(data["band"])
    slope, intercept = data["law"]
    target, (lo_t, hi_t) = data["target"], data["target_tokens"]

    def ratio(flops, size):
        return flops / (6 * np.asarray(size) ** 2)

    fig = Fig(900, 600)
    ax = Axes(fig, 90, 90, 760, 390, (1e18, 1e25), (0, 50), xlog=True)
    powers = {10.0**k: k for k in range(18, 26)}
    ax.frame(
        list(powers),
        range(0, 51, 10),
        "بودجه آموزش (FLOP)، توان ده",
        "توکن برای هر پارامتر، در نقطه بهینه",
        xfmt=lambda v: fa(powers[v]),
    )
    ax.band(axis, ratio(axis, high), ratio(axis, low), "blue")
    truth = [ratio(c, REFIT.optimum(c)[0]) for c in axis]
    ax.plot(axis, truth, "gray", width=3, dash="10 8")
    ax.plot(axis, ratio(axis, np.exp(intercept + slope * np.log(axis))), "blue")
    for flops, size in data["bottoms"]:
        fig.dot(ax.px(flops), ax.py(ratio(flops, size)), 6, "amber")
    x = ax.px(target)
    fig.line(x, ax.y, x, ax.y + ax.h, "red", 2.5, "8 7")
    fig.text(x, ax.y - 22, "بودجه هدف", MIN_SIZE, "red", 600)
    fig.text(ax.px(2e19), ax.py(37), "اجراهای کوچیک", MIN_SIZE, "amber", 700)
    label = f"{fa(round(lo_t))} تا {fa(round(hi_t))}"
    fig.text(x + 14, ax.py(34), label, MIN_SIZE, "blue", 700, "left", halo=True)
    fig.arrow(x + 70, ax.py(32), x + 70, ax.py(hi_t) + 6, "blue", 2)
    end = ax.px(4e24)
    fig.text(end, ax.py(5), "فرمول مبنا", MIN_SIZE, "gray", 600)
    fig.arrow(
        end, ax.py(7.5), end, ax.py(ratio(4e24, REFIT.optimum(4e24)[0])) + 6, "gray", 2
    )
    return fig


@figure("ch06-lifetime")
def lifetime() -> Fig:
    """The reader sees the cheapest model move left as served tokens grow."""
    flops = 1e23
    target = REFIT.loss(*REFIT.optimum(flops))
    fig = Fig(900, 600)
    ax = Axes(fig, 90, 90, 600, 400, (5e9, 3e11), (1.0, 2.0), xlog=True)
    ax.frame(
        [5e9, 1e10, 2e10, 5e10, 1e11, 2e11],
        [1.0, 1.25, 1.5, 1.75, 2.0],
        SIZE_AXIS,
        "کل محاسبات نسبت به کمترین مقدار",
        xfmt=billions,
        yfmt=lambda v: fa(v, 2),
    )
    sizes = np.logspace(np.log10(5e9), np.log10(3e11), 401)
    tokens = np.array([REFIT.tokens_for(n, target) for n in sizes])
    cases = ((0, "فقط آموزش"), (1e12, "۱ تریلیون\nتوکن"), (1e13, "۱۰ تریلیون\nتوکن"))
    for (served, name), color in zip(cases, RAMP[3:], strict=True):
        total = 6 * sizes * tokens + 2 * sizes * served
        ratio = total / total.min()
        keep = ratio <= 2.0
        ax.plot(sizes[keep], ratio[keep], color, width=4, dash=DASH.get("main"))
        best = int(np.argmin(total))
        ax.point(sizes[best], 1.0, "", color)
        best_x = sizes[best:][ratio[best:] <= 1.9][-1]
        fig.text(ax.px(best_x) + 12, ax.py(1.9), name, MIN_SIZE, color, 700, "left")
    return fig
