"""Chapter 15: the learning rate of LoRA is not the learning rate of full tuning."""

from ch15_lora import SEEDS, Recipe, topic_task, tuned
from llmeng import results
from llmeng.evaluate import spread, topic_f1
from llmeng.tasks import predict_topics
from llmeng.train import load_base

RATES = {0: (1e-4, 3e-4, 1e-3, 3e-3), 16: (3e-4, 1e-3, 3e-3, 1e-2)}


def main() -> None:
    base = load_base()
    data, test = topic_task()
    print("macro F1 after 200 steps, seeds 0 to 2: mean (lowest to highest)")
    saved = {}
    for rank, rates in RATES.items():
        name = f"LoRA r={rank}" if rank else "full tuning"
        for lr in rates:
            models = [tuned(base, Recipe(rank, lr), data, seed) for seed in SEEDS]
            scores = [topic_f1(test, predict_topics(model, test)) for model in models]
            saved.setdefault(name, []).append([lr, scores])
            print(f"{name:<12} lr {lr:.0e}   {spread(scores)}", flush=True)
    results.save("ch15_rates", saved)


if __name__ == "__main__":
    main()
