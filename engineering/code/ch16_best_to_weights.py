"""Chapter 16: pay for best-of-4 once: train the policy on its own best answers."""

import torch

from ch16_dpo import sft_loss, to_tensors, train
from ch16_policy import (
    decode_answers,
    encode_prompts,
    fits,
    human_replies,
    right_share,
    sample,
    spread,
    start_policy,
)
from ch16_preferences import read, score_texts, with_own_answers
from ch16_preferences import train as train_reward_model
from llmeng.data import Preference, make_tickets
from llmeng.model import GPT

N, SEEDS = 4, 3


# region winners
def winners(judge: GPT, tickets: list[Preference], texts: list[str]) -> list[str]:
    """texts holds N answers for each ticket in a row; keep the best of each N."""
    prompts = [t.prompt for t in tickets for _ in range(N)]
    best = score_texts(judge, prompts, texts).view(-1, N).argmax(1).tolist()
    return [texts[i * N + j] for i, j in enumerate(best)]


# endregion


def write_pool(tickets: list[Preference]) -> list[str]:
    policy = start_policy()
    torch.manual_seed(1)
    prompts = encode_prompts([t.prompt for t in tickets for _ in range(N)])
    parts = prompts.to(policy.embed.weight.device).split(640)
    return [text for part in parts for text in read(policy, part)]


@torch.no_grad()
def writes_right(model: GPT) -> dict[str, float]:
    """The test of ch16_dpo.py: free answers for 128 new tickets, four for each."""
    tickets = [t for t in make_tickets(200, seed=777) if fits(t.prompt)][:128]
    questions = encode_prompts([t.prompt for t in tickets for _ in range(4)])
    torch.manual_seed(0)
    answers = sample(model, questions.to(model.embed.weight.device))
    truth = [t.reply for t in tickets for _ in range(4)]
    return {"right": right_share(decode_answers(answers), truth)}


def main() -> None:
    pairs = human_replies(1_000, seed=2)
    pool, labeled = write_pool(pairs), with_own_answers(pairs)
    truth = [p.chosen for p in pairs]
    repeated = [t for t in truth for _ in range(N)]
    print(
        f"answers of the start policy that are right: {right_share(pool, repeated):.2f}"
    )
    device = start_policy().embed.weight.device
    chosen, after = [], []
    for seed in range(SEEDS):
        judge = train_reward_model(labeled, seed)
        best = winners(judge, pairs, pool)
        chosen.append(right_share(best, truth))
        data = to_tensors(
            [Preference(p.prompt, b, b, "") for p, b in zip(pairs, best, strict=True)],
            device,
        )
        after.append(train(data, sft_loss, 1e-4, seed, writes_right)[-1]["right"])
    print(f"winners among {N} that are right:             {spread(chosen)}")
    print(f"one answer after SFT on the winners:        {spread(after)}")


if __name__ == "__main__":
    main()
