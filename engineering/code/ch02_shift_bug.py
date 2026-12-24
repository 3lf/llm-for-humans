"""Chapter 2: the most famous training bug, and the two numbers that show it."""

import torch

from llmeng.data import load_tokenizer
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.train import loss_on, pick_device, sample_batch, split_corpus

STEPS, SHOWN = 60, (0, 20, 40, 59)


# region shift-bug
def train_log(shifted: bool) -> tuple[GPT, list[float]]:
    """Without the shift, the target of each token is the token itself."""
    torch.manual_seed(0)
    rng, device = torch.Generator().manual_seed(0), pick_device()
    model, ids = GPT(NOKHODI).to(device), split_corpus()[0]
    optimizer, losses = torch.optim.AdamW(model.parameters(), lr=1e-3), []
    for _ in range(STEPS):
        inputs, targets = (x.to(device) for x in sample_batch(ids, 16, 128, rng))
        loss = loss_on(model, inputs, targets if shifted else inputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


# endregion


@torch.no_grad()
def held_out(model: GPT) -> tuple[float, float]:
    """Loss on new text for the wrong question and for the right one."""
    ids = split_corpus()[1][:4_097].to(next(model.parameters()).device)
    inputs, targets = ids[:-1].view(32, 128), ids[1:].view(32, 128)
    return loss_on(model, inputs, inputs).item(), loss_on(model, inputs, targets).item()


def main() -> None:
    print("step      " + "".join(f"{step:>7}" for step in SHOWN) + "   new text")
    for name, shifted in (("correct", True), ("no shift", False)):
        model, losses = train_log(shifted)
        copy, next_token = held_out(model)
        row = "".join(f"{losses[step]:>7.2f}" for step in SHOWN)
        print(f"{name:<10}{row} {next_token if shifted else copy:>10.2f}")
    print(f"the model without the shift, asked for the next token: {next_token:.2f}")

    tokenizer = load_tokenizer()
    prompt = torch.tensor([tokenizer.encode("حافظه پر می‌شه")])
    text = model.generate(prompt.to(pick_device()), new_tokens=6)[0].tolist()
    print("it writes:", tokenizer.decode(text))


if __name__ == "__main__":
    main()
