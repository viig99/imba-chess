"""Compare the gradients that each horizon sends into the shared value network."""
import torch
import torch.nn.functional as F

from preference_v2 import CHECKPOINT, LEARN, OUT, SEEDS, atomic_json, forward, setup


def main():
    torch.set_num_threads(4)
    _, _, model = setup()
    saved = torch.load(CHECKPOINT, weights_only=False, map_location="cpu", mmap=True)
    model.load_state_dict(saved["model"])
    model.requires_grad_(False)
    # All hidden layers of the value MLP, before either final linear readout.
    parameters = list(model.value_head[:-1].requires_grad_(True).parameters())
    names = ["main", "0.80", "0.90", "0.95"]
    matrices = []
    for seed in SEEDS:
        train = torch.load(OUT/f"train-{seed}.pt", weights_only=True)
        for b in train[:8]:
            out = forward(model, b)
            idx = b["supervised_indices"]
            logits = out["auxiliary_value_logits"][idx].view(-1, 3, 3)
            main_loss = F.cross_entropy(out["value_logits"][idx], b["value_target"][idx])
            losses = [main_loss] + [
                LEARN.auxiliary_value_weight * F.cross_entropy(
                    logits[:, h], b["auxiliary_value_target"][:, h]) for h in range(3)]
            gradients = torch.stack([torch.cat([p.flatten() for p in torch.autograd.grad(
                loss, parameters, retain_graph=True)]) for loss in losses])
            matrices.append(gradients @ gradients.T)
    gram = torch.stack(matrices)
    norms = gram.diagonal(dim1=1, dim2=2).sqrt()
    cosine = gram / (norms[:, :, None] * norms[:, None, :])
    combined = gram[:, 1:, 1:].sum((1, 2)).sqrt()
    result = dict(names=names, batches=len(gram), mean_cosine=cosine.mean(0).tolist(),
                  mean_norm=norms.mean(0).tolist(),
                  combined_aux_to_main=float((combined / norms[:, 0]).mean()))
    print(result)
    atomic_json(OUT/"gradients.json", result)


if __name__ == "__main__":
    main()
