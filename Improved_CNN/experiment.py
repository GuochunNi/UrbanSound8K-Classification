"""Select the architecture variant and checkpoint using fold 9 only."""
import csv
import json
from time import perf_counter

import torch
from torch import nn
from audio_data import MODELS, OUT, cached, dataset, digest, project
from network import ImprovedCNN, infer

SEED, BATCH, EPOCHS, PATIENCE = 42, 64, 30, 8
LR, WD = .001, .01


def train_variant(name, train, validation, augmented):
    x, y = train
    vx, vy = validation
    torch.manual_seed(SEED)
    order = torch.Generator().manual_seed(SEED)
    model = ImprovedCNN(augmented).to(memory_format=torch.channels_last)
    model.fit_stats(x)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=1e-5) if augmented else None
    criterion = nn.CrossEntropyLoss()
    path = MODELS / f"{name}.pth"
    best = None
    start = perf_counter()
    with (OUT / f"{name}_history.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "lr", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"])
        for epoch in range(1, EPOCHS+1):
            tic = perf_counter()
            rate = opt.param_groups[0]["lr"]
            model.train()
            loss_sum, correct = 0., 0
            for batch in torch.randperm(len(x), generator=order).split(BATCH):
                opt.zero_grad(set_to_none=True)
                out = model(x[batch])
                loss = criterion(out, y[batch])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss.")
                loss.backward()
                opt.step()
                loss_sum += loss.item()*len(batch)
                correct += (out.detach().argmax(1) == y[batch]).sum().item()
            logits = infer(model, vx)
            vloss = criterion(logits, vy).item()
            acc = (logits.argmax(1) == vy).sum().item() / len(vy)
            elapsed = perf_counter()-tic
            log.writerow([epoch, rate, loss_sum/len(y), correct/len(y), vloss, acc, elapsed])
            stream.flush()
            print(f"{name} {epoch:02} train={correct/len(y):.2%} val={acc:.2%} loss={vloss:.4f} {elapsed:.1f}s", flush=True)
            if best is None or acc > best["val_accuracy"]:
                best = dict(variant=name, epoch=epoch, val_accuracy=acc, val_loss=vloss)
                torch.save(model.state_dict(), path)
            if schedule:
                schedule.step()
            if epoch - best["epoch"] >= PATIENCE:
                break
    best.update(epochs_run=epoch, training_seconds=perf_counter()-start, sha256=digest(path),
                parameters=sum(p.numel() for p in model.parameters()))
    print(best, flush=True)
    return best


def run(root):
    data, groups = dataset(root)
    train, val = [cached(data, groups[k], k) for k in ("train", "validation")]
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    trials = [train_variant("logmel", train, val, False),
              train_variant("augmented", train, val, True)]
    winner = max(trials, key=lambda r: r["val_accuracy"])
    decision = dict(selection="highest fold 9 accuracy; earliest epoch, then first variant on ties",
                    winner=winner["variant"], trials=trials, seed=SEED, batch_size=BATCH,
                    max_epochs=EPOCHS, patience=PATIENCE, learning_rate=LR, weight_decay=WD)
    (OUT / "selection.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print("Locked", winner["variant"])


if __name__ == "__main__":
    run(project())
