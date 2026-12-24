"""Train the 3D CNN with several seeds; keep the epoch with the best validation AUC. Saves logits for evaluation."""
import json, sys, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from noduler.data import load
from noduler.model import Nodule3DCNN

torch.set_num_threads(2)

def augment(x):
    # random flips on each axis and a random 90-degree turn in the axial plane: nodules have no fixed orientation
    for ax in (2, 3, 4):
        if torch.rand(1) < 0.5:
            x = x.flip(ax)
    return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(3, 4))

def predict(model, x, bs=128):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(torch.from_numpy(x[i:i + bs]).unsqueeze(1)).numpy())
    return np.concatenate(out)

def run(seed, data, epochs=25, bs=32):
    torch.manual_seed(seed); np.random.seed(seed)
    (xtr, ytr), (xva, yva), (xte, _) = data["train"], data["val"], data["test"]
    model = Nodule3DCNN()
    pos_weight = torch.tensor((ytr == 0).sum() / (ytr == 1).sum(), dtype=torch.float32)   # class imbalance
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(xtr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = augment(torch.from_numpy(xtr[idx]).unsqueeze(1))
            loss = loss_fn(model(xb), torch.from_numpy(ytr[idx]).float())
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        auc = roc_auc_score(yva, predict(model, xva)); hist.append(round(auc, 4))
        if auc > best:
            best, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, f"docs/model_seed{seed}.pt")
    return predict(model, xva), predict(model, xte), best, hist

if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    data, out = load(), {}
    for s in seeds:
        t = time.time()
        lv, lt, best, hist = run(s, data)
        out[s] = {"val_logits": lv.tolist(), "test_logits": lt.tolist(), "best_val_auc": best, "val_auc_by_epoch": hist}
        print(f"seed {s}: best val AUC {best:.3f} ({time.time()-t:.0f}s)", flush=True)
    json.dump(out, open("docs/logits.json", "w"))
