from .config import *
from .mlp import MLP
from .results import f1_bacc, slsn_pr_auc
from .rnn import GRUClassifier


def class_weights(y, power=WEIGHT_POWER):
    """Tempered inverse-frequency class weights: w_c proportional to (N / N_c)^power."""
    if power <= 0.0:
        return None
    cnt = np.bincount(y, minlength=N_CLASSES).astype(float)
    present = (cnt > 0).sum()
    raw = np.where(cnt > 0, (len(y) / (present * np.maximum(cnt, 1))) ** power, 0.0)
    mean_present = raw[cnt > 0].mean() if present > 0 else 1.0
    return torch.tensor(raw / max(mean_present, 1e-8), dtype=torch.float32)


def oversample(X, y, seed):
    if not HAVE_IMBLEARN:
        return X, y
    cnt = np.bincount(y)
    cnt = cnt[cnt > 0]
    try:
        k = min(5, cnt.min() - 1)
        if k >= 1:
            return SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y)
        return RandomOverSampler(random_state=seed).fit_resample(X, y)
    except Exception:
        return X, y


def train_nn(
    model, tr_in, ytr, va_in, yva, eval_in, lr, wd, weight,
    max_epochs, patience, run_seed=SEED, monitor="macro_f1", history=None, batch_size=BATCH,
):
    """Restore the best validation checkpoint, with optional early stopping."""
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    model = model.to(DEVICE)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    gen = torch.Generator().manual_seed(run_seed)
    loader = DataLoader(
        TensorDataset(*[T(a) for a in tr_in], T(ytr).long()),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    va = [T(a).to(DEVICE) for a in va_in]
    yva_t = T(yva).long().to(DEVICE)
    w_dev = None if weight is None else weight.to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=w_dev)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_score, state, bad, best_epoch = -np.inf, copy.deepcopy(model.state_dict()), 0, 0
    started = time.monotonic()
    log(f"Training {type(model).__name__} [seed={run_seed}]: train={len(ytr):,}, val={len(yva):,}, lr={lr}, wd={wd}, batch={batch_size}, monitor={monitor}")
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for *xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(*[x.to(DEVICE) for x in xb]), yb.to(DEVICE))
            loss_sum += loss.item() * len(yb)
            seen += len(yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            logits_va = model(*va)
            vl = crit(logits_va, yva_t).item()
            p_va = torch.softmax(logits_va, 1).cpu().numpy()

        if monitor == "slsn_pr_auc":
            score = slsn_pr_auc(yva, p_va)
        elif monitor == "macro_f1":
            score = f1_bacc(yva, p_va.argmax(1))[0]
        else:
            score = -vl

        if not np.isfinite(score):
            score = -vl

        log(f"  Epoch {epoch:03d}/{max_epochs} | train_loss={loss_sum/max(seen,1):.5f} | val_loss={vl:.5f} | {monitor}={score:.4f} | best={max(best_score,score):.4f} | elapsed={time.monotonic()-started:.1f}s")
        if history is not None:
            history.append(dict(epoch=epoch, train_loss=loss_sum / max(seen, 1), val_loss=vl, val_score=float(score)))
        if score > best_score + 1e-4:
            best_score, state, bad, best_epoch = score, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            bad += 1
            if patience is not None and bad >= patience:
                log(f"  Early stopping at epoch {epoch}; best {monitor}={best_score:.4f}")
                break
    if history is not None:
        for r in history:
            r['best_epoch'] = best_epoch
    log(f"Training finished in {time.monotonic()-started:.1f}s; restoring best weights")
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return {name: torch.softmax(model(*[T(a).to(DEVICE) for a in xs]), 1).cpu().numpy()
                for name, xs in eval_in.items()}


def fit_nn(kind, hp, D, seed, max_epochs, patience=15, monitor="macro_f1"):
    tr, va, te, y = D["tr"], D["va"], D["te"], D["y"]
    wp = hp.get("weight_power", WEIGHT_POWER)
    if kind == "MLP":
        Xtr, ytr = D["Z"][tr], y[tr]
        if hp.get("smote", False):
            Xtr, ytr = oversample(Xtr, ytr, seed)
            weight = None
        else:
            weight = class_weights(ytr, power=wp)
        model = MLP(D["Z"].shape[1], hp["hidden"], hp["dropout"])
        tr_in, va_in = [Xtr], [D["Z"][va]]
        ev = {"val": va_in, "test": [D["Z"][te]]}
    else:
        ytr, weight = y[tr], class_weights(y[tr], power=wp)
        model = GRUClassifier(D["T"].shape[1], hp["hidden"], hp["layers"], hp["dropout"], hp["static"])
        tr_in, va_in = [D["S"][tr], D["T"][tr]], [D["S"][va], D["T"][va]]
        ev = {"val": va_in, "test": [D["S"][te], D["T"][te]]}
    return train_nn(
        model, tr_in, ytr, va_in, y[va], ev, hp["lr"], hp["wd"], weight,
        max_epochs, patience, run_seed=seed, monitor=monitor,
    )
