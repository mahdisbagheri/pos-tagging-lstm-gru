"""Training, evaluation and error-analysis utilities shared by both releases."""
import time
import torch
from torch.utils.data import DataLoader
from pos_lstm import TAGS, PAD_TAG_ID, token_loss, token_metrics, EarlyStopping

def train_model(model, train_loader, val_loader, epochs=20, lr=0.002, device='cpu', patience=4, min_delta=0.001):
    """Train up to epochs, stop on validation macro F1, and restore best weights.

    The EarlyStopping implementation is defined in pos_lstm.py.
    Never use the test set for checkpoint selection.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    stopper = EarlyStopping(patience=patience, min_delta=min_delta)
    history = {'train_loss': [], 'val_accuracy': [], 'val_macro_f1': [], 'epoch_seconds': []}
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        total_loss = 0.0
        batches = 0
        for tokens, labels, lengths, _ in train_loader:
            tokens, labels = (tokens.to(device), labels.to(device))
            optimizer.zero_grad()
            logits = model(tokens, lengths)
            loss = token_loss(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        report = evaluate_model(model, val_loader, device=device)
        history['train_loss'].append(total_loss / max(batches, 1))
        history['val_accuracy'].append(report['accuracy'])
        history['val_macro_f1'].append(report['macro_f1'])
        history['epoch_seconds'].append(time.monotonic() - started)
        print(f"Epoch {epoch}/{epochs}: train_loss={history['train_loss'][-1]:.4f}, val_acc={report['accuracy']:.4f}, val_macro_f1={report['macro_f1']:.4f}, seconds={history['epoch_seconds'][-1]:.1f}")
        if stopper.step(model, report['macro_f1'], epoch):
            print(f'Early stopping after {epoch} epochs ({patience} consecutive non-improving epochs).')
            break
    stopper.restore_best(model)
    history['best_epoch'] = stopper.best_epoch
    history['best_val_macro_f1'] = stopper.best_f1
    history['epochs_ran'] = len(history['train_loss'])
    history['stopped_early'] = history['epochs_ran'] < epochs
    print(f'Restored weights from epoch {stopper.best_epoch}; best validation macro F1={stopper.best_f1:.4f}.')
    return history

@torch.no_grad()
def evaluate_model(model, loader, device='cpu'):
    model.eval()
    true, pred = ([], [])
    for x, y, lengths, _ in loader:
        x = x.to(device)
        logits = model(x, lengths).cpu()
        ok = y != PAD_TAG_ID
        true.append(y[ok])
        pred.append(logits.argmax(-1)[ok])
    y = torch.cat(true)
    p = torch.cat(pred)
    logits = torch.nn.functional.one_hot(p, num_classes=len(TAGS)).float()
    return token_metrics(logits, y)

@torch.no_grad()
def by_length(model, loader, device='cpu'):
    model.eval()
    buckets = {'1-10': ([], []), '11-20': ([], []), '21-40': ([], []), '41+': ([], [])}
    for x, y, lengths, _ in loader:
        logits = model(x.to(device), lengths).cpu().argmax(-1)
        for j, L in enumerate(lengths.tolist()):
            label = '1-10' if L <= 10 else '11-20' if L <= 20 else '21-40' if L <= 40 else '41+'
            buckets[label][0].extend(y[j, :L].tolist())
            buckets[label][1].extend(logits[j, :L].tolist())
    result = {}
    for name, (gold, guess) in buckets.items():
        if not gold:
            continue
        pred = torch.nn.functional.one_hot(torch.tensor(guess), num_classes=len(TAGS)).float()
        result[name] = token_metrics(pred, torch.tensor(gold))
    return result

@torch.no_grad()
def sample_errors(model, loader, limit=5, device='cpu'):
    model.eval()
    examples = []
    for x, y, lengths, words in loader:
        pred = model(x.to(device), lengths).cpu().argmax(-1)
        for j, L in enumerate(lengths.tolist()):
            wrong = [i for i in range(L) if pred[j, i] != y[j, i]]
            if wrong:
                examples.append({'sentence': ' '.join(words[j]), 'errors': [(words[j][i], TAGS[int(y[j, i])], TAGS[int(pred[j, i])]) for i in wrong[:8]]})
                if len(examples) >= limit:
                    return examples
    return examples
