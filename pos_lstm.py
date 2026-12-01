"""HW4 Q3 POS tagging with a handwritten, differentiable LSTMCell.
The dataset parser excludes CoNLL-U multiword tokens and empty nodes.
"""
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset
TAGS = ('ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ', 'NOUN', 'NUM', 'PART', 'PRON', 'PROPN', 'PUNCT', 'SCONJ', 'SYM', 'VERB', 'X')
PAD_TOKEN = '<PAD>'
UNK_TOKEN = '<UNK>'
PAD_TAG_ID = -100

def parse_conllu(path):
    """Return [(tokens, UPOS_tags), ...]. Ignore metadata and range/decimal IDs."""
    sentences = []
    words, tags = ([], [])
    path = Path(path)

    def finish_sentence():
        if words:
            if len(words) != len(tags):
                raise ValueError(f'Token/tag misalignment in {path}')
            sentences.append((words.copy(), tags.copy()))
            words.clear()
            tags.clear()
    with path.open('r', encoding='utf-8') as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.rstrip('\r\n')
            if not line.strip():
                finish_sentence()
                continue
            if line.startswith('#'):
                continue
            fields = line.split('\t')
            if len(fields) != 10:
                raise ValueError(f'Invalid CoNLL-U row in {path} at line {line_number}: {line!r}')
            token_id = fields[0]
            if '-' in token_id or '.' in token_id:
                continue
            if not token_id.isdecimal():
                raise ValueError(f'Invalid token ID {token_id!r} at line {line_number}')
            word, upos = (fields[1], fields[3])
            if not word or upos not in TAGS:
                raise ValueError(f'Invalid form/UPOS at {path}:{line_number}: {word!r}, {upos!r}')
            words.append(word)
            tags.append(upos)
    finish_sentence()
    return sentences

def build_vocab(train, min_freq=2):
    """Build *only from training sentences* to avoid data leakage."""
    if min_freq < 1:
        raise ValueError('min_freq must be at least 1')
    counts = Counter((word.lower() for words, _ in train for word in words))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, count in counts.items():
        if count >= min_freq and word not in vocab:
            vocab[word] = len(vocab)
    return vocab

class POSTagDataset(Dataset):

    def __init__(self, pairs, vocab):
        self.pairs = pairs
        self.vocab = vocab
        self.tag_to_id = {t: i for i, t in enumerate(TAGS)}

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        tokens, tags = self.pairs[index]
        return (torch.tensor([self.vocab.get(t.lower(), 1) for t in tokens], dtype=torch.long), torch.tensor([self.tag_to_id[t] for t in tags], dtype=torch.long), list(tokens))

def collate_pos(batch):
    """Right padding; labels use -100, which CrossEntropyLoss ignores."""
    if not batch:
        raise ValueError('Cannot collate an empty batch')
    lengths = torch.tensor([len(token_ids) for token_ids, _, _ in batch], dtype=torch.long)
    max_length = int(lengths.max().item())
    if max_length == 0:
        raise ValueError('Empty sentences are not supported')
    batch_size = len(batch)
    tokens = torch.full((batch_size, max_length), 0, dtype=torch.long)
    labels = torch.full((batch_size, max_length), PAD_TAG_ID, dtype=torch.long)
    original_words = []
    for row, (token_ids, tag_ids, words) in enumerate(batch):
        length = int(lengths[row].item())
        if len(tag_ids) != length or len(words) != length:
            raise ValueError('Token/tag/original-word lengths must match')
        tokens[row, :length] = token_ids
        labels[row, :length] = tag_ids
        original_words.append(list(words))
    return (tokens, labels, lengths, original_words)

class ManualLSTMCell(nn.Module):
    """PyTorch-compatible gate order i, f, g, o. Autograd is allowed for training.
    Implement forward without calling nn.LSTM/nn.LSTMCell.
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size, self.hidden_size = (input_size, hidden_size)
        k = hidden_size ** (-0.5)
        self.W_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size).uniform_(-k, k))
        self.W_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size).uniform_(-k, k))
        self.bias_ih = nn.Parameter(torch.zeros(4 * hidden_size))
        self.bias_hh = nn.Parameter(torch.zeros(4 * hidden_size))

    def forward(self, x, state):
        previous_h, previous_c = state
        affine = F.linear(x, self.W_ih, self.bias_ih) + F.linear(previous_h, self.W_hh, self.bias_hh)
        input_logit, forget_logit, candidate_logit, output_logit = affine.chunk(4, dim=-1)
        input_gate = torch.sigmoid(input_logit)
        forget_gate = torch.sigmoid(forget_logit)
        candidate = torch.tanh(candidate_logit)
        output_gate = torch.sigmoid(output_logit)
        next_c = forget_gate * previous_c + input_gate * candidate
        next_h = output_gate * torch.tanh(next_c)
        return (next_h, next_c)

def compare_with_torch_lstmcell(cell, real_embeddings):
    """Compare the custom cell with PyTorch on embeddings from real UD tokens."""
    import copy
    device = real_embeddings.device
    custom = copy.deepcopy(cell).to(device=device, dtype=torch.float64)
    reference = nn.LSTMCell(custom.input_size, custom.hidden_size).to(device=device, dtype=torch.float64)
    with torch.no_grad():
        reference.weight_ih.copy_(custom.W_ih)
        reference.weight_hh.copy_(custom.W_hh)
        reference.bias_ih.copy_(custom.bias_ih)
        reference.bias_hh.copy_(custom.bias_hh)
    x_custom = real_embeddings.detach().to(torch.float64).clone().requires_grad_(True)
    x_reference = x_custom.detach().clone().requires_grad_(True)
    n_items = x_custom.size(0)
    h0 = x_custom.new_zeros(n_items, custom.hidden_size)
    c0 = x_custom.new_zeros(n_items, custom.hidden_size)
    h_custom, c_custom = custom(x_custom, (h0, c0))
    h_ref, c_ref = reference(x_reference, (h0.clone(), c0.clone()))
    forward_error = max((h_custom - h_ref).abs().max().item(), (c_custom - c_ref).abs().max().item())
    grad_custom = torch.autograd.grad(h_custom.sum() + c_custom.sum(), x_custom)[0]
    grad_ref = torch.autograd.grad(h_ref.sum() + c_ref.sum(), x_reference)[0]
    gradient_error = (grad_custom - grad_ref).abs().max().item()
    return (forward_error, gradient_error)

class ManualLSTMTagger(nn.Module):

    def __init__(self, vocab_size, n_tags=len(TAGS), embed_size=64, hidden_size=64, bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.fwd = ManualLSTMCell(embed_size, hidden_size)
        self.bwd = ManualLSTMCell(embed_size, hidden_size) if bidirectional else None
        self.head = nn.Linear(hidden_size * (2 if bidirectional else 1), n_tags)

    def _run_direction(self, x, lengths, cell, reverse=False):
        """Padded positions must not modify states; reverse order respects lengths."""
        batch_size, steps, _ = x.shape
        hidden_size = cell.hidden_size
        hidden = x.new_zeros(batch_size, hidden_size)
        memory = x.new_zeros(batch_size, hidden_size)
        lengths = lengths.to(device=x.device)
        outputs = []
        indices = range(steps - 1, -1, -1) if reverse else range(steps)
        for t in indices:
            valid = (lengths > t).unsqueeze(-1)
            candidate_h, candidate_c = cell(x[:, t, :], (hidden, memory))
            hidden = torch.where(valid, candidate_h, hidden)
            memory = torch.where(valid, candidate_c, memory)
            outputs.append(torch.where(valid, hidden, torch.zeros_like(hidden)))
        if reverse:
            outputs.reverse()
        return torch.stack(outputs, dim=1)

    def forward(self, tokens, lengths):
        embeddings = self.embedding(tokens)
        forward_states = self._run_direction(embeddings, lengths, self.fwd)
        if self.bwd is not None:
            backward_states = self._run_direction(embeddings, lengths, self.bwd, reverse=True)
            features = torch.cat([forward_states, backward_states], dim=-1)
        else:
            features = forward_states
        return self.head(features)

class GRUTagger(nn.Module):

    def __init__(self, vocab_size, n_tags=len(TAGS), embed_size=64, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, n_tags)

    def forward(self, tokens, lengths):
        z = self.embedding(tokens)
        p = pack_padded_sequence(z, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(p)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=tokens.shape[1])
        return self.head(out)

def token_loss(logits, labels):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=PAD_TAG_ID)

def token_metrics(logits, labels, n_tags=len(TAGS)):
    """Token accuracy and macro-F1 excluding padding; F1 includes all 17 tags."""
    valid = labels != PAD_TAG_ID
    n_tokens = int(valid.sum().item())
    if n_tokens == 0:
        return {'accuracy': 0.0, 'macro_f1': 0.0, 'n_tokens': 0}
    gold = labels[valid].reshape(-1).long()
    guesses = logits.argmax(dim=-1)[valid].reshape(-1).long()
    correct = gold == guesses
    accuracy = correct.float().mean().item()
    true_support = torch.bincount(gold, minlength=n_tags).float()
    pred_support = torch.bincount(guesses, minlength=n_tags).float()
    true_positives = torch.bincount(gold[correct], minlength=n_tags).float()
    denominator = true_support + pred_support
    per_tag_f1 = torch.where(denominator > 0, 2 * true_positives / denominator.clamp(min=1), torch.zeros_like(denominator))
    macro_f1 = per_tag_f1.mean().item()
    return {'accuracy': accuracy, 'macro_f1': macro_f1, 'n_tokens': n_tokens}

class EarlyStopping:
    """Stop training based on validation macro F1 and restore the best model."""

    def __init__(self, patience=4, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_f1 = float('-inf')
        self.best_epoch = 0
        self.best_state = None
        self.wait = 0

    def step(self, model, val_macro_f1, epoch):
        """Record a new best checkpoint or count a non-improving epoch."""
        if val_macro_f1 > self.best_f1 + self.min_delta:
            self.best_f1 = float(val_macro_f1)
            self.best_epoch = int(epoch)
            self.best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= self.patience

    def restore_best(self, model):
        """Load the weights saved at the best validation macro F1 epoch."""
        if self.best_state is None:
            raise RuntimeError('Cannot restore: no validation checkpoint has been saved')
        model.load_state_dict(self.best_state)
        return self.best_epoch
