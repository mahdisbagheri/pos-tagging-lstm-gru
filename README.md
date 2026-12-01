# Part-of-Speech Tagging with LSTM, BiLSTM and GRU

Token-level sequence labeling on Universal Dependencies English Web Treebank, comparing a manual LSTM implementation with bidirectional LSTM and a PyTorch GRU baseline.

## Methodology

- Implement input, forget, output and candidate gates explicitly.
- Verify the custom cell against PyTorch LSTMCell.
- Build vocabulary from training data and handle unknown tokens.
- Use variable-length batches, padding and masked loss/metrics.
- Restore the best validation macro-F1 checkpoint using early stopping.
- Analyze errors and performance by sentence length.

## Training configuration

Official train/development/test splits, 17 UPOS tags, embedding and hidden size 64, batch size 64, LR 0.002, maximum 20 epochs, patience 4 and minimum improvement 0.001.

## Experimental results

| Model | Token accuracy | Macro F1 |
|---|---:|---:|
| LSTM | 89.48% | 82.53% |
| BiLSTM | **91.88%** | **85.61%** |
| GRU | 89.12% | 82.00% |

All models were evaluated on 25,094 non-padding test tokens. The custom LSTM cell matched the PyTorch reference in forward and input-gradient checks on the tested batch.

### Macro F1 by sentence length

| Tokens | LSTM | BiLSTM | GRU |
|---|---:|---:|---:|
| 1–10 | 81.29% | 84.55% | 80.36% |
| 11–20 | 83.79% | 86.47% | 83.39% |
| 21–40 | 82.74% | 85.54% | 82.50% |
| 41+ | 76.29% | 85.29% | 76.30% |

BiLSTM performed best in this experiment, particularly for long sentences.

## Getting started

Open [pos_tagging.ipynb](pos_tagging.ipynb) in Jupyter. The companion modules `pos_lstm.py`, `data_utils.py` and `training_utils.py` are included. The data helper downloads missing official splits into `data/` (or `PROJECT_DATA_DIR`); place the original splits there for exact dataset reproduction. Dataset: [UD English-EWT](https://github.com/UniversalDependencies/UD_English-EWT).

## Limitations and attribution

Models differ in parameter count and training cost, so the comparison does not isolate bidirectionality. No repeated-seed uncertainty was reported. Adapted from supplied academic starter code; verify redistribution rights before reuse.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Dataset configuration and validation checks

Set `PROJECT_DATA_DIR` to the input directory (standard: `data/`). Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests check notebook syntax and selected model behavior; the full training runs are not part of the test suite.


The manual LSTM cell passed a local CPU forward and input-gradient comparison against PyTorch. Full training was not repeated.
