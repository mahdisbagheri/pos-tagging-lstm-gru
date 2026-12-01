# POS Tagging with LSTM and GRU

Sequence labeling on Universal Dependencies English-EWT using a manually implemented LSTM cell, bidirectional LSTM and PyTorch GRU.

## Recorded test results
| Model | Token accuracy | Macro F1 |
|---|---:|---:|
| LSTM | 89.48% | 82.53% |
| BiLSTM | 91.88% | 85.61% |
| GRU | 89.12% | 82.00% |

Includes padding masks, gradient verification, early stopping and sequence-length/error analysis. Model parameter counts differ.

## Run
`pos_tagging.ipynb` requires the companion modules `pos_lstm.py`, `data_utils.py` and `training_utils.py`, which are not yet included. Dataset: [UD English-EWT](https://github.com/UniversalDependencies/UD_English-EWT).

Adapted from course-provided starter material.
