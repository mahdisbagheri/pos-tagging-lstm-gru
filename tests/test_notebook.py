import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_lstm_cell_matches_pytorch():
    import torch
    from pos_lstm import ManualLSTMCell, compare_with_torch_lstmcell
    torch.manual_seed(42)
    cell = ManualLSTMCell(3, 4)
    errors = compare_with_torch_lstmcell(cell, torch.randn(2, 3))
    assert max(errors) < 1e-6
