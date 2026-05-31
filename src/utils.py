
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict

import torch


def move_batch(batch: Dict[str, Any], device: torch.device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def save_json(obj: Dict[str, Any], path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_history_csv(path, row: Dict[str, Any]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
