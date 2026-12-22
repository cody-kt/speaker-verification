"""Score verification trials with cosine similarity."""

from pathlib import Path

import numpy as np


def load_trials(path: Path) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Return (labels, key pairs) from lines of 'label key_a key_b'."""

    labels, pairs = [], []
    with path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            fields = line.split()
            if len(fields) != 3 or fields[0] not in ("0", "1"):
                raise ValueError(f"{path}, line {line_num}: expected "
                                 f"'0|1 key_a key_b', got {line.strip()!r}")
            label, key_a, key_b = fields
            labels.append(int(label))
            pairs.append((key_a, key_b))
            
    return np.array(labels), pairs


def score_trials(embeddings: dict[str, np.ndarray],
                 pairs: list[tuple[str, str]]) -> np.ndarray:
    """Return one unit-normalized cosine score per pair."""

    row = {key: i for i, key in enumerate(embeddings)}
    embeddings_matrix = np.stack(list(embeddings.values()))     # (clips, dim)
    idx = np.array([(row[a], row[b]) for a, b in pairs])        # (trials, 2)

    return np.sum(embeddings_matrix[idx[:, 0]] * embeddings_matrix[idx[:, 1]], axis=1)