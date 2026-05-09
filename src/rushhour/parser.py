"""Read the puzzle file and label puzzles by difficulty."""

from pathlib import Path


def read_puzzles(path):
    """Return the list of puzzle strings from a text file (one per line)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"puzzle file not found: {p}")
    puzzles = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            if len(line) != 36:
                raise ValueError(f"line {lineno}: puzzle must be 36 characters, got {len(line)}")
            for ch in line:
                if ch != "." and not (ch.isalpha() and ch.isupper()):
                    raise ValueError(f"line {lineno}: invalid character {ch!r}")
            puzzles.append(line)
    return puzzles


def difficulty_for_index(index_1_based):
    """Bucket label by 1-based puzzle index."""
    if 1 <= index_1_based <= 10:
        return "Beginner"
    if 11 <= index_1_based <= 20:
        return "Intermediate"
    if 21 <= index_1_based <= 30:
        return "Advanced"
    if 31 <= index_1_based <= 40:
        return "Expert"
    return "Unknown"
