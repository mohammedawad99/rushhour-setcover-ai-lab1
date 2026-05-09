"""Parser for OR-Library style Set Cover Problem files."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SetCoverInstance:
    """A parsed Set Cover instance."""

    name: str
    m: int                      # number of elements
    n: int                      # number of subsets
    costs: list                 # n ints
    element_to_subsets: list    # m lists of 0-based subset indices
    subset_to_elements: list    # n lists of 0-based element indices


def read_instance(path):
    """Read a SCP file in OR-Library format and return a SetCoverInstance.

    File layout (whitespace-separated tokens):
        m n
        c_1 c_2 ... c_n
        for each element i = 1..m:
            k_i j_1 j_2 ... j_{k_i}
    Subset indices are 1-based in the file and are converted to 0-based.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"SCP file not found: {p}")

    tokens = p.read_text(encoding="utf-8").split()
    if len(tokens) < 2:
        raise ValueError(f"{p}: file is too short to contain m and n")

    idx = 0

    def next_int(label):
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(f"{p}: unexpected end of file while reading {label}")
        try:
            value = int(tokens[idx])
        except ValueError:
            raise ValueError(f"{p}: expected integer for {label}, got {tokens[idx]!r}")
        idx += 1
        return value

    m = next_int("m")
    n = next_int("n")
    if m <= 0 or n <= 0:
        raise ValueError(f"{p}: m and n must be positive (got m={m}, n={n})")

    costs = [next_int(f"cost {j + 1}") for j in range(n)]

    element_to_subsets = []
    for i in range(m):
        k = next_int(f"coverage size for element {i + 1}")
        if k < 0:
            raise ValueError(f"{p}: negative coverage size for element {i + 1}")
        cover = []
        for _ in range(k):
            j = next_int(f"covering subset for element {i + 1}")
            if j < 1 or j > n:
                raise ValueError(
                    f"{p}: subset index {j} out of range [1,{n}] for element {i + 1}"
                )
            cover.append(j - 1)
        if not cover:
            raise ValueError(f"{p}: element {i + 1} has no covering subset")
        element_to_subsets.append(cover)

    subset_to_elements = [[] for _ in range(n)]
    for i, subs in enumerate(element_to_subsets):
        for j in subs:
            subset_to_elements[j].append(i)

    return SetCoverInstance(
        name=p.stem,
        m=m,
        n=n,
        costs=costs,
        element_to_subsets=element_to_subsets,
        subset_to_elements=subset_to_elements,
    )
