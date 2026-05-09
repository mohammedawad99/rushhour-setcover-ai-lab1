"""Move tokens for Rush Hour solutions, e.g. "5XR", "2QD", "1BU"."""

from dataclasses import dataclass


VALID_DIRECTIONS = ("L", "R", "U", "D")


@dataclass(frozen=True)
class Move:
    """A single move: car letter, direction, number of cells, exit flag."""

    car: str
    direction: str
    steps: int
    is_exit: bool = False

    def __post_init__(self):
        if not isinstance(self.car, str) or len(self.car) != 1 or self.car == ".":
            raise ValueError(f"invalid car letter: {self.car!r}")
        if not (self.car.isalpha() and self.car.isupper()):
            raise ValueError(f"car letter must be uppercase A-Z, got {self.car!r}")
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"direction must be one of {VALID_DIRECTIONS}, got {self.direction!r}")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps <= 0:
            raise ValueError(f"steps must be a positive integer, got {self.steps!r}")


def encode_move(move):
    """Encode a Move in the official game format, e.g. Move('X','R',5) -> 'XR5'."""
    return f"{move.car}{move.direction}{move.steps}"


def parse_move_token(token):
    """Parse a move token into a Move.

    Accepts the official game format "<car><dir><steps>" (e.g. "CL3",
    "XR5") and, for backward compatibility, the old internal format
    "<steps><car><dir>" (e.g. "3CL", "5XR"). Raises ValueError on
    malformed input.
    """
    if not isinstance(token, str) or len(token) < 3:
        raise ValueError(f"bad token: {token!r}")
    if token[0].isdigit():
        car = token[-2]
        direction = token[-1]
        steps_str = token[:-2]
    else:
        car = token[0]
        direction = token[1]
        steps_str = token[2:]
    if not steps_str.isdigit():
        raise ValueError(f"bad step count in token: {token!r}")
    return Move(car=car, direction=direction, steps=int(steps_str))
