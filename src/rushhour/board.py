"""Rush Hour board model: 6x6 state, vehicles, legal moves, exit move."""

from dataclasses import dataclass

from .move_format import Move


BOARD_SIZE = 6
EMPTY_CELL = "."
RED_CAR = "X"
EXIT_ROW = 2  # 0-based row of the exit; the assignment calls it "row 3"


@dataclass(frozen=True)
class Vehicle:
    """A car or truck on the board."""

    name: str
    cells: tuple
    orientation: str  # "H" or "V"
    length: int


class Board:
    """Immutable 6x6 Rush Hour board, hashable by its 36-char state string."""

    def __init__(self, vehicles, state):
        self._vehicles = {v.name: v for v in vehicles}
        self._state = state

    @classmethod
    def from_string(cls, puzzle):
        """Parse a 36-character puzzle string into a Board."""
        if not isinstance(puzzle, str):
            raise ValueError("puzzle must be a string")
        if len(puzzle) != BOARD_SIZE * BOARD_SIZE:
            raise ValueError(f"puzzle must be {BOARD_SIZE * BOARD_SIZE} characters, got {len(puzzle)}")
        for ch in puzzle:
            if ch != EMPTY_CELL and not (ch.isalpha() and ch.isupper()):
                raise ValueError(f"invalid character {ch!r}")

        groups = {}
        for i, ch in enumerate(puzzle):
            if ch == EMPTY_CELL:
                continue
            r, c = divmod(i, BOARD_SIZE)
            groups.setdefault(ch, []).append((r, c))

        if RED_CAR not in groups:
            raise ValueError(f"red car {RED_CAR!r} not found")

        vehicles = []
        for name, cells in groups.items():
            cells_sorted = tuple(sorted(cells))
            length = len(cells_sorted)
            rows = {r for r, _ in cells_sorted}
            cols = {c for _, c in cells_sorted}
            if len(rows) == 1 and len(cols) > 1:
                orientation = "H"
                cs = [c for _, c in cells_sorted]
                if cs != list(range(cs[0], cs[0] + length)):
                    raise ValueError(f"vehicle {name!r} cells are not contiguous")
            elif len(cols) == 1 and len(rows) > 1:
                orientation = "V"
                rs = [r for r, _ in cells_sorted]
                if rs != list(range(rs[0], rs[0] + length)):
                    raise ValueError(f"vehicle {name!r} cells are not contiguous")
            else:
                raise ValueError(f"vehicle {name!r} must be a single row or column")
            if length not in (2, 3):
                raise ValueError(f"vehicle {name!r} has invalid length {length}")
            vehicles.append(Vehicle(name=name, cells=cells_sorted, orientation=orientation, length=length))

        x = next(v for v in vehicles if v.name == RED_CAR)
        if x.orientation != "H":
            raise ValueError("red car X must be horizontal")
        if x.cells[0][0] != EXIT_ROW:
            raise ValueError(f"red car X must be on row index {EXIT_ROW}")
        return cls(vehicles, puzzle)

    def to_string(self):
        return self._state

    def vehicles(self):
        return list(self._vehicles.values())

    def get_vehicle(self, name):
        if name not in self._vehicles:
            raise KeyError(f"vehicle {name!r} not found")
        return self._vehicles[name]

    def occupancy_grid(self):
        s = self._state
        return [list(s[i * BOARD_SIZE:(i + 1) * BOARD_SIZE]) for i in range(BOARD_SIZE)]

    def can_exit(self):
        """True iff every cell to the right of X on the exit row is empty."""
        x = self._vehicles[RED_CAR]
        c_max = x.cells[-1][1]
        grid = self.occupancy_grid()
        for c in range(c_max + 1, BOARD_SIZE):
            if grid[EXIT_ROW][c] != EMPTY_CELL:
                return False
        return True

    def exit_move(self):
        """Return the terminal exit Move for X, or None if not currently legal."""
        if not self.can_exit():
            return None
        c_min = self._vehicles[RED_CAR].cells[0][1]
        return Move(car=RED_CAR, direction="R", steps=BOARD_SIZE - c_min, is_exit=True)

    def legal_moves(self):
        """All legal moves, including the terminal exit move when available.

        For every vehicle and every reachable shift length we emit one
        Move; multi-cell moves are returned as a single Move with steps>1.
        """
        moves = []
        grid = self.occupancy_grid()
        for v in self._vehicles.values():
            if v.orientation == "H":
                r = v.cells[0][0]
                c_min, c_max = v.cells[0][1], v.cells[-1][1]
                k = 0
                cc = c_min - 1
                while cc >= 0 and grid[r][cc] == EMPTY_CELL:
                    k += 1
                    moves.append(Move(v.name, "L", k))
                    cc -= 1
                k = 0
                cc = c_max + 1
                while cc < BOARD_SIZE and grid[r][cc] == EMPTY_CELL:
                    k += 1
                    moves.append(Move(v.name, "R", k))
                    cc += 1
            else:
                c = v.cells[0][1]
                r_min, r_max = v.cells[0][0], v.cells[-1][0]
                k = 0
                rr = r_min - 1
                while rr >= 0 and grid[rr][c] == EMPTY_CELL:
                    k += 1
                    moves.append(Move(v.name, "U", k))
                    rr -= 1
                k = 0
                rr = r_max + 1
                while rr < BOARD_SIZE and grid[rr][c] == EMPTY_CELL:
                    k += 1
                    moves.append(Move(v.name, "D", k))
                    rr += 1
        em = self.exit_move()
        if em is not None:
            moves.append(em)
        return moves

    def apply_move(self, move):
        """Return a new Board after applying an in-board (non-exit) move."""
        if move.is_exit:
            raise ValueError("exit moves are terminal; do not apply them to the board")
        v = self._vehicles[move.car]
        if v.orientation == "H" and move.direction not in ("L", "R"):
            raise ValueError(f"horizontal vehicle {v.name!r} cannot move {move.direction!r}")
        if v.orientation == "V" and move.direction not in ("U", "D"):
            raise ValueError(f"vertical vehicle {v.name!r} cannot move {move.direction!r}")

        grid = self.occupancy_grid()
        if v.orientation == "H":
            r = v.cells[0][0]
            c_min, c_max = v.cells[0][1], v.cells[-1][1]
            if move.direction == "R":
                path = [(r, c_max + i) for i in range(1, move.steps + 1)]
                new_cells = tuple((r, c + move.steps) for (r, c) in v.cells)
            else:
                path = [(r, c_min - i) for i in range(1, move.steps + 1)]
                new_cells = tuple((r, c - move.steps) for (r, c) in v.cells)
        else:
            c = v.cells[0][1]
            r_min, r_max = v.cells[0][0], v.cells[-1][0]
            if move.direction == "D":
                path = [(r_max + i, c) for i in range(1, move.steps + 1)]
                new_cells = tuple((rr + move.steps, cc) for (rr, cc) in v.cells)
            else:
                path = [(r_min - i, c) for i in range(1, move.steps + 1)]
                new_cells = tuple((rr - move.steps, cc) for (rr, cc) in v.cells)

        for (rr, cc) in path:
            if not (0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE):
                raise ValueError(f"move {move} would leave the board")
            if grid[rr][cc] != EMPTY_CELL:
                raise ValueError(f"move {move} blocked at ({rr},{cc})")

        chars = list(self._state)
        for (rr, cc) in v.cells:
            chars[rr * BOARD_SIZE + cc] = EMPTY_CELL
        for (rr, cc) in new_cells:
            chars[rr * BOARD_SIZE + cc] = v.name
        return Board.from_string("".join(chars))

    def pretty(self):
        """Return a readable multi-line view of the board."""
        return "\n".join(
            " ".join(self._state[i * BOARD_SIZE:(i + 1) * BOARD_SIZE])
            for i in range(BOARD_SIZE)
        )

    def __eq__(self, other):
        return isinstance(other, Board) and self._state == other._state

    def __hash__(self):
        return hash(self._state)
