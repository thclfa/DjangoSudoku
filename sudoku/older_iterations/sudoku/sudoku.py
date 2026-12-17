import time
from collections import defaultdict, Counter
from itertools import combinations, chain
from typing import Tuple, Any, Set, Iterable, Union, overload, cast, Literal, Optional, List, Iterator, Mapping, \
    Callable

import numpy as np

ALPHA = "ABCDEFGHJ" # JKLMNOPQRSTUVWXYZ"
VALID_MARKS = set(range(1, 10))
AxisName = Literal["row", "col", "box"]
ROW: AxisName = "row"
COL: AxisName = "col"
BOX: AxisName = "box"


def get_box_number(row: int, col: int) -> int:
    """Returns the box that the row and column are in"""
    return (row // 3) * 3 + (col // 3)


def get_box_position(row: int, col: int) -> Tuple[int, int]:
    """Returns the (row, col) of the top-left cell of the box"""
    return row // 3 * 3, col // 3 * 3


def get_box_slice(row: int, col: int) -> Tuple[slice, slice]:
    """Returns the row and column slices corresponding to the 3x3 box containing (row, col)"""
    start_row = (row // 3) * 3
    start_col = (col // 3) * 3
    return slice(start_row, start_row + 3), slice(start_col, start_col + 3)


def get_box_list(row: int, col: int) -> Tuple[List[int], List[int]]:
    """Returns the row and column lists corresponding to the 3x3 box containing (row, col)"""
    start_row = (row // 3) * 3
    start_col = (col // 3) * 3
    return list(range(start_row, start_row + 3)), list(range(start_col, start_col + 3))


class Cell:
    def __init__(self, row, col, value=None, marks=None):
        self.row = row
        self.col = col
        self.box = get_box_number(row, col)
        self.box_position = get_box_position(row, col)
        self.box_slice = get_box_slice(row, col)

        self.value = value

        # Initialize marks
        if value is not None:
            self.marks = set()
        elif marks is not None:
            self.marks = set(marks)
        else:
            self.marks = VALID_MARKS

    def set(self, value):
        """Sets the value and clears marks"""
        self.value = value
        self.marks.clear()

    def __isub__(self, other: Union["Cell", Iterable[int], int]):
        if isinstance(other, Cell):
            self.marks.difference_update(other.marks)
        elif isinstance(other, Iterable) and not isinstance(other, (str, bytes)):
            self.marks.difference_update(other)
        else:
            self.marks.discard(other)
        return self

    def __iadd__(self, other: Union["Cell", Iterable[int], int]):
        if isinstance(other, Cell):
            self.marks.update(other.marks)
        elif isinstance(other, Iterable) and not isinstance(other, (str, bytes)):
            self.marks.update(other)
        else:
            self.marks.add(other)
        return self

    def union(self, item: Union["Cell", Iterable[int], int]) -> Set[int]:
        """Returns the union of this cell's marks and the given marks or value."""
        if isinstance(item, Cell):
            return self.marks | item.marks
        elif isinstance(item, Iterable) and not isinstance(item, (str, bytes)):
            return self.marks | set(item)
        return self.marks | {item}

    def intersect(self, item: Union["Cell", Iterable[int], int]) -> Set[int]:
        """Returns the intersection of this cell's marks and the given marks or value."""
        if isinstance(item, Cell):
            return self.marks & item.marks
        elif isinstance(item, Iterable) and not isinstance(item, (str, bytes)):
            return self.marks & set(item)
        return {item} if item in self.marks else set()

    def issuperset(self, item: Union["Cell", Iterable[int], int]) -> bool:
        """Returns true if the cell contains all the marks in item"""
        if isinstance(item, Cell):
            return self.marks.issuperset(item.marks)
        elif isinstance(item, Iterable) and not isinstance(item, (str, bytes)):
            return self.marks.issuperset(item)
        else:
            return item in self.marks

    def isdisjoint(self, item: Union["Cell", Iterable[int], int]) -> bool:
        """Returns true if the cell shares no marks with the item (i.e., the sets are disjoint)."""
        return not self.intersect(item)

    def sorted_marks(self) -> Tuple[int]:
        """Returns a sorted tuple of cells marks"""
        return tuple(sorted(self.marks))

    def shared_axis(self, other: "Cell") -> Literal["row", "col", "box"]:
        """Returns the shared axis or None"""
        if self.row == other.row:
            return "row"
        if self.col == other.col:
            return "col"
        if self.box == other.box:
            return "box"

    def __repr__(self):
        return f"Cell({ALPHA[self.row]}{self.col + 1})"

    def __str__(self):
        return f"{self.value if self.value else self.marks}"

    def __len__(self):
        return len(self.marks)

    def __eq__(self, other: "Cell"):
        return isinstance(other, Cell) and self.row == other.row and self.col == other.col

    def __hash__(self):
        return hash((self.row, self.col))

    def __gt__(self, other):
        return (self.col, self.row) > (self.col, other.row)

    def __lt__(self, other):
        return (self.col, self.row) < (self.col, other.row)

    def same_state(self, other: "Cell") -> bool:
        """Returns True if both cells share the same value or marks."""
        return self.value == other.value and self.marks == other.marks


class CellArray(np.ndarray):
    """Typed ndarray subclass to store Sudoku Cell objects with static type support."""

    @overload
    def __getitem__(self, index: Tuple[int, int]) -> Union["Cell", "CellArray"]:
        ...

    @overload
    def __getitem__(self, index: int) -> Union["Cell", "CellArray"]:
        ...

    @overload
    def __getitem__(self, index: slice) -> Union["Cell", "CellArray"]:
        ...

    @overload
    def __getitem__(self, index: Tuple[slice, int]) -> Union["Cell", "CellArray"]:
        ...

    @overload
    def __getitem__(self, index: Tuple[int, slice]) -> Union["Cell", "CellArray"]:
        ...

    def __getitem__(self, index: Union[int, slice, Tuple]) -> Union["Cell", "CellArray"]:
        result = super().__getitem__(index)
        if isinstance(result, np.ndarray):
            return cast(CellArray, result.view(CellArray))
        return cast(Cell, result)

    def __setitem__(self, index: Union[int, slice, Tuple], value: "Cell"):
        super().__setitem__(index, value)

    def __array_finalize__(self, obj):
        # Required to preserve subclass on slicing/views
        if obj is None:
            return

    def flatten(self, order: Literal["K", "A", "C", "F"] | None = "C") -> "CellArray":
        """Return a 1D view of the cell array with CellArray typing."""
        return cast(CellArray, super().flatten(order).view(CellArray))

    @classmethod
    def full(cls, shape: tuple[int, int] = (9, 9), values: Optional[np.ndarray] = None,
             marks: Optional[np.ndarray] = None) -> "CellArray":
        arr = np.empty(shape, dtype=object).view(cls)
        for r in range(shape[0]):
            for c in range(shape[1]):
                value = values[r, c] if values is not None else None
                cell_marks = set(marks[r, c]) if marks is not None else set()

                arr[r, c] = Cell(r, c, value=value, marks=cell_marks)
        return cast(CellArray, arr)

    @classmethod
    def from_iter(cls, cells: Iterable["Cell"]) -> "CellArray":
        # If it's a single CellArray, flatten it
        if isinstance(cells, CellArray):
            cells = cells.flatten()

        # Handle nested or miswrapped CellArrays inside lists
        elif isinstance(cells, (list, set, tuple)) and any(isinstance(c, CellArray) for c in cells):
            flattened = []
            for c in cells:
                if isinstance(c, CellArray):
                    flattened.extend(c.flatten())
                else:
                    flattened.append(c)
            cells = flattened

        return cast(CellArray, np.array(list(cells), dtype=object).reshape(-1).view(cls))

    @classmethod
    def of(cls, *cells: "Cell") -> "CellArray":
        return cast(CellArray, np.array(cells, dtype=object).reshape(-1).view(cls))

    @property
    def values(self) -> list[int | None] | list[list[int | None]]:
        """Returns a collection of values for each cell"""
        if self.ndim == 1:
            return [cell.value for cell in self]
        return [[cell.value for cell in row] for row in self]

    @property
    def marks(self) -> list[set[int]] | list[list[set[int]]]:
        """Returns a collection of marks (as sets) for each cell"""
        if self.ndim == 1:
            return [cell.marks for cell in self]
        return [[cell.marks for cell in list(row)] for row in self]

    @property
    def counts(self) -> Counter[int]:
        """Returns a Counter of all marks across this CellArray"""
        return Counter(sorted(chain.from_iterable(self.marks)))

    def filter(self, func) -> "CellArray":
        return self.from_iter([cell for cell in self.flatten() if func(cell)])

    def split_by(self, func) -> Tuple["CellArray", "CellArray"]:
        """
        Splits the CellArray into two groups based on `func`.
        Returns (matching_cells, non_matching_cells).
        """
        matching, non_matching = [], []

        for cell in self:
            (matching if func(cell) else non_matching).append(cell)

        return (
            CellArray.from_iter(matching),
            CellArray.from_iter(non_matching)
        )

    def rows(self) -> list[int] | list[list[int]]:
        if self.ndim == 1:
            return [cell.row for cell in self]
        return [[cell.row for cell in row] for row in self]

    def cols(self) -> list[int] | list[list[int]]:
        if self.ndim == 1:
            return [cell.col for cell in self]
        return [[cell.col for cell in row] for row in self]

    def summary(self) -> list:
        """
        Returns a list or nested list where each element is:
        - the cell's value if filled
        - or the cell's marks if empty

        Works with any shape of CellArray.
        """

        def cell_summary(cell: Cell):
            return cell.value if cell.value is not None else cell.marks

        if self.ndim == 1:
            return [cell_summary(cell) for cell in self]
        return [[cell_summary(cell) for cell in row] for row in self]

    def __hash__(self):
        return hash(tuple(map(hash, self.flatten())))

    def same_state(self, other: "CellArray") -> bool:
        """Returns True if two CellArrays are equal across values and marks."""
        if self.shape != other.shape:
            return False
        for a, b in zip(self.flatten(), other.flatten()):
            if not a.same_state(b):
                return False
        return True


def applymap(func, array: np.ndarray, dtype=CellArray) -> np.ndarray:
    """Applies a function to each element of a 2D NumPy object array."""
    return cast(dtype, np.vectorize(func)(array).view(dtype))


class UCounter(Counter):
    """A Counter object that removed zero and negative values"""
    def subtract(self, __iterable: Iterable[Any] | Mapping[any, int] | None = ...) -> None:
        super().subtract(__iterable)
        self += Counter()


class Board:
    def __init__(self, values: list[list[int]], marks: Optional[list[list[set]]] = None, debug_level: int = 0):
        # Normalize input values
        values = np.array([
            [val if val != 0 else None for val in row]
            for row in values
        ], dtype=object)

        # Initialize the board
        self.cells: CellArray = CellArray.full((9, 9), values, marks)

        # Initialize mark tracking structure
        self.cell_mark_length_count: dict[int, set[Cell]] = {i: set() for i in VALID_MARKS}
        self.axis_mark_counts: dict[AxisName, list[UCounter]] = {axis: [UCounter() for _ in range(9)] for axis in ("row", "col", "box")}

        # Build box cache, just an easy way to linearly index boxes
        self.boxes: dict[int, CellArray] = {
            i: self.cells[row:row + 3, col:col + 3].flatten()
            for i, (row, col) in enumerate((r, c) for r in (0, 3, 6) for c in (0, 3, 6))
        }
        self.row_counts = Counter()

        # Fill in initial marks and update mark counts
        self.generate_marks()

        self.debug_level = debug_level
        self.step_counter = 0
        self.history = []

        if debug_level > 0:
            self.display()

    def row(self, r: int | Cell) -> CellArray:
        """Returns the cells along index or Cell row."""
        if isinstance(r, Cell):
            return self.cells[r.row]
        return self.cells[r]

    def col(self, c: int | Cell) -> CellArray:
        """Returns the cells along index or Cell column."""
        if isinstance(c, Cell):
            return self.cells[:, c.col]
        return self.cells[:, c]

    def box(self, b: int | Cell) -> CellArray:
        """Returns the cells in index or Cell box."""
        if isinstance(b, Cell):
            return self.boxes[b.box]
        return self.boxes[b]

    def axis(self, i: int | Cell, axis: Literal["row", "col", "box"]) -> CellArray:
        """Returns the cells along the specified axis ('row', 'col', or 'box') for index or Cell."""
        if axis == "row":
            return self.row(i)
        elif axis == "col":
            return self.col(i)
        elif axis == "box":
            return self.box(i)

    def axis_all(self, i: int | Cell) -> Tuple["CellArray", "CellArray", "CellArray"]:
        """Returns the cells along all axis ('row', 'col', and 'box') for index or Cell."""
        return self.row(i), self.col(i), self.box(i)

    def peers(self, target: Cell, exclude_cell: bool = True) -> set[Cell]:
        """Returns a CellArray of all cells that share a row, column or box with the target"""
        peers = set(self.row(target.row)) | set(self.col(target.col)) | set(self.box(target.box))
        if exclude_cell:
            peers.discard(target)

        return peers

    def shared_peers(self, targets: Iterable[Cell], exclude_cells: bool = True) -> set[Cell]:
        """
        Returns the intersection of peers for all target cells.
        These are cells that are peers of every input cell.
        """
        targets = list(targets)
        if not targets:
            return set([])

        # Start with the peers of the first cell
        shared = self.peers(targets[0], exclude_cell=False)

        # Intersect with peers of the rest
        for target in targets[1:]:
            shared &= self.peers(target, exclude_cell=False)

        # Optionally exclude the target cells themselves
        if exclude_cells:
            shared.difference_update(targets)

        return shared

    def all_peers(self, targets: Iterable[Cell], exclude_cells: bool = True) -> set[Cell]:
        """
        Returns the union of all peers from the given target cells.
        These are all cells that share a row, column, or box with any of the input cells.
        """
        result: set[Cell] = set([])

        for target in targets:
            result.update(self.peers(target, exclude_cell=False))

        if exclude_cells:
            result.difference_update(targets)

        return result

    def _print_record(self, record):
        def __fmt(items):

            cells = []
            if isinstance(items, Iterable):
                try:
                    for item, _ in items:
                        if isinstance(item, Cell):
                            cells.append(item)
                except TypeError:
                    for item in items:
                        if isinstance(item, Cell):
                            cells.append(item)

            result = ', '.join([f"{ALPHA[cell.row]}{cell.col + 1}" for cell in cells])

            return result

        targets = __fmt(record.get('target'))
        changes = __fmt(record.get('changes'))

        # print(f"Step {record.get('step')}: {record.get('technique')} "
        #       f"in {targets} "
        #       f"changing {changes}")
        print(record)

    def _update_axis_counts(self, cell, marks_override=None):
        marks = marks_override if marks_override else cell.marks
        self.axis_mark_counts["row"][cell.row].update(marks)
        self.axis_mark_counts["col"][cell.col].update(marks)
        self.axis_mark_counts["box"][cell.box].update(marks)

    def _subtract_axis_counts(self, cell, marks_override=None):
        marks = marks_override if marks_override else cell.marks
        self.axis_mark_counts["row"][cell.row].subtract(marks)
        self.axis_mark_counts["col"][cell.col].subtract(marks)
        self.axis_mark_counts["box"][cell.box].subtract(marks)

    def _counts_where(self, index: int, axis_name: AxisName, func: Callable[[int, int], bool]) -> list[int]:
        return [mark for mark, count in self.axis_mark_counts[axis_name][index].items() if func(mark, count)]

    def set_value(self, cell, value, **record_data) -> dict[str, list[Cell] | str | tuple[Any, Any, Any, Any]]:
        """
        Sets the value at (row, col), removes it from all peers' marks,
        and returns a list of cells that were changed.
        """
        undo_record = record_data | {
            "step": self.step_counter,
            "action": "set_value",
            "target": (cell, cell.marks.copy()),
            "changes": []
        }
        self.step_counter += 1

        # Convert value for removal
        value_set = {value}

        # Iterate cell peers and if the mark exists, remove it and record the change
        for peer in self.peers(cell):
            if value in peer.marks:
                old_len = len(peer.marks)
                undo_record["changes"].append((peer, peer.marks.copy()))
                peer -= value_set
                self._subtract_axis_counts(peer, value_set)
                self._update_mark_count(peer, old_len)

        # Set the value in the target cell and clear its marks
        self._subtract_axis_counts(cell)
        cell.set(value)
        self._update_mark_count(cell, 1)
        self.history.append(undo_record)

        if self.debug_level > 0:
            # print(undo_record)
            self._print_record(undo_record)

        return undo_record

    def remove_marks(self, cells: CellArray, value: int | set[int], **record_data) -> dict[str, list[Any] | str]:
        """
        Removes one or more values from the marks of a NumPy array of Cells.
        Returns a list of (row, col, old_marks) for each changed cell, for use in undo.
        """
        if not isinstance(value, set):
            value = {value}

        undo_record = record_data | {
            "step": self.step_counter,
            "action": "remove_marks",
            "changes": []
        }
        self.step_counter += 1

        # Iterate affected cells and if the mark exists, remove it and record the change
        for cell in cells.flatten():
            shared_marks = cell.marks & value
            if shared_marks:
                old_len = len(cell.marks)
                cell.marks -= value
                self._update_mark_count(cell, old_len)
                self._subtract_axis_counts(cell, value)
                undo_record["changes"].append((cell, shared_marks))

        self.history.append(undo_record)

        if self.debug_level > 0:
            # print(undo_record)
            self._print_record(undo_record)

        return undo_record

    def enforce_exact_marks(self, cells: CellArray, keep: set[int], **record_data) -> dict[str, list[Any] | str]:
        """
        Enforces that the given cells retain only the marks in `keep`.
        Any other marks are removed. Returns a change record compatible with undo().
        """
        undo_record = record_data | {
            "step": self.step_counter,
            "action": "remove_marks",
            "changes": []
        }
        self.step_counter += 1

        for cell in cells.flatten():
            to_remove = cell.marks - keep
            if to_remove:
                old_len = len(cell.marks)
                old_marks = cell.marks.copy()
                cell.marks &= keep
                self._update_mark_count(cell, old_len)
                self._subtract_axis_counts(cell, to_remove)
                undo_record["changes"].append((cell, old_marks))

        self.history.append(undo_record)

        if self.debug_level > 0:
            # print(undo_record)
            self._print_record(undo_record)

        return undo_record

    def generate_marks(self):
        """Generates the boards marks (candidates) or corrects existing marks."""
        for cell in self.cells.flatten():
            if cell.value is not None:
                # Remove from old mark count set (just in case)
                for count in range(1, 10):
                    self.cell_mark_length_count[count].discard(cell)

                cell.marks.clear()
                continue

            # Find used values
            row = self.row(cell.row)
            col = self.col(cell.col)
            box = self.box(cell.box)
            used = (set(row.values) | set(col.values) | set(box.values)) - {None}

            # Track old mark count before mutation
            old_len = len(cell.marks)
            # self._subtract_cell_mark_counts(cell)

            if not cell.marks:
                cell.marks = VALID_MARKS - used
            else:
                # Step 3: Validate/fix provided marks
                cell.marks &= VALID_MARKS  # Keep only 1–9
                cell.marks -= used  # Remove already-used values

            # Remove from old mark set (if it was already added)
            self._update_mark_count(cell, old_len)
            self._update_axis_counts(cell)

    def is_valid(self):
        """
        Returns True if the board is valid.

        A board is considered valid if:
        - All filled values (1–9) appear only once per row, column, and box.
        - No cell's marks contain a value that already exists as a filled value
          in its corresponding row, column, or box.
        """
        for i in range(9):
            row, col, box = self.axis_all(i)

            # Validate filled values: no duplicates
            is_invalid = any(
                count > 1
                for axis in (row, col, box)
                for value, count in Counter(axis.values).items() if value is not None
            )

            if is_invalid:
                return False

            # Validate marks: no mark overlaps with filled values
            is_invalid = any(
                bool(set(v for v in axis.values if v is not None) & marks)
                for axis in (row, col, box)
                for marks in axis.marks
            )

            if is_invalid:
                return False

        return True

    def same_state(self, other: "Board") -> bool:
        """Returns True if both boards are in the same state of values and marks."""
        return self.cells.same_state(other.cells)

    def undo_record(self, record: dict | list[dict], debug_log: bool = False):
        """Undoes a record or list of records in chronological order. Supports 'set_value' and 'remove_marks' actions."""

        def _reset_marks(cell, previous_marks):
            old_len = len(cell.marks)
            if debug_log:
                print(f"Restoring {cell} marks: {cell.marks} to {previous_marks}")
            cell.marks = previous_marks
            self._update_mark_count(cell, old_len)

        def _undo(single_record: dict):
            action = record.get("action")

            if action == "set_value":
                target, previous_value, previous_marks = record["target"]
                target.value = previous_value
                _reset_marks(target, previous_marks)

                for peer, old_marks in single_record["changes"]:
                    _reset_marks(peer, old_marks)

            elif action == "remove_marks":
                for peer, _, old_marks in single_record["changes"]:
                    _reset_marks(peer, old_marks)
            else:
                raise ValueError(f"Unknown undo action type: {action}")

        if isinstance(record, list):
            for r in reversed(record):
                _undo(r)
        else:
            _undo(record)

    def undo(self, debug_log: bool = False):
        return self.undo_record(self.history[-1], debug_log)

    def _update_mark_count(self, cell: Cell, old_len: int):
        if old_len:
            self.cell_mark_length_count[old_len].discard(cell)
        if cell.marks:
            self.cell_mark_length_count[len(cell.marks)].add(cell)

    def display(self):
        """
        Prints the board or slice with tab-separated columns,
        aligning values and marks vertically.
        """

        def cell_str(val):
            return str(val)

        summary_rows = self.cells.summary()

        # Handle both 1D and 2D summary structure
        if self.cells.ndim == 1:
            summary_rows = [summary_rows]

        # Convert all values to strings
        str_rows = [[cell_str(val) for val in row] for row in summary_rows]

        # Get number of columns safely
        num_cols = max(len(row) for row in str_rows)

        # Compute column widths
        col_widths = [
            max(len(row[i]) if i < len(row) else 0 for row in str_rows)
            for i in range(num_cols)
        ]

        # Column header
        col_labels = [' '] + [str(i+1) for i in range(num_cols)]
        header = '\t'.join([col_labels[0]] + [
            col_labels[i + 1].ljust(col_widths[i]) for i in range(num_cols)
        ])
        print(header)

        # Print aligned with padding
        for i, row in enumerate(str_rows):
            padded = [
                row[i].ljust(col_widths[i]) if i < len(row) else ''.ljust(col_widths[i])
                for i in range(num_cols)
            ]
            print(f"{ALPHA[i]}\t" + "\t".join(padded))

        print(f"Board State: {'Valid' if self.is_valid() else 'Invalid'}.")

    def __print_pretty(self):
        """Displays the board in an easy-to-read format."""
        len_row = 0
        for i in range(9):
            row = self.row(i)

            grids = []
            for cell in row:
                if cell.value:
                    grid = [cell.value if i == 4 else ' ' for i in range(9)]
                else:
                    grid = [i if i in cell.marks else '.' for i in range(1, 10)]

                grids.append(np.array(grid).reshape((3, 3)))

            for r in range(3):
                line_parts = []
                for idx, grid in enumerate(grids):
                    line_parts.append(''.join(grid[r]))
                    if idx in {2, 5}:
                        line_parts.append(u'\u2502')

                line = '  '.join(line_parts)
                len_row = len(line)
                print(line)

            if i in {2, 5}:
                print(u'\u2500' * len_row)
            else:
                print('-' * len_row)

    def __getitem__(self, item):
        r, c = item
        return self.cells[r, c]

    def __repr__(self):
        return str(self.cells)

    def __hash__(self):
        return hash(self.cells)

    def __eq__(self, other):
        return isinstance(other, Board) and self.cells == other.cells


class SudokuSolver(Board):
    def naked_singles(self):
        """Finds and sets one naked single (cell with only 1 candidate)."""
        while self.cell_mark_length_count[1]:
            cell = next(iter(self.cell_mark_length_count[1]))
            mark = next(iter(cell.marks))
            self.set_value(cell, mark, technique="naked_single")

    def naked_pairs(self):
        """Finds and sets all naked pairs (cells with only 2 candidate mark)."""
        print(self.cell_mark_length_count[2], [i for i, l in self.cell_mark_length_count.items() if self.cells[3, 4] in l], self.cells[3, 4])
        self.display()
        for cell1, cell2 in combinations(self.cell_mark_length_count[2], 2):
            shared_axis = cell1.shared_axis(cell2)

            # If they don't share an axis or have differing marks skip this combination
            if not shared_axis or cell1.marks != cell2.marks:
                continue

            # Get the cells along the shared axis for mark removal
            targets = self.axis(cell1, shared_axis).filter(
                lambda c: bool(c.marks & cell1.marks) and c not in (cell1, cell2)
            )

            print(cell1.__repr__(), cell2.__repr__(), targets)

            if targets.size:
                self.remove_marks(targets, cell1.marks, technique="naked_pair", targets=[cell1, cell2])

        raise Exception

    def hidden_singles(self):

        for axis_name in (ROW, COL, BOX):
            for idx in range(9):
                counter = self.axis_mark_counts[axis_name][idx]
                marks =



        for axis_name, counters in self.axis_mark_counts.items():
            for idx in range(9):
                for mark, count in list(counters[idx].items()):
                    if count == 1:
                        # Get the cell with the mark found
                        axis = self.axis(idx, axis_name)
                        cell = next((c for c in axis if mark in c.marks), None)

                        if cell:
                            self.set_value(cell, mark, technique="hidden_single")

                            print(idx, axis_name, cell.__repr__(), mark)

                        # singles.append((axis_name, ALPHA[i] if axis_name == ROW else i, mark, cell))

        # for i in range(9):
        #     for axis_name, axis in ((ROW, self.row(i)), (COL, self.col(i)), (BOX, self.box(i))):
        #         single_counts = [mark for mark, count in axis.counts.items() if count == 1] #  self._counts_where(i, axis_name, lambda m, c: c == 1)
        #         print(i, axis_name, single_counts)
        #
        #         for mark in single_counts:
        #             cell = next((cell for cell in axis if mark in cell.marks), None)
        #
        #             if cell is not None:
        #                 self.set_value(cell, mark, technique="hidden_single")

        #
        #
        # for i in range(9):
        #     for axis_name, axis in (("row", self.row(i)), ("col", self.col(i)), ("box", self.box(i))):
        #         for element in [element for element, count in axis.counts.items() if count == 1]:
        #             # Get the hidden single and record it
        #             cell = next((cell for cell in axis if element in cell.marks), None)
        #
        #             if cell is not None:
        #                 self.set_value(cell, element, technique="hidden_single")
        #                 print(cell.__repr__(), element, axis_name, cell.marks)

    def _hidden_marks(self, n: int = 2):
        assert 1 < n < 5

        for i in range(9):
            for axis_name, axis in [(ROW, self.row(i)), (COL, self.col(i))]:  # , ("box", self.box(i))
                counts = axis.counts

                # Get all candidate marks with count <= n
                potential_marks = [mark for mark, count in counts.items() if 1 < count <= n]

                for mark_group in combinations(potential_marks, n):
                    mark_set = set(mark_group)
                    cells_with_marks = axis.filter(lambda c: bool(c.marks & mark_set))

                    # Must be exactly n cells
                    if cells_with_marks.size != n:
                        continue

                    # Skip if these cells contain *only* the group marks — no actual pruning possible
                    if all(c.marks <= mark_set for c in cells_with_marks):
                        continue

                    # Hidden set found: remove unrelated marks from these cells
                    technique = f"hidden_{['pair', 'triple', 'quad'][n - 2]}"
                    self.enforce_exact_marks(cells_with_marks, mark_set, technique=technique)

    def hidden_pairs(self):
        return self._hidden_marks(n=2)

    def hidden_triples(self):
        return self._hidden_marks(n=3)

    def hidden_quad(self):
        return self._hidden_marks(n=4)

    def _intersection_removal(self, n: int = 2):
        """If any one number occurs n times in just one unit (any row, column or box) then we can remove
        that number from the intersection of another unit. There are four types of intersection:

        Pointing Groups:
            If they are aligned on a row, mark can be removed from the rest of the row.
            If they are aligned on a column, mark can be removed from the rest of the column.

        Box-line Reduction:
            If they are all in the same box, mark can be removed from the rest of the box.
            If they are all in the same box, mark can be removed from the rest of the box.
        """
        assert 1 < n < 4

        for box_idx, box in self.boxes.items():
            box_counts = box.counts
            box_rows, box_cols = get_box_list(box[0].row, box[0].col)

            for axis_name, axis_indices in [("row", box_rows), ("col", box_cols)]:
                for idx in axis_indices:
                    axis = self.row(idx) if axis_name == "row" else self.col(idx)

                    # Get the cells along the axis that exist within box_idx
                    axis_box = axis.filter(lambda c: c.box == box_idx)

                    # Get relevant counts
                    axis_counts = axis.counts
                    axis_box_counts = axis_box.counts

                    for mark, count in axis_box_counts.items():
                        if count != n:
                            continue

                        # Pointing group
                        if axis_counts[mark] > n and box_counts[mark] == n:
                            by_marks = axis.filter(lambda c: mark in c.marks)
                            targets, cause = by_marks.split_by(lambda c: c.box != box_idx and mark in c.marks)
                            technique = "pointing_pair" if n == 2 else "pointing_triple"

                        # Box-line reduction
                        elif axis_counts[mark] == n and box_counts[mark] > n:
                            by_marks = box.filter(lambda c: mark in c.marks)
                            targets, cause = by_marks.split_by(
                                lambda c: getattr(c, axis_name) != idx and mark in c.marks)
                            technique = "box_line_reduction"
                        else:
                            continue

                        if targets.size:
                            self.remove_marks(targets, mark, technique=technique, target=cause.tolist())

    def pointing_pairs(self):
        return self._intersection_removal(n=2)

    def pointing_triple(self):
        return self._intersection_removal(n=3)

    def x_wing(self):
        pass

    def solve(self, techniques=None):
        failures = 0
        profile_counts = defaultdict(int)
        profile_times = defaultdict(float)

        # Use default techniques
        if not techniques:
            techniques = [
                self.naked_singles,
                self.hidden_singles,
                # self.hidden_pairs,
                # self.naked_pairs,
                # self.pointing_pairs,
                # self.pointing_triple,
                # self.hidden_triples,
                # self.x_wing,
                # self.swordfish,
                # self.xy_wing,
                # self.xyz_wing
            ]

        # Iterate each technique until no techniques produce results. Allow for 5 passthroughs before termination.
        while failures < 5:
            did_advance = False

            for tech in techniques:
                tech_name = tech.__name__
                start_time = time.perf_counter()
                start_step = self.step_counter

                tech()

                elapsed = time.perf_counter() - start_time
                profile_times[tech_name] += elapsed
                profile_counts[tech_name] += 1

                if self.step_counter > start_step:
                    did_advance = True
                    failures = 0
                    break  # Re-start technique loop

            if not did_advance:
                failures += 1

        if self.debug_level > 0:
            self.display()

        if self.debug_level > 1:
            # Print profiling results
            print("\nTechnique Profiling Summary:")
            for name in profile_times:
                print(f"{name:<20} | runs: {profile_counts[name]:>3} "
                      f"| total time: {profile_times[name]:.4f}s "
                      f"| avg time: {profile_times[name]/profile_counts[name]:.4f}s")

        return self.history


if __name__ == "__main__":
    import boards as bd

    # for b in [bd.naked_singles_board, bd.hidden_singles_board, bd.naked_pairs_board, bd.pointing_pairs_board]:
    #     board = SudokuSolver(b, debug_level=0)
    #     board.solve()
    #     board.print()

    board = SudokuSolver(bd.naked_pairs_board, debug_level=1)
    print([v if v else 0 for v in board.cells.flatten().values])
    board.solve()
