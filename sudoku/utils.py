import functools
import time
from collections import Counter
from itertools import chain

import pandas as pd
import numpy as np
from typing import Set, Tuple, List, Callable, Optional, Iterable, Any, Generator

cache = {}
ALPHA = 'ABCDEFGHI'





def default_condition(node1, node2, **kwargs) -> bool:
    """
    Default Condition for the Depth-First Search (DFS). Compares Node1 with Node2 using some function and kwargs

    Parameters:
    :param node1: Left node to be compared
    :param node2: Right node to be compared
    :param kwargs: Optional keyword arguments for the comparison

    Returns:
    :return: True
    """
    return True


def dfs(node, nodes, visited, path, condition=None, **kwargs):
    """
    Depth-First Search (DFS) with optional condition.

    Parameters:
    :param node: The current node being visited.
    :param nodes: A collection of all possible nodes to visit.
    :param visited: A set to keep track of visited nodes.
    :param path: A list to accumulate the chain of nodes visited.
    :param condition: An optional callable that takes two nodes, and returns a boolean indicating whether to traverse to the neighbor.
    :param kwargs: Optional keyword arguments for the condition function

    Returns:
    :return: The path of nodes visited.
    """
    if condition is None:
        condition = default_condition

    if node not in visited:
        visited.add(node)
        path.append(node)
        for neighbour in nodes:
            if condition(node, neighbour, **kwargs):
                dfs(neighbour, nodes, visited, path, condition, **kwargs)

    return path


def memoize(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        key = (func, args, frozenset(kwargs.items()))
        if key not in cache:
            cache[key] = func(*args, **kwargs)
        return cache[key]

    return wrapper


def clamp(number, n) -> int:
    return max(2, min(number, n))


def compare_dataframes(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """Compares the difference of two dataframes, where changed cells are represented by `df1 | df2` and `NaN`
    for unchanged values"""
    diff_df = pd.DataFrame(
        np.where(df1 != df2, df1.astype(str) + ' | ' + df2.astype(str), np.NaN),
        index=df1.index,
        columns=df1.columns
    )
    return diff_df


@memoize
def index_to_row_col(index: int) -> Tuple[int, int]:
    row = index // 9
    col = index % 9
    return row, col


@memoize
def box_from_row_col(row: int, col: int) -> int:
    """Returns the box number for a row and col"""
    return (row // 3) * 3 + (col // 3)


@memoize
def bidx_rc(row: int, col: int) -> Tuple[slice, slice]:
    """Shorthand for getting a box slice from Numeric row col indices"""
    bx, by = row // 3 * 3, col // 3 * 3
    return slice(bx, bx + 3), slice(by, by + 3)


@memoize
def bidx_b(box: int) -> Tuple[slice, slice]:
    """Shorthand for getting a box slice from a box number"""
    bx, by = box // 3 * 3, box % 3 * 3
    return slice(bx, bx + 3), slice(by, by + 3)


def format_cell(row: int, col: int) -> str:
    """Formats an integer row, col value into an `{ALPHA[row]}{c+1}` string"""
    return f"{ALPHA[row]}{col + 1}"


def format_cells(cells: Iterable[Tuple]) -> str:
    """Formats a list of row/col tuples into a comma separated string"""
    return ', '.join(format_cell(*cell[:2]) for cell in cells)


def counts_from_iterable(iterable) -> Counter:
    """Returns a Counter object from an iterable"""
    return Counter(chain.from_iterable(iterable))


@memoize
def cell_neighbours_as_set(row: int, col: int) -> Set[Tuple[int, int, int]]:
    neighbours = set()

    # Add the cells in the same column
    for r in range(9):
        if r != row:
            neighbours.add((r, col, box_from_row_col(r, col)))

    # Add the cells in the same row
    for c in range(9):
        if c != col:
            neighbours.add((row, c, box_from_row_col(row, c)))

    # Add the remaining cells in the 3x3 box
    box_start_row = (row // 3) * 3
    box_start_col = (col // 3) * 3

    for r in range(box_start_row, box_start_row + 3):
        for c in range(box_start_col, box_start_col + 3):
            # Orthogonal cells have already been added above, so skip them here
            if r != row and c != col:
                neighbours.add((r, c, box_from_row_col(r, c)))
    return neighbours


def enumerate_cells() -> Generator[tuple[int, int, int], Any, None]:
    """Enumerates all cells yields row, column, box indexes as a tuple"""
    for r in range(9):
        for c in range(9):
            b = box_from_row_col(r, c)
            yield r, c, b


def enumerate_box(box) -> Generator[tuple[int, int], Any, None]:
    br, bc = bidx_b(box)
    for r in range(br.start, br.stop):
        for c in range(bc.start, bc.stop):
            yield r, c


def enumerate_neighbours(row: int, col: int) -> Generator[tuple[int, int, int], Any, None]:
    """Enumerates the neighbours of supplied row and column, yields row, column and box indexes as a tuple"""
    # Enumerate all cells in the same row
    for c in range(9):
        if c != col:
            yield row, c, box_from_row_col(row, c)

    # Enumerate all cells in the same column
    for r in range(9):
        if r != row:
            yield r, col, box_from_row_col(r, col)

    # Enumerate the remaining cells in the 3x3 box
    box = box_from_row_col(row, col)
    box_start_row = (row // 3) * 3
    box_start_col = (col // 3) * 3

    for r in range(box_start_row, box_start_row + 3):
        for c in range(box_start_col, box_start_col + 3):
            # If the row or col have been used already skip them since they'd been yielded earlier
            if r != row and c != col:
                yield r, c, box


def enumerate_grid_boxes() -> Generator[tuple[int, tuple[slice[int, int, Any], slice[int, int, Any]]], Any, None]:
    """Enumerate all BOXES and returns tuple of `index, box_slice` where box number is
    equivalent to `range(9)`"""
    index = 0
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            yield index, (slice(br, br + 3), slice(bc, bc + 3))
            index += 1


def solve_board(sudoku, show_board=True, show_log=True, attempts=10) -> Tuple[bool, float, dict, int]:
    """Solves a Sudoku object and displays initial state and numbered logs if flagged.
    Returns is_solved, duration_ms, techniques_used"""
    # Display whole board flattened
    if show_board:
        print(sudoku.flattened())

    # Solve the board
    is_solved, duration_ms, step_count, techniques_used = sudoku.solve(attempts)

    # Print the logs of the board if flag set only for the first iteration
    if show_log:
        for step, log in enumerate(sudoku.log):
            print(step + 1, log)
        print("Solved" if is_solved else "Failed", f"in {duration_ms:.5f} ms")

    return is_solved, duration_ms, techniques_used, step_count


def is_valid(sudoku_board) -> bool:
    for i in range(9):
        row = [v for v in sudoku_board[i] if v != 0]
        if any(count > 1 for count in Counter(row).values()):
            return False

        col = [row[i] for row in sudoku_board if row[i] != 0]
        if any(count > 1 for count in Counter(col).values()):
            return False

        bx, by = i // 3 * 3, i % 3 * 3
        box = [v for r in sudoku_board[bx:bx + 3] for v in r[by:by + 3] if v != 0]
        if any(count > 1 for count in Counter(box).values()):
            return False

    return True
