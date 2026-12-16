from collections import defaultdict, namedtuple
import time
import itertools as it

import pandas as pd
import numpy as np

from typing import List, Tuple

from django.db import models

from .utils import *


class Difficulty(models.IntegerChoices):
    EASY = 0, "Easy"
    MEDIUM = 1, "Medium"
    HARD = 2, "Hard"
    EXTREME = 3, "Extreme"

# Simple technique representation: (name, method, difficulty)
Technique = namedtuple('Technique', ['name', 'method', 'difficulty'])


class Sudoku:
    NUMS = set(range(1, 10))
    LENGTH = 9
    BOXES = 3

    def __init__(self, df, marks=None):
        self.NUMS = set(range(1, 10))
        self.LENGTH = 9
        self.BOXES = 3

        self.box_counts = {}
        self.col_counts = {}
        self.row_counts = {}
        self.board: pd.DataFrame = df
        self.marks: pd.DataFrame = marks if marks is not None else self.generate_marks()

        self.log = []
        self.board_snapshots = []
        self.update_counts()

        self.techniques = [
            # Easy techniques - run first
            Technique("naked_singles", self.naked_singles, Difficulty.EASY),
            Technique("hidden_singles", self.hidden_singles, Difficulty.EASY),
            # Medium techniques
            Technique("pointing_pairs", lambda: self.intersection_removal(2), Difficulty.MEDIUM),
            Technique("naked_pairs", lambda: self.naked_groups(2), Difficulty.MEDIUM),
            Technique("hidden_pairs", lambda: self.hidden_groups(2), Difficulty.MEDIUM),
            # Hard Techniques
            Technique("pointing_triples", lambda: self.intersection_removal(3), Difficulty.HARD),
            Technique("naked_triples", lambda: self.naked_groups(3), Difficulty.HARD),
            Technique("hidden_triples", lambda: self.hidden_groups(3), Difficulty.HARD),
            # Extreme techniques - run last
            Technique("x_wing", self.x_wing, Difficulty.EXTREME),
            Technique("xy_wing", self.xy_wing, Difficulty.EXTREME),
            Technique("xyz_wing", self.xyz_wing, Difficulty.EXTREME),
            Technique("swordfish", self.swordfish, Difficulty.EXTREME),
            Technique("simple_colouring", self.simple_colouring, Difficulty.EXTREME),
            Technique("naked_quad", lambda: self.naked_groups(4), Difficulty.EXTREME),
            Technique("hidden_quad", lambda: self.hidden_groups(4), Difficulty.EXTREME),
            Technique("naked_quint", lambda: self.naked_groups(5), Difficulty.EXTREME),
            Technique("hidden_quint", lambda: self.hidden_groups(5), Difficulty.EXTREME),
        ]

    @classmethod
    def empty(cls):
        return cls(pd.DataFrame(np.zeros(dtype=int, shape=(9, 9))), None)

    @classmethod
    def from_records(cls, record: List[List[int]], marks: List[List[set]] = None):
        return cls(
            pd.DataFrame.from_records(record).fillna(0),
            pd.DataFrame.from_records(marks) if marks else None
        )

    @classmethod
    def from_json(cls, data: dict):
        values = [[0 for _ in range(cls.LENGTH)] for _ in range(cls.LENGTH)]
        markings = [[set() for _ in range(cls.LENGTH)] for _ in range(cls.LENGTH)]

        for idx, cell in data.items():
            row, col = index_to_row_col(int(idx))
            if isinstance(cell, int):
                values[row][col] = cell
            elif isinstance(cell, list):
                markings[row][col] = set(cell)

        new_board = cls.from_records(values)
        for r, cols in enumerate(markings):
            for c, marks in enumerate(cols):
                if marks:
                    new_board.marks.iloc[r, c] = marks

        return new_board

    # Boolean Methods
    def is_solved(self) -> bool:
        if (self.board == 0).any().any():
            return False
        for i in range(self.LENGTH):
            if set(self.board.iloc[i, :]) != self.NUMS or set(self.board.iloc[:, i]) != self.NUMS:
                return False
        for _, (br, bc) in enumerate_grid_boxes():
            box = self.board.iloc[br, bc].stack()
            if set(box) != self.NUMS:
                return False
        return True

    def is_valid(self) -> bool:
        for i in range(self.LENGTH):
            if (
                any(c > 1 for c in self.row_counts[i].values())
                or any(c > 1 for c in self.col_counts[i].values())
                or any(c > 1 for c in self.box_counts[i].values())
            ):
                return False
        return True

    # Value/Mark Generation/Modification Methods
    def generate_marks(self) -> pd.DataFrame:
        marks = self.board.map(lambda x: self.NUMS if x == 0 else set())
        for i, b in enumerate_grid_boxes():
            row_values = set(self.board.iloc[i, :].values)
            col_values = set(self.board.iloc[:, i].values)
            box_values = set(self.board.iloc[b].stack().values)
            marks.iloc[i, :] -= row_values
            marks.iloc[:, i] -= col_values
            marks.iloc[b] = marks.iloc[b].map(lambda cell: cell - box_values)
        return marks

    def update_counts(self) -> None:
        for i, b in enumerate_grid_boxes():
            self.row_counts[i] = counts_from_iterable(self.marks.iloc[i, :])
            self.col_counts[i] = counts_from_iterable(self.marks.iloc[:, i])
            self.box_counts[i] = counts_from_iterable(self.marks.iloc[b].stack())

    def set_value(self, row: int, col: int, val: int) -> None:
        self.board.at[row, col] = val
        self.marks.at[row, col] = set()
        val_set = {val}
        for n_row, n_col, n_box in cell_neighbours_as_set(row, col):
            self.marks.at[n_row, n_col] -= val_set
        self.update_counts()

    def remove_marking_from_grid(self, marking: int, rows: list, cols: list) -> list:
        reduction_cells = []
        for r in rows:
            for c in cols:
                if marking in self.marks.at[r, c]:
                    self.marks.at[r, c] -= {marking}
                    reduction_cells.append((r, c))
        return reduction_cells

    # Sudoku Technique Methods
    def naked_singles(self) -> bool:
        for row in range(self.LENGTH):
            for col in range(self.LENGTH):
                marks = self.marks.at[row, col]
                if len(marks) == 1:
                    (value,) = marks
                    self.log.append(f"Naked Single at ({format_cell(row, col)}) with value {value}")
                    self.set_value(row, col, value)
                    return True
        return False

    def hidden_singles(self) -> bool:
        for row in range(self.LENGTH):
            for col in range(self.LENGTH):
                marks = self.marks.at[row, col]
                if not marks:
                    continue
                box = box_from_row_col(row, col)
                for mark in marks:
                    if self.row_counts[row].get(mark, 0) == 1 or \
                       self.col_counts[col].get(mark, 0) == 1 or \
                       self.box_counts[box].get(mark, 0) == 1:
                        self.log.append(f"Hidden Single at ({format_cell(row, col)}) with value {mark}")
                        self.set_value(row, col, mark)
                        return True
        return False

    def naked_groups(self, n: int = 2) -> bool:
        assert n >= 2, "Group size must be at least 2"
        for dimension, selector in [
            ('row', lambda idx: self.marks.loc[idx, :]),
            ('col', lambda idx: self.marks.loc[:, idx]),
            ('box', lambda idx: self.marks.iloc[bidx_b(idx)].stack()),
        ]:
            for i in range(self.LENGTH):
                series = selector(i)
                n_mark_count = sum(1 for marks in series if len(marks) == n)
                if n_mark_count < n:
                    continue
                series_mask = series.map(lambda x: x if len(x) == n else np.nan).dropna()
                axis_duplicates = series_mask[series_mask.duplicated(keep=False)]
                if not axis_duplicates.empty:
                    naked_sets = axis_duplicates[axis_duplicates.duplicated()]
                    for naked_set in naked_sets:
                        filtered_duplicates = axis_duplicates[axis_duplicates == naked_set]
                        if filtered_duplicates.size != n:
                            continue
                        positions = filtered_duplicates.index
                        diff = series.index.difference(positions)
                        mask = series[diff].map(lambda x: len(x & naked_set) > 0)
                        if mask.sum():
                            if dimension == 'box':
                                cells = ', '.join(format_cell(r, c) for r, c in positions)
                                for row, col in diff:
                                    self.marks.iloc[row, col] = self.marks.iloc[row, col] - naked_set
                            else:
                                if dimension == 'row':
                                    rows, cols = i, diff
                                    cells = ', '.join([format_cell(i, p) for p in positions])
                                else:
                                    rows, cols = diff, i
                                    cells = ', '.join([format_cell(p, i) for p in positions])
                                self.marks.iloc[rows, cols] -= naked_set
                            pair_str = ', '.join(str(num) for num in sorted(naked_set))
                            kind = ['Pair', 'Triple', 'Quad', 'Quint'][n - 2]
                            self.log.append(f'Naked {kind} found in ({cells}) with marks ({pair_str})')
                            self.update_counts()
                            return True
        return False

    def intersection_removal(self, n: int = 2) -> bool:
        assert 2 <= n <= 3, "N must be either 2 or 3"
        for box, (box_row_slice, box_col_slice) in enumerate_grid_boxes():
            box_df = self.marks.iloc[box_row_slice, box_col_slice]
            box_counts = self.box_counts[box]
            box_rows = box_df.index
            box_columns = box_df.columns
            for br, bc in zip(box_rows, box_columns):
                for is_row, axis_box_df, axis_counts in [
                    (True, box_df.loc[br, :], self.row_counts[br]),
                    (False, box_df.loc[:, bc], self.col_counts[bc])
                ]:
                    for mark, count in counts_from_iterable(axis_box_df).items():
                        if count != n:
                            continue
                        if axis_counts.get(mark, 0) > n and box_counts.get(mark, 0) == n:
                            is_pointing = True
                        elif axis_counts.get(mark, 0) == n and box_counts.get(mark, 0) > n:
                            is_pointing = False
                        else:
                            continue
                        if is_row:
                            cells = [(br, col) for col in box_columns if mark in box_df.loc[br, col]]
                            if is_pointing:
                                reduction_rows = [br]
                                reduction_cols = [col for col in range(9) if col not in box_columns]
                            else:
                                reduction_rows = [row for row in box_rows if row != br]
                                reduction_cols = box_columns
                        else:
                            cells = [(row, bc) for row in box_rows if mark in box_df.loc[row, bc]]
                            if is_pointing:
                                reduction_rows = [row for row in range(9) if row not in box_rows]
                                reduction_cols = [bc]
                            else:
                                reduction_rows = box_rows
                                reduction_cols = [col for col in box_columns if col != bc]
                        reduction_cells = self.remove_marking_from_grid(mark, reduction_rows, reduction_cols)
                        technique_used = {2: 'Pointing Pair', 3: 'Pointing Triple'}[n]
                        cells_str, reduction_cells_str = format_cells(cells), format_cells(reduction_cells)
                        self.log.append(f"{technique_used} found in cells ({cells_str}) removing {mark} from ({reduction_cells_str})")
                        self.update_counts()
                        return True
        return False

    def hidden_groups(self, n: int = 2) -> bool:
        assert n >= 2, "Group size must be at least 2"
        for i in range(self.LENGTH):
            for dimension, counts, series in (
                    ('row', self.row_counts[i], self.marks.iloc[i, :]),
                    ('col', self.col_counts[i], self.marks.iloc[:, i]),
                    ('box', self.box_counts[i], self.marks.iloc[bidx_b(i)].stack()),
            ):
                potential_hidden_candidates = [candidate for candidate, count in counts.items() if 2 <= count <= n]
                if len(potential_hidden_candidates) < n:
                    continue
                for comb in it.combinations(potential_hidden_candidates, n):
                    cells_with_candidates = [index for index, candidates in series.items() if
                                             any(c in candidates for c in comb)]
                    if len(cells_with_candidates) == n and any(
                            [len(series.loc[index]) > n for index in cells_with_candidates]):
                        if dimension == 'row':
                            cells = [(i, c) for c in cells_with_candidates]
                        elif dimension == 'col':
                            cells = [(r, i) for r in cells_with_candidates]
                        else:
                            cells = cells_with_candidates
                        kind = {2: 'Pair', 3: 'Triple', 4: 'Quad', 5: 'Quint'}[n]
                        comb_set = set(comb)
                        values = ', '.join(map(str, comb_set))
                        self.log.append(f"Hidden {kind} found in ({format_cells(cells)}) with marks ({values})")
                        for row, col in cells:
                            self.marks.at[row, col] = self.marks.at[row, col] & comb_set
                        self.update_counts()
                        return True
        return False

    def x_wing(self) -> bool:
        row_precomputed, col_precomputed = {}, {}
        for i, j in it.combinations(range(self.LENGTH), 2):
            row_intersection = [self.marks.at[i, k] & self.marks.at[j, k] for k in range(self.LENGTH)]
            col_intersection = [self.marks.at[k, i] & self.marks.at[k, j] for k in range(self.LENGTH)]
            if any(count > 1 for count in counts_from_iterable(row_intersection).values()):
                row_precomputed[(i, j)] = row_intersection
            if any(count > 1 for count in counts_from_iterable(col_intersection).values()):
                col_precomputed[(i, j)] = col_intersection
        for (ri, rj), row_intersection in row_precomputed.items():
            for (ci, cj), col_intersection in col_precomputed.items():
                shared_markings = row_intersection[ci] & row_intersection[cj] & col_intersection[ri] & col_intersection[rj]
                if len(shared_markings) == 1:
                    (marking,) = shared_markings
                    ri_count = self.row_counts[ri][marking]
                    rj_count = self.row_counts[rj][marking]
                    ci_count = self.col_counts[ci][marking]
                    cj_count = self.col_counts[cj][marking]
                    is_row = ri_count == 2 and rj_count == 2 and ci_count > 2 and cj_count > 2
                    is_col = ri_count > 2 and rj_count > 2 and ci_count == 2 and cj_count == 2
                    if is_row ^ is_col:
                        reduction_rows = [ri, rj] if is_col else self.board.index.difference([ri, rj])
                        reduction_cols = self.board.columns.difference([ci, cj]) if is_col else [ci, cj]
                        reduction_cells = format_cells(self.remove_marking_from_grid(marking, reduction_rows, reduction_cols))
                        cells = format_cells([(ri, ci), (rj, ci), (ri, cj), (rj, cj)])
                        self.log.append(f"X-Wing in cells ({cells}) removing {marking} from ({reduction_cells})")
                        self.update_counts()
                        return True
        return False

    def xy_wing(self) -> bool:
        candidate_pairs = [
            (row, col, (row // 3) * 3 + (col // 3), self.marks.at[row, col])
            for row in range(self.LENGTH)
            for col in range(self.LENGTH)
            if len(self.marks.at[row, col]) == 2
        ]
        if len(candidate_pairs) < 3:
            return False
        for (r1, c1, b1, markings1), (r2, c2, b2, markings2), (r3, c3, b3, markings3) in it.permutations(candidate_pairs, 3):
            if (r1 == r2 or c1 == c2 or b1 == b2) and (r1 == r3 or c1 == c3 or b1 == b3) and not (r2 == r3 or c2 == c3 or b2 == b3):
                pincer_markings = markings2 & markings3
                if len(pincer_markings) == 1:
                    (pincer_marking,) = pincer_markings
                    pivot_markings = (markings2 | markings3) - pincer_markings
                    if markings1 == pivot_markings:
                        neighbours2 = cell_neighbours_as_set(r2, c2)
                        neighbours3 = cell_neighbours_as_set(r3, c3)
                        shared_neighbours = neighbours2 & neighbours3
                        modified_cells = set()
                        for (ri, ci, _) in shared_neighbours:
                            if pincer_marking in self.marks.at[ri, ci]:
                                self.marks.at[ri, ci] -= pincer_markings
                                modified_cells.add((ri, ci))
                        if modified_cells:
                            self.log.append(f"XY-Wing in cells ({ALPHA[r1]}{c1 + 1}, {ALPHA[r2]}{c2 + 1}, {ALPHA[r3]}{c3 + 1}) removing {pincer_marking} from ({format_cells(modified_cells)})")
                            self.update_counts()
                            return True
        return False

    def swordfish(self) -> bool:
        row_precomputed, col_precomputed = {}, {}
        for i, j, k in it.combinations(range(self.LENGTH), 3):
            row_intersection = np.bitwise_or.reduce(self.marks.loc[[i, j, k], :])
            row_counts = {k: v for k, v in counts_from_iterable(row_intersection).items() if v > 2}
            if row_counts:
                row_precomputed[(i, j, k)] = row_intersection, row_counts
            col_intersection = np.bitwise_or.reduce(self.marks.loc[:, [i, j, k]].T)
            col_counts = {k: v for k, v in counts_from_iterable(col_intersection).items() if v > 2}
            if col_counts:
                col_precomputed[(i, j, k)] = col_intersection, col_counts
        for (ri, rj, rk), (row_intersection, row_counts) in row_precomputed.items():
            for (ci, cj, ck), (col_intersection, col_counts) in col_precomputed.items():
                shared_markings = row_intersection[ci] & row_intersection[cj] & row_intersection[ck] & col_intersection[ri] & col_intersection[rj] & col_intersection[rk]
                if len(shared_markings) == 1:
                    (marking,) = shared_markings
                    is_row = row_counts.get(marking, 0) == 3 and col_counts.get(marking, 0) > 3
                    is_col = row_counts.get(marking, 0) > 3 and col_counts.get(marking, 0) == 3
                    if is_row ^ is_col:
                        reduction_rows = [ri, rj, rk] if is_col else self.board.index.difference([ri, rj, rk])
                        reduction_cols = self.board.columns.difference([ci, cj, ck]) if is_col else [ci, cj, ck]
                        reduction_cells = format_cells(self.remove_marking_from_grid(marking, reduction_rows, reduction_cols))
                        cells = format_cells([(ri, ci), (ri, cj), (ri, ck), (rj, ci), (rj, cj), (rj, ck), (rk, ci), (rk, cj), (rj, ck)])
                        self.log.append(f"Swordfish in cells ({cells}) removing {marking} from ({reduction_cells})")
                        self.update_counts()
                        return True
        return False

    def simple_colouring(self) -> bool:
        def dfs_condition(node1, node2, **kwargs):
            ra, ca, ba = node1
            rb, cb, bb = node2
            marking = kwargs.get('marking')
            if (ra == rb and self.row_counts[ra][marking] == 2) or \
                    (ca == cb and self.col_counts[ca][marking] == 2) or \
                    (ba == bb and self.box_counts[ba][marking] == 2):
                return True
            return False

        possible_cells = defaultdict(set)
        for r, c, b in enumerate_cells():
            for mark in self.marks.at[r, c]:
                if self.row_counts[r][mark] == 2 or self.col_counts[c][mark] == 2 or self.box_counts[b][mark] == 2:
                    possible_cells[mark].add((r, c, b))

        mark_chains = defaultdict(list)
        for mark, cells in possible_cells.items():
            for node in cells:
                chain = dfs(node, cells, set(), [], dfs_condition, marking=mark)
                if len(chain) > 2:
                    mark_chains[mark].append(chain)

        for mark, chains in mark_chains.items():
            for chain in chains:
                r1, c1, b1 = chain[0]
                state = True
                for (r2, c2, b2) in chain[1:]:
                    state = not state
                    if not state:
                        continue
                    if (r1 == r2 and self.row_counts[r1][mark] > 2) or (c1 == c2 and self.col_counts[c1][mark] > 2):
                        reduction_state = True
                        reduction_cells = set()
                        for (r3, c3, _) in chain:
                            if not reduction_state:
                                continue
                            self.marks.at[r3, c3].remove(mark)
                            reduction_cells.add((r3, c3))
                            reduction_state = not reduction_state
                        if reduction_cells:
                            cells = format_cells([(r1, c1), (r2, c2)])
                            reduction_cells = format_cells(sorted(reduction_cells))
                            self.log.append(f"Simple Colouring in cells ({cells}) removing {mark} from ({reduction_cells})")
                            self.update_counts()
                            return True
        return False

    def xyz_wing(self) -> bool:
        candidate_pairs = [
            (row, col, (row // 3) * 3 + (col // 3), self.marks.at[row, col])
            for row in range(self.LENGTH)
            for col in range(self.LENGTH)
            if len(self.marks.at[row, col]) == 2 or len(self.marks.at[row, col]) == 3
        ]
        if len(candidate_pairs) < 3:
            return False
        for (r1, c1, b1, markings1), (r2, c2, b2, markings2), (r3, c3, b3, markings3) in it.permutations(candidate_pairs, 3):
            if (r1 == r2 or c1 == c2 or b1 == b2) and (r1 == r3 or c1 == c3 or b1 == b3) and not (r2 == r3 or c2 == c3 or b2 == b3):
                if len(markings1) == 3 and len(markings2) == 2 and len(markings3) == 2:
                    xyz = markings1 & markings2 & markings3
                    if len(xyz) == 1:
                        xz = markings1 & markings2
                        yz = markings1 & markings3
                        if len(xz) == 2 and len(yz) == 2:
                            (pincer_marking,) = xyz
                            c1_neighbours = cell_neighbours_as_set(r1, c1)
                            c2_neighbours = cell_neighbours_as_set(r2, c2)
                            c3_neighbours = cell_neighbours_as_set(r3, c3)
                            shared_neighbours = c1_neighbours & c2_neighbours & c3_neighbours
                            modified_cells = set()
                            for (ri, ci, _) in shared_neighbours:
                                if pincer_marking in self.marks.at[ri, ci]:
                                    self.marks.at[ri, ci] -= xyz
                                    modified_cells.add((ri, ci))
                            if modified_cells:
                                self.log.append(f"XYZ-Wing in cells ({format_cell(r1, c1)}, {format_cell(r2, c2)}, {format_cell(r3, c3)}) removing {pincer_marking} from ({format_cells(modified_cells)})")
                                self.update_counts()
                                return True
        return False

    # Solution Methods
    def solve(self, attempts: int = 10, steps: int = np.inf) -> Tuple[bool, float, int, dict]:
        failure_count = 0
        steps_taken = 0
        techniques_used = defaultdict(int)
        solve_start = time.perf_counter()

        while not self.is_solved() and failure_count < attempts and steps_taken < steps:
            for technique in self.techniques:
                if technique.method():
                    techniques_used[technique.name] += 1
                    self._capture_snapshot()
                    steps_taken += 1
                    failure_count = 0
                    break
                failure_count += 1

        sorted_techniques = dict(sorted(techniques_used.items()))
        total_duration = (time.perf_counter() - solve_start) * 1000

        return failure_count == 0, total_duration, steps_taken, sorted_techniques

    def hint(self, attempts: int = 10) -> Tuple[bool, float, int, dict]:
        return self.solve(attempts=attempts, steps=1)

    def _capture_snapshot(self):
        flattened = {}
        for i, (value, marks) in enumerate(zip(self.board.stack(), self.marks.stack())):
            if value:
                flattened[i] = int(value)
            elif marks:
                flattened[i] = list(marks)
        self.board_snapshots.append(flattened)

    # Formatting/Serialization Methods
    def flattened(self) -> pd.DataFrame:
        df = pd.DataFrame(
            [[self.board.iloc[r, c] if self.board.iloc[r, c] else self.marks.iloc[r, c] for c in range(self.LENGTH)]
             for r in range(self.LENGTH)])
        df.columns = list(range(1, 10))
        df.index = list(ALPHA[:9])
        return df

    def to_json(self) -> dict:
        flattened = {}
        for i, (value, marks) in enumerate(zip(self.board.stack(), self.marks.stack())):
            if value:
                flattened[i] = int(value)
            elif marks:
                flattened[i] = list(marks)
        return {
            'board': flattened,
            'log': {step: log for step, log in enumerate(self.log)},
            'snapshots': self.board_snapshots
        }

    def print_logs(self):
        for j, l in enumerate(self.log):
            print(j + 1, l)

