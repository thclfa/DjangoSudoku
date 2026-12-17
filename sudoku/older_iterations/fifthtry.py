import itertools as it
import re
from collections import Counter
from functools import lru_cache
from itertools import chain

import numpy as np
import pandas as pd

# ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVXYZ'
# ALPHA_KEYS_INT = {k: v for k, v in zip(ALPHABET, range(len(ALPHABET)))}


@lru_cache(maxsize=27)
def _bidxi(row, col, boxes=3):
    """Shorthand for getting a box slice from Numeric row col indices"""
    bx, by = row // boxes * boxes, col // boxes * boxes
    return slice(bx, bx + boxes), slice(by, by + boxes)


# @lru_cache(maxsize=27)
# def _bidxk(row, col, boxes=3):
#     """Shorthand for getting a box slice from Alpha row col indices"""
#     bx, by = ALPHA_KEYS_INT[row] // boxes * boxes, ALPHA_KEYS_INT[col] // boxes * boxes
#     return slice(bx, bx + boxes), slice(by, by + boxes)


@lru_cache(maxsize=27)
def _bidxb(box, boxes=3):
    """Shorthand for getting a box slice from a box number"""
    bx, by = box // boxes * boxes, box % boxes * boxes
    return slice(bx, bx + boxes), slice(by, by + boxes)


def format_cell_str(iterable):
    return re.sub("[\[\]\']", '', str(iterable))


def get_counts(df: pd.DataFrame):
    counter = Counter(chain(*df.values))
    del counter[0]
    return counter


def counts_where(dataset, func):
    # {num: count for num, count in counts.items() if clamp_min <= count <= i}
    return {row: key for row, counts in dataset.items() for key, count in counts.items() if func(count)}.items()


def filter_empty_sets(series):
    """Remove empty sets from a series"""
    return series[series != set()]


def set_shared(iterable, num=2):
    """Find sets that have at least num shared values"""
    out = set()

    for combination in it.combinations(iterable, num):
        intersection = set.intersection(*combination)
        if len(intersection) > 1:
            out = set.union(out, intersection)

    return out


class Sudoku:
    def __init__(self, board, boxes=3, debug=False):

        self.box_counts = None
        self.col_counts = None
        self.row_counts = None
        self.board: pd.DataFrame = board
        self.marks: pd.DataFrame = pd.DataFrame()

        self.debug = debug
        self.length = len(board.columns)
        self.boxes = boxes

        self.nums = set(range(1, self.length + 1))
        self.boxes = boxes

        self.init_marks()
        self.init_counts()

        self._log = {}

    @classmethod
    def empty(cls, boxes=3, debug=False):
        return cls(pd.DataFrame(np.zeros(dtype=int, shape=(boxes * boxes, boxes * boxes))), boxes, debug)

    @classmethod
    def from_records(cls, record, marks=None, boxes=3, debug=False):
        """
        Creates a new Sudoku object from a numpy array. Marks should include an additional dimension (will be converted
        to sets)
        """
        new_sudoku = cls(pd.DataFrame.from_records(record).fillna(0), boxes, debug)
        if marks:
            new_sudoku.marks = pd.DataFrame.from_records(marks).map(lambda x: set(x))
            new_sudoku.init_counts()
        return new_sudoku

    @property
    def board_counts(self):
        """
        Return the counts for the board. Excludes Zero.
        """
        return get_counts(self.board)

    def init_counts(self):
        self.row_counts = {row: get_counts(self.marks.loc[row, :]) for row in self.board.index}
        self.col_counts = {col: get_counts(self.marks.loc[:, col]) for col in self.board.columns}
        self.box_counts = {box: get_counts(self.marks.iloc[_bidxb(box)].stack()) for box in range(self.length)}

    def to_json(self):
        """
        Returns the Sudoku object as JSON. Viable for frontend visualisation.
        """
        return self.board.replace(0, np.NaN).to_json(), self.marks.to_json(), self._log

    def log(self, string):
        self._log[len(self._log)] = string

    def is_solved(self):
        """Checks if all rows/columns/boxes have only one of each number"""
        for i in range(len(self.board.index)):
            r = self.board.iloc[:, i].value_counts()
            c = self.board.iloc[i, :].value_counts()
            b = self.board.iloc[_bidxb(i)].stack().value_counts()

            # As empty cells are represented as zero many zeros will fail here
            if not all(r * c * b == 1):
                return False
        return True

    def init_marks(self):
        """Initializes the marks for the board"""
        self.marks = self.board.map(lambda x: self.nums if x == 0 else set())

        for i in range(self.length):
            # Remove the row/col/box values from each row/col/box
            self.marks.iloc[i, :] -= set(self.board.iloc[i, :].values)
            self.marks.iloc[:, i] -= set(self.board.iloc[:, i].values)

            box_slice = _bidxb(i)
            box_values = set(self.board.iloc[box_slice].stack().values)
            self.marks.iloc[box_slice] -= (box_values, box_values, box_values)

    def set_value(self, row, col, val):
        """Update the board at a location, and remove value from adjacent row/col/box marks"""
        if isinstance(row, str):
            row = int(row)
        if isinstance(col, str):
            col = int(col)

        self.board.iloc[row, col] = val
        self.marks.iloc[row, col] = set()
        val = {val}
        self.marks.iloc[row, :] -= val
        self.marks.iloc[:, col] -= val
        self.marks.iloc[_bidxi(row, col)] -= (val, val, val)
        self.init_counts()

    # Easy/Simple Solving Techniques
    def naked_singles(self):
        """Solves for any naked singles, where a naked single is a box with a single mark"""
        singles = self.marks.map(lambda x: x.pop() if len(x) == 1 else 0)
        tuples = singles[singles != 0].stack().index.tolist()

        if len(tuples):
            for r, c in tuples:
                r, c = int(r), int(c)
                val = singles.iloc[r, c]
                self.set_value(r, c, val)
                self.log(f"Naked Single at ( {r}{c} ) of value {val}")

            return True
        return False

    def hidden_singles(self):
        """If a mark exists only once in a cells row, column or box; then that cells value is that mark."""
        # Identify row/mark pairs where a mark exists once
        is_changed = False
        for row, single in counts_where(self.row_counts, lambda x: x == 1):
            # Find the column that the mark exists in
            col = self.marks.loc[row, :].where({single} & self.marks.loc[row, :]).dropna().index[0]
            self.log(f"Hidden Single in Row {row} at ( {row}{col} ) of value {single}")
            self.set_value(row, col, single)
            is_changed = True

        # Identify col/mark pairs where a mark exists once
        for col, single in counts_where(self.col_counts, lambda x: x == 1):
            # Find the column that the mark exists in
            row = self.marks.loc[:, col].where({single} & self.marks.loc[:, col]).dropna().index[0]
            self.log(f"Hidden Single in Col {row} at ( {row}{col} ) of value {single}")
            self.set_value(row, col, single)
            is_changed = True

        # Identify box/mark pairs where a mark exists once
        for box, single in counts_where(self.box_counts, lambda x: x == 1):
            # Find the row/column that the value exists in (a bit tricker than the above, but we know its isolated to a value in the box)
            bidx = _bidxb(box)
            row, col = \
                self.marks.iloc[bidx].stack().where({single} & self.marks.iloc[bidx].stack()).dropna().index[0]
            self.log(f"Hidden Single in Box {box} at ( {row}{col} ) of value {single}")
            self.set_value(row, col, single)
            is_changed = True

        return is_changed

    # Intermediate
    def naked_pairs_triples_quad_quint(self, num):
        masked_board = self.marks.map(lambda x: x if len(x) == num else np.NaN)
        row_duplicates = masked_board.apply(lambda x: x[x.duplicated(keep=False)], axis=1)
        col_duplicates = masked_board.apply(lambda x: x[x.duplicated(keep=False)], axis=0)
        box_duplicates = masked_board.copy()

        for box in [masked_board.iloc[_bidxb(i)] for i in range(len(masked_board.index))]:
            stack = box.stack()
            box_duplicates.loc[box.index, box.columns] = stack[stack.duplicated(keep=False)].unstack()

        def check_duplicates(duplicates, axis):
            # There might be multiple duplicates in a series, so lets find out what ones actually exist
            sub_groups = duplicates[duplicates.duplicated()]

            # Iterate through them
            for group in sub_groups:
                # Now actually get the grouped items
                filtered_group = duplicates[duplicates == group]

                # Check to see if the number of filtered items == length of first item (pairs, triples, quads etc.)
                if filtered_group.size != num:
                    continue

                # Create empty mask
                group_mask = self.marks == None

                # Depending on the axis, we need a different approach to finding the cells
                # and building the mask for them
                print_string = ""

                if axis == 0:  # Col
                    R, c = filtered_group.index, filtered_group.name
                    cells = ', '.join([f"{r}{c}" for r in R])
                    print_string = f"Col {c} ( {cells} )"

                    group_mask.loc[:, c] = self.marks.loc[:, c] != group

                elif axis == 1:  # Row
                    C, r = filtered_group.index, filtered_group.name
                    cells = ', '.join([f"{r}{c}" for c in C])
                    print_string = f"Row {r} ( {cells} )"

                    group_mask.loc[r, :] = self.marks.loc[r, :] != group

                elif axis == 3:  # Box
                    C, R = filtered_group.index
                    cells = ', '.join([f"{r}{c}" for c, r in zip(C, R)])
                    print_string = f"Box ( {cells} )"

                    group_mask.loc[C, R] = (self.marks.loc[R, C].stack() != group).unstack()

                # Filter out any cells that don't unionise and remove empty sets
                mask_check = filter_empty_sets(self.marks[group_mask].stack().apply(lambda x: x & group))

                # If we don't have any other cells in the series difference we can just skip the rest
                if mask_check.size == 0:
                    continue

                # Just print stuff depending on the num input
                if 2 == num:
                    self.log(f'Hidden Pair in {print_string} of value {group} removing from {mask_check.index.tolist()}')
                elif 3 == num:
                    self.log(f'Hidden Triple in {print_string} of value {group} removing from {mask_check.index.tolist()}')
                elif 4 == num:
                    self.log(f'Hidden Quad in {print_string} of value {group} removing from {mask_check.index.tolist()}')
                elif 5 == num:
                    self.log(f'Hidden Quint in {print_string} of value {group} removing from {mask_check.index.tolist()}')

                # Loop the other cells and remove the group values from them
                for r, c in mask_check.index.tolist():
                    self.marks.loc[r, c] -= group
                self.init_counts()
                return True

            return False

        # Iterate the rows and columns in search of duplicates
        for r, c in zip(range(self.length), range(self.length)):
            row = row_duplicates.iloc[r, :].dropna()
            if row.size and check_duplicates(row, axis=1):
                return True

            col = col_duplicates.iloc[:, c].dropna()
            if col.size and check_duplicates(col, axis=0):
                return True

            box = box_duplicates.iloc[_bidxi(r, c)].stack()
            if box.size and check_duplicates(box, axis=3):
                return True

        return False

    def hidden_pair_triple_quad(self, N=2):
        """Candidate reduction technique where if N marks appears in only N empty cells in a row, column or box.
        Then these marks are assumed to only exist in these cells, and thus all other marks in these cells can be
        removed.

        Parameters
        ----------
        N : int
            Whether we're looking for a pair (2), triple (3) or quad
        """
        kind = ['Pair', 'Triple', 'Quad', 'Quint'][N - 2]

        def check(series_func, counts_func):
            """Inner function we can repeat for row, col or box"""
            series = series_func()
            counts = counts_func()

            clamp_min = max(2, N - 1)

            # Check for counts between n-1 to n, this just how we do
            hidden_values = {num: count for num, count in counts.items() if clamp_min <= count <= N}

            # If there aren't at least N counts between our min/max, this couldn't possibly have a group
            if len(hidden_values) >= N:
                hidden_and = filter_empty_sets(
                    series.apply(lambda x: x & hidden_values.keys()).apply(lambda x: x if len(x) > 1 else set()))

                # If we don't have at least N groups, we can move on
                if len(hidden_and) >= N:
                    hidden_shared = set_shared(hidden_and.values, clamp_min)
                    hidden_size = len(hidden_shared)

                    if hidden_size == N:
                        # Get keys that have a length greater than N
                        cells = [key for key, item in series.items() if
                                 len(item) > N and len(item & hidden_shared) == N]

                        # The number of shared cells should obviously equal the kind of hidden p/t/q we found
                        if len(cells) == N:
                            return cells, hidden_shared

            return False, False

        is_changed = False
        for r, c, b in zip(self.marks.index, self.marks.columns, range(self.boxes)):
            row, values = check(lambda: self.marks.loc[r, :], lambda: self.row_counts[r])

            if row and values:
                self.marks.loc[r, row] = values
                is_changed = True
                positions = [f'( {r}{x} )' for x in row]
                self.log(f'Hidden {kind} in Row {r} at {format_cell_str(positions)} with marks {values}')
                self.init_counts()

            col, values = check(lambda: self.marks.loc[:, c], lambda: self.col_counts[c])
            if col and values:
                self.marks.loc[col, c] = values
                is_changed = True
                positions = [f'( {x}{c} ) ' for x in col]
                self.log(f'Hidden {kind} in Col {c} at {format_cell_str(positions)} with marks {values}')
                self.init_counts()

            box, values = check(lambda: self.marks.iloc[_bidxb(b)].stack(), lambda: self.box_counts[b])
            if box and values:
                for row, col in box:
                    self.marks.loc[row, col] = values
                is_changed = True
                self.log(f'Hidden {kind} in Box {b} at {format_cell_str(box)} with marks {values}')
                self.init_counts()

            """
            for i in range(2,5):
                row = self.marks.loc[r,:]
                row_count = self.row_counts[r]

                clamp_min = max(2, i-1)
                hidden_values   = {num: count for num, count in row_count.items() if clamp_min <= count <= i}

                # If there aren't at least i counts between our min/max, this couldn't possibly have a group
                if len(hidden_values) < i: continue

                hidden_and = filter_empty_sets(row.apply(lambda x: x & hidden_values.keys()).apply(lambda x: x if len(x) > 1 else set()))

                # If our unions aren't the same length as i, we couldn't possibly have a group
                if len(hidden_and) < i: continue

                hidden_shared   = set_shared(hidden_and.values, clamp_min)
                hidden_size     = len(hidden_shared)

                if hidden_size == i:
                    if hidden_size == 2:
                        kind = 'Pair'
                    elif hidden_size == 3:
                        kind = 'Triple'
                    elif hidden_size == 4:
                        kind = 'Quad'
                    else:
                        continue

                    idx = [key for key, item in row.items() if len(item & hidden_shared) == i]
                    if len(idx) != i: 
                        continue                    

                    debug_log(f'Hidden {kind} in Row {r} at {idx} with value of {hidden_shared}')
                    self.marks.loc[r, idx] = hidden_shared
                    self.init_counts()
                    is_changed = True

            for i in range(2,5):
                col = self.marks.loc[:,c]
                col_count = self.col_counts[c]

                clamp_min = max(2, i-1)
                hidden_values   = {num: count for num, count in col_count.items() if clamp_min <= count <= i}

                # If there aren't at least i counts between our min/max, this couldn't possibly have a group
                if len(hidden_values) < i: continue

                hidden_and = filter_empty_sets(col.apply(lambda x: x & hidden_values.keys()).apply(lambda x: x if len(x) > 1 else set()))

                # If our unions aren't the same length as i, we couldn't possibly have a group
                if len(hidden_and) < i: continue

                hidden_shared   = set_shared(hidden_and.values, clamp_min)
                hidden_size     = len(hidden_shared)

                if hidden_size == i:
                    if hidden_size == 2:
                        kind = 'Pair'
                    elif hidden_size == 3:
                        kind = 'Triple'
                    elif hidden_size == 4:
                        kind = 'Quad'
                    else: continue

                    idx = [key for key, item in col.items() if len(item & hidden_shared) == i]
                    if len(idx) != i: 
                        continue                    

                    debug_log(f'Hidden {kind} in Col {c} at {idx} with value of {hidden_shared}')
                    self.marks.loc[idx, c] = hidden_shared
                    self.init_counts()
                    is_changed = True
            """

        return is_changed

    def pointing_pairs_triples(self):
        """A pointing pair/triple are like-marks that exists in a row or column residing in the same box

        Conditions for the pair/triple for either:

            1. Exist nowhere else in the box, remove the rest in that column or row
            2. Exist nowhere else in the row or column, remove the rest from the box
        """
        for i in range(self.length):
            box = self.marks.iloc[_bidxb(i)]
            box_count = self.box_counts[i]

            for r, c in zip(box.index, box.columns):
                box_row_count = {k: v for k, v in get_counts(box.loc[r, :]).items() if v > 1}
                box_col_count = {k: v for k, v in get_counts(box.loc[:, c]).items() if v > 1}

                if len(box_row_count):
                    row_count = self.row_counts[r]
                    a_row_pairs = dict(box_row_count.items() & box_count.items() - row_count.items())  # Rule 1
                    b_row_pairs = dict(row_count.items() & box_row_count.items() - box_count.items())  # Rule 2

                    if a_row_pairs:
                        key, count = a_row_pairs.popitem()
                        self.log(f'Pointing ' + (
                            'Pair' if count == 2 else 'Triple') + f' found in Box {i} in Row {r} of value {key} (R1)')
                        self.marks.loc[r, self.marks.columns.difference(box.columns)] -= {key}
                        self.init_counts()
                        return True

                    if b_row_pairs:
                        key, count = b_row_pairs.popitem()
                        self.log(f'Pointing ' + (
                            'Pair' if count == 2 else 'Triple') + f' found in Box {i} in Row {r} of value {key} (R1)')
                        rows = box.index.difference([r])
                        self.marks.loc[rows, box.columns] = self.marks.loc[rows, box.columns].map(
                            lambda x: x - {key})
                        self.init_counts()
                        return True

                if len(box_col_count):
                    col_count = self.col_counts[c]
                    a_col_pairs = dict(box_col_count.items() & box_count.items() - col_count.items())  # Rule 1
                    b_col_pairs = dict(col_count.items() & box_col_count.items() - box_count.items())  # Rule 2

                    if a_col_pairs:
                        key, count = a_col_pairs.popitem()
                        self.log(f'Pointing ' + (
                            'Pair' if count == 2 else 'Triple') + f' found in Box {i} in Col {r} of value {key} (R1)')
                        self.marks.loc[self.marks.index.difference(box.index), c] -= {key}
                        self.init_counts()
                        return True

                    if b_col_pairs:
                        key, count = b_col_pairs.popitem()
                        self.log(f'Pointing ' + (
                            'Pair' if count == 2 else 'Triple') + f' found in Box {i} in Col {r} of value {key} (R1)')
                        cols = box.columns.difference([c])
                        self.marks.loc[box.index, cols] = self.marks.loc[box.index, cols].map(
                            lambda x: x - {key})
                        self.init_counts()
                        return True
        return False

    # Expert
    # The expert techniques are a bit difficult to describe since they have varying situations where they can be
    # activated. Google them if you're interested.
    def x_wing(self):

        for (ri, ra), (rj, rb) in it.combinations(zip(range(self.length), self.board.index), 2):
            # Find the union of two rows, here we try to get marks that exist in both rows
            row_and = np.bitwise_and.reduce(self.marks.loc[[ra, rb], :])
            # If the union doesn't contain at least one pair, move on
            row_counts = [k for k, v in Counter(chain(*row_and)).items() if v > 1]

            if len(row_counts) < 1:
                continue

            for (ci, ca), (cj, cb) in it.combinations(zip(range(self.length), self.board.columns), 2):
                # Do the same for the columns
                col_and = np.bitwise_and.reduce(self.marks.loc[:, [ca, cb]].T)
                col_counts = [k for k, v in Counter(chain(*col_and)).items() if v > 1]

                if len(col_counts) < 1:
                    continue

                # Check to see if row and columns corners share at least one number
                shared = row_and[ci] & row_and[cj] & col_and[ri] & col_and[rj]

                # If we have a shared value let's gooo!
                if len(shared) == 1:
                    as_int = shared.pop()  # Just get the value as an int

                    # Get the count of each row for the integer
                    row_a_value = self.row_counts[ra].get(as_int)
                    row_b_value = self.row_counts[rb].get(as_int)
                    col_a_value = self.col_counts[ca].get(as_int)
                    col_b_value = self.col_counts[cb].get(as_int)

                    # We have to make sure that both either a row pair has 2 counts while the col pair has more than 2
                    # or the other way around, and we have an X-Wing
                    is_row = row_a_value == 2 and row_b_value == 2 and col_a_value > 2 and col_b_value > 2
                    is_col = row_a_value > 2 and row_b_value > 2 and col_a_value == 2 and col_b_value == 2

                    # Just make sure that only one of the two are a thing
                    if is_row ^ is_col:
                        if is_col:  # Clear the Columns!
                            self.log(
                                f"X-Wing in cells ( {ra}{ca}, {ra}{cb}, {rb}{ca}, {rb}{cb} ) Removing {as_int} from other Columns")
                            col_diff = self.board.columns.difference([ca, cb])
                            self.marks.loc[[ra, rb], col_diff] = self.marks.loc[[ra, rb], col_diff].apply(
                                lambda x: x - {as_int})
                        elif is_row:  # Clear the Rows!
                            self.log(
                                f"X-Wing in cells ( {ra}{ca}, {ra}{cb}, {rb}{ca}, {rb}{cb} ) Removing {as_int} from other Rows")
                            row_diff = self.board.index.difference([ra, rb])
                            self.marks.loc[row_diff, [ca, cb]] = self.marks.loc[row_diff, [ca, cb]].apply(
                                lambda x: x - {as_int})

                        self.init_counts()
                        return True
        return False

    def swordfish(self):
        i = 0
        for (ri, ra), (rj, rb), (rk, rc) in it.combinations(zip(range(self.length), self.board.index), 3):
            # Find the union of two rows, here we try to get marks that exist in both rows
            row_and = np.bitwise_or.reduce(self.marks.loc[[ra, rb, rc], :])
            # If the union doesn't contain at least one pair, move on
            row_counts = {k: v for k, v in Counter(chain(*row_and)).items() if v > 2}

            if len(row_counts) < 1:
                continue

            for (ci, ca), (cj, cb), (ck, cc) in it.combinations(zip(range(self.length), self.board.columns), 3):
                i = i + 1
                # Do the same for the columns
                col_and = np.bitwise_or.reduce(self.marks.loc[:, [ca, cb, cc]].T)
                col_counts = {k: v for k, v in Counter(chain(*col_and)).items() if v > 2}

                if len(col_counts) < 1:
                    continue

                # Check to see if row and columns corners share at least one number
                shared = row_and[ci] & row_and[cj] & row_and[ck] & col_and[ri] & col_and[rj] & col_and[rk]

                # If we have a shared value let's gooo!
                if len(shared) == 1:
                    as_int = shared.pop()  # Just get the value as an int

                    # Here we attempt to discover the axis of the Swordfish (and if it exists)
                    # Clearing the rows requires that each row has 3 of the value, and that the columns have more than 3
                    # Clearing the cols requires that each column has 3 of the value, and that the rows have more than 3
                    is_row = row_counts.get(as_int, 0) == 3 and col_counts.get(as_int, 0) > 3
                    is_col = row_counts.get(as_int, 0) > 3 and col_counts.get(as_int, 0) == 3

                    # Just make sure that only one of the two are a thing
                    if is_row ^ is_col:
                        if is_col:  # Clear the Columns!
                            self.log(
                                f"Swordfish in cells ( {ra}{ca}, {ra}{cb}, {ra}{cc}, {rb}{ca}, {rb}{cb}, {rb}{cc}, {rc}{ca}, {rc}{cb}, {rc}{cc} ) Removing {as_int} from other Columns")
                            col_diff = self.board.columns.difference([ca, cb, cc])
                            self.marks.loc[[ra, rb, rc], col_diff] = self.marks.loc[[ra, rb, rc], col_diff].apply(
                                lambda x: x - {as_int})
                        elif is_row:  # Clear the Rows!
                            self.log(
                                f"Swordfish in cells ( {ra}{ca}, {ra}{cb}, {ra}{cc}, {rb}{ca}, {rb}{cb}, {rb}{cc}, {rc}{ca}, {rc}{cb}, {rc}{cc} ) Removing {as_int} from other Rows")
                            row_diff = self.board.index.difference([ra, rb, rc])
                            self.marks.loc[row_diff, [ca, cb, cc]] = self.marks.loc[row_diff, [ca, cb, cc]].apply(
                                lambda x: x - {as_int})

                        self.init_counts()
                        return True
        return False

    def jellyfish(self):
        raise NotImplementedError()

    def xy_wing(self):
        raise NotImplementedError()

    def xyz_wing(self):
        raise NotImplementedError()

    def solve(self):
        i = 0

        while not self.is_solved():
            if self.naked_singles():
                continue
            if self.hidden_singles():
                continue
            if self.pointing_pairs_triples():
                continue
            if self.naked_pairs_triples_quad_quint(2):
                continue
            if self.hidden_pair_triple_quad(2):
                continue
            if self.naked_pairs_triples_quad_quint(3):
                continue
            if self.hidden_pair_triple_quad(3):
                continue
            if self.naked_pairs_triples_quad_quint(4):
                continue
            if self.hidden_pair_triple_quad(4):
                continue
            if self.naked_pairs_triples_quad_quint(5):
                continue
            if self.hidden_pair_triple_quad(5):
                continue
            if self.x_wing():
                continue
            if self.swordfish():
                continue
            # No solution was found try a couple more times before we quit for good
            if i > 4:
                return False
            i += 5

        return True

    def hint(self):
        i = 0
        while not self.is_solved():
            if self.naked_singles():
                break
            if self.hidden_singles():
                break
            if self.pointing_pairs_triples():
                break
            if self.naked_pairs_triples_quad_quint(2):
                break
            if self.hidden_pair_triple_quad(2):
                break
            if self.naked_pairs_triples_quad_quint(3):
                break
            if self.hidden_pair_triple_quad(3):
                break
            if self.naked_pairs_triples_quad_quint(4):
                break
            if self.hidden_pair_triple_quad(4):
                break
            if self.naked_pairs_triples_quad_quint(5):
                break
            if self.hidden_pair_triple_quad(5):
                break
            if self.x_wing():
                break
            if self.swordfish():
                break
            # No solution was found so break
            if i > 4:
                return False
            i += 5

        return True

    def print_sudoku(self):
        board = self.board.to_dict()
        for i, row in board.items():
            if i % 3 == 0 and i != 0:
                print("-" * 21)  # Print a separator line every 3 rows

            for j, value in row.items():
                end_char = " | " if j in [2, 5] else " "
                print(value, end=end_char)

                if j == 8:
                    print()  # Move to the next line after printing 9 values


if __name__ == '__main__':
    naked_singles_board = np.array([
        [0, 0, 0, 7, 6, 4, 0, 0, 0],
        [1, 2, 6, 5, 9, 8, 0, 0, 0],
        [0, 9, 0, 0, 3, 0, 6, 8, 0],

        [8, 0, 0, 0, 5, 6, 4, 7, 0],
        [0, 0, 2, 3, 0, 0, 8, 0, 0],
        [0, 5, 4, 0, 0, 0, 0, 2, 0],

        [9, 3, 1, 0, 0, 7, 5, 6, 0],
        [0, 7, 0, 9, 0, 5, 0, 4, 2],
        [0, 0, 5, 0, 0, 3, 0, 9, 0]
    ]).T

    pointing_pairs_board = np.array([
        [0, 5, 0, 0, 0, 8, 0, 4, 0],
        [0, 7, 0, 0, 4, 0, 0, 0, 0],
        [4, 0, 0, 2, 0, 0, 0, 0, 3],

        [2, 0, 0, 0, 6, 0, 0, 0, 0],
        [7, 8, 0, 3, 0, 1, 9, 0, 4],
        [0, 0, 0, 0, 9, 0, 0, 0, 8],

        [1, 0, 0, 0, 0, 7, 0, 0, 5],
        [0, 0, 0, 0, 3, 0, 0, 8, 0],
        [0, 6, 0, 5, 0, 0, 0, 9, 0]
    ]).T

    pointing_triple_naked_pair_board = np.array([
        [0, 1, 5, 0, 0, 8, 7, 4, 3],
        [0, 6, 0, 0, 7, 4, 0, 0, 0],
        [4, 7, 0, 0, 0, 5, 6, 0, 0],
        [3, 0, 0, 2, 0, 1, 9, 0, 7],
        [0, 9, 6, 0, 4, 0, 1, 0, 0],
        [1, 0, 7, 0, 0, 9, 0, 0, 4],
        [0, 0, 9, 5, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 9, 0],
        [5, 0, 1, 4, 9, 0, 2, 7, 0]
    ]).T

    hidden_singles_board = np.array([
        [0, 0, 0, 0, 2, 0, 0, 0, 0],
        [7, 0, 1, 9, 0, 4, 2, 0, 5],
        [0, 9, 0, 8, 0, 7, 0, 1, 0],
        [0, 7, 8, 0, 0, 0, 9, 3, 0],
        [5, 0, 0, 0, 0, 0, 0, 0, 2],
        [0, 3, 2, 0, 0, 0, 5, 7, 0],
        [0, 2, 0, 1, 0, 8, 0, 5, 0],
        [6, 0, 4, 5, 0, 3, 1, 0, 7],
        [0, 0, 0, 0, 4, 0, 0, 0, 0]
    ]).T

    x_wing_board = np.array([
        [3, 0, 0, 1, 0, 0, 0, 0, 8],
        [0, 0, 0, 0, 0, 0, 0, 7, 0],
        [9, 0, 2, 0, 0, 6, 0, 1, 5],

        [0, 0, 0, 6, 3, 0, 0, 0, 0],
        [0, 3, 0, 0, 0, 0, 0, 0, 0],
        [6, 0, 8, 2, 0, 5, 9, 3, 4],

        [0, 0, 0, 7, 6, 0, 5, 4, 1],
        [0, 4, 0, 5, 2, 0, 6, 0, 0],
        [0, 6, 5, 0, 4, 0, 0, 2, 3]
    ]).T

    swordfish_board = np.array([
        [9, 1, 0, 0, 8, 7, 5, 0, 0],
        [3, 8, 0, 5, 9, 2, 0, 0, 0],
        [0, 7, 5, 1, 3, 0, 0, 9, 8],

        [6, 9, 8, 2, 7, 0, 0, 5, 4],
        [0, 0, 0, 0, 5, 0, 0, 0, 0],
        [7, 5, 0, 0, 4, 9, 8, 0, 0],

        [8, 3, 0, 7, 6, 5, 4, 1, 0],
        [1, 0, 7, 9, 2, 0, 0, 8, 5],
        [5, 0, 0, 0, 1, 0, 0, 7, 0]
    ]).T

    sudoku = Sudoku.from_records(x_wing_board, None)

    if sudoku.solve():
        sudoku.print_sudoku()