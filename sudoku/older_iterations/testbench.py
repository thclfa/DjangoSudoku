import numpy as np
import itertools as it
from enum import Flag
from timeit import timeit

## Defaults Variables

BOARD = []
BOXES = (0, 0)
CELLS = np.ndarray([])
NUMBERS = np.ndarray([], dtype=int)
ROWS, COLS = (0, 0)
BROWS, BCOLS = (0, 0)

## Class Types

class MatchType(Flag):
    NONE = 0
    ROW = 1
    COL = 2
    BOX = 4

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class Cell:
    def __init__(self, board: np.ndarray, row: int, col: int):
        self.value = board[row,col]
        self.marks = np.zeros(len(NUMBERS), dtype=int)
        self.row = row
        self.col = col
        self.pos = (row, col)
        self.box = (row//BROWS*BROWS, col//BCOLS*BCOLS)

    def __gt__(self, other):
        return self.row*self.col > other.row*other.col

    def __lt__(self, other):
        return ~(self > other)

    def set_value(self, value: int):
        self.value = value
        if value > 0:
            self.marks = np.zeros(len(NUMBERS), dtype=int)
            row, col, box = get_all_except(self)
            for x in np.unique(np.hstack( (row,col,box) )):
                x.marks[value-1] = 0

    def count_nonzero(self) -> int:
        return np.count_nonzero(self.marks)

    def marks_nonzero(self) -> np.ndarray:
        return self.marks[np.nonzero(self.marks)]

    def pos_str(self) -> str:
        return '%s%s' % (ALPHABET[self.row], self.col+1)

    def __repr__(self) -> str:
        return str(self.value) if self.value != 0 else '-' 
        # return "C(%s,%s)." % (self.row,self.col)

## Helper Functions

def ridx(row): return np.s_[row, :]
def cidx(col): return np.s_[:, col]
def bidx(row, col):
    br, bc = row//BROWS*BROWS, col//BCOLS*BCOLS
    return np.s_[br:br+BROWS, bc:bc+BCOLS]

def get_row(row): return CELLS[ridx(row)]
def get_col(col): return CELLS[cidx(col)]
def get_box(pos): return CELLS[bidx(*pos)].flatten()
def get_all(cell):  return get_row(cell.row), get_col(cell.col), get_box(cell.pos)

def get_row_except(cell, others=[]): return np.setdiff1d(get_row(cell.row), [cell, *others], True)
def get_col_except(cell, others=[]): return np.setdiff1d(get_col(cell.col), [cell, *others], True)
def get_box_except(cell, others=[]): return np.setdiff1d(get_box(cell.pos), [cell, *others], True)
def get_all_except(cell, others=[]): return get_row_except(cell, others), get_col_except(cell, others), get_box_except(cell, others)

def get_values1d(cells): return [x.value for x in cells if x.value != 0]
def get_marks1d(cells): return [x.marks_nonzero() for x in cells]

def get_uvalues1d(cells): return np.unique(get_values1d(cells))
def get_umarks1d(cells): return np.unique(np.hstack(get_marks1d(cells)))

# Solution Functions

def init_marks():
    for C in CELLS.flatten():
        C.marks = np.zeros(len(NUMBERS), dtype=int)

        if C.value == 0:        
            row = get_uvalues1d(get_row(C.row))
            col = get_uvalues1d(get_col(C.col))
            box = get_uvalues1d(get_box(C.pos))

            used_vals = np.unique(np.hstack( (row,col,box) ))
            unused_vals = np.setdiff1d(NUMBERS, used_vals)
            C.marks[unused_vals-1] = unused_vals

def update_marks() -> bool:
    # Naked Pair Marks
    possible_pairs = [x for x in CELLS.flatten() if x.count_nonzero() == 2]

    while len(possible_pairs) > 0:
        C = possible_pairs.pop(0)
        for N in [n for n in possible_pairs if np.equal(C,n) and (C.row == n.row or C.col == n.col)]:
            shared_marks = C.marks_nonzero()
            
            if C.box == N.box:
                box = get_box(C.pos)
                box_except = np.setdiff1d(box, [C,N], True)
                box_marks = get_umarks1d(box_except)

                if np.any(np.in1d(shared_marks, box_marks)):
                    print("Naked Pair in cells (%s, %s) for value %s" % (C.pos_str(), N.pos_str(), C.marks[np.nonzero(C.marks)]))
                    for x in box_except:
                        x.marks[shared_marks-1] = 0
                    return True

            line = get_row(C.row) if C.row == N.row else get_col(C.col)
            line_except = np.setdiff1d(line, [C,N], True)
            line_marks = get_umarks1d(line_except)

            if np.any(np.in1d(shared_marks, line_marks)):
                print("Naked Pair in cells (%s, %s) for value %s" % (C.pos_str(), N.pos_str(), C.marks[np.nonzero(C.marks)]))
                for x in line_except:
                    x.marks[shared_marks-1] = 0
                return True

    # Pointing Pairs
    possible_pairs = [x for x in CELLS.flatten() if x.count_nonzero() > 1]
    while len(possible_pairs) > 0:
        C = possible_pairs.pop(0)
        row, col, box = get_all(C)

        for N in [n for n in possible_pairs if C.box == n.box and (C.row == n.row or C.col == n.col)]: #C.row == x.row or C.col == x.col]:            
            shared_marks = np.intersect1d(C,N)

            box_diff = np.setdiff1d(box, [C, N], True)
            box_marks = get_umarks1d(box_diff)
            box_marks_diff = np.setdiff1d(shared_marks, box_marks)

            line = row if (C.row == N.row) else col
            line_diff = np.setdiff1d(line, [C, N], True)
            line_marks = get_umarks1d(line_diff)
            line_marks_diff = np.setdiff1d(shared_marks, line_marks)

            # Skip if it's not a pair minimum, bad juju otherwise
            if len(line_marks_diff) > 2 or len(box_marks_diff) > 2:
                continue
            
            # Check for pointing pair in the box, erase difference from line
            if np.any(~np.in1d(box_marks_diff, box_marks)) and np.any(np.in1d(box_marks_diff, line_marks)):
                print("Pointing Pair in cells (%s, %s) for values %s" % (C.pos_str(), N.pos_str(), box_marks_diff))
                for x in [x for x in line_diff if x.value == 0]:
                    x.marks[box_marks_diff-1] = 0
                return True

            # Check for pointing pair in line, erase difference from box
            if np.any(~np.in1d(line_marks_diff, line_marks)) and np.any(np.in1d(line_marks_diff, box_marks)):
                print("Pointing Pair in cells (%s, %s) for values %s" % (C.pos_str(), N.pos_str(), line_marks_diff))
                for x in [x for x in box_diff if x.value == 0]:
                    x.marks[line_marks_diff-1] = 0
                return True

    # Hidden Pair Marks
    possible_pairs = [x for x in CELLS.flatten() if np.count_nonzero(x.marks) > 1]

    while len(possible_pairs) > 0:
        C = possible_pairs.pop(0)
        row, col, box = get_all_except(C)

        for N in [x for x in np.hstack( (row, col, box) ) if x.value == 0 and x in possible_pairs]:
            shared_marks = np.intersect1d(C.marks, N.marks[np.nonzero(N.marks)])

            if len(shared_marks) > 1 and max(C.count_nonzero(), N.count_nonzero()) > 2:
                if C.box == N.box: line = box
                elif C.row == N.row: line = row
                elif C.col == N.col: line = col
                else: continue

                line_diff = np.setdiff1d(line, [C,N], True)
                line_marks = get_umarks1d(line_diff)
                line_marks_diff = np.setdiff1d(shared_marks, line_marks)

                if len(line_marks_diff) == 2:
                    print("Hidden Pair in cells (%s, %s) with values %s" % (C.pos_str(), N.pos_str(), line_marks_diff))
                    for x in [C, N]:
                        x.marks[NUMBERS[~np.in1d(NUMBERS, line_marks_diff)]-1] = 0
                    return True

    # Naked Triple Marks (Where at least two of 3 cells have 3 matching marks and the other has 2 or 3)
    for C in [x for x in CELLS.flatten() if x.count_nonzero() == 3]:
        row = [x for x in get_row_except(C) if 2 <= x.count_nonzero() <= 3]
        col = [x for x in get_col_except(C) if 2 <= x.count_nonzero() <= 3]
        box = [x for x in get_box_except(C) if 2 <= x.count_nonzero() <= 3]

        c_marks = C.marks_nonzero()
        for A, B in [x for x in it.chain(it.combinations(row,2), it.combinations(col,2), it.combinations(box,2))]:
            a_marks = A.marks_nonzero()
            b_marks = B.marks_nonzero()
            a_match = np.count_nonzero(np.in1d(a_marks, c_marks))
            b_match = np.count_nonzero(np.in1d(b_marks, c_marks))

            # The sum of A and B's marks and their intersects with C marks must equal 5.
            if len(a_marks)+len(b_marks) == (a_match+b_match) == 5:
                if C.box == A.box == B.box:   line = get_box(C.pos)
                elif C.row == A.row == B.row: line = get_row(C.row)
                elif C.col == A.col == B.col: line = get_col(C.col)
                else: continue
                
                line_diff = np.setdiff1d(line, [C,A,B], True)
                line_marks = get_umarks1d(line_diff)
                line_marks_diff = np.setdiff1d(c_marks, line_marks)

                if np.array_equal(line_marks_diff, c_marks):
                    continue

                print("Naked Triple in cells (%s, %s, %s) with values %s %s %s" % (C.pos_str(), A.pos_str(), B.pos_str(), c_marks, a_marks, b_marks))
                for x in line_diff:
                    x.marks[c_marks-1] = 0
                return True

    # Hidden Triple Marks

    # Naked Quad Marks

    # Hidden Quad Marks

    # Naked Quint Marks

    # X Wing

    # XY Wing

    # XYZ Wing

    # Swordfish

    return False

def solve():
    i = 0

    # Generate all the marks
    init_marks()

    print("ATTEMPTING TO SOLVE SUDOKU PUZZLE...")
    while 0 in [x.value for x in CELLS.flatten()]:        
        i += 1

        # SOLVE HIDDEN SINGLES
        hidden_singles = [x for x in CELLS.flatten() if x.count_nonzero() > 1]

        if len(hidden_singles) > 0:
            for n in hidden_singles:
                row, col, box = get_all_except(n)
                row_diff = np.setdiff1d(n.marks_nonzero(), get_umarks1d(row))
                col_diff = np.setdiff1d(n.marks_nonzero(), get_umarks1d(col))
                box_diff = np.setdiff1d(n.marks_nonzero(), get_umarks1d(box))

                if len(row_diff) == 1 or len(col_diff) == 1 or len(box_diff) == 1:
                    if len(row_diff) == 1: n.set_value(row_diff[0])
                    elif len(col_diff) == 1: n.set_value(col_diff[0])
                    elif len(box_diff) == 1: n.set_value(box_diff[0])
                    print("Hidden Single in cell (%s) with value of %s" % (n.pos_str(), n.value))

        # SOLVE NAKED SINGLES
        naked_singles = [x for x in CELLS.flatten() if x.count_nonzero() == 1]

        if len(naked_singles) > 0:
            for n in naked_singles:
                n.set_value(n.marks_nonzero()[0])
                print("Naked Single in cell (%s) with value of %s" % (n.pos_str(), n.value))

        update_marks()

        # if(update_marks() == False):
        #     print("SOLUTION NOT FOUND.")
        #     return

    print("SOLUTION FOUND in %s iterations." % i)

if __name__ == '__main__':
    BOXES = (3,3)

    # Expert, Naked/Hidden Single, Pointing Pairs
    BOARD = np.array([
        [0,5,0, 0,7,0, 0,8,3],
        [0,0,4, 0,0,0, 0,6,0],
        [0,0,0, 0,5,0, 0,0,0],

        [8,3,0, 6,0,0, 0,0,0],
        [0,0,0, 9,0,0, 1,0,0],
        [0,0,0, 0,0,0, 3,0,0],
        
        [5,0,7, 0,6,0, 4,3,0],
        [0,0,0, 3,0,2, 0,0,0],
        [1,0,3, 0,0,0, 0,0,0]
        ])

    # Only Naked Singles
    # BOARD = np.array([
    #     [0,0,0, 7,6,4, 0,0,0],
    #     [1,2,6, 5,9,8, 0,0,0],
    #     [0,9,0, 0,3,0, 6,8,0],

    #     [8,0,0, 0,5,6, 4,7,0],
    #     [0,0,2, 3,0,0, 8,0,0],
    #     [0,5,4, 0,0,0, 0,2,0],
        
    #     [9,3,1, 0,0,7, 5,6,0],
    #     [0,7,0, 9,0,5, 0,4,2],
    #     [0,0,5, 0,0,3, 0,9,0]
    #     ])

    # Has Hidden Pairs
    BOARD = np.array([
        [6,5,0, 0,0,0, 0,0,2],
        [0,0,0, 8,0,0, 0,0,4],
        [0,0,9, 0,0,6, 1,0,0],

        [0,0,3, 0,2,0, 0,6,0],
        [0,0,0, 7,0,8, 0,0,0],
        [0,4,0, 0,5,0, 9,0,0],

        [0,0,1, 3,0,0, 4,0,9],
        [8,0,0, 0,0,9, 0,0,0],
        [5,0,0, 0,0,0, 0,7,3]
    ])

    ROWS, COLS = BOARD.shape
    BROWS, BCOLS = BOXES
    NUMBERS = np.arange(1,BROWS*BCOLS+1)
    CELLS = np.array([[Cell(BOARD,r,c) for c in range(COLS)] for r in range(ROWS)])

    init_marks()
    # print(CELLS)
    # solve()
    # print(CELLS)

    # C = CELLS[3,6]
    # A = CELLS[3,1]
    # B = CELLS[3,8]
    
    # def cs(args):
    #     for c, a, b in args:
    #         c = set(c)
    #         a = set(a)
    #         b = set(b)
    #         print(c,a,b)

    #         print(a.intersection(c), b.intersection(c))
    #         print(a.difference(c), b.difference(c))
    #         print(a.issubset(c), b.issubset(c))
    #         print()
            
            



    
    # print(len(set([7,8]).([5,7,8]))+len(set([5,7,8]).symmetric_difference(set([5,7,8]))) == 5)

    def cs(args):
        for c,a,b in args:
            C = set(c)
            A = set(a)
            B = set(b)
            print(timeit(lambda: np.count_nonzero(np.in1d(a,c)) + np.count_nonzero(np.in1d(b,c)) == 5, number=100))
            print(timeit(lambda: len(A & C) + len(B & C) == 5, number=100))
            print()


    # cs([ [ [5,7,8], [7,8], [5,7,8] ],
    #         [ [1,4,9], [1,9], [1,4] ], 
    #         [ [1,4,9], [1,3,4,7,9], [1,3,4,7]]
    # ])

    print(timeit(lambda: set([5,7,8]) - set([5,7]), number=100))
    print(timeit(lambda: [x for x in np.array([5,7,8]) if x not in np.array([5,7])], number=100))

    a = set([1,4,9]) #[5,7,8])
    b = set([5,8])

    print(a, b)
    print("Equivalent: %s\nNot Equivalent: %s\nA is subset of B: %s\nA is superset of B: %s\nA B Union: %s\nA B intersection: %s\nIn A but not B: %s\nIn one of A or B: %s" % (a==b,a!=b,a<=b,a>b,a|b,a&b,a-b,a^b))

    print("A equal to B:",a==b)
    print("A != B", a!=b)

    # def ct(args):
    #     for c, a, b in args:
    #         c1 = np.count_nonzero(np.in1d(a, c)) # np.setdiff1d(c,a, True)
    #         c2 = np.count_nonzero(np.in1d(b, c)) # np.setdiff1d(c,b, True)

    #         if len(a) + len(b) == 5 and c1 + c2 == 5: #len(c1) + len(c2) == 1:
    #             print(c,a,b, "WINNER!")



    # ct(cab)

    # print(timeit(lambda: ct(cab), number=100))

    # a = [x for x in get_row_except(C) if np.count_nonzero(x.marks) == 3]
    # b = np.extract(lambda x: np.count_nonzero(x.marks) == 3, get_row_except(C))

    # print([x.marks for x in a])
    # print([x.marks for x in b])

    # for _ in range(3):
    #     print(timeit(lambda: [x for x in get_row_except(C) if np.count_nonzero(x) == 3], number=100),
    #           timeit(lambda: map(lambda x: np.count_nonzero(x) == 3, get_row_except(C)), number=100))

