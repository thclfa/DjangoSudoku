import numpy as np
import itertools as it
from timeit import timeit
from functools import reduce
from operator import add
from collections import Counter

from node import *

# class Cell:
#     def __init__(self, sudoku, row, col, boxshape):
#         self.row = row
#         self.col = col
#         self.pos = (row, col)
#         self.lpos = row*sudoku.cols + col
#         self.box = (row//boxshape[0]*boxshape[0], col//boxshape[1]*boxshape[1])
#         self.value = sudoku.board[row,col]
#         self.marks = set()
#         self.state = None

#     def __gt__(self, other): return self.lpos > other.lpos
#     def __lt__(self, other): return not (self > other)
#     def __str__(self): return "%s%s" % ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[self.row], self.col+1)
#     def __repr__(self): return str(self.value) if self.value != 0 else '-' 

class Sudoku:
    rows, cols = (9, 9)
    brows, bcols = (3, 3)
    board = np.zeros( (rows,cols), dtype=int)
    cells = np.ndarray( (rows,cols), dtype=Cell)
    marks = set(range(1,brows*bcols+1))

    def load(board, boxshape):
        S = Sudoku()
        S.board = board
        S.rows, S.cols = board.shape
        S.brows, S.bcols = boxshape
        S.marks = set(range(1,S.brows*S.bcols+1))
        S.cells = np.array([[Cell(S,r,c,boxshape) for c in range(S.cols)] for r in range(S.rows)])

        return S

    def __repr__(self): return str(self.cells)

    def get_row(self, row): 
        return self.cells[row,:]

    def get_col(self, col): 
        return self.cells[:, col]

    def get_box(self, pos): 
        r, c = pos[0]//self.brows*self.brows, pos[1]//self.bcols*self.bcols
        return self.cells[r:r+self.brows,c:c+self.bcols].flatten()
        
    def get_all(self, pos): 
        return self.get_row(pos[0]), self.get_col(pos[1]), self.get_box(pos)

    def get_all_except(self, cell, other): 
        row = self.get_except(self.get_row(cell.row), other, True)
        col = self.get_except(self.get_col(cell.col), other, True)
        box = self.get_except(self.get_box(cell.pos), other, True)
        return row, col, box

    def get_all_values(self, cells): 
        return [x.value for x in cells if x.value != 0]

    def get_unique_marks(self, cells): 
        return set.union(*[x.marks for x in cells])

    def get_seen(self, cell): 
        return self.get_except( reduce(np.union1d, self.get_all(cell.pos)), cell)

    def get_except(self, cells, other, unique=False): 
        return np.setdiff1d(cells, other, unique)

    def get_marks(self, cells): 
        return sum([list(x.marks) for x in cells], [])

    def get_counts(self, cells):
         return Counter(self.get_marks(cells))

    def update_value(self, cell, value):
        cell.value = value
        if value > 0:
            cell.marks = set()
            for x in np.unique(np.hstack(self.get_all_except(cell, cell))):
                x.marks.discard(value)

    def generate_marks(self):
        for cell in self.cells.flat:
            cell.marks = set()

            if cell.value == 0:
                cell.marks = self.marks - {*self.get_all_values(self.get_seen(cell))}

    def solve(self):
        def naked_single():              
            available = set()
            while True:
                available.update([x for x in self.cells.flat if len(x.marks) == 1])

                if len(available) == 0:
                    return False

                cell = available.pop()
                self.update_value(cell, cell.marks.pop())
                print("Naked Single in cell (%s) with candidate value %s." % (cell, cell.value))
            

        def hidden_single():
            for cell in (x for x in self.cells.flat if len(x.marks) > 1):
                row, col, box = self.get_all_except(cell, cell)
                row_diff = cell.marks - self.get_unique_marks(row)
                col_diff = cell.marks - self.get_unique_marks(col)
                box_diff = cell.marks - self.get_unique_marks(box)

                if len(row_diff) == 1: self.update_value(cell, row_diff.pop())
                elif len(col_diff) == 1: self.update_value(cell, col_diff.pop())
                elif len(box_diff) == 1: self.update_value(cell, box_diff.pop())
                else: continue

                print("Hidden Single in cell (%s) with candidate value %s." % (cell, cell.value))
                return True
            return False

        def naked_pair():
            for cell in (x for x in self.cells.flat if len(x.marks) == 2):
                row = self.get_except(self.get_row(cell.row), cell)
                col = self.get_except(self.get_col(cell.col), cell)

                for a in (x for x in np.hstack( [row, col] ) if cell.marks == x.marks):
                    if cell.row == a.row:   line = np.setdiff1d(row,a) 
                    elif cell.col == a.col: line = np.setdiff1d(col,a)
                    else: continue

                    shared = list(cell.marks)
                    counts = Counter(sum([tuple(x.marks) for x in line],()) )
                    if counts[shared[0]] > 0 or counts[shared[1]] > 0:
                        print("Naked Pair in cells (%s, %s) with candidate values %s." % (cell, a, ', '.join([str(x) for x in cell.marks])))
                        for x in line:
                            x.marks -= cell.marks
                        return True
            return False

        def hidden_pair():
            unchecked = [x for x in self.cells.flat if len(x.marks) > 1]
            while len(unchecked) > 0:
                c = unchecked.pop(0)
                row, col, box = self.get_all_except(c, c)

                for n in (x for x in unchecked if x.value == 0 and (c.box == x.box or c.row == x.row or c.col == x.col)):
                    shared_marks = c.marks & n.marks

                    if len(shared_marks) > 1 and max(len(c.marks),len(n.marks)) > 2:
                        if c.box == n.box: line = box
                        elif c.row == n.row: line = row
                        elif c.col == n.col: line = col

                        line_diff = np.setdiff1d(line, [c,n], True)
                        line_marks = self.get_unique_marks(line_diff)
                        line_marks_diff = shared_marks - line_marks

                        if len(line_marks_diff) == 2:
                            print("Hidden Pair in cells (%s, %s) with candidate values %s." % (c, n, ', '.join([str(x) for x in line_marks_diff])))
                            for x in [c, n]:
                                x.marks -= self.marks - line_marks_diff
                            return True
            return False

        def pointing_pair():
            for cell in (x for x in self.cells.flatten() if len(x.marks) > 1):
                row, col, box = self.get_all(cell.pos)
                row_counts = Counter(sum([list(r.marks) for r in row],[]))
                col_counts = Counter(sum([list(c.marks) for c in col],[]))
                box_counts = Counter(sum([list(b.marks) for b in box],[]))

                for a in [x for x in self.get_except(self.get_box(cell.pos), cell) if x.row == cell.row or x.col == cell.col]:
                    for mark in list(cell.marks & a.marks):
                        line_counts = row_counts if cell.row == a.row else col_counts

                        if box_counts[mark] == 2 and line_counts[mark] > 2:
                            print("Pointing Pair in cells (%s, %s) with candidate values %s." % (cell, a, mark))
                            for x in np.setdiff1d(row, [cell,a]) if cell.row == a.row else np.setdiff1d(col, [cell,a]):
                                x.marks -= set([mark])
                            return True
                    
                        # if line_counts[mark] == 2 and box_counts[mark] > 2:
                        #     print("Pointing Pair in cells (%s, %s) with candidate values %s." % (c, a, mark))
                        #     for x in np.setdiff1d(box, [c,a]):
                        #         x.marks -= set([mark])
                        #     return True
            return False

        def box_reduction():
            for cell in self.cells.flat:
                if cell.value != 0: continue




        def pointing_triple():
            for cell in (x for x in self.cells.flatten() if len(x.marks) > 1):
                row, col, box = self.get_all(cell.pos)
                row_counts = self.get_counts(row)
                col_counts = self.get_counts(col)
                box_counts = self.get_counts(box)

                for a, b in (x for x in it.combinations(self.get_except(self.get_box(cell.pos), cell),2) if x[0].row == x[1].row == cell.row or x[0].col == x[1].col == cell.col):
                    for mark in list(cell.marks & a.marks & b.marks):
                        line_counts = row_counts if cell.row == a.row == b.row else col_counts

                        if box_counts[mark] == 3 and line_counts[mark] > 3:
                            print("Pointing Triple in cells (%s, %s, %s) with candidate values %s." % (cell, a, b, mark))
                            for x in np.setdiff1d(row, [cell,a,b]) if cell.row == a.row == b.row else np.setdiff1d(col, [cell,a,b]):
                                x.marks -= set([mark])
                            return True
                    
                        # if line_counts[mark] == 3 and box_counts[mark] > 3:
                        #     print("Pointing Triple in cells (%s, %s) with candidate values %s." % (c, a, mark))
                        #     for x in np.setdiff1d(box, [c,a]):
                        #         x.marks -= set([mark])
                        #     return True
            return False            

        def naked_triple():
            for cell in (x for x in self.cells.flat if len(x.marks) == 3):
                row, col, _ = self.get_all_except(cell, cell)

                for a, b in (x for x in it.chain(it.combinations(row,2), it.combinations(col,2))):
                    if 1 < len(a.marks) < 4 and 1 < len(b.marks) < 4:
                        if len(cell.marks & a.marks) == len(a.marks) and len(cell.marks & b.marks) == len(b.marks):
                            if cell.row == a.row == b.row:   line = np.setdiff1d(row,[a,b]) 
                            elif cell.col == a.col == b.col: line = np.setdiff1d(col,[a,b])
                            else: continue

                            shared = list(cell.marks)
                            counts = Counter(sum([tuple(x.marks) for x in line],()) )

                            if counts[shared[0]] > 0 or counts[shared[1]] > 0 or counts[shared[2]] > 0:
                                print("Naked Triple in cells (%s, %s, %s) with candidate values %s." % (cell, a, b, ', '.join([str(x) for x in cell.marks]) ))
                                for x in line:
                                    x.marks -= cell.marks
                                return True
            return False

        def hidden_triple():
            for cell in (x for x in self.cells.flat if len(x.marks) > 2):
                row, col, _ = self.get_all_except(cell, cell)

                for a, b in (x for x in it.chain(it.combinations(row,2), it.combinations(col,2))):
                    if len(a.marks) > 1 and len(b.marks) > 1 and len(set.union(cell.marks,a.marks,cell.marks)) > 3:
                        if len(cell.marks & a.marks) > 1 and len(cell.marks & b.marks) > 1:
                            if cell.row == a.row == b.row:   line = np.setdiff1d(row,[a,b]) 
                            elif cell.col == a.col == b.col: line = np.setdiff1d(col,[a,b])
                            else: continue

                            others = self.get_unique_marks(line)
                            shared = cell.marks - others

                            if len(shared) == 3:
                                print("Hidden Triple in cells (%s, %s, %s) with candidate values %s." % (cell, a, b, ', '.join([str(x) for x in shared]) ))
                                for x in [a,b,cell]:
                                    x.marks -= others
                                return True
            return False

        def x_wing():
            for tl in (x for x in self.cells[:self.rows-2,:self.cols-2].flat if len(x.marks) > 1):
                for tr in (x for x in self.cells[tl.row,tl.col+1:] if len(tl.marks & x.marks) > 0):
                    for bl in (x for x in self.cells[tl.row+1:,tl.col] if len(tl.marks & tr.marks & x.marks) > 0):
                        br = self.cells[bl.row,tr.col]

                        shared_marks = tl.marks & tr.marks & bl.marks & br.marks
                        if len(shared_marks) != 1:
                            continue

                        mark = tuple(shared_marks)[0]
                        rows = self.get_row([tl.row,bl.row]).flat
                        cols = self.get_col([tl.col,tr.col]).flat 
                        row_count = reduce(add,[tuple(c.marks) for c in rows]).count(mark) > 4
                        col_count = reduce(add,[tuple(c.marks) for c in cols]).count(mark) > 4

                        if   (row_count, col_count) == (1,0): line = np.setdiff1d(rows,[tl,tr,bl,br]) 
                        elif (row_count, col_count) == (0,1): line = np.setdiff1d(cols,[tl,tr,bl,br])
                        else: continue
                        
                        if len(self.get_unique_marks(line) & shared_marks) == 1:
                            print("X-Wing in cells (%s, %s, %s, %s) with candidate value %s." % (tl, tr, bl, br, ', '.join([str(x) for x in shared_marks]) ))
                            for x in [x for x in line]:
                                x.marks -= shared_marks
                            return True
            return False

        def xy_wing():
            for c in (x for x in self.cells.flat if len(x.marks) == 2):
                potential_wings = [x for x in np.hstack(self.get_all_except(c.pos, c)) if len(x.marks) == 2 and len(c.marks & x.marks) == 1]
                wing_pairs = [(a,b) for a,b in it.combinations(potential_wings,2) if len(a.marks & b.marks) == 1 and a.row != b.row and a.col != b.col]

                for a,b in wing_pairs:
                    shared_mark = a.marks & b.marks

                    if len(shared_mark) == 1:
                        A = set([x for x in np.hstack(self.get_all_except(a.pos,[c,a,b])) if len(x.marks) == 2])
                        B = set([x for x in np.hstack(self.get_all_except(b.pos,[c,a,b])) if len(x.marks) == 2])
                        C = list(A & B)

                        if len(C) > 0:
                            if len(self.get_unique_marks(C) & shared_mark) == 1:
                                print("XY-Wing in cells (%s) with candidate value %s." % (', '.join([str(x) for x in [c,a,b]]), shared_mark))
                                for x in C:
                                    x.marks -= shared_mark
                                return True
            return False

        def xyz_wing():
            for h in (x for x in self.cells.flat if len(x.marks) == 3):
                rh, rc, rb = self.get_all_except(h.pos, h)
                R = [x for x in rh if len(x.marks) == 2 and len(h.marks & x.marks) == 2]
                C = [x for x in rc if len(x.marks) == 2 and len(h.marks & x.marks) == 2]
                B = [x for x in rb if len(x.marks) == 2 and len(h.marks & x.marks) == 2 and h.row != x.row and h.col != x.col]

                for c in it.product(*[x for x in [R,C,B] if len(x) > 0]):
                    if len(c) == 2:
                        shared_marks = set.intersection(*[x.marks for x in c])
                        if len(shared_marks) == 1:
                            a,b = c
                            A = np.compress([a.row==h.row,a.col==h.col,a.box==h.box],self.get_all(a.pos),axis=0).flatten()
                            B = np.compress([b.row==h.row,b.col==h.col,b.box==h.box],self.get_all(b.pos),axis=0).flatten()
                            seen = [x for x in np.setdiff1d(tuple(set(A) & set(B)), [h,a,b], True) if x.value == 0]

                            if len(seen) > 0:
                                if len(self.get_unique_marks(seen) & shared_marks) == 1:
                                    print("XYZ-Wing in cells (%s, %s, %s) with candidate value %s" % (h, a, b, ', '.join([str(x) for x in shared_marks]) ))
                                    for x in seen:
                                        x.marks -= shared_marks
                                    return True
            return False

        def swordfish():
            # Get all marks for each row and column (these are non-unique)
            row_marks = np.array([[tuple(r.marks) for r in self.get_row(i)] for i in range(self.rows)], dtype=object)
            col_marks = np.array([[tuple(c.marks) for c in self.get_col(i)] for i in range(self.cols)], dtype=object)

            # Get unique marks for each row and column
            row_unique = np.array([set.union(*[set(x) for x in r]) for r in row_marks]) 
            col_unique = np.array([set.union(*[set(x) for x in c]) for c in col_marks])

            # Count the number of marks existing in each row and column
            row_counts = np.array([Counter(sum(r,()) ) for r in row_marks])
            col_counts = np.array([Counter(sum(c,()) ) for c in col_marks])

            for r1, r2, r3 in it.combinations(range(self.rows), 3):
                for c1, c2, c3 in it.combinations(range(self.cols), 3):
                    # if (r1, r2, r3) == (2,3,8) and (c1, c2, c3) == (1,2,5):
                        row_intersections = set.intersection(*row_unique[ [r1, r2, r3] ])
                        col_intersections = set.intersection(*col_unique[ [c1, c2, c3] ])
                        shared = set(row_intersections & col_intersections)

                        if len(shared) == 1:
                            cells = [x for x in self.cells[ [r1,r1,r1,r2,r2,r2,r3,r3,r3], [c1,c2,c3,c1,c2,c3,c1,c2,c3]].flat if len(x.marks & shared) == 1]

                            mark = list(shared).pop()
                            mark_count_row = reduce(add, row_counts[ [r1, r2, r3] ])[mark] - len(cells)
                            mark_count_col = reduce(add, col_counts[ [c1, c2, c3] ])[mark] - len(cells)

                            if np.count_nonzero([mark_count_row, mark_count_col]) == 1:
                                rows = np.setdiff1d(self.cells[ [r1,r2,r3], :], cells)
                                cols = np.setdiff1d(self.cells[ :, [c1,c2,c3]], cells)
                                diff = np.union1d(rows,cols)
                                    
                                print("Swordfish in cells (%s) with candidate value %s." % (', '.join([str(x) for x in cells]), mark))
                                for x in diff:
                                    x.marks -= shared
                                return True
            return False

        def jellyfish():
            # Get all marks for each row and column (these are non-unique)
            row_marks = np.array([[tuple(r.marks) for r in self.get_row(i)] for i in range(self.rows)], dtype=object)
            col_marks = np.array([[tuple(c.marks) for c in self.get_col(i)] for i in range(self.cols)], dtype=object)

            # Get unique marks for each row and column
            row_unique = np.array([set.union(*[set(x) for x in r]) for r in row_marks]) 
            col_unique = np.array([set.union(*[set(x) for x in c]) for c in col_marks])

            # Count the number of marks existing in each row and column
            row_counts = np.array([Counter(sum(r,()) ) for r in row_marks])
            col_counts = np.array([Counter(sum(c,()) ) for c in col_marks])

            for r1, r2, r3, r4 in it.combinations(range(self.rows), 4):
                for c1, c2, c3, c4 in it.combinations(range(self.cols), 4):
                    row_intersections = set.intersection(*row_unique[ [r1, r2, r3, r4] ])
                    col_intersections = set.intersection(*col_unique[ [c1, c2, c3, c4] ])
                    shared = set(row_intersections & col_intersections)

                    if len(shared) == 1:
                        cells = [x for x in self.cells[ [r1,r1,r1,r1,r2,r2,r2,r2,r3,r3,r3,r3,r4,r4,r4,r4], [c1,c2,c3,c4,c1,c2,c3,c4,c1,c2,c3,c4,c1,c2,c3,c4]].flat if len(x.marks & shared) == 1]

                        mark = list(shared).pop()
                        mark_count_row = reduce(add, row_counts[ [r1, r2, r3, r4] ])[mark] - len(cells)
                        mark_count_col = reduce(add, col_counts[ [c1, c2, c3, c4] ])[mark] - len(cells)

                        if np.count_nonzero([mark_count_row, mark_count_col]) == 1:
                            rows = np.setdiff1d(self.cells[ [r1,r2,r3,r4], :], cells)
                            cols = np.setdiff1d(self.cells[ :, [c1,c2,c3,c4]], cells)
                            diff = np.union1d(rows,cols)
                                
                            print("Jellyfish in cells (%s) with candidate value %s." % (', '.join([str(x) for x in cells]), mark))
                            for x in diff:
                                x.marks -= shared  
                            return True
            return False

        def simple_colouring():
                # Get all marks for each row and column (these are non-unique)
                row_marks = np.array([[tuple(r.marks) for r in self.get_row(i)] for i in range(self.rows)], dtype=object)
                col_marks = np.array([[tuple(c.marks) for c in self.get_col(i)] for i in range(self.cols)], dtype=object)
                box_marks = np.array([[tuple(c.marks) for c in self.get_box(i)] for i in it.product(range(0,self.rows,self.brows), range(0,self.cols,self.bcols))], dtype=object)

                # Count the number of marks existing in each row and column
                row_counts = np.array([Counter(sum(r,()) ) for r in row_marks])
                col_counts = np.array([Counter(sum(c,()) ) for c in col_marks])
                box_counts = np.array([Counter(sum(b,()) ) for b in box_marks])

                def conjugate_pairs(cell, mark):
                    pairs = set()
                    bindx = cell.box[0] + cell.box[1]//self.bcols

                    if box_counts[bindx][mark] == 2:
                        for c in (x for x in self.get_except(self.get_box(cell.pos), cell) if mark in x.marks):
                            pairs.add(c)

                    if row_counts[cell.row][mark] == 2:
                        for c in (x for x in self.get_except(self.get_row(cell.row), cell) if mark in x.marks):
                            pairs.add(c)

                    if col_counts[cell.col][mark] == 2:
                        for c in (x for x in self.get_except(self.get_col(cell.col), cell) if mark in x.marks):
                            pairs.add(c)

                    return pairs

                for mark in range(1,self.brows * self.bcols+1):
                    visited = set()
                    marked = [x for x in self.cells.flat if mark in x.marks]
                    chains = []

                    for cell in marked:
                        if cell not in visited:
                            visited.add(cell)
                            cell.state = True
                            queue = [cell]
                            chain = [cell]

                            while queue:
                                node = queue.pop(0)

                                for neighbour in conjugate_pairs(node, mark):
                                    if neighbour not in visited:
                                        neighbour.state = not node.state
                                        queue.append(neighbour)
                                        chain.append(neighbour)
                                        visited.add(neighbour)

                            if len(chain) > 2:
                                chains.append(chain)
                    
                    if len(chains) > 0:
                        unchained = np.setdiff1d(marked, np.hstack(chains))

                        for chain in chains:
                            # Rule 2
                            for u in chain:
                                for n in [x for x in np.setdiff1d(chain, u) if x.row == u.row or x.col == u.col or x.box == u.box]:
                                    if n.state == u.state:
                                        removed = sorted([x for x in chain if x.state == u.state])
                                        print("Simple Colouring (%s) removes candidate %s." % (', '.join([str(x) for x in chain]), mark) )
                                        for x in removed:
                                            x.marks -= {mark}
                                        return True

                            # Rule 4
                            for u in unchained:
                                shared_int = set(chain) & set(np.hstack(self.get_all_except(u, u)))
                                shared_states = set([x.state for x in shared_int])
                                
                                if len(shared_states) == 2:
                                    print("Simple Colouring (%s) removes candidate %s." % (', '.join([str(x) for x in chain]), mark))
                                    u.marks -= {mark}
                                    return True
                return False

        # BEGIN SOLVE
        self.generate_marks()

        while 0 in [x.value for x in self.cells.flat]:
            # Solving Techniques
            if naked_single():  continue
            if hidden_single(): continue
            # Easy Techniques
            if naked_pair():    continue
            if hidden_pair():   continue
            if pointing_pair(): continue
            if box_reduction(): continue
            # Medium Techniques
            if naked_triple():  continue
            if hidden_triple(): continue
            if pointing_triple(): continue
            # if naked_quad(): continue
            # if hidden_quad(): continue
            # Hard Techniques
            if x_wing():        continue
            if xy_wing():       continue
            if simple_colouring(): continue
            if xyz_wing():      continue
            # Extreme Techniques
            if swordfish():     continue
            if jellyfish():     continue
            
            print("Puzzle Unsolvable")
            return
        
        print("Puzzle Solved!")


from node import *

class Su:

    def load(board, shape):
        S = Su()
        S.board = board
        S.shape = board.shape
        S.bshape = shape
        S.rows, S.cols = board.shape
        S.brows, S.bcols = shape
        S.cells = np.array([[Cell(S, r, c) for c in range(S.cols)] for r in range(S.rows)])
        S.numbers = set(range(1,np.product(shape)+1))
        return S

    @property
    def marks(self):
        return np.array([[self.cells[r,c].marks for c in range(self.cols)] for r in range(self.rows)])

    @property
    def values(self):
        return np.array([[self.cells[r,c].value for c in range(self.cols)] for r in range(self.rows)])

    def get_row(self, row): return self.cells[row,:]
    def get_col(self, col): return self.cells[:, col]
    def get_box(self, pos): 
        r, c = pos[0]//self.brows*self.brows, pos[1]//self.bcols*self.bcols
        return self.cells[r:r+self.brows,c:c+self.bcols].flatten()
    def get_all(self, pos): return self.get_row(pos[0]), self.get_col(pos[1]), self.get_box(pos)
    def get_all_except(self, cell, cells): 
        row, col, box = self.get_all(cell.pos)
        return np.setdiff1d(row, cells), np.setdiff1d(col, cells), np.setdiff1d(box, cells)

    def get_seen(self, cell): return np.setdiff1d(reduce(np.union1d, self.get_all(cell.pos)), cell)

    def get_values(self, cells): return [x.value for x in cells if x.value != 0]
    def get_marks(self, cells): return [list(x.marks) for x in cells]

    def mark_counts(self, cells): return Counter(sum(self.get_marks(cells),[]))
    def row_counts(self, row): return self.mark_counts(self.get_row(row))
    def col_counts(self, col): return self.mark_counts(self.get_col(col))
    def box_counts(self, box): return self.mark_counts(self.get_box(box))

    def __repr__(self): return str(self.cells)

    def generate_marks(self):
        for cell in self.cells.flat:
            if cell.value != 0:
                continue

            cell.marks = self.numbers - set(self.get_values(self.get_seen(cell)))
            print(cell, self.get_seen(cell), ':', cell.marks)

    # Solving Algorithms
    def update_value(self, cell, value):
        cell.value = value
        for other in self.get_seen(cell):
            if value in other:
                other -= {value}

    def naked_singles(self):
        while True:
            singles = [c for c in self.cells.flat if len(c) == 1]
            if len(singles) == 0:
                return False

            cell = singles.pop(0)
            self.update_value(cell, cell.marks.pop())
            print("Naked Single at (%s) of value %s." % (cell, cell.value))

    def hidden_singles(self):
        for cell in self.cells.flat:
            if cell.value != 0:
                continue

            row, col, box = self.get_all_except(cell, cell)
            row_diff = cell.marks - set(self.get_values(row))
            col_diff = cell.marks - set(self.get_values(col))
            box_diff = cell.marks - set(self.get_values(box))

            if len(row_diff) == 1: self.update_value(cell, row_diff.pop())
            elif len(col_diff) == 1: self.update_value(cell, col_diff.pop())
            elif len(box_diff) == 1: self.update_value(cell, box_diff.pop())
            else: continue
            
            print("Hidden Single at (%s) of value %s." % (cell, cell.value))
            return True
        return False


    def solve(self):
        self.generate_marks()

        while 0 in self.values.flatten():
            self.naked_singles()
            if (self.hidden_singles()): continue


            return False
        return True


class Link:
    def __init__(self, value, state=None, depth=None):
        self.value = value
        self.state = state
        self.depth = depth

    def is_related(self, other, condition=lambda x: x):
        return condition(self, other)

    def __str__(self):
        return "<N {}:{}>".format(self.value, self.state)

if __name__ == '__main__':
    '''
    # EMPTY
    board = np.array([
        [0,0,0, 0,0,0, 0,0,0],
        [0,0,0, 0,0,0, 0,0,0],
        [0,0,0, 0,0,0, 0,0,0],

        [0,0,0, 0,0,0, 0,0,0],
        [0,0,0, 0,0,0, 0,0,0],
        [0,0,0, 0,0,0, 0,0,0],

        [0,0,0, 0,0,0, 0,0,0],
        [0,0,0, 0,0,0, 0,0,0],
        [0,0,0, 0,0,0, 0,0,0]        
    ])

    #EZ-Mode
    board=np.array([[0,0,0,7,6,4,0,0,0],[1,2,6,5,9,8,0,0,0],[0,9,0,0,3,0,6,8,0],[8,0,0,0,5,6,4,7,0],[0,0,2,3,0,0,8,0,0],[0,5,4,0,0,0,0,2,0],[9,3,1,0,0,7,5,6,0],[0,7,0,9,0,5,0,4,2],[0,0,5,0,0,3,0,9,0]])

    #PointingPair
    board=np.array([[0,5,0,0,7,0,0,8,3],[0,0,4,0,0,0,0,6,0],[0,0,0,0,5,0,0,0,0],[8,3,0,6,0,0,0,0,0],[0,0,0,9,0,0,1,0,0],[0,0,0,0,0,0,3,0,0],[5,0,7,0,6,0,4,3,0],[0,0,0,3,0,2,0,0,0],[1,0,3,0,0,0,0,0,0]])

    #X-Wing
    board=np.array([[6,5,0,0,0,0,0,0,2],[0,0,0,8,0,0,0,0,4],[0,0,9,0,0,6,1,0,0],[0,0,3,0,2,0,0,6,0],[0,0,0,7,0,8,0,0,0],[0,4,0,0,5,0,9,0,0],[0,0,1,3,0,0,4,0,9],[8,0,0,0,0,9,0,0,0],[5,0,0,0,0,0,0,7,3]])

    #XYZ-Wing
    board=np.array([[9,0,0,0,0,6,7,5,1],[6,7,0,5,0,0,0,0,4],[0,0,1,7,0,0,0,8,0],[2,1,3,4,7,9,5,6,8],[8,0,7,0,0,0,0,4,0],[4,0,5,0,0,0,0,7,0],[0,0,0,1,2,7,4,0,0],[1,0,0,0,0,0,0,2,7],[7,2,0,0,3,4,8,1,5]])

    #SWORDFISH
    board=np.array([[0,0,1,0,0,5,0,0,2],[0,7,0,0,2,0,0,5,0],[3,0,0,8,0,0,1,0,0],[6,0,0,9,0,0,4,0,0],[0,1,0,0,3,0,0,8,0],[0,0,9,0,0,7,0,0,6],[0,0,7,0,0,3,0,0,1],[0,3,0,0,5,0,0,2,0],[1,0,0,7,0,0,6,0,0]])

    #XY-Wing
    board=np.array([[0,0,0,0,0,2,0,0,0],[8,0,4,9,3,0,0,0,5],[0,6,0,0,0,4,0,1,0],[0,1,0,0,5,0,0,9,0],[5,0,6,0,0,0,8,0,1],[0,2,0,0,1,0,0,0,0],[0,3,0,2,0,0,0,7,0],[2,0,0,0,6,0,4,0,9],[0,0,0,8,0,0,0,0,0]])

    #Jellyfish
    board=np.array([[0,6,0,3,0,9,0,8,0],[0,0,3,0,0,0,6,0,0],[2,0,0,0,6,0,0,0,1],[0,8,0,1,0,3,0,9,0],[0,0,0,0,7,0,0,0,0],[0,7,0,2,0,6,0,5,0],[7,0,0,0,3,0,0,0,4],[0,0,9,0,0,0,8,0,0],[0,3,0,5,0,1,0,7,0]])

    #Hidden/NakedTripleandX-Wing
    board=np.array([[3,0,0,0,0,0,0,9,7],[0,0,7,0,9,1,0,0,0],[0,0,0,3,0,0,0,8,0],[6,0,0,0,0,3,0,1,5],[0,0,1,8,0,2,7,0,0],[7,3,0,9,1,0,0,0,2],[0,6,0,0,0,9,0,0,0],[0,7,0,5,2,0,4,0,0],[4,5,0,0,0,0,0,0,8]])

    #SinglesChain
    board=np.array([[0,0,7,0,8,3,6,0,0],[0,3,9,7,0,6,8,0,0],[8,2,6,4,1,9,7,5,3],[6,4,0,1,9,0,3,8,7],[0,8,0,3,6,7,0,0,0],[0,7,3,0,4,8,0,6,0],[3,9,0,8,7,0,0,2,6],[7,6,4,9,0,0,1,3,8],[2,0,8,6,3,0,9,7,0]])

    #AIC
    board=np.array([[0,0,3,7,0,1,6,0,0],[0,4,0,0,0,0,0,0,5],[0,0,0,0,8,0,0,0,0],[0,0,0,0,9,0,2,0,0],[0,3,0,2,0,8,0,4,0],[0,0,8,0,6,0,0,0,0],[0,0,0,9,0,0,0,0,0],[0,0,1,3,0,2,7,0,0],[7,0,0,0,0,0,0,6,0]])

    #X-Cycle
    board=np.array([[0,2,4,1,0,0,6,7,0],[0,6,0,0,7,0,4,1,0],[7,0,0,9,6,4,0,2,0],[2,4,6,5,9,1,3,8,7],[1,3,5,4,8,7,2,9,6],[8,7,9,6,2,3,1,5,4],[4,0,0,0,0,9,7,6,0],[3,5,0,7,1,6,9,4,0],[6,9,7,0,4,0,0,3,1]])

    # AIC
    board=np.array([[6,5,0,0,0,0,0,0,2],[0,0,0,8,0,0,0,0,4],[0,0,9,0,0,6,1,0,0],[0,0,3,0,2,0,0,6,0],[0,0,0,7,0,8,0,0,0],[0,4,0,0,5,0,9,0,0],[0,0,1,3,0,0,4,0,9],[8,0,0,0,0,9,0,0,0],[5,0,0,0,0,0,0,7,3]])
    '''

    board=np.array([[0,0,0,7,6,4,0,0,0],[1,2,6,5,9,8,0,0,0],[0,9,0,0,3,0,6,8,0],[8,0,0,0,5,6,4,7,0],[0,0,2,3,0,0,8,0,0],[0,5,4,0,0,0,0,2,0],[9,3,1,0,0,7,5,6,0],[0,7,0,9,0,5,0,4,2],[0,0,5,0,0,3,0,9,0]])

    board = np.array([
        [0, 2, 4,   1, 0, 0,    6, 7, 0],
        [0, 6, 0,   0, 7, 0,    4, 1, 0],
        [7, 0, 0,   9, 6, 4,    0, 2, 0],

        [2, 4, 6,   5, 9, 1,    3, 8, 7],
        [1, 3, 5,   4, 8, 7,    2, 9, 6],
        [8, 7, 9,   6, 2, 3,    1, 5, 4],

        [4, 0, 0,   0, 0, 9,    7, 6, 0],
        [3, 5, 0,   7, 1, 6,    9, 4, 0],
        [6, 9, 7,   0, 4, 0,    0, 3, 1]
    ])

    self = Su.load(board, (3,3))
    print(self)
    self.generate_marks()
    self.solve()
    print(self)

#     mark = 4
#     marked = [x for x in self.cells.flat if mark in x]
#     visited = set()
#     trees = []

#     for cell in marked:
#         chain = []

#         root = Link(cell, state=True, depth=0)
#         queue = [root]

#         while queue:
#             node = queue.pop(0)

#             for child in marked:
                

# # for cell in marked:
# #     if cell in visited:
# #         continue
    
# #     root = Node(cell, state=True)
# #     tree = Tree(root)
# #     visited.add(cell)
# #     queue = [root]

# #     while queue:
# #         node = queue.pop(0)
    
# #         for child in marked:
# #             if node.cell.is_conjugate_pair(child,mark):
# #                 cnode = next(tree.breadth_search(func=lambda x: x.cell == child))
# #                 if cnode:
# #                     if cnode.depth <= node.depth:
# #                         continue

# #                     node.children.append(cnode)
# #                 else:
# #                     cnode = Node(child, state=not node.state, parent=node)
# #                     queue.append(cnode)

# #                 visited.add(child)
                    
# #     if len(tree.get_nodes()) > 1:
# #         trees.append(tree)


# # for t in trees:
# #     print(t.root, ':', *t.get_nodes())

# # print("Reduce Lambda:".rjust(20),timeit(lambda: np.count_nonzero(reduce(lambda x,y: x+y, [tuple(x.marks) for x in cells]) == 1), number=n))
# # print("Reduce Add:".rjust(20),timeit(lambda: np.count_nonzero(reduce(add, [tuple(x.marks) for x in cells]) == 1), number=n))
# # print("Sum:".rjust(20),timeit(lambda: np.count_nonzero(sum([list(x.marks) for x in cells],[]) == 1), number=n))
# # print("Comprehension:".rjust(20),timeit(lambda: np.count_nonzero([x for i in cells for x in tuple(i.marks)] == 1),number=n))
# # print("Chain:".rjust(20),timeit(lambda: np.count_nonzero(tuple(it.chain.from_iterable([tuple(x.marks) for x in cells])) == 1),number=n))
# # print("Hstack:".rjust(20),timeit(lambda: np.count_nonzero(np.hstack([tuple(x.marks) for x in S.cells[0,:] if len(x.marks) > 0]) == 1),number=n))

# # S.solve()
# # print(S.cells)

# # def int_addition(a: int, b: int) -> int:
# #     '''
# #     Returns the sum of two integers.

# #     Parameters
# #     ----------
# #     a : int 
# #         The first integer
# #     b : int
# #         The second integer

# #     Returns
# #     -------
# #     out : int
# #         An integer representing the sum of the inputs

# #     Examples
# #     --------
# #     >>> int_addition(1,2)
# #     3
# #     '''
# #     assert isinstance(a, int), 'int_addition() function argument not of <type int>'
# #     assert isinstance(b, int)
# #     return a + b