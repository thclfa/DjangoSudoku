from typing import Iterable
import numpy as np


class Cell(object):
    '''
    Node Object for the Sudoku Library

    All set operations performed on this object are applied to self.marks
    '''

    def __init__(self, sudoku, row, col):
        self.sudoku = sudoku
        self.row = row
        self.col = col

        self.value = sudoku.board[row, col]
        self.marks = set()

    @property
    def pos(self): return (self.row, self.col)
    @property
    def box(self): return (self.row//self.sudoku.brows*self.sudoku.brows, self.col//self.sudoku.bcols*self.sudoku.bcols)
    @property
    def lpos(self): return self.row*self.sudoku.cols + self.col

    @property
    def value(self): return self._value
    @value.setter
    def value(self, value):
        self._value = value
        if value > 0:
            self.marks = set()

    def can_see(self, other):
        return self.row == other.row or self.col == other.col or self.box == other.box and not (self.col == other.col and self.row == other.row)

    def is_conjugate_pair(self, other, mark):
        if self.pos == other.pos: 
            return False
        if self.box == other.box:
            if self.sudoku.box_counts(self.box)[mark] == 2:
                return True
        if self.row == other.row:
            if self.sudoku.row_counts(self.row)[mark] == 2:
                return True
        if self.col == other.col:
            if self.sudoku.col_counts(self.col)[mark] == 2:
                return True
        
        return False

    # Object Comparisons
    def __gt__(self, other): return self.lpos > other.lpos
    def __lt__(self, other): return not (self > other)
    def __str__(self): return "%s%s" % ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[self.row], self.col+1)
    def __repr__(self): return str(self.value) if self.value != 0 else '-' 

    def __len__(self): return len(self.marks)
 
    # Set Operations
    def __invert__(self): return self.sudoku.numbers - self.marks
    def __sub__(self, other): return self.marks - (other.marks if isinstance(other, Cell) else other)
    def __and__(self, other): return self.marks & (other.marks if isinstance(other, Cell) else other)
    def __or__(self, other): return self.marks | (other.marks if isinstance(other, Cell) else other)
    def __xor__(self, other): return self.marks ^ (other.marks if isinstance(other, Cell) else other)
    def is_(self, other): return self.marks == other.marks
    def is_not(self, other): return self.marks != other.marks
    def __contains__(self, other): return (other.marks if isinstance(other, Cell) else other) in self.marks
 
    def __isub__(self, other): self.marks -= (other.marks if isinstance(other, Cell) else other)
    def __iand__(self, other): self.marks &= (other.marks if isinstance(other, Cell) else other)
    def __ior__(self, other):  self.marks |= (other.marks if isinstance(other, Cell) else other)
    def __ixor__(self, other): self.marks ^= (other.marks if isinstance(other, Cell) else other)

class Node():
    def __init__(self, cell, state=None, parent=None):
        self.cell = cell
        self.state = state
        self.parent = parent
        self.children = []
        self.depth = 0
        if parent:
            self.depth = parent.depth + 1
            parent.children.append(self)

    def __gt__(self, other): return self.cell > other.cell
    def __lt__(self, other): return self.cell < other.cell

    def __repr__(self):
        return "<Node {}>".format(self.cell)

    def path(self):
        node, path_back = self, []
        while node:
            path_back.append(node)
            node = node.parent
        return list(reversed(path_back))

    def expand(self):
        return self.children

    def extend(self, objects, state=None, problem=lambda x: x):
        start_len = len(self.children)
        if not isinstance(objects, Iterable):
            objects = [objects]
        
        for obj in objects:
            if problem(obj):
                self.children.append(Node(obj, state=state, parent=self))

        if len(self.children) > start_len:
            return True
        else:
            return False

class Tree:

    def __init__(self, root):
        self.root = root

    def get_nodes(self):
        children = []
        unchecked = self.root.expand().copy()

        while unchecked:
            node = unchecked.pop(0)
            children.append(node)
            expanded = node.expand().copy()

            if len(expanded) > 0:
                unchecked.extend(expanded)

        return np.unique([self.root] + children)

    def get_cells(self):
        return [x.cell for x in self.get_nodes()]

    def get_leaves(self):
        return [x for x in self.get_nodes() if len(x.expand()) == 0]

    def find(self, mode='bfs', func=lambda x: x):
        if mode == 'bfs':
            return [x for x in self.breadth_search(func)]
        elif mode == 'dfs':
            return [x for x in self.depth_search(func)]
        else:
            return None

    def breadth_search(self, func=lambda x: x):
        frontier = [self.root]
        explored = set()

        while frontier:
            node = frontier.pop(0)
            
            if func(node):
                yield node
            
            explored.add(node)
            frontier.extend(node.expand())

        yield None

    def depth_search(self, func=lambda x: x):
        frontier = [self.root]
        explored = set()

        while frontier:
            node = frontier.pop()

            if func(node):
                yield node
            
            explored.add(node)
            frontier.extend(node.expand())

        yield None
                

