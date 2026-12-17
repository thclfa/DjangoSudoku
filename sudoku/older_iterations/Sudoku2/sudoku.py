import numpy as np
import itertools as it
from functools import reduce

class Cell:
    def __init__(self, sudoku, row, col):
        self.sudoku = sudoku
        self.row = row
        self.col = col
        self.box = (self.row//self.sudoku.brows*self.sudoku.brows, self.col//self.sudoku.bcols*self.sudoku.bcols)
        self._value = sudoku.board[row,col]
        self.marks = sudoku.numbers - {self.value}

    @property 
    def value(self): return self._value
    @value.setter
    def value(self, value):
        self._value = value
        if value > 0:
            self.marks = set()

    def can_see(self, other):
        return self.row == other.row or self.col == other.col or self.box == other.box and self != other

    def __gt__(self, other): return self.pos > other.pos
    def __lt__(self, other): return self.pos < other.pos
    def __str__(self): return '{}{}'.format('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[self.row], self.col+1)
    def __repr__(self): return str(self.value)
    

class Sudoku:
    def __init__(self, board, shape):
        self.board = board
        self.shape = shape
        self.brows, self.bcols = shape
        self.rows, self.cols = board.shape
        self.numbers = set(range(1,np.prod(shape)+1))
        self.cells = np.array([[Cell(self, row, col) for col in range(self.cols)] for row in range(self.rows)])

    def __getitem__(self, idx): return self.cells[idx]

    def r_(self, row): return self[row, :]
    def c_(self, col): return self[:, col]
    def b_(self, box): return self[box[0]:box[0]+self.brows, box[1]:box[1]+self.bcols]
    def get_all(self, cell): return self.r_(cell.row), self.c_(cell.col), self.b_(cell.box)
    def get_seen(self, cell): return np.setdiff1d(reduce(np.union1d, self.get_all(cell)), cell)

    def get_values(self, cells): return [cell.value for cell in cells]
    def get_marks(self, cells): return [cell.marks for cell in cells]

    def generate_marks(self):
        for cell in self.cells.flat:
            if cell.value != 0:
                continue
        cell.marks = self.numbers - set(self.get_values(self.get_seen(cell)))

    ### SOLVING ALGORITHMS

    def set_value(self, cell, value):
        cell.value = value
        for other in self.get_seen(cell):
            if value in other.marks:
                other.marks -= {value}

    def naked_singles(self):
        while True:
            singles = (c for c in self.cells.flat if len(c) == 1)
            if len(singles) == 0:
                return False

            cell = singles.pop(0)
            self.set_value(cell, cell.marks.pop())
            print("Naked Single at (%s) of value %s." % (cell, cell.value))

    def hidden_singles(self):
        for cell in self.cells.flat:
            if cell.value != 0:
                continue

            row, col, box = self.get

            
    
if __name__ == '__main__':
    board=np.array([
        [0,0,0,7,6,4,0,0,0],
        [1,2,6,5,9,8,0,0,0],
        [0,9,0,0,3,0,6,8,0],
        [8,0,0,0,5,6,4,7,0],
        [0,0,2,3,0,0,8,0,0],
        [0,5,4,0,0,0,0,2,0],
        [9,3,1,0,0,7,5,6,0],
        [0,7,0,9,0,5,0,4,2],
        [0,0,5,0,0,3,0,9,0]])
    
    self = Sudoku(board, (3,3))
    self.generate_marks()

    print(self.get_seen(self[0,0]))
