import numpy as np
import time
import os
import random as rng
import itertools as it
from functools import reduce
from collections import Counter

def clearConsole():
    command = 'clear'
    if os.name in ('nt', 'dos'):  # If Machine is running on Windows, use cls
        command = 'cls'
    os.system(command)

def modClamp(x, lo, hi):
    return ((x-lo) % (hi-lo)) + lo

class Sudoku:
    def __init__(self, shape):
        # self.generatePuzzle(shape)
        print('hi')

    def loadBoard(self, puzzle, shape):
        self.side = np.prod(shape)
        self.board = np.array(puzzle)
        self.squares = self.side*self.side
        self.shape = shape
        self.numbers = np.arange(1, self.side+1)

    def generatePuzzle(self, shape, difficulty=0):
        R,C = shape
        side = R*C
        rR = range(R)
        cR = range(C)

        def shuffle(a): return rng.sample(a, len(a))
        def pattern(r,c): return (R * (r%R) + r//C + c) % side

        # Randomize Rows/Cols/Numbers
        rows = [g*R + r for g in shuffle(rR) for r in shuffle(rR)]
        cols = [g*C + c for g in shuffle(cR) for c in shuffle(cR)]
        nums = shuffle(range(1,R*C+1))

        # Build the sudoku grid
        board = np.array([ [nums[pattern(r,c)] for c in cols] for r in rows])
        self.solution = board

        # Load the board
        self.loadBoard(board,shape)

        # Remove Numbers
        cells = shuffle(list(it.product(range(self.side), repeat=2)))

        while len(cells) > 17:
            r,c = cells.pop()
            old = self.board[r,c]
            self.board[r,c] = 0

            if not self.isSolvable():
                print(r,c,old)
                self.board[r,c] = old


    def numEmpty(self):
        return np.count_nonzero(self.board==0)

    def getCol(self, col):
        return np.unique(self.board[:,col])

    def getRow(self, row):
        return np.unique(self.board[row,:])

    def getBox(self, coord):
        W,H = self.shape
        r = (coord[0]//H) * H
        c = (coord[1]//W) * W 
        return np.unique(self.board[r:r+H,c:c+W])

    def getOtherRows(self, coord):
        _,H = self.shape
        r = coord[0]
        RS = (r//H) * H
        rows = [self.getRow(modClamp(r+n),RS,RS+3) for n in [1,2]]

        return np.unique(rows)

    def safeNums(self, cell):
        r,c = cell
        used = np.unique(np.concatenate( (self.getRow(r), self.getCol(c), self.getBox(cell)) ) )
        return self.numbers[~np.in1d(self.numbers, used)]

    def isSolvable(self):
        R,C = self.board.shape
        _,W = self.shape
        n = 0

        for r in range(R):
            for c in range(C):
                row = self.getRow(r)
                col = self.getCol(c)
                box = self.getBox((r,c))
                used = np.unique(np.concatenate( (row, col, box) ))
                n += self.numbers[~np.in1d(self.numbers, used)].size == 1

        return n >= 1

    def solve(self):
        R,C = self.board.shape
        
        # while self.numEmpty() != 0:
        for r in range(R):
            rows = [list(self.safeNums((r,c))) if self.board[r,c] == 0 else [] for c in range(C)]
            counter = Counter([x for safe in rows for x in safe])
            least_common = counter.most_common()[::-1]

            # print(least_common)
            # print(least_common[0])

            for x in least_common:
                print(r,x)
                # if x[1] == 1:

                # location = [i for i, x in enumerate(R) if least_common[0] in x]



        # while self.numEmpty() != 0:
        #     for r in range(R):
        #         for c in range(C):
        #             if self.board[r,c] == 0:
        #                 n = self.safeNums((r,c))

        #                 if n.size == 1:
        #                     self.board[r,c] = n[0]

        # self.printInfo()

    def check(self, solvesteps=0):
        R,C = self.board.shape

        for r in range(R):
            for c in range(C):
                safe = self.safeNums((r,c))
                print((r,c), safe)
                if solvesteps > 0 and safe.size == 1:
                    self.board[r,c] = safe[0]

    def printInfo(self):
        print('%sShape: %s\nBox Shape:%s\nNumEmpty: %s\nSolvable: %s' % (self, self.board.shape, self.shape, self.numEmpty(), self.isSolvable()))

    def printCellInfo(self, coord):
        R,C = coord
        print('Coord:%s - %s\nAllowed: %s\nBox: %s\nRow: %s\nCol: %s\n' % (
            coord, self.board[R,C], self.safeNums(coord), self.getBox(coord), self.getRow(R), self.getCol(C)))

    def __str__(self):
        # https://stackoverflow.com/questions/70007178/printing-a-sudoku-board-in-a-specific-format
        R,C = self.board.shape
        W,H = self.shape

        def expandLine(line):
            return line[0] + line[5:9].join([line[1:5]*(H-1)]*H) + line[9:13]
                            #0123456789abc
        line0  = expandLine("╔═══╤═══╦═══╗")
        line1  = expandLine("║ . │ . ║ . ║")
        line2  = expandLine("╟───┼───╫───╢")
        line3  = expandLine("╠═══╪═══╬═══╣")
        line4  = expandLine("╚═══╧═══╩═══╝")
        symbol = ' 123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        nums = [ [""]+[symbol[n] for n in R] for R in self.board]

        s = '%s\n' % line0
        for r in range(1,R+1):
            s += '%s\n' % "".join(n+s for n,s in zip(nums[r-1],line1.split(".")))
            s += '%s\n' % [line2,line3,line4][(r%R==0)+(r%H==0)]

        return s

def printBoard(board, shape):
    # https://stackoverflow.com/questions/70007178/printing-a-sudoku-board-in-a-specific-format
    R,C = board.shape
    W,H = shape

    def expandLine(line):
        return line[0] + line[5:9].join([line[1:5]*(H-1)]*H) + line[9:13]
                        #0123456789abc
    line0  = expandLine("╔═══╤═══╦═══╗")
    line1  = expandLine("║ . │ . ║ . ║")
    line2  = expandLine("╟───┼───╫───╢")
    line3  = expandLine("╠═══╪═══╬═══╣")
    line4  = expandLine("╚═══╧═══╩═══╝")
    symbol = ' 123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-'
    nums = [ [""]+[symbol[n] for n in R] for R in board]

    print(line0)
    for r in range(1,R+1):
        print("".join(n+s for n,s in zip(nums[r-1],line1.split("."))))
        print([line2,line3,line4][(r%R==0)+(r%H==0)])

p = np.array([
    [0,0,0,0,2,0,0,0,0],
    [7,0,1,9,0,4,2,0,5],
    [0,9,0,8,0,7,0,1,0],
    [0,7,8,0,0,0,9,3,0],
    [5,0,0,0,0,0,0,0,2],
    [0,3,2,0,0,0,5,7,0],
    [0,2,0,1,0,8,0,5,0],
    [6,0,4,5,0,3,1,0,7],
    [0,0,0,0,4,0,0,0,0]
    ])

p = np.array([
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

p = np.array([
    [0,5,0, 0,7,0, 0,8,3],
    [0,0,4, 0,0,0, 0,6,0],
    [0,0,0, 0,5,0, 0,0,0],

    [8,3,0, 6,0,0, 0,0,0],
    [0,0,0, 9,0,0, 1,0,0],
    [0,0,0, 0,0,0, 3,0,0],
    
    [5,0,7, 0,0,0, 4,3,0],
    [0,0,0, 3,0,2, 0,0,0],
    [1,0,3, 0,0,0, 0,0,0]
    ])

import timeit

shape = (3,3)
b = Sudoku(shape)
b.loadBoard(p, shape)
# b.generatePuzzle(shape)
b.printInfo()

R,C = b.board.shape
H,W = shape

# while b.numEmpty() != 0:

# for i in range(20):


    

def buildPossibles():
    P = np.zeros((H*W,R,C), int)
    for n in b.numbers:
        B = np.zeros((R,C),int) # b.board.copy()
        for r in range(R):
            for c in range(C):
                if B[r,c] == 0 and b.board[r,c] == 0:
                    row = b.getRow(r)
                    col = b.getCol(c)
                    box = b.getBox((r,c))

                    if not (n in box or n in row or n in col):
                        B[r,c] = n
        P[n-1,:,:] = B
    return P

P = buildPossibles()

# for r in range(R):
#     for c in range(C):
#         if b.board[r,c] == 0:
#             used = P[:,r,c]
#             N = b.numbers[~np.in1d(b.numbers, used)]
#             print((r,c), N)


print(b)

def getBoxPos(r,c):
    return (r//H) * H, (c//W) * W

def pointingPairs():
    # Find Row Pairs
    for r in range(R):
        for n in range(0,H*W):
            p = np.where(P[n,r,:] == n+1)[0]

            if len(p) == 2:
                ar, ac = getBoxPos(r,p[0])
                br, bc = getBoxPos(r,p[1])

                if ac == bc:
                    P[n,ar:ar+H,ac:ac+W] = 0
                    P[n,r,p] = n+1

    # Find Column Pairs
    for c in range(C):
        for n in range(0,H*W):
            p = np.where(P[n,:,c] == n+1)[0]

            if len(p) == 2:
                ar, ac = getBoxPos(p[0],c)
                br, bc = getBoxPos(p[1],c)

                if ar == br:
                    P[n,ar:ar+H,ac:ac+W] = 0
                    P[n,p,c] = n+1

print(P[:,0,:])

    # for r in range(0, b.side, H):
    #     for c in range(0, b.side, W):
    #         box = np.array(N[r:r+H, c:c+W])
    #         count = list(zip(*np.where(box==0)))

    #         for row,col in count:
    #             B[r+row][c+col].append(n)

# print(B, shape)

# print(B)

    # print(b.safeNums((r,c)))

# for r in range(R):
#     columns = [list(b.safeNums((r,c))) if b.board[r,c] == 0 else [] for c in range(C)]
#     counter = Counter([x for s in columns for x in s])
#     least_common = counter.most_common()[::-1]

#     for key, count in least_common:
#         if count == 1:
#             for c, safe in enumerate(columns):
#                 if key in safe:
#                     print('Coord: %s\nKey: %s\nSafe: %s\nBox: %s' % ((r,c),key,columns,b.getBox((r,c))))
#                     b.board[r,c] = key
#                     print(b)
      

    # location = [i for i, x in enumerate(rows) if least_common[0] in x]
    # # least_common = sorted(least_common, key=lambda x: x[1])
    # # print(rows)
    # print(least_common)
    # # print(location)

# b.solve()


def btimeit():
    cell = (0,3)
    runs = 1
    print('Cell: %s' % str(cell))
    print('b.getBox : %s s' % (timeit.timeit(lambda: b.getBox(cell), number=runs)) )
    print('b.getRow : %s s' % (timeit.timeit(lambda: b.getRow(cell), number=runs)) )
    print('b.getCol : %s s' % (timeit.timeit(lambda: b.getCol(cell), number=runs)) )
    print('b.safeNums : %s s' % (timeit.timeit(lambda: b.safeNums(cell), number=runs)) )
    print('b.isSolvable : %s s' % (timeit.timeit(lambda: b.isSolvable(), number=runs)) )

# btimeit()

