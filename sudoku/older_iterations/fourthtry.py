import numpy as np
from functools import lru_cache

boxes = (3,3)
board = np.array([
    [0,5,0, 0,7,0, 0,8,3],
    [0,0,4, 0,0,0, 0,6,0],
    [0,0,0, 0,5,0, 0,0,0],

    [8,3,0, 6,0,0, 0,0,0],
    [0,0,0, 9,0,0, 1,0,0],
    [0,0,0, 0,0,0, 3,0,0],
    
    [5,2,7, 0,6,0, 4,3,0],
    [4,0,0, 3,0,2, 0,0,0],
    [1,6,3, 0,0,0, 0,0,0]
    ])

markings = np.ndarray(board.shape, set)
numbers = set(range(1,board.shape[0]+1))
rows, cols = board.shape
brows, bcols = boxes

def ridx(row): return np.s_[row, :]
def cidx(col): return np.s_[:, col]
def bidx(row, col):
    br = row//brows*brows
    bc = col//bcols*bcols
    return np.s_[br:br+brows, bc:bc+bcols]

def generate_candidates():
    for r in range(rows):
        for c in range(cols):
            if board[r,c] == 0:
                row = set(board[ridx(r)])
                col = set(board[cidx(c)])
                box = set(board[bidx(r,c)].flatten())

                markings[r,c] = numbers.difference(row.union(col,box))
            else:
                markings[r,c] = set()












class Sudoku:
    def __init__(s, board, boxes):
        s.board = board
        s.rows, s.cols = board.shape
        s.brows, s.bcols = boxes
        s.marks = np.ndarray(board.shape, set)
        s.numbers = set(range(1, board.shape[0]+1))

    def ridx(s, row): return np.s_[row, 0:s.cols]
    def cidx(s, col): return np.s_[0:s.rows, col]
    def bidx(s, row, col):
        br, bc = row//s.brows*s.brows, col//s.bcols*s.bcols
        return np.s_[br:br+s.brows, bc:bc+s.bcols]

    def ridxm(s, row):
        mask = np.zeros(s.board.shape, dtype=bool)
        mask[s.ridx(row)] = True
        return mask

    def cidxm(s, col):
        mask = np.zeros(s.board.shape, dtype=bool)
        mask[s.cidx(col)] = True
        return mask

    def bidxm(s, row, col):
        mask = np.zeros(s.board.shape, dtype=bool)
        mask[s.bidx(row, col)] = True
        return mask

    def generate_candidates(s):
        for r in range(s.rows):
            for c in range(s.cols):
                if s.board[r,c] == 0:
                    row = set(s.board[s.ridx(r)])
                    col = set(s.board[s.cidx(c)])
                    box = set(s.board[s.bidx(r,c)].flatten())

                    s.marks[r,c] = s.numbers.difference(row.union(col, box))
                else:
                    s.marks[r,c] = set()

    def find_hidden_singles(s):

        singles = []

        for r in range(s.rows):
            for c in range(s.cols):
                if s.board[r,c] == 0:

                    rowm = s.ridxm(r)
                    rowm[r,c] = False
                    row = s.marks[r,c].difference(set.union(*s.marks[rowm]))
                    if len(row) == 1:
                        singles.append( (r,c,list(row)[0]) )
                        continue

                    colm = s.cidxm(c)  
                    colm[r,c] = False
                    col = s.marks[r,c].difference(set.union(*s.marks[colm]))
                    if len(col) == 1:
                        singles.append( (r,c,list(col)[0]) )
                        continue

                    boxm = s.bidxm(r,c)
                    boxm[r,c] = False
                    box = s.marks[r,c].difference(set.union(*s.marks[boxm].flatten()))
                    if len(box) == 1:
                        singles.append( (r,c,list(box)[0]) )
                        continue

                    


        return singles


    def get_naked_singles(self):
        return next((x for x in self.board.flatten() if len(x.markings) == 1), None)
        return next(filter(lambda x: len(x.markings) == 1, self.board.flatten()), None)

    

    


# if __name__ == '__main__':


#     s = Sudoku(board, (3,3) )
#     print(s.board)
#     print(s.marks)

#     print(s.bidx(0,0))

#     s.generate_candidates()

#     print(s.marks)

#     s.find_hidden_singles()


# class Sudoku:
#     def __init__(self, board, box_shape):

#         # Dimensions
#         self.box_shape = box_shape
#         self.rows, self.cols = board.shape
#         self.brows, self.bcols = box_shape

#         # Board Numbers
#         self.board = board
#         self.markings = np.zeros( (self.rows, self.cols, np.prod(box_shape)), int)

#         # Counts
#         self.box_count = np.prod(box_shape)
#         self.square_count = np.prod(board.shape)

#         # Init First Markers
#         self.update_markers()

#     @lru_cache(maxsize=None)
#     def get_box_slice(self, r, c): 
#         br, bc = r//self.brows*self.brows, c//self.bcols*self.bcols
#         return np.s_[br:br+self.brows, bc:bc+self.bcols]

#     def get_msqr(self, r, c):   return self.markings[r,c,:]
#     def get_mrow(self, r):      return self.markings[r,:,:]
#     def get_mcol(self, c):      return self.markings[:,c,:]
#     def get_mbox(self, r, c):   return self.markings[self.get_box_slice(r,c)]
#     def get_counts(self, a):    return np.unique(a, return_counts=True)

#     def update_markers(self):
#         for r in range(self.rows):
#             for c in range(self.cols):
#                 if self.board[r,c] != 0:
#                     continue

#                 row = np.unique(self.board[r,:])
#                 col = np.unique(self.board[:,c])
#                 box = np.unique(self.board[self.get_box_slice(r,c)])
#                 num = np.unique(np.concatenate( (row, col, box) ))

#                 marks = np.arange(9)+1
#                 marks = marks[~np.isin(marks, num)]

#                 self.markings[r,c,marks-1] = marks

#     def find_hidden_singles(self):
#         coords = []

#         for r in range(self.rows):
#             for c in range(self.cols):
#                 row = self.get_counts(self.get_mrow(r))
#                 col = self.get_counts(self.get_mcol(c))
#                 box = self.get_counts(self.get_mbox(r,c))
                
#                 print('='*10)
#                 print((r+1,c+1))
#                 print(row)
#                 print(col)
#                 print(box)

#                 if np.any(row[1]==1) or np.any(col[1]==1) or np.any(box[1]==1):
#                     np.append(coords, (r,c))

#         return coords