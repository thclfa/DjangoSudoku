import numpy as np
from numpy.core.numeric import count_nonzero

B = np.array([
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

board = B.copy()
shape = (3,3)
H,W = shape
R,C = board.shape
numbers = range(1,H*W+1)

class Sudoku:
    def loadBoard(self, board, shape):
        self.board = board
        self.size = board.size
        self.shape = shape
        self.H, self.W = shape
        self.R, self.C = board.shape
        self.numbers = range(1,H*W+1)
        self.markings = np.zeros((H*W,R,C), int)

    def __getitem__(self, key): return self.board[key]
    def __setitem__(self, key, value): self.board[key] = value
    def __str__(self): printBoard(self.board)



def initMarkings(B):
    B.M = np.zeros((H*W,R,C), int)

    for n in B.numbers:
        subboard = np.zeros((B.R,B.C), int)
        for r in range(B.R):
            for c in range(B.C):
                if board[r,c] == 0:
                    br, bc = ((r//B.H) * B.H, (c//B.W) * B.W)
                    if all(n not in i for i in (B.board[r,:], board[:,c], board[br:br+H,bc:bc+W])):
                        subboard[r,c] = n
        B.markings[n-1,:,:] = subboard
    
    return M

def printMarkings(M):
    def expandLine(line):
        return line[0] + line[9:17].join([line[1:9]*(W-1)]*W) + line[17:25]
                        #0123456789abcdefghijklmno
    line0  = expandLine("╔═══════╤═══════╦═══════╗")
    line1  = expandLine("║ . . . │ . . . ║ . . . ║")
    line2  = expandLine("╟───────┼───────╫───────╢")
    line3  = expandLine("╠═══════╪═══════╬═══════╣")
    line4  = expandLine("╚═══════╧═══════╩═══════╝")

    print(line0)
    for r in range(1,R+1):
        n1 = [""] + list(np.array([[str(n if n != 0 else ' ') for n in M[0:3,r-1,c]] for c in range(C)]).flatten())
        n2 = [""] + list(np.array([[str(n if n != 0 else ' ') for n in M[3:6,r-1,c]] for c in range(C)]).flatten())
        n3 = [""] + list(np.array([[str(n if n != 0 else ' ') for n in M[6:9,r-1,c]] for c in range(C)]).flatten())
        print("".join(n+s for n,s in zip(n1,line1.split("."))))
        print("".join(n+s for n,s in zip(n2,line1.split("."))))
        print("".join(n+s for n,s in zip(n3,line1.split("."))))
        print([line2,line3,line4][(r%R==0)+(r%H==0)])

def printBoard(B):
    # https://stackoverflow.com/questions/70007178/printing-a-sudoku-board-in-a-specific-format
    def expandLine(line):
        return line[0] + line[5:9].join([line[1:5]*(B.H-1)]*B.H) + line[9:13]
                        #0123456789abc
    line0  = expandLine("╔═══╤═══╦═══╗")
    line1  = expandLine("║ . │ . ║ . ║")
    line2  = expandLine("╟───┼───╫───╢")
    line3  = expandLine("╠═══╪═══╬═══╣")
    line4  = expandLine("╚═══╧═══╩═══╝")
    symbol = ' 123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-'
    nums = [ [""]+[symbol[n] for n in B.R] for B.R in board]

    print(line0)
    for r in range(1,B.R+1):
        print("".join(n+s for n,s in zip(nums[r-1],line1.split("."))))
        print([line2,line3,line4][(r%B.R==0)+(r%B.H==0)])

def updateMarkings(M):
    def updataData():
        num = M[:,r,c].T
        unum = np.unique(num)[1:]
        row = M[:,r,:].T
        col = M[:,:,c].T
        box = M[:,br:br+H,bc:bc+W].reshape(H*W,H*W).T   
        return num, unum, row, col, box

    # for r in range(1):
    #     for c in range(1):
    for _ in range(5):
        for r in range(R):
            for c in range(C):
                br,bc = ((r//H)*H, (c//W)*W)
                num, unum, row, col, box = updataData()

                # Hidden Singles
                if unum.size != 0:
                    where = np.where(np.count_nonzero(np.hstack((row, col, box))[:,unum-1], axis=0) == 1)[0]
                    if where.size > 0:
                        n = unum[where]
                        # print((r,c), where, n, np.hstack((row, col, box))[:,unum-1])
                        M[n-1,:,c] = 0
                        M[n-1,r,:] = 0
                        M[n-1,br:br+H,bc:bc+W] = 0
                        M[n-1,r,c] = n
                        num, unum, row, col, box = updataData()
                
                if unum.size >= 2:
                    # Naked Pairs
                    if unum.size == 2:
                        cwhere = np.where( (row == num).all(axis=1) )[0]
                        rwhere = np.where( (col == num).all(axis=1) )[0]
                        if cwhere.size == 2:
                            M[unum-1,r,:] = 0
                            if np.all((cwhere//W)*W == bc):
                                M[unum-1,br:br+H,bc:bc+H] = 0
                            M[unum-1,r,np.array([cwhere]).T] = unum
                            # if np.any(box != M[unum-1,br:br+H,bc:bc+H]) and np.any(row != M[unum-1,r,:]):
                            #     print('NAKED PAIR (%s) at %s: %s' % (unum, (r,c), cwhere))
                            num, unum, row, col, box = updataData()   
                        if rwhere.size == 2:
                            M[unum-1,:,c] = 0
                            if np.all((rwhere//H)*H == br):
                                M[unum-1,br:br+H,bc:bc+H] = 0
                            M[unum-1,np.array([rwhere]).T,c] = unum
                            # if np.any(box != M[unum-1,br:br+H,bc:bc+H]) and np.any(row != M[unum-1,r,:]):
                            #     print('NAKED PAIR (%s) at %s: %s' % (unum, (r,c), cwhere))
                            num, unum, row, col, box = updataData()   

                    # Pointing Pairs
                    for n in unum:
                        cwhere = np.where(row[:,n-1] == n)[0]
                        rwhere = np.where(col[:,n-1] == n)[0]
                        if np.all((cwhere//W)*W == bc): # Row Pointing Pairs
                            M[n-1,r,:] = 0
                            M[n-1,br:br+H,bc:bc+H] = 0
                            M[n-1,r,cwhere] = n
                            # if np.any(box != M[n-1,br:br+H,bc:bc+H]) or np.any(row != M[n-1,r,:]):
                            #     print('Row PP (%s) at %s' % (n, (r,list(cwhere))))
                            num, unum, row, col, box = updataData()
                        elif np.all((rwhere//H)*H == br): # Col Pointing Pairs
                            M[n-1,:,c] = 0
                            M[n-1,br:br+H,bc:bc+H] = 0
                            M[n-1,rwhere,c] = n
                            # if np.any(box != M[n-1,br:br+H,bc:bc+H]) or np.any(col != M[n-1,:,c]):
                            #     print('Col PP (%s) at %s' % (n, (list(rwhere),c)))
                            num, unum, row, col, box = updataData()
    return M

def solveSingles(board, M):
    for r in range(R):
        for c in range(C):
            cell = np.unique(M[:,r,c].T)[1:]
            if cell.size == 1: # Naked Single
                print('Solved (%s) at %s' % (cell[0], (r+1,c+1)))
                board[r,c] = cell[0]

def solve(board, shape):
    while np.count_nonzero(board) != R*C:
        M = initMarkings()
        M = updateMarkings(M)
        # printMarkings()
        solveSingles(board, M)
        printBoard()

import timeit

# print(timeit.timeit(lambda: solve(), number=2))

solve()

'''
    # rm = [list((np.where(row == n)[0]//W)*H) for n in unum]
    # rb = [np.all(rm[n] == rm[n][0]) for n in range(len(rm))]
    
    # print(rm, rb,'\n',rm[rb==True])




    # # Find Row Pointing Pairs (Only Candidates in a Row with value)
    # # Searches each row 
    # for n in range(1,H*W+1):
    #     for r in range(R):
    #         rowNums = np.where(M[n-1,r,:]==n)[0]
    #         if np.size(rowNums):
    #             colNums = (rowNums//W)*W
    #             # print(n,r, (r//H)*H,N,'\b',BC)
    #             if np.all(colNums==colNums[0]):
    #                 br, bc = [(r//H)*H, colNums[0]] 
    #                 print("RPP (%s) at %s:\n%s" % (n, (r), M[n-1,br:br+H,bc:bc+W]))
    #                 M[n-1,br:br+H,bc:bc+W] = 0
    #                 M[n-1,r,rowNums] = n
    #                 print(M[n-1,br:br+H,bc:bc+W])
                    

    # # Find Column Pointing Pairs (Only Candidates in a Column with value)
    # for n in range(1,H*W+1):
    #     for c in range(C):
    #         colNums = np.where(M[n-1,:,c]==n)[0]
    #         if np.size(colNums):
    #             rowNums = (colNums//H)*H
    #             if np.all(rowNums==rowNums[0]):
    #                 br, bc = (rowNums[0], (c//W)*W)
    #                 print("CPP (%s) at %s:\n%s" % (n, (c), M[n-1,br:br+H,bc:bc+W]))
    #                 M[n-1,br:br+H,bc:bc+W] = 0
    #                 M[n-1,colNums,c] = n
    #                 print(M[n-1,br:br+H,bc:bc+W])

    # # Find Box Pointing Pairs (Only Candidates in a Box with value, clear column or row)
    # for n in range(1,H*W+1):
    #     for r in range(0, R, H):
    #         for c in range(0, C, W):
    #             N = np.array(np.where(M[n-1,r:r+H,c:c+W] == n))
    #             if np.size(N,1) >= 2 and np.size(N,1) <= 3:
    #                 if all(N[0,:] == N[0,0]): # If all rows are equal
    #                     # print(n,(r,c), 'Row: ', M[n-1, r+N[0,0], :], '\n', M[n-1,r:r+H,c:c+W])
    #                     print("BPP (%s) at %s:\n%s" % (n, (r,c), M[n-1, r+N[0,0], :]) )
    #                     M[n-1, r+N[0,0], :] = 0
    #                     M[n-1, r+N[0], c+N[1]] = n
    #                     print(M[n-1, r+N[0,0], :])
    #                 elif all(N[1,:] == N[1,0]):  # If all columns are equal
    #                     # print(n, (r,c), 'Column: ',M[n-1, :, r+N[1,0]], '\n', M[n-1,r:r+H,c:c+W])
    #                     print("BPP (%s) at %s:\n%s" % (n, (r,c), M[n-1, :, c+N[1,0]]) )
    #                     M[n-1, :, c+N[1,0]] = 0
    #                     M[n-1, r+N[0], c+N[1]] = n 
    #                     print(M[n-1, :, c+N[1,0]])
    '''