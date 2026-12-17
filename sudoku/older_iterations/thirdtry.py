import numpy as np

class Sudoku:
    def __init__(self, board, shape):
        self.loadBoard(board, shape)

    def loadBoard(self, board, shape):
        self.board = board.copy()
        self.size = board.shape
        self.R, self.C = board.shape
        self.shape = shape
        self.H, self.W = shape
        self.numbers = range(1,np.prod(shape)+1)
        self.markings = np.zeros((np.prod(shape),self.R,self.C), int)
        self.numbox = np.prod(self.shape)
        self.numsquare = np.prod(self.size)

    def __getitem__(self, key): return self.board[key]
    def __setitem__(self, key, value): self.board[key] = value
    def __str__(self):
        # https://stackoverflow.com/questions/70007178/printing-a-sudoku-board-in-a-specific-format
        def expandLine(line):
            return line[0] + line[5:9].join([line[1:5]*(self.H-1)]*self.H) + line[9:13]
                            #0123456789abc
        line0  = expandLine("╔═══╤═══╦═══╗")
        line1  = expandLine("║ . │ . ║ . ║")
        line2  = expandLine("╟───┼───╫───╢")
        line3  = expandLine("╠═══╪═══╬═══╣")
        line4  = expandLine("╚═══╧═══╩═══╝")
        symbol = ' 123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-'
        nums = [ [""]+[symbol[n] for n in R] for R in self.board]
        
        string = line0 + '\n'

        for r in range(1,self.R+1):
            string += "".join(n+s for n,s in zip(nums[r-1],line1.split("."))) + '\n'
            string += [line2,line3,line4][(r%self.R==0)+(r%self.H==0)] + '\n'
        
        return string

    def solveSingles(self):
        for r in range(self.R):
            for c in range(self.C):
                cell = np.unique(self.markings[:,r,c].T)[1:]
                if cell.size == 1: # Naked Single
                    print('Solved (%s) at %s' % (cell[0], (r+1,c+1)))
                    self[r,c] = cell[0]

    def solve(self):
        while np.count_nonzero(self.board) != self.numsquare:
            self.initMarkings()
            self.updateMarkings()
            # printMarkings()
            self.solveSingles()
            print(self)

    def initMarkings(self):
        '''
        Initializes the Markings based by searching for singles
        '''
        self.markings = np.zeros((self.numbox,self.R,self.C), int)

        for n in self.numbers:
            for r in range(self.R):
                for c in range(self.C):
                    if self.board[r,c] == 0:
                        br, bc = ((r//self.H) * self.H, (c//self.W) * self.W)
                        if all(n not in i for i in (self[r,:], self[:,c], self[br:br+self.H,bc:bc+self.W])):
                            self.markings[n-1,r,c] = n

    def updateMarkings(self):
        def updataData():
            num = self.markings[:,r,c].T
            unum = np.unique(num)[1:]
            row = self.markings[:,r,:].T
            col = self.markings[:,:,c].T
            box = self.markings[:,br:br+self.H,bc:bc+self.W].reshape(self.numbox,self.numbox).T   
            return num, unum, row, col, box

        # Update the markings loop, runs 5 times because idk how to figure out how many times it should actually
        # run for lmao
        for _ in range(5):
            for r in range(self.R):
                for c in range(self.C):
                    br,bc = ((r//self.H)*self.H, (c//self.W)*self.W)
                    num, unum, row, col, box = updataData()

                    # Hidden Singles
                    if unum.size != 0:
                        where = np.where(np.count_nonzero(np.hstack((row, col, box))[:,unum-1], axis=0) == 1)[0]
                        if where.size > 0:
                            n = unum[where]
                            # print((r,c), where, n, np.hstack((row, col, box))[:,unum-1])
                            self.markings[n-1,:,c] = 0
                            self.markings[n-1,r,:] = 0
                            self.markings[n-1,br:br+self.H,bc:bc+self.W] = 0
                            self.markings[n-1,r,c] = n
                            num, unum, row, col, box = updataData()
                    
                    if unum.size >= 2:
                        # Naked Pairs
                        if unum.size == 2:
                            cwhere = np.where( (row == num).all(axis=1) )[0]
                            rwhere = np.where( (col == num).all(axis=1) )[0]
                            if cwhere.size == 2:
                                self.markings[unum-1,r,:] = 0
                                if np.all((cwhere//self.W)*self.W == bc):
                                    self.markings[unum-1,br:br+self.H,bc:bc+self.H] = 0
                                self.markings[unum-1,r,np.array([cwhere]).T] = unum
                                # if np.any(box != M[unum-1,br:br+H,bc:bc+H]) and np.any(row != M[unum-1,r,:]):
                                #     print('NAKED PAIR (%s) at %s: %s' % (unum, (r,c), cwhere))
                                num, unum, row, col, box = updataData()   
                            if rwhere.size == 2:
                                self.markings[unum-1,:,c] = 0
                                if np.all((rwhere//self.H)*self.H == br):
                                    self.markings[unum-1,br:br+self.H,bc:bc+self.H] = 0
                                self.markings[unum-1,np.array([rwhere]).T,c] = unum
                                # if np.any(box != M[unum-1,br:br+H,bc:bc+H]) and np.any(row != M[unum-1,r,:]):
                                #     print('NAKED PAIR (%s) at %s: %s' % (unum, (r,c), cwhere))
                                num, unum, row, col, box = updataData()   

                        # Pointing Pairs
                        for n in unum:
                            cwhere = np.where(row[:,n-1] == n)[0]
                            rwhere = np.where(col[:,n-1] == n)[0]
                            if np.all((cwhere//self.W)*self.W == bc): # Row Pointing Pairs
                                self.markings[n-1,r,:] = 0
                                self.markings[n-1,br:br+self.H,bc:bc+self.H] = 0
                                self.markings[n-1,r,cwhere] = n
                                # if np.any(box != M[n-1,br:br+H,bc:bc+H]) or np.any(row != M[n-1,r,:]):
                                #     print('Row PP (%s) at %s' % (n, (r,list(cwhere))))
                                num, unum, row, col, box = updataData()
                            elif np.all((rwhere//self.H)*self.H == br): # Col Pointing Pairs
                                self.markings[n-1,:,c] = 0
                                self.markings[n-1,br:br+self.H,bc:bc+self.H] = 0
                                self.markings[n-1,rwhere,c] = n
                                # if np.any(box != M[n-1,br:br+H,bc:bc+H]) or np.any(col != M[n-1,:,c]):
                                #     print('Col PP (%s) at %s' % (n, (list(rwhere),c)))
                                num, unum, row, col, box = updataData()

    def printMarkings(self):
        def expandLine(line):
            return line[0] + line[9:17].join([line[1:9]*(self.W-1)]*self.W) + line[17:25]
                            #0123456789abcdefghijklmno
        line0  = expandLine("╔═══════╤═══════╦═══════╗")
        line1  = expandLine("║ . . . │ . . . ║ . . . ║")
        line2  = expandLine("╟───────┼───────╫───────╢")
        line3  = expandLine("╠═══════╪═══════╬═══════╣")
        line4  = expandLine("╚═══════╧═══════╩═══════╝")

        print(line0)
        for r in range(1,self.R+1):
            n1 = [""] + list(np.array([[str(n if n != 0 else ' ') for n in self.markings[0:3,r-1,c]] for c in range(C)]).flatten())
            n2 = [""] + list(np.array([[str(n if n != 0 else ' ') for n in self.markings[3:6,r-1,c]] for c in range(C)]).flatten())
            n3 = [""] + list(np.array([[str(n if n != 0 else ' ') for n in self.markings[6:9,r-1,c]] for c in range(C)]).flatten())
            print("".join(n+s for n,s in zip(n1,line1.split("."))))
            print("".join(n+s for n,s in zip(n2,line1.split("."))))
            print("".join(n+s for n,s in zip(n3,line1.split("."))))
            print([line2,line3,line4][(r%self.R==0)+(r%self.H==0)])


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

sudoku = Sudoku(BOARD,(3,3))
print(sudoku)
sudoku.solve()
