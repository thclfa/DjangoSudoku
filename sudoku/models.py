from django.db import models
from .sudoku import Sudoku, Difficulty


class SudokuRecord(models.Model):
    name = models.CharField(max_length=100, unique=True)
    board = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)
    difficulty = models.IntegerField(default=0, choices=Difficulty)

    def to_sudoku(self):
        return Sudoku.from_records(self.board)

    def to_json(self):
        return self.to_sudoku().to_json()

    @classmethod
    def from_sudoku(cls, name, sudoku: Sudoku, difficulty=Difficulty.EASY):
        return cls(
            name=name,
            board=sudoku.board.values.tolist(),
            difficulty=difficulty
        )

    def __str__(self):
        return self.name
