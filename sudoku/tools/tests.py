import json
from pathlib import Path
from sudoku.sudoku import Sudoku

def test_all_boards():
    boards_path = Path(__file__).parent / "boards.json"
    all_boards = json.loads(boards_path.read_text())

    total_duration = 0

    for name, board in all_boards.items():
        success, ms, steps = test_board(name, board)
        total_duration += ms

    print(f"\ntotal duration: {total_duration:.1f} ms")


def test_board(name, board):
    sudoku = Sudoku.from_records(board)
    success, ms, techniques_used, steps_taken = sudoku.solve()

    assert success, f"{name} failed"
    print(f"{name:<20} {ms:>8.1f} ms  {steps_taken:>4} steps")

    return success, ms, steps_taken


if __name__ == '__main__':
    test_all_boards()