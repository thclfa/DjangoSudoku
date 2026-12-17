# Django Sudoku Solver

A small Django application that provides a web interface for a heuristic Sudoku solver.

The solver was developed iteratively over several years, starting from simple experiments and evolving into a more structured implementation that uses candidate tracking, constraint propagation, and multiple solving techniques. This repository contains the current version integrated into a Django project with a browser-based board.

## Features

- Interactive Sudoku board in the browser
- Load and display puzzles
- Heuristic solver with multiple techniques
- Visual feedback for values and candidate markings

## Solver

The core solver lives in the `sudoku` app. It maintains possible candidates for each cell and applies a series of logical techniques to reduce them, rather than relying solely on brute-force search.

Earlier versions of the solver (from simple backtracking experiments through more advanced constraint-based approaches) are not included here. The version in this repository is the one currently wired into the Django application.

## Running locally

```bash
pip install -r requirements.txt
python manage.py makemigrations
python manage.py migrate
python manage.py load_boards  # loads boards.json into the database
python manage.py runserver
```

Then go to http://127.0.0.1:8000/

## Notes

This is a personal project focused on the solver logic and a minimal Django integration. 
It is not intended as a full production application.
