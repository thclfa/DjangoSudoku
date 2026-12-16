import json

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST, require_GET

from .sudoku import Sudoku
from .models import SudokuRecord


def home(request):
    record = SudokuRecord.objects.first()

    board = record.to_sudoku()
    board_json = board.to_json()

    return render(request, 'sudoku/home.html', {'board_json': board_json, 'board': board})


@require_POST
def solve(request):
    try:
        board_json = json.loads(request.body.decode('utf-8'))
        sudoku = Sudoku.from_json(board_json)
        sudoku.solve()

        json_data = sudoku.to_json()

        return JsonResponse({'status': 'success', 'data': json_data}, status=200)
    except json.JSONDecodeError:
        return JsonResponse({'status': 'error', 'message': 'Invalid JSON'}, status=400)


@require_POST
def hint(request):
    try:
        board_json = json.loads(request.body.decode('utf-8'))
        sudoku = Sudoku.from_json(board_json)
        sudoku.hint()

        json_data = sudoku.to_json()

        return JsonResponse({'status': 'success', 'data': json_data}, status=200)
    except json.JSONDecodeError:
        return JsonResponse({'status': 'error', 'message': 'Invalid JSON'}, status=400)


@require_GET
def get(request):
    board_id = request.GET.get('id')
    if board_id:
        record = SudokuRecord.objects.filter(id=board_id).first()
    else:
        record = SudokuRecord.objects.first()

    if not record:
        return JsonResponse({'status': 'error', 'message': 'Puzzle not found'}, status=404)

    return JsonResponse({'status': 'success', 'data': record.to_json()})


@require_GET
def list_puzzles(request):
    puzzles = SudokuRecord.objects.all().values('id', 'name')
    return JsonResponse({'status': 'success', 'data': list(puzzles)})
