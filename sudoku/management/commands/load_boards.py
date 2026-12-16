import json
from pathlib import Path

from django.core.management.base import BaseCommand
from sudoku.models import SudokuRecord


class Command(BaseCommand):
    help = "Load boards from boards.json into SudokuRecord"

    def handle(self, *args, **options):
        boards_path = Path(__file__).resolve().parent.parent.parent / "boards.json"

        print(boards_path)

        data = json.loads(boards_path.read_text())

        created = 0
        updated = 0

        for name, board in data.items():
            obj, was_created = SudokuRecord.objects.update_or_create(
                name=name,
                defaults={"board": board},
            )
            if was_created:
                created += 1
            else:
                updated += 1

        self.stdout.write(
            self.style.SUCCESS(
                f"Done. Created: {created}, Updated: {updated}"
            )
        )