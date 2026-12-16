from playwright.sync_api import sync_playwright
import re
import pandas as pd
import sudoku as su
import sudoku_boards as sb


def extract_number(text):
    # Use a regular expression to find the first occurrence of a number in the text
    match = re.search(r'\d+', text)
    if match:
        return int(match.group(0))
    return None


def extract_cells(page):
    grid_cells = page.query_selector_all("""#grid > .gridCell""")

    results = []

    for cell in grid_cells:
        value_container = cell.query_selector(".gridCellValue")
        candidates_container = cell.query_selector(".gridCellCandidateContainer")
        candidate_elements = candidates_container.query_selector_all(".gridCellCandidate")

        cell_id = extract_number(cell.get_attribute("id"))
        value = extract_number(value_container.text_content())
        candidates = [int(c.get_attribute("data-content")) for c in candidate_elements if c.text_content()]

        results.append({
            "cell_id": cell_id,
            "value": value,
            "candidates": candidates
        })

    return results


def get_sample_count(page):
    # Find number of samples
    number_samples_text = page.query_selector("""//*[@id='functionArea']/div[29]""").text_content()
    number_samples = extract_number(number_samples_text)

    return number_samples

def load_sample(page, sample=2):
    samples_button = page.query_selector("#EVENT_SAMPLES")
    samples_button.click()

    page.query_selector("#SELECTED_PUZZLE_ID").fill(str(sample))
    page.query_selector("#EVENT_SELECT_PUZZLE_BY_ID").click()


def populate_board(page, board):
    clear_button = page.query_selector("""#EVENT_CLEAR""")
    clear_button.click()

    grid_cells = page.query_selector_all("""#grid > .gridCell""")

    sudoku = su.Sudoku.from_records(board)
    json = sudoku.to_json()

    print(sudoku.flattened())

    for k, v in json['board'].items():
        cell = grid_cells[k]
        cell.click()

        if isinstance(v, int):
            cell.press(str(v))
        else:
            candidate_elements = cell.query_selector_all(".gridCellCandidate")

            for candidate in v:
                candidate_elements[candidate-1].click()


def run(playwright):
    browser = playwright.chromium.launch(headless=False)
    page = browser.new_page()
    url = "https://www.sudoku-solutions.com/"

    # Navigate to your page
    page.goto(url)

    number_samples = get_sample_count(page)

    load_sample(page, 100)

    # populate_board(page, sb.xy_wing_board)

    input("Press Enter to close the browser...")

    browser.close()
    return []


with sync_playwright() as playwright:
    pd.set_option('display.max_rows', None)  # or specify a number larger than your DataFrame's row count
    pd.set_option('display.max_columns', None)  # or the number of columns you have
    pd.set_option('display.width', None)  # Adjusts the width of your terminal to ensure complete columns are displayed
    pd.set_option('display.max_colwidth', None)  # Display full content of each field

    data = run(playwright)
    for item in data:
        print(item)
