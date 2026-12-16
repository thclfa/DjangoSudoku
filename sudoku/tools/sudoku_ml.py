import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

from sudoku.core.sudoku import SudokuGame, SudokuGameML


def generate_sudoku_data(num_samples=1000):
    data = []
    np.random.seed(0)
    for _ in range(num_samples):
        # Randomly generate number of empty cells between 10 and 70
        empty_cells = np.random.randint(10, 71)

        # Assume 'naked_singles' is more effective with fewer empty cells
        # 'hidden_singles' becomes more effective as the puzzle progresses (fewer empty cells)
        if empty_cells > 45:
            effective_technique = 'naked_singles'
        else:
            effective_technique = 'hidden_singles'

        # Add to dataset
        data.append([empty_cells, effective_technique])

    return pd.DataFrame(data, columns=['empty_cells', 'technique_used'])


def train():
    # Generate and prepare the data
    df = generate_sudoku_data()
    le = LabelEncoder()
    df['technique_used'] = le.fit_transform(df['technique_used'])

    # Split the data
    X = df[['empty_cells']]  # Features
    y = df['technique_used']  # Target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train the model
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%")

    # Define a function to use the model for predictions
    def predict_technique(empty_cells):
        technique_index = model.predict([[empty_cells]])
        return le.inverse_transform(technique_index)[0]

    # Test the prediction function
    example_empty_cells = 30
    predicted_technique = predict_technique(example_empty_cells)
    print(f"Predicted technique for {example_empty_cells} empty cells: {predicted_technique}")

    return model, le


def main(model, le):
    # Assuming 'model' and 'le' are already trained and loaded
    initial_board = [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9]
    ]
    game = SudokuGameML(initial_board, model, le)
    game.play()
    for state, technique in game.history:
        print(f"Applied {technique}:")
        print(state)

if __name__ == "__main__":
    train()

