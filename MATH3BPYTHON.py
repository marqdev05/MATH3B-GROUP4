from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_FOLDER = Path(__file__).resolve().parent

# helpers
def as_fraction(value):
    return Fraction(str(value))


def pretty(value):
    value = as_fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def to_numpy(matrix):
    return np.array([[float(value) for value in row] for row in matrix], dtype=float)


def format_matrix(matrix, split_at=None):
    lines = []
    for row in matrix:
        entries = [pretty(value) for value in row]
        if split_at is not None:
            entries.insert(split_at, "|")
        lines.append("[ " + "  ".join(entries) + " ]")
    return "\n".join(lines)


def show_matrix(title, matrix, split_at=None):
    print(f"\n{title}:")
    print(format_matrix(matrix, split_at))


def section(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


# determinant
def determinant(matrix):
    """Determinant by cofactor expansion along the first row."""
    rows = [[as_fraction(value) for value in row] for row in matrix]
    if any(len(row) != len(rows) for row in rows):
        raise ValueError("A determinant needs a square matrix.")

    def det_of(block):
        if len(block) == 1:
            return block[0][0]
        if len(block) == 2:
            return block[0][0] * block[1][1] - block[0][1] * block[1][0]
        total = Fraction(0)
        for column in range(len(block)):
            minor = [row[:column] + row[column + 1:] for row in block[1:]]
            total += (-1) ** column * block[0][column] * det_of(minor)
        return total

    return det_of(rows)


# row reduction
def reduced_row_echelon(matrix, pivot_columns=None, show_steps=False,
    display_columns=None, split_at=None):
    
    work = [[as_fraction(value) for value in row] for row in matrix]
    row_count, col_count = len(work), len(work[0])
    columns = range(col_count) if pivot_columns is None else pivot_columns
    pivots, current_row = [], 0

    def snapshot(note):
        if not show_steps:
            return
        print("    " + note)
        if display_columns is not None:
            print(format_matrix([row[:display_columns] for row in work], split_at))

    for column in columns:
        if current_row >= row_count:
            break

        pivot_row = next(
            (i for i in range(current_row, row_count) if work[i][column] != 0), None
        )
        if pivot_row is None:
            continue

        if pivot_row != current_row:
            work[current_row], work[pivot_row] = work[pivot_row], work[current_row]
            snapshot(f"swap row {current_row + 1} <-> row {pivot_row + 1}")

        pivot_value = work[current_row][column]
        if pivot_value != 1:
            work[current_row] = [value / pivot_value for value in work[current_row]]
            scale = pretty(Fraction(1) / pivot_value)
            snapshot(f"({scale}) x row {current_row + 1} -> row {current_row + 1}")

        for row_index in range(row_count):
            if row_index == current_row or work[row_index][column] == 0:
                continue
            multiplier = work[row_index][column]
            work[row_index] = [
                work[row_index][j] - multiplier * work[current_row][j]
                for j in range(col_count)
            ]
            sign = "+" if multiplier < 0 else "-"
            amount = pretty(-multiplier if multiplier < 0 else multiplier)
            snapshot(f"row {row_index + 1} -> row {row_index + 1} {sign} ({amount}) x row {current_row + 1}")

        pivots.append(column)
        current_row += 1

    return work, pivots


def find_rank(matrix):
    """Rank = number of pivot columns."""
    _, pivot_columns = reduced_row_echelon(matrix)
    return len(pivot_columns)


def find_inverse(matrix):
    """Reduce [A | I] to [I | A^-1]; refuse singular matrices."""
    size = len(matrix)
    if size != len(matrix[0]):
        raise ValueError("An inverse only exists for a square matrix.")
    augmented = [
        [as_fraction(value) for value in matrix[row]]
        + [Fraction(1 if row == col else 0) for col in range(size)]
        for row in range(size)
    ]
    reduced, pivots = reduced_row_echelon(augmented, pivot_columns=range(size))
    left_block = [row[:size] for row in reduced]
    identity = [[Fraction(1 if r == c else 0) for c in range(size)] for r in range(size)]
    if left_block != identity or len(pivots) != size:
        raise ValueError("This matrix is singular - it has no inverse.")
    return [row[size:] for row in reduced]


# graph
def draw_fitted_curve(coefficients, points):
    """Draw the parabola, the data points, and the predictions."""
    a0, a1, a2 = (float(value) for value in coefficients)
    given_x = [x for x, y in points]
    given_y = [y for x, y in points]
    right_edge = max(max(given_x), 5) + 0.4
    x_values = np.linspace(min(given_x) - 0.5, right_edge, 400)
    y_values = a2 * x_values**2 + a1 * x_values + a0

    plt.figure(figsize=(9, 5.5))
    plt.plot(x_values, y_values, color="#1565c0", lw=2.5,
             label="p(x) = 2x² - x + 3")
    plt.scatter(given_x, given_y, s=90, color="#d32f2f", zorder=5,
                label="given data points")

    predicted_x = [3, 5]
    predicted_y = [a2 * x**2 + a1 * x + a0 for x in predicted_x]
    plt.scatter(predicted_x, predicted_y, s=90, facecolors="white",
                edgecolors="#2e7d32", linewidths=2, zorder=5,
                label="values predicted by the curve")
    plt.annotate("p(3) = 18", (3, predicted_y[0]), textcoords="offset points",
                 xytext=(12, -16), color="#2e7d32")
    plt.annotate("p(5) = 48", (5, predicted_y[1]), textcoords="offset points",
                 xytext=(-78, -22), color="#2e7d32")

    plt.title("Polynomial interpolation: one parabola through three points")
    plt.xlabel("x")
    plt.ylabel("p(x)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = OUTPUT_FOLDER / "MATH3BPYTHON_GRAPH.png"
    plt.savefig(path, dpi=160)
    plt.close()
    print("Graph saved to:", path)


# main
def main():
    points = [(1, 4), (2, 9), (4, 31)]
    coefficient_matrix = [[1, x, x**2] for x, y in points]
    answer_vector = [[y] for x, y in points]

    section("THE PROBLEM")
    print("Fit p(x) = a0 + a1*x + a2*x^2 through (1,4), (2,9), (4,31).")
    print("Each row is [1, x, x^2] and the right side is y.")
    show_matrix("Coefficient matrix A", coefficient_matrix)
    show_matrix("Answer vector b", answer_vector)

    section("1. DETERMINANT")
    print("Our determinant:", determinant(coefficient_matrix))
    print("NumPy determinant:", round(float(np.linalg.det(to_numpy(coefficient_matrix)))))

    section("2. GAUSS-JORDAN ON [A | b] - EVERY ROW OPERATION")
    augmented = [row + answer_vector[i] for i, row in enumerate(coefficient_matrix)]
    show_matrix("Starting augmented matrix", augmented, split_at=3)
    reduced, pivots = reduced_row_echelon(
        augmented, show_steps=True, display_columns=4, split_at=3
    )
    show_matrix("Final RREF", reduced, split_at=3)
    coefficients = [row[-1] for row in reduced]
    print("Coefficients a0, a1, a2:", ", ".join(pretty(value) for value in coefficients))
    print("NumPy solve:", np.round(
        np.linalg.solve(to_numpy(coefficient_matrix), to_numpy(answer_vector)).ravel(), 6
    ))

    section("3. RANK, NULLITY AND THE CURVE")
    print("Pivot columns:", pivots, "-> rank =", len(pivots))
    print("Nullity = 3 - rank =", 3 - len(pivots), "(no free variables)")
    print("So the fitted curve is p(x) = 2x² - x + 3.")

    section("4. INVERSE FROM [A | I] (same row operations)")
    our_inverse = find_inverse(coefficient_matrix)
    show_matrix("A inverse - exact fractions", our_inverse)
    print("NumPy inverse (rounded):")
    print(np.round(np.linalg.inv(to_numpy(coefficient_matrix)), 6))
    identity_check = np.round(to_numpy(coefficient_matrix) @ to_numpy(our_inverse), 10)
    identity_check[np.abs(identity_check) < 1e-10] = 0
    print("A x A inverse (checked against the identity):")
    print(identity_check)

    section("5. CRAMER'S RULE")
    base = determinant(coefficient_matrix)
    for column in range(3):
        changed = [row[:] for row in coefficient_matrix]
        for row_index in range(3):
            changed[row_index][column] = answer_vector[row_index][0]
        top = determinant(changed)
        print(f"x{column + 1} = det(A{column + 1})/det(A) = {top}/{base} = {pretty(top / base)}")

    section("6. CHECK THE FITTED CURVE")
    a0, a1, a2 = coefficients
    for x, y in points:
        print(f"p({x}) = {pretty(a2*x**2 + a1*x + a0)}  (data says {y})")
    print(f"p(5) = {pretty(a2*25 + a1*5 + a0)}  (prediction beyond the data)")

    section("7. SINGULAR CASE - POINTS (1,4), (1,5), (2,9)")
    bad_matrix = [[1, 1, 1], [1, 1, 1], [1, 2, 4]]
    print("Two points have the same x = 1, so two rows are identical.")
    print("Determinant:", determinant(bad_matrix), " Rank:", find_rank(bad_matrix))
    try:
        find_inverse(bad_matrix)
    except ValueError as problem:
        print("Inverse check:", problem)

    section("8. GRAPH")
    draw_fitted_curve(coefficients, points)


if __name__ == "__main__":
    main()