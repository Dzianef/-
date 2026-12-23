import random


def get_matrix_size() -> tuple[int, int]:
    rows = int(input("Введите количество строк\n"))
    cols = int(input("Введите количество столбцов\n"))
    return rows, cols


def check_choice(choice: int) -> None:
    if choice not in (1, 2):
        raise ValueError("Введите 1 или 2")


def rand_fill(rows: int, cols: int) -> list[list[int]]:
    min_val = int(input("Нижняя граница\n"))
    max_val = int(input("Верхняя граница\n"))
    if min_val > max_val:
        raise ValueError("Нижняя граница должна быть меньше верхней")
    matrix = []
    for i in range(rows):
        row = [random.randint(min_val, max_val) for i in range(cols)]
        matrix.append(row)
    return matrix


def keyboard_fill(rows: int, cols: int) -> list[list[int]]:
    matrix = []
    for i in range(rows):
        row = []
        for j in range(cols):
            val = int(input())
            row.append(val)
        matrix.append(row)
    return matrix


def print_matrix(matrix: list[list[int]]) -> None:
    for row in matrix:
        print(*row)


def sum_columns_without_zeros(matrix: list[list[int]]) -> list[int] | None:
    rows = len(matrix)
    cols = len(matrix[0])
    summ = []
    for j in range(cols):
        has_zero = False
        column_sum = 0
        for i in range(rows):
            if matrix[i][j] == 0:
                has_zero = True
                break
            column_sum += matrix[i][j]
        if not has_zero:
            summ.append(column_sum)
    return summ if summ else None


def reverse_rows(matrix: list[list[int]]) -> list[list[int]]:
    rows = len(matrix)
    for i in range(rows // 2):
        matrix[i], matrix[rows - 1 - i] = matrix[rows - 1 - i], matrix[i]
    return matrix


def multiply_rows_without_positives(matrix: list[list[int]]) -> list[int] | None:
    rows = len(matrix)
    cols = len(matrix[0])
    result = []
    for i in range(rows):
        has_positive = False
        temp = 1
        for j in range(cols):
            if matrix[i][j] > 0:
                has_positive = True
                break
            temp *= matrix[i][j]
        if not has_positive:
            result.append(temp)
    return result if result else None


def move_min_positive_right(matrix: list[list[int]]) -> bool:
    rows = len(matrix)
    cols = len(matrix[0])
    min_pos = None
    min_i, min_j = -1, -1
    for i in range(rows):
        for j in range(cols):
            val = matrix[i][j]
            if val > 0:
                if min_pos is None or val < min_pos:
                    min_pos = val
                    min_i, min_j = i, j
    if min_pos is None:
        return False
    if min_i != rows - 1:
        matrix[min_i], matrix[rows - 1] = matrix[rows - 1], matrix[min_i]
    if min_j != cols - 1:
        for i in range(rows):
            matrix[i][min_j], matrix[i][cols - 1] = matrix[i][cols - 1], matrix[i][min_j]
    return True


def main() -> None:
    rows, cols = get_matrix_size()
    choice = int(input("Заполнение:\n 1) самостоятельно\n 2) рандом\n"))
    check_choice(choice)
    if choice == 1:
        matrix = keyboard_fill(rows, cols)
    else:
        matrix = rand_fill(rows, cols)
    print_matrix(matrix)
    summ = sum_columns_without_zeros(matrix)
    if summ is None:
        print("Все столбцы содержат хотя бы один ноль\n")
    else:
        print(summ)
    reverse_rows(matrix)
    print_matrix(matrix)
    mult_result = multiply_rows_without_positives(matrix)
    if mult_result is None:
        print("Все строки содержат хотя бы один положительный элемент\n")
    else:
        print(mult_result)
    result = move_min_positive_right(matrix)
    if not result:
        print("В матрице нет положительных элементов\n")
    else:
        print("Матрица после перемещения положительного в угол\n")
        print_matrix(matrix)


if __name__ == "__main__":
    main()
