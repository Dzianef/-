import random


def input_size_array(max_size: int) -> int:
    n = int(input("Введите размер\n"))
    check_size_array(n, max_size)
    return n


def check_size_array(n: int, max_size: int) -> None:
    if not (0 < n <= max_size):
        raise ValueError("Размер массива должен быть больше 0 и меньше/равен 100")


def check_choice(choice: int) -> None:
    if choice not in (1, 2):
        raise ValueError("Введите 1 или 2")


def rand_fill(array: list[int], n: int) -> None:
    min_val = int(input("Нижняя граница\n"))
    max_val = int(input("Верхняя граница\n"))
    if min_val > max_val:
        raise ValueError("Нижняя граница должна быть меньше верхней")
    for i in range(n):
        array[i] = random.randint(min_val, max_val)


def keyboard_fill(array: list[int], n: int) -> None:
    for i in range(n):
        array[i] = int(input("Введите элемент массива"))


def sum_of_not_even(array: list[int], n: int) -> int:
    summ = 0
    for i in range(0, n, 2):
        summ += array[i]
    return summ


def multiply_segment(array: list[int], n: int) -> int | None:
    multiply = 1
    first_pos = -1
    last_pos = -1
    for i in range(n):
        if array[i] > 0:
            first_pos = i
            break
    for i in range(n - 1, -1, -1):
        if array[i] > 0:
            last_pos = i
            break
    if first_pos == -1 or last_pos == -1 or last_pos - first_pos <= 1:
        return None
    for i in range(first_pos + 1, last_pos):
        multiply *= array[i]
    return multiply


def input_threshold() -> int:
    return int(input("Введите число\n"))


def compress_delete_below(array: list[int], n: int, threshold: int) -> None:
    index = 0
    for i in range(n):
        if abs(array[i]) <= threshold:
            array[index] = array[i]
            index += 1
    for i in range(index, n):
        array[i] = 0


def max_element_by_freq(array: list[int], n: int) -> int | None:
    for k in range(1, n + 1):
        max_val = None
        found = False
        i = 0
        while i < n:
            count = 0
            for j in range(n):
                if array[j] == array[i]:
                    count += 1
            if count == k:
                if max_val is None or array[i] > max_val:
                    max_val = array[i]
                found = True
            i += 1
        if found:
            return max_val
    return None


def sum_betwen_zeroes(array: list[int], n: int) -> int | None:
    first_zero = -1
    last_zero = -1
    for i in range(n):
        if array[i] == 0:
            if first_zero == -1:
                first_zero = i
            last_zero = i
    if first_zero == -1 or first_zero == last_zero:
        return None
    summ = 0
    for i in range(first_zero + 1, last_zero):
        summ += array[i]
    return summ


def rearrange_array(array: list[int], n: int) -> None:
    for i in range(n):
        if array[i] < 0:
            idx = -1
            for j in range(i + 1, n):
                if array[j] >= 0:
                    idx = j
                    break
            if idx != -1:
                temp = array[idx]
                for j in range(idx, i, -1):
                    array[j] = array[j - 1]
                array[i] = temp


def main() -> None:
    max_size = 100
    arr = [0] * max_size
    n = input_size_array(max_size)
    choice = int(input("Заполнение:\n 1) самостоятельно;\n 2) рандом\n"))
    check_choice(choice)
    if choice == 1:
        keyboard_fill(arr, n)
    if choice == 2:
        rand_fill(arr, n)
    print(arr)
    summ = sum_of_not_even(arr, n)
    print(summ)
    mult = multiply_segment(arr, n)
    if mult is None:
        print("Нет двух положительных элементов с числами между ними")
    else:
        print(mult)
    maximum = max_element_by_freq(arr, n)
    print(maximum)
    sum_between = sum_betwen_zeroes(arr, n)
    if sum_between is None:
        print("Нет двух нулевых элементов")
    else:
        print(sum_between)
    thershold = input_threshold()
    compress_delete_below(arr, n, thershold)
    print(arr)
    rearrange_array(arr, n)
    print(arr)


if __name__ == "__main__":
    main()
