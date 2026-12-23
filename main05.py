import math


def input_xy() -> tuple[float, float]:
    x = float(input("Введите координату x\n"))
    y = float(input("Введите координату y\n"))
    return x, y


def check_xy_area(coords: tuple[float, float]) -> bool:
    circle = coords[0] ** 2 + coords[1] ** 2
    cos = math.cos(2 * coords[0])
    line = -coords[0] + 3
    parabola = coords[0] ** 2 + coords[0] * 2 - math.sqrt(15)
    if circle >= 15:
        return False
    if coords[1] < parabola and coords[1] >= cos and coords[1] >= line:
        return True
    if coords[1] < cos and coords[1] < 0 and coords[1] >= parabola:
        return True
    if coords[1] < cos and coords[1] > 0 and coords[1] >= parabola and coords[0] < -2:
        return True
    return False


def main() -> None:
    coord = input_xy()
    if check_xy_area(coord):
        print("Точка находится в зоне\n")
    else:
        print("Точка находится не в зоне\n")


if __name__ == "__main__":
    main()
