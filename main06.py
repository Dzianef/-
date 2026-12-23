def input_text() -> str:
    return input("Введите строку\n")


def get_longest_words(text: str) -> str:
    words = text.split()
    if not words:
        return ""
    max_len = 0
    result = []
    for word in words:
        if len(word) > max_len:
            max_len = len(word)
            result = [word]
        elif len(word) == max_len:
            result.append(word)
    return "; ".join(result)


def is_palindrome(word: str) -> bool:
    return word == word[::-1]


def get_palindromes_sorted(text: str) -> str:
    words = text.split()
    palindromes = []
    for word in words:
        if is_palindrome(word):
            palindromes.append(word)
    palindromes.sort(key=len)
    return " ".join(palindromes)


def main() -> None:
    text = input_text()
    result1 = get_longest_words(text)
    print(result1)
    result = get_palindromes_sorted(text)
    print(result)


if __name__ == "__main__":
    main()
