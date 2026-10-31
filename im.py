import torch
import numpy as np
import os
import gzip
import struct
import urllib.request
import matplotlib.pyplot as plt


# ============================================================================
# ЗАГРУЗЧИК MNIST (без изменений)
# ============================================================================

def download_mnist(data_dir: str = "./mnist_data") -> None:
    os.makedirs(data_dir, exist_ok=True)
    base_url = "https://ossci-datasets.s3.amazonaws.com/mnist/"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    for filename in files:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"Скачиваю {filename}...")
            urllib.request.urlretrieve(base_url + filename, filepath)
        else:
            print(f"Файл уже есть: {filename}")


def load_images(filepath: str) -> np.ndarray:
    with gzip.open(filepath, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 2051
        image_data = f.read(num_images * rows * cols)
        images = np.frombuffer(image_data, dtype=np.uint8)
    return images.reshape(num_images, rows, cols)


def load_labels(filepath: str) -> np.ndarray:
    with gzip.open(filepath, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        assert magic == 2049
        label_data = f.read(num_labels)
    return np.frombuffer(label_data, dtype=np.uint8)


def load_mnist() -> tuple:
    data_dir = "./mnist_data"
    download_mnist(data_dir)
    x_train = load_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    y_train = load_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    x_test = load_images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = load_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))
    return x_train, y_train, x_test, y_test


# ============================================================================
# ФУНКЦИИ СЕТИ (без изменений)
# ============================================================================

def SummNeurons(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return np.dot(x, weight.T)


def ReLUFunk(s: np.ndarray) -> np.ndarray:
    return np.maximum(0, s)


def Layer(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return ReLUFunk(SummNeurons(x, weight))


def Softmax(r: np.ndarray) -> np.ndarray:
    exp_r = np.exp(r - np.max(r, axis=1, keepdims=True))
    return exp_r / np.sum(exp_r, axis=1, keepdims=True)


def LossFunk(y: np.ndarray, y_true: np.ndarray) -> float:
    batch_size = y.shape[0]
    correct_class_y = y[range(batch_size), y_true]
    losses = -np.log(correct_class_y + 1e-8)
    return float(np.mean(losses))


def Init_weights(n_in: int, n_out: int) -> np.ndarray:
    return np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)


def BackwardPass(x: np.ndarray, y_true: np.ndarray, y: np.ndarray, l1: np.ndarray, W1: np.ndarray, W2: np.ndarray) -> tuple:
    batch_size = x.shape[0]
    y2 = y.copy()
    y2[range(batch_size), y_true] -= 1
    y2 /= batch_size
    dW2 = np.dot(y2.T, l1)
    dl1 = np.dot(y2, W2)
    dz1 = dl1 * (l1 > 0)
    dW1 = np.dot(dz1.T, x)
    return dW1, dW2


def UpdateWeights(W1: np.ndarray, W2: np.ndarray, dW1: np.ndarray, dW2: np.ndarray, learning_rate: float) -> tuple:
    W1 -= learning_rate * dW1
    W2 -= learning_rate * dW2
    return W1, W2


def ForwardPass(x: np.ndarray, W1: np.ndarray, W2: np.ndarray) -> np.ndarray:
    """Полный проход через сеть, возвращает вероятности."""
    l1 = Layer(x, W1)
    s2 = SummNeurons(l1, W2)
    return Softmax(s2)


# ============================================================================
# НОВЫЕ ФУНКЦИИ ВИЗУАЛИЗАЦИИ
# ============================================================================

def VisualizePredictions(x: np.ndarray, y_true: np.ndarray, W1: np.ndarray, W2: np.ndarray, num_samples: int = 15) -> None:
    """Показывает случайные картинки с предсказаниями."""
    probs = ForwardPass(x[:num_samples], W1, W2)
    predictions = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    fig, axes = plt.subplots(3, 5, figsize=(14, 9))
    for i, ax in enumerate(axes.flat):
        img = x[i].reshape(28, 28)
        pred = predictions[i]
        true = y_true[i]
        conf = confidences[i]
        
        is_correct = pred == true
        color = 'green' if is_correct else 'red'
        
        ax.imshow(img, cmap='gray')
        ax.set_title(f"Pred: {pred} | True: {true}\n{conf:.2f}", color=color, fontsize=10)
        ax.axis('off')

    plt.suptitle("Предсказания модели (зелёный — правильно, красный — ошибка)", 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def ShowMistakes(x: np.ndarray, y_true: np.ndarray, W1: np.ndarray, W2: np.ndarray, num_mistakes: int = 10) -> None:
    """Показывает только те картинки, где сеть ошиблась."""
    probs = ForwardPass(x, W1, W2)
    predictions = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    
    wrong_indices = np.where(predictions != y_true)[0]
    
    if len(wrong_indices) == 0:
        print("Ошибок нет!")
        return
    
    wrong_indices = wrong_indices[:num_mistakes]
    
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for i, ax in enumerate(axes.flat):
        if i < len(wrong_indices):
            idx = wrong_indices[i]
            img = x[idx].reshape(28, 28)
            pred = predictions[idx]
            true = y_true[idx]
            conf = confidences[idx]
            
            ax.imshow(img, cmap='gray')
            ax.set_title(f"Pred: {pred} | True: {true}\n{conf:.2f}", color='red', fontsize=10)
            ax.axis('off')

    plt.suptitle(f"Ошибки модели ({len(wrong_indices)} из {len(x)} примеров)", 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def ShowConfidence(x: np.ndarray, y_true: np.ndarray, W1: np.ndarray, W2: np.ndarray, num_samples: int = 10) -> None:
    """Показывает уверенность модели для случайных примеров."""
    indices = np.random.choice(len(x), num_samples, replace=False)
    x_sample = x[indices]
    y_sample = y_true[indices]
    
    probs = ForwardPass(x_sample, W1, W2)
    predictions = np.argmax(probs, axis=1)
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(12, num_samples * 1.5))
    for i in range(num_samples):
        img = x_sample[i].reshape(28, 28)
        pred = predictions[i]
        true = y_sample[i]
        is_correct = pred == true
        color = 'green' if is_correct else 'red'
        
        axes[i, 0].imshow(img, cmap='gray')
        axes[i, 0].set_title(f"True: {true}", fontsize=10)
        axes[i, 0].axis('off')
        
        bars = axes[i, 1].bar(range(10), probs[i], color='lightblue')
        bars[pred].set_color(color)
        bars[true].set_edgecolor('black')
        axes[i, 1].set_ylim(0, 1)
        axes[i, 1].set_title(f"Pred: {pred}", color=color, fontsize=10)
        axes[i, 1].set_xlabel("Цифра")
        if i == 0:
            axes[i, 1].set_ylabel("Вероятность")

    plt.suptitle("Уверенность модели для каждого класса", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def ShowConfusionMatrix(x: np.ndarray, y_true: np.ndarray, W1: np.ndarray, W2: np.ndarray) -> None:
    """Матрица ошибок: сколько каких цифр сеть путает."""
    probs = ForwardPass(x, W1, W2)
    predictions = np.argmax(probs, axis=1)
    
    confusion = np.zeros((10, 10), dtype=int)
    for true, pred in zip(y_true, predictions):
        confusion[true, pred] += 1
    
    plt.figure(figsize=(8, 6))
    plt.imshow(confusion, cmap='Blues')
    plt.colorbar(label='Количество')
    plt.xlabel('Предсказанная цифра')
    plt.ylabel('Истинная цифра')
    plt.title('Матрица ошибок', fontsize=14, fontweight='bold')
    
    for i in range(10):
        for j in range(10):
            plt.text(j, i, str(confusion[i, j]), ha='center', va='center',
                     color='white' if confusion[i, j] > confusion.max() / 2 else 'black')
    
    plt.tight_layout()
    plt.show()


def VisualizeWeights(W1: np.ndarray, num_neurons: int = 16) -> None:
    """Показывает, что сеть научилась видеть."""
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        if i < num_neurons:
            weight_img = W1[i].reshape(28, 28)
            ax.imshow(weight_img, cmap='RdBu')
            ax.set_title(f"Нейрон {i}", fontsize=9)
            ax.axis('off')

    plt.suptitle("Веса первого слоя: что сеть 'научилась видеть'", 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ============================================================================

def main() -> None:
    batch_size = 10000
    input_size = 784
    hidden_size = 128
    num_classes = 10
    learning_rate = 0.1
    num_epochs = 150

    print("=" * 60)
    print("Загрузка данных MNIST...")
    print("=" * 60)
    
    x_train_raw, y_train, x_test_raw, y_test = load_mnist()
    
    x_train = x_train_raw.astype(np.float32) / 255.0
    x_train = x_train.reshape(-1, 784)
    
    x_test = x_test_raw.astype(np.float32) / 255.0
    x_test = x_test.reshape(-1, 784)

    print(f"x_train: {x_train.shape}, y_train: {y_train.shape}")
    print(f"x_test: {x_test.shape}, y_test: {y_test.shape}")

    print("\n" + "=" * 60)
    print("Инициализация весов...")
    print("=" * 60)
    W1 = Init_weights(input_size, hidden_size)
    print(f"Слой 1: W1={W1.shape}")

    W2 = Init_weights(hidden_size, num_classes)
    print(f"Слой 2: W2={W2.shape}")

    total_params = W1.size + W2.size
    print(f"Всего параметров: {total_params:,}")

    print("\n" + "=" * 60)
    print("Начало обучения...")
    print("=" * 60)

    loss_history = []

    for epoch in range(num_epochs):
        indices = np.random.permutation(len(x_train))
        x_shuffled = x_train[indices]
        y_shuffled = y_train[indices]

        epoch_loss = 0.0
        num_batches = 0

        for i in range(0, len(x_train), batch_size):
            x_batch = x_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]

            l1 = Layer(x_batch, W1)
            s2 = SummNeurons(l1, W2)
            y = Softmax(s2)

            loss = LossFunk(y, y_batch)
            epoch_loss += loss
            num_batches += 1

            dW1, dW2 = BackwardPass(x_batch, y_batch, y, l1, W1, W2)
            W1, W2 = UpdateWeights(W1, W2, dW1, dW2, learning_rate)

        avg_loss = epoch_loss / num_batches
        loss_history.append(avg_loss)

        train_acc = np.mean(np.argmax(ForwardPass(x_train[:1000], W1, W2), axis=1) == y_train[:1000])
        print(f"Эпоха {epoch + 1}/{num_epochs}: Loss = {avg_loss:.4f}, Train Acc = {train_acc * 100:.2f}%")

    print("\n" + "=" * 60)
    print("Тестирование на тестовой выборке...")
    print("=" * 60)
    
    test_probs = ForwardPass(x_test, W1, W2)
    test_predictions = np.argmax(test_probs, axis=1)
    test_acc = np.mean(test_predictions == y_test)
    print(f"Точность на тестовой выборке: {test_acc * 100:.2f}%")

    print("\n" + "=" * 60)
    print("Визуализация результатов...")
    print("=" * 60)

    # 1. График loss по эпохам
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, num_epochs + 1), loss_history, marker='o', linewidth=2, markersize=8)
    plt.xlabel('Эпоха', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Изменение функции потерь по эпохам', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 2. Предсказания на случайных картинках
    VisualizePredictions(x_test, y_test, W1, W2, num_samples=15)

    # 3. Ошибки модели
    ShowMistakes(x_test, y_test, W1, W2, num_mistakes=10)

    # 4. Уверенность предсказаний
    ShowConfidence(x_test, y_test, W1, W2, num_samples=10)

    # 5. Матрица ошибок
    ShowConfusionMatrix(x_test, y_test, W1, W2)

    # 6. Что сеть научилась видеть
    VisualizeWeights(W1, num_neurons=16)


if __name__ == "__main__":
    main()