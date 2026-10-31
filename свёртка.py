import numpy as np
import matplotlib.pyplot as plt
import os
import gzip
import struct
import urllib.request
import time


# ============================================================================
# ЗАГРУЗЧИК MNIST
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
            print(f"  Скачиваю {filename}...")
            urllib.request.urlretrieve(base_url + filename, filepath)
        else:
            print(f"  Файл уже есть: {filename}")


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
# СВЁРТКА
# ============================================================================

def Conv2D(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    H, W = x.shape
    k = kernel.shape[0]
    out_H = H - k + 1
    out_W = W - k + 1
    z = np.zeros((out_H, out_W))
    for i in range(out_H):
        for j in range(out_W):
            patch = x[i:i+k, j:j+k]
            z[i, j] = np.sum(patch * kernel)
    return z


def ConvLayer(x: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    H, W = x.shape
    num_filters, k, _ = kernels.shape
    out_H = H - k + 1
    out_W = W - k + 1
    out = np.zeros((out_H, out_W, num_filters))
    for f in range(num_filters):
        out[:, :, f] = Conv2D(x, kernels[f])
    return out


def ReLUFunk(s: np.ndarray) -> np.ndarray:
    return np.maximum(0, s)


def ConvLayerReLU(x: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    z = ConvLayer(x, kernels)
    return ReLUFunk(z)


def Init_conv_weights(num_filters: int, kernel_size: int) -> np.ndarray:
    num_inputs = kernel_size * kernel_size
    kernels = np.random.randn(num_filters, kernel_size, kernel_size) * np.sqrt(2.0 / num_inputs)
    return kernels


# ============================================================================
# ИНФОРМАЦИОННЫЕ ФУНКЦИИ
# ============================================================================

def PrintConvInfo(x: np.ndarray, kernels: np.ndarray, out: np.ndarray, layer_name: str) -> None:
    """Печатает подробную информацию о свёрточном слое."""
    H, W = x.shape
    num_filters, k, _ = kernels.shape
    out_H, out_W = out.shape[0], out.shape[1]
    
    print(f"\n  [{layer_name}]")
    print(f"  Вход:            {x.shape}  (картинка {H}x{W})")
    print(f"  Ядро:            {k}x{k}, фильтров: {num_filters}")
    print(f"  Выход:           {out.shape}  (картинка {out_H}x{out_W}x{num_filters})")
    print(f"  Параметры:       {num_filters * k * k}")
    print(f"  Пикселей на входе:  {H * W}")
    print(f"  Пикселей на выходе: {out_H * out_W * num_filters}")
    
    receptive_field = k * k
    print(f"  Каждый нейрон видит: {receptive_field} пикселей (окно {k}x{k})")


def PrintStats(z: np.ndarray, name: str) -> None:
    """Печатает статистику значений."""
    print(f"\n  Статистика [{name}]:")
    print(f"    Минимум:    {z.min():.4f}")
    print(f"    Максимум:   {z.max():.4f}")
    print(f"    Среднее:    {z.mean():.4f}")
    print(f"    Доля нулей: {(z == 0).mean() * 100:.1f}%")


def PrintComparison(x: np.ndarray, kernels: np.ndarray) -> None:
    """Сравнивает свёртку с полносвязным слоем."""
    H, W = x.shape
    num_filters, k, _ = kernels.shape
    
    conv_params = num_filters * k * k
    
    out_H = H - k + 1
    out_W = W - k + 1
    fc_params = (H * W) * (out_H * out_W * num_filters)
    
    print(f"\n  Сравнение с полносвязным слоем:")
    print(f"    Свёрточный слой: {conv_params} параметров")
    print(f"    Полносвязный:    {fc_params:,} параметров")
    print(f"    Выигрыш:         {fc_params / conv_params:,.0f}x")


# ============================================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================================

def VisualizeConvDetailed(x: np.ndarray, kernels: np.ndarray, out_before: np.ndarray, out_after: np.ndarray) -> None:
    """Подробная визуализация свёртки."""
    num_filters = kernels.shape[0]
    num_show = min(4, num_filters)
    
    fig, axes = plt.subplots(4, num_show + 1, figsize=(3 * (num_show + 1), 12))
    
    axes[0, 0].imshow(x, cmap='gray')
    axes[0, 0].set_title("Вход", fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')
    
    for row in range(1, 4):
        axes[row, 0].axis('off')
    
    for f in range(num_show):
        axes[0, f + 1].imshow(kernels[f], cmap='RdBu')
        axes[0, f + 1].set_title(f"Ядро {f}", fontsize=11, fontweight='bold')
        axes[0, f + 1].axis('off')
        
        im1 = axes[1, f + 1].imshow(out_before[:, :, f], cmap='viridis')
        axes[1, f + 1].set_title(f"Свёртка {f}", fontsize=10)
        axes[1, f + 1].axis('off')
        plt.colorbar(im1, ax=axes[1, f + 1], fraction=0.046)
        
        im2 = axes[2, f + 1].imshow(out_after[:, :, f], cmap='viridis')
        axes[2, f + 1].set_title(f"ReLU {f}", fontsize=10)
        axes[2, f + 1].axis('off')
        plt.colorbar(im2, ax=axes[2, f + 1], fraction=0.046)
        
        axes[3, f + 1].hist(out_after[:, :, f].flatten(), bins=20, color='steelblue', edgecolor='black')
        axes[3, f + 1].set_title(f"Гистограмма {f}", fontsize=10)
        axes[3, f + 1].set_xlabel("Значение")
        axes[3, f + 1].set_ylabel("Частота")
    
    axes[1, 0].set_ylabel("Свёртка", fontsize=12, fontweight='bold')
    axes[2, 0].set_ylabel("После ReLU", fontsize=12, fontweight='bold')
    axes[3, 0].set_ylabel("Распределение", fontsize=12, fontweight='bold')
    
    plt.suptitle("Свёрточный слой: подробный разбор", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def VisualizeMultipleImages(x_train: np.ndarray, kernels: np.ndarray, num_images: int = 4) -> None:
    """Показывает свёртку на нескольких картинках."""
    num_filters = kernels.shape[0]
    
    fig, axes = plt.subplots(num_images, num_filters + 1, figsize=(3 * (num_filters + 1), 3 * num_images))
    
    for img_idx in range(num_images):
        x = x_train[img_idx]
        out = ConvLayerReLU(x, kernels)
        
        axes[img_idx, 0].imshow(x, cmap='gray')
        axes[img_idx, 0].set_title(f"Вход {img_idx}", fontsize=10)
        axes[img_idx, 0].axis('off')
        
        for f in range(num_filters):
            axes[img_idx, f + 1].imshow(out[:, :, f], cmap='viridis')
            if img_idx == 0:
                axes[img_idx, f + 1].set_title(f"Фильтр {f}", fontsize=10)
            axes[img_idx, f + 1].axis('off')
    
    plt.suptitle("Свёртка на разных картинках", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ============================================================================

def main() -> None:
    print("=" * 70)
    print("ЗАГРУЗКА ДАННЫХ")
    print("=" * 70)
    x_train_raw, y_train, x_test_raw, y_test = load_mnist()
    x_train = x_train_raw.astype(np.float32) / 255.0
    x_test = x_test_raw.astype(np.float32) / 255.0
    
    print(f"\n  Тренировочные данные: {x_train.shape}")
    print(f"  Тестовые данные:      {x_test.shape}")
    print(f"  Метки:                {np.unique(y_train)}")
    
    print("\n" + "=" * 70)
    print("ТЕСТ НА ПРОСТОЙ КАРТИНКЕ")
    print("=" * 70)
    
    x_simple = np.array([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.float32)
    
    print(f"\n  Простая картинка: {x_simple.shape}")
    print("  (вертикальная полоса в центре)")
    
    num_filters = 3
    kernel_size = 3
    kernels_simple = Init_conv_weights(num_filters, kernel_size)
    
    start_time = time.time()
    out_before_simple = ConvLayer(x_simple, kernels_simple)
    out_after_simple = ConvLayerReLU(x_simple, kernels_simple)
    elapsed = time.time() - start_time
    
    PrintConvInfo(x_simple, kernels_simple, out_after_simple, "Простая картинка")
    PrintStats(out_before_simple, "До ReLU")
    PrintStats(out_after_simple, "После ReLU")
    print(f"\n  Время выполнения: {elapsed:.4f} сек")
    
    print("\n" + "=" * 70)
    print("ТЕСТ НА РЕАЛЬНОЙ КАРТИНКЕ")
    print("=" * 70)
    
    x_real = x_train[0]
    label = y_train[0]
    print(f"\n  Картинка: {x_real.shape}")
    print(f"  Метка: {label}")
    
    num_filters = 8
    kernel_size = 3
    kernels_real = Init_conv_weights(num_filters, kernel_size)
    
    start_time = time.time()
    out_before_real = ConvLayer(x_real, kernels_real)
    out_after_real = ConvLayerReLU(x_real, kernels_real)
    elapsed = time.time() - start_time
    
    PrintConvInfo(x_real, kernels_real, out_after_real, "Реальная картинка")
    PrintStats(out_before_real, "До ReLU")
    PrintStats(out_after_real, "После ReLU")
    PrintComparison(x_real, kernels_real)
    print(f"\n  Время выполнения: {elapsed:.4f} сек")
    
    print("\n" + "=" * 70)
    print("СРАВНЕНИЕ С ПОЛНОСВЯЗНЫМ СЛОЕМ")
    print("=" * 70)
    
    input_size = 28 * 28
    hidden_size = 128
    fc_params = input_size * hidden_size
    
    conv_params = num_filters * kernel_size * kernel_size
    
    print(f"\n  Полносвязный слой (784 -> 128):")
    print(f"    Параметры: {fc_params:,}")
    print(f"    Каждый нейрон видит: ВСЕ 784 пикселя")
    
    print(f"\n  Свёрточный слой ({num_filters} фильтров {kernel_size}x{kernel_size}):")
    print(f"    Параметры: {conv_params}")
    print(f"    Каждый нейрон видит: только {kernel_size * kernel_size} пикселей")
    
    print(f"\n  Выигрыш в параметрах: {fc_params / conv_params:,.0f}x")
    
    print("\n" + "=" * 70)
    print("ВИЗУАЛИЗАЦИЯ")
    print("=" * 70)
    
    VisualizeConvDetailed(x_real, kernels_real, out_before_real, out_after_real)
    VisualizeMultipleImages(x_train[:4], kernels_real, num_images=4)
    
    print("\nГотово!")


if __name__ == "__main__":
    main()