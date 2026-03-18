import sys
import subprocess


required_packages = ['numpy', 'matplotlib', 'pillow']


for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random

# Реализация кодирования Хэмминга (7,4)

def hamming_encode(bits4):
    d1, d2, d3, d4 = bits4
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p3 = d2 ^ d3 ^ d4
    return np.array([p1, p2, d1, p3, d2, d3, d4])

# Реализация декодирования и исправления ошибок
def hamming_decode(bits7):
    p1, p2, d1, p3, d2, d3, d4 = bits7
    s1 = p1 ^ d1 ^ d2 ^ d4
    s2 = p2 ^ d1 ^ d3 ^ d4
    s3 = p3 ^ d2 ^ d3 ^ d4
    syndrome = s1 + 2*s2 + 4*s3
    corrected = bits7.copy()
    if syndrome != 0:
        corrected[syndrome - 1] ^= 1
    return np.array([corrected[2], corrected[4], corrected[5], corrected[6]])

### Загрузка и подготовка изображения
### Используется чёрно-белое изображение, преобразованное в бинарный вид.

img = Image.open('logo-wnlab.png').convert('L')
img = img.resize((282, 243))
img_np = np.array(img)


binary_img = (img_np > 128).astype(np.int8)

### Кодирование изображения кодом Хэмминга

flat_bits = binary_img.flatten()
encoded_bits = []


for i in range(0, len(flat_bits), 4):
    block = flat_bits[i:i+4]
    if len(block) < 4:
        block = np.pad(block, (0, 4 - len(block)))
    encoded_bits.append(hamming_encode(block))


encoded_bits = np.concatenate(encoded_bits)

### Внесение помех

def generate_burst_error_indices(N, min_len, max_len, total_errors):
    if total_errors > N:
        raise ValueError("Сумма ошибок не может превышать длину массива")
    if min_len > max_len:
        raise ValueError("min_len не может быть больше max_len")
    if min_len <= 0:
        raise ValueError("min_len должен быть > 0")

    # --- 1. Разбиваем total_errors на случайные burst ---
    bursts = []
    remaining = total_errors

    while remaining > 0:
        max_allowed = min(max_len, remaining)
        length = random.randint(min_len, max_allowed)

        # если остаток меньше min_len — добавляем к предыдущему burst
        if remaining - length < min_len and remaining - length != 0:
            length = remaining

        bursts.append(length)
        remaining -= length

    # --- 2. Размещаем burst в массиве ---
    occupied = set()
    indices = []

    for burst_len in bursts:
        placed = False
        attempts = 0

        while not placed:
            if attempts > 1000:
                raise RuntimeError("Не удалось разместить burst без пересечений")

            start = random.randint(0, N - burst_len)
            candidate = set(range(start, start + burst_len))

            if not (candidate & occupied):
                occupied.update(candidate)
                indices.extend(candidate)
                placed = True

            attempts += 1

    return sorted(indices)

def add_noise(bits: np.array, error_rate_coef: int, single_errors_only: bool):
    """
    Предполагается, что error_rate_coef то 1 до 100.

    В случае только одной ошибки в блоке (single_errors_only=True), 
    количество ошибок ограничено количеством блоков (n_blocks).
    Чтобы сохранить соответствие количества ошибок между режимами 
    с одиночными и любыми ошибками, общее количество ошибок ограничено
    количеством блоков. Тогда error_rate_coef определяет процент ошибок
    от максимального количества ошибок.
    """
    # 
    if not 0 <= error_rate_coef <= 100:
        raise ValueError("error_rate_coef должен быть в диапазоне от 0 до 100")

    n = len(bits)
    if n == 0:
        return []

    noisy_bits = np.array(bits).copy().flatten()

    bits_len = len(bits)
    n_blocks = int((bits_len // 7))
    n_errors = int(n_blocks * (error_rate_coef/100))


    error_indices_all_blocks = np.array([ i * 7 + random.randrange(7) for i in range(n_blocks)])

    if single_errors_only:
        errors_ind = random.sample(error_indices_all_blocks.tolist(), n_errors)
    else:
        errors_ind = generate_burst_error_indices(bits_len, 1, 50, n_errors)

    noisy_bits[errors_ind] ^= 1

    return noisy_bits

### Случайные одиночные ошибки с заданной вероятностью.
### Предполагается, что error_rate_coef то 1 до 100.

error_rate = 100

noisy_bits_single = add_noise(encoded_bits, error_rate, single_errors_only=True)

### Случайные ошибки с заданной вероятностью (могут быть не одиночными).

noisy_bits_multiple = add_noise(encoded_bits, error_rate, single_errors_only=False)

### Декодирование и исправление ошибок

def decode_bits(bits):
    decoded_bits = []

    for i in range(0, len(bits), 7):
        block = bits[i:i+7]
        decoded_bits.append(hamming_decode(block))

    decoded_bits = np.concatenate(decoded_bits)

    return decoded_bits

decoded_bits_single = decode_bits(noisy_bits_single)
decoded_img_single = decoded_bits_single[:binary_img.size].reshape(binary_img.shape)

decoded_bits_multiple = decode_bits(noisy_bits_multiple)
decoded_img_multiple = decoded_bits_multiple[:binary_img.size].reshape(binary_img.shape)

### Визуальное сравнение результатов

plt.figure(figsize=(8, 12))


plt.subplot(3, 2, 1)
plt.title('Исходное изображение')
plt.imshow(binary_img, cmap='gray')
plt.axis('off')


plt.subplot(3, 2, 3)
noisy_bits_img_single = noisy_bits_single[:binary_img.size].reshape(binary_img.shape)
ber = 1 - np.sum(np.equal(binary_img, noisy_bits_img_single))/np.prod(binary_img.shape)
title = 'С одиночными помехами' + f'\nBER: {ber:.2f}'
plt.title(title)
plt.imshow(noisy_bits_img_single, cmap='gray')
plt.axis('off')

plt.subplot(3, 2, 4)


ber = 1 - np.sum(np.equal(binary_img, decoded_img_single))/np.prod(binary_img.shape)
title = 'После исправления одиночных помех' + f'\nBER: {ber:.2f}'
plt.title(title)
plt.imshow(decoded_img_single, cmap='gray')
plt.axis('off')

plt.subplot(3, 2, 5)
noisy_bits_img_multiple = noisy_bits_multiple[:binary_img.size].reshape(binary_img.shape)
ber = 1 - np.sum(np.equal(binary_img, noisy_bits_img_multiple))/np.prod(binary_img.shape)
title = 'С помехами' + f'\nBER: {ber:.2f}'
plt.title(title)
plt.imshow(noisy_bits_multiple[:binary_img.size].reshape(binary_img.shape), cmap='gray')
plt.axis('off')


plt.subplot(3, 2, 6)
ber = 1 - np.sum(np.equal(binary_img, decoded_img_multiple))/np.prod(binary_img.shape)
title = 'После исправления помех' + f'\nBER: {ber:.2f}'
plt.title(title)
plt.imshow(decoded_img_multiple, cmap='gray')
plt.axis('off')


plt.show()

### Сравнение типов помех

ber_dict = {'одиночная': [], 'множественная': []}
for i in range(1, 100):
    noisy_bits_single = add_noise(encoded_bits, i, single_errors_only=True)
    noisy_bits_multiple = add_noise(encoded_bits, i, single_errors_only=False)

    decoded_bits_single = decode_bits(noisy_bits_single)
    decoded_img_single = decoded_bits_single[:binary_img.size].reshape(binary_img.shape)
    ber_dict['одиночная'].append(1 - np.sum(np.equal(binary_img, decoded_img_single))/np.prod(binary_img.shape))

    decoded_bits_multiple = decode_bits(noisy_bits_multiple)
    decoded_img_multiple = decoded_bits_multiple[:binary_img.size].reshape(binary_img.shape)
    ber_dict['множественная'].append(1 - np.sum(np.equal(binary_img, decoded_img_multiple))/np.prod(binary_img.shape))

plt.figure(figsize=(12, 8))
for key, value in ber_dict.items():
    plt.plot(value, label = key)

plt.title('Сравнение зависимостей BER для разных типов ошибок от интенсивности\n Код Хэмминга (7, 4)')
plt.xlabel('Error rate')
plt.ylabel('BER')
plt.legend()
plt.grid()
plt.show()

### Заполнение преобразований

def transform(bits):
    bits = np.array(bits).copy()
    block_size = 7
    n_blocks = len(bits) // block_size
    usable = n_blocks * block_size
    tail = bits[usable:]
    matrix = bits[:usable].reshape(n_blocks, block_size)
    interleaved = matrix.T.flatten()
    return np.concatenate([interleaved, tail])

def revert(bits):
    bits = np.array(bits).copy()
    block_size = 7
    n_blocks = len(bits) // block_size
    usable = n_blocks * block_size
    tail = bits[usable:]
    matrix = bits[:usable].reshape(block_size, n_blocks)
    deinterleaved = matrix.T.flatten()
    return np.concatenate([deinterleaved, tail])

### Проверка преобразований

if np.array_equal(encoded_bits, revert(transform(encoded_bits))):
    print('Прямое и обратное преобразования соответствуют!')
else:
    print('Что-то не так! После последовательного применения прямого и обратного преобразований данные поменялись!')

error_rate = 75

transformed_bits = transform(encoded_bits)
noisy_bits_transform = add_noise(transformed_bits, error_rate, single_errors_only=False)

reverted_bits = revert(noisy_bits_transform)

decoded_bits_transform = decode_bits(reverted_bits)
decoded_img_transform = decoded_bits_transform[:binary_img.size].reshape(binary_img.shape)

noisy_bits_multiple = add_noise(encoded_bits, error_rate, single_errors_only=False)
decoded_bits_multiple = decode_bits(noisy_bits_multiple)
decoded_img_multiple = decoded_bits_multiple[:binary_img.size].reshape(binary_img.shape)

plt.figure(figsize=(12, 8))


plt.subplot(2, 3, 2)
plt.title('Исходное изображение')
plt.imshow(binary_img, cmap='gray')
plt.axis('off')


plt.subplot(2, 3, 4)
noisy_bits_img_multiple = noisy_bits_multiple[:binary_img.size].reshape(binary_img.shape)
ber = 1 - np.sum(np.equal(binary_img, noisy_bits_img_multiple))/np.prod(binary_img.shape)
title = 'С помехами' + f'\nBER: {ber:.2f}'
plt.title(title)
plt.imshow(noisy_bits_multiple[:binary_img.size].reshape(binary_img.shape), cmap='gray')
plt.axis('off')


plt.subplot(2, 3, 5)
ber = 1 - np.sum(np.equal(binary_img, decoded_img_multiple))/np.prod(binary_img.shape)
title = 'После исправления помех' + f'\nBER: {ber:.2f}'
plt.title(title)
plt.imshow(decoded_img_multiple, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 6)
ber = 1 - np.sum(np.equal(binary_img, decoded_img_transform))/np.prod(binary_img.shape)
title = 'После преобразования и исправления помех' + f'\nBER: {ber:.2f}'
plt.title(title)
plt.imshow(decoded_img_transform, cmap='gray')
plt.axis('off')


plt.show()

ber_dict = {'множественная': [], 'множественная с преобразованием': []}
for e in range(0, 100):
    transformed_bits = transform(encoded_bits)
    noisy_bits_transform = add_noise(transformed_bits, e, single_errors_only=False)
    reverted_bits = revert(noisy_bits_transform)

    decoded_bits_transform = decode_bits(reverted_bits)
    decoded_img_transform = decoded_bits_transform[:binary_img.size].reshape(binary_img.shape)
    ber = 1 - np.sum(np.equal(binary_img, decoded_img_transform))/np.prod(binary_img.shape)
    ber_dict['множественная с преобразованием'].append(ber)

    noisy_bits_multiple = add_noise(encoded_bits, e, single_errors_only=False)
    decoded_bits_multiple = decode_bits(noisy_bits_multiple)
    decoded_img_multiple = decoded_bits_multiple[:binary_img.size].reshape(binary_img.shape)
    ber = 1 - np.sum(np.equal(binary_img, decoded_img_multiple))/np.prod(binary_img.shape)
    ber_dict['множественная'].append(ber)

plt.figure(figsize=(12, 8))
for key, value in ber_dict.items():
    plt.plot(value, label = key)

plt.title('Сравнение зависимостей BER для множественных ошибок от интенсивности\n Код Хэмминга (7, 4)')
plt.xlabel('Error rate')
plt.ylabel('BER')
plt.legend()
plt.grid()
plt.show()
