import numpy as np

def generate_linear(n_samples=500, centers=[[-2, -2], [2, 2]], cov=[[1.0, 0.5], [0.5, 1.0]], noise_prob=0.0, random_state=42):
    """
    Генерирует линейно разделимые данные: два гауссовых облака с заданными центрами и ковариацией.
    Параметры:
    - n_samples: общее количество точек (поровну на класс)
    - centers: список из двух центров [center0, center1]
    - cov: ковариационная матрица (2x2)
    - noise_prob: вероятность инвертировать метку (шум)
    - random_state: seed для воспроизводимости
    Возвращает:
    - X: массив признаков (n_samples, 2)
    - y: метки классов (0 или 1)
    """
    np.random.seed(random_state)
    n_per_class = n_samples // 2
    X0 = np.random.multivariate_normal(centers[0], cov, n_per_class)
    X1 = np.random.multivariate_normal(centers[1], cov, n_per_class)
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n_per_class), np.ones(n_per_class)])
    
    # Добавление шума (инверсия меток)
    if noise_prob > 0:
        noise_mask = np.random.random(n_samples) < noise_prob
        y[noise_mask] = 1 - y[noise_mask]
    
    # Перемешивание данных
    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]

def generate_xor(n_samples=500, noise_prob=0.0, scale=3.0, random_state=42):
    """
    Генерирует нелинейно разделимые данные типа XOR.
    Точки располагаются в углах квадрата:
    - Класс 0: углы (0,0) и (scale, scale)
    - Класс 1: углы (0, scale) и (scale, 0)
    Параметры:
    - n_samples: общее количество точек (поровну на 4 угла)
    - noise_prob: вероятность инвертировать метку
    - scale: размер квадрата
    - random_state: seed
    """
    np.random.seed(random_state)
    n_per_corner = n_samples // 4
    corners = np.array([[0, 0], [scale, scale], [0, scale], [scale, 0]])
    labels = [0, 0, 1, 1]  # классы для каждого угла
    X_list = []
    y_list = []
    for (cx, cy), label in zip(corners, labels):
        # Добавляем небольшой шум в координаты (чтобы точки не были строго в углах)
        points = np.random.normal(loc=[cx, cy], scale=0.4, size=(n_per_corner, 2))
        X_list.append(points)
        y_list.append([label] * n_per_corner)
    
    X = np.vstack(X_list)
    y = np.hstack(y_list)
    
    # Шум в метках
    if noise_prob > 0:
        noise_mask = np.random.random(n_samples) < noise_prob
        y[noise_mask] = 1 - y[noise_mask]
    
    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]

def generate_circle(n_samples=500, radius=1.0, noise_prob=0.0, random_state=42):
    """
    Генерирует нелинейно разделимые данные: точки внутри круга (класс 1) и снаружи (класс 0).
    Параметры:
    - n_samples: общее количество точек
    - radius: радиус круга
    - noise_prob: вероятность инвертировать метку
    - random_state: seed
    """
    np.random.seed(random_state)
    # Генерируем точки равномерно в квадрате [-2r, 2r] x [-2r, 2r]
    side = 2.5 * radius
    X = np.random.uniform(-side, side, size=(n_samples, 2))
    # Вычисляем расстояние от центра (0,0)
    distances = np.linalg.norm(X, axis=1)
    y = (distances <= radius).astype(int)
    
    # Шум в метках
    if noise_prob > 0:
        noise_mask = np.random.random(n_samples) < noise_prob
        y[noise_mask] = 1 - y[noise_mask]
    
    return X, y