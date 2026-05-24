import numpy as np
import matplotlib.pyplot as plt
from perceptron import Perceptron
from data_generator import generate_linear, generate_xor, generate_circle

# Функция для визуализации данных и разделяющей границы
def plot_decision_boundary(model, X, y, title):
    plt.figure(figsize=(8, 6))
    # Точки данных
    plt.scatter(X[y==0, 0], X[y==0, 1], c='red', label='Класс 0', alpha=0.6)
    plt.scatter(X[y==1, 0], X[y==1, 1], c='blue', label='Класс 1', alpha=0.6)
    
    # Сетка для построения границы
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),np.linspace(y_min, y_max, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.2, colors=['red', 'blue'])
    plt.xlabel('Признак 1')
    plt.ylabel('Признак 2')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

# Обучение перцептрона и вывод результатов
def train_and_evaluate(X, y, dataset_name, epochs=200, lr=0.1, batch_size=32):
    # Стандартизация
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    X_norm = (X - mean) / std
    
    # Для простоты используем все данные как обучающие (нет отдельного теста)
    # Но для валидации возьмем 30% случайных
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X_norm, y, test_size=0.3, random_state=42)
    
    model = Perceptron(n_features=2, learning_rate=lr, n_epochs=epochs, batch_size=batch_size)
    model.fit(X_train, y_train, X_val, y_val)
    
    train_acc = model.accuracy(X_train, y_train)
    val_acc = model.accuracy(X_val, y_val)
    print(f"\n{dataset_name}")
    print(f"Точность на обучении: {train_acc:.4f}")
    print(f"Точность на валидации: {val_acc:.4f}")
    
    # Визуализация (используем нормализованные данные, но граница будет в нормализованном пространстве)
    plot_decision_boundary(model, X_norm, y, f"{dataset_name} - разделяющая граница")
    return model

# ------------------------------
# Эксперименты
# ------------------------------

# 1. Линейно разделимые данные (гауссовы облака)
X_lin, y_lin = generate_linear(n_samples=500, centers=[[-2, -2], [2, 2]], cov=[[1.0, 0.5], [0.5, 1.0]], noise_prob=0.0)
train_and_evaluate(X_lin, y_lin, "Линейно разделимые данные: Гауссовы облака")

# 2. XOR (нелинейно разделимые)
X_xor, y_xor = generate_xor(n_samples=500, noise_prob=0.0, scale=3.0)
train_and_evaluate(X_xor, y_xor, "Нелинейно разделимые данные: XOR")

# 3. Окружность (нелинейно разделимые)
X_circ, y_circ = generate_circle(n_samples=500, radius=1.5, noise_prob=0.0)
train_and_evaluate(X_circ, y_circ, "Нелинейно разделимые данные: окружность (внутри/снаружи круга)")

# 4. Линейно разделимые с шумом (для демонстрации устойчивости)
X_lin_noise, y_lin_noise = generate_linear(n_samples=500, noise_prob=0.1)
train_and_evaluate(X_lin_noise, y_lin_noise, "Линейно разделимые с шумом: гауссовы облака + шум 10%")
X_lin_noise, y_lin_noise = generate_linear(n_samples=500, noise_prob=0.3)
train_and_evaluate(X_lin_noise, y_lin_noise, "Линейно разделимые с шумом: гауссовы облака + шум 30%")
X_lin_noise, y_lin_noise = generate_linear(n_samples=500, noise_prob=0.5)
train_and_evaluate(X_lin_noise, y_lin_noise, "Линейно разделимые с шумом: гауссовы облака + шум 50%")