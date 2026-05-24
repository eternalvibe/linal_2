import numpy as np
import matplotlib.pyplot as plt
from perceptron import Perceptron, generate_and_prepare_data

# Однослойный перцептрон с моментом
class PerceptronMomentum:
    def __init__(self, n_features, learning_rate=0.1, n_epochs=100, batch_size=32, beta=0.9):
        # Инициализация параметров
        self.lr = learning_rate
        self.epochs = n_epochs
        self.batch_size = batch_size
        self.beta = beta               # коэффициент момента (0 = обычный SGD)
        # Инициализация весов (малые случайные)
        self.w = np.random.randn(n_features) * 0.01
        self.b = 0.0
        # Инициализация скоростей (velocity) для момента
        self.v_w = np.zeros_like(self.w)
        self.v_b = 0.0
        # Хранение истории потерь
        self.train_loss_history = []
        self.val_loss_history = []
    
    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def forward(self, X):
        z = np.dot(X, self.w) + self.b
        return self._sigmoid(z)
    
    def predict(self, X):
        probs = self.forward(X)
        return (probs >= 0.5).astype(int)
    
    def compute_loss(self, y_true, y_pred):
        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1 - eps)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def accuracy(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    # Обучение модели с мини-батчами и моментом
    def fit(self, X_train, y_train, X_val, y_val):
        n_samples = X_train.shape[0]
        
        for epoch in range(self.epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                y_pred = self.forward(X_batch)
                error = y_pred - y_batch
                dw = (1 / X_batch.shape[0]) * np.dot(X_batch.T, error)
                db = (1 / X_batch.shape[0]) * np.sum(error)
                
                # Обновление с моментом
                self.v_w = self.beta * self.v_w - self.lr * dw
                self.w += self.v_w
                self.v_b = self.beta * self.v_b - self.lr * db
                self.b += self.v_b
            
            train_pred = self.forward(X_train)
            train_loss = self.compute_loss(y_train, train_pred)
            self.train_loss_history.append(train_loss)
            
            val_pred = self.forward(X_val)
            val_loss = self.compute_loss(y_val, val_pred)
            self.val_loss_history.append(val_loss)
        
        return self

# ------------------------------
# Загрузка данных (общая для всех экспериментов)
# ------------------------------
X_train, X_test, y_train, y_test, X_val, y_val = generate_and_prepare_data(random_state=42)

# ------------------------------
# Эксперименты с разными значениями импульса
# ------------------------------
betas = [0.0, 0.5, 0.9, 0.99]
results = []

for beta in betas:
    model = PerceptronMomentum(n_features=2, learning_rate=0.1, n_epochs=100, batch_size=32, beta=beta)
    model.fit(X_train, y_train, X_val, y_val)
    
    train_acc = model.accuracy(X_train, y_train)
    test_acc = model.accuracy(X_test, y_test)
    results.append({
        'beta': beta,
        'train_loss_hist': model.train_loss_history,
        'val_loss_hist': model.val_loss_history,
        'train_acc': train_acc,
        'test_acc': test_acc
    })

# ------------------------------
# Построение графиков
# ------------------------------
plt.figure(figsize=(14, 6))

# График train loss
plt.subplot(1, 2, 1)
for res in results:
    plt.plot(res['train_loss_hist'], label=f"β = {res['beta']}")
plt.xlabel('Эпоха')
plt.ylabel('Train loss (BCE)')
plt.title('Влияние момента на сходимость (обучение)')
plt.legend()
plt.grid(True)

# График val loss
plt.subplot(1, 2, 2)
for res in results:
    plt.plot(res['val_loss_hist'], label=f"β = {res['beta']}")
plt.xlabel('Эпоха')
plt.ylabel('Validation loss (BCE)')
plt.title('Влияние момента на сходимость (валидация)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------
# Вывод итоговых точностей
# ------------------------------
print("\n=== Итоговая точность на тестовой выборке ===")
for res in results:
    print(f"β = {res['beta']:4.2f} : Test accuracy = {res['test_acc']:.4f}")