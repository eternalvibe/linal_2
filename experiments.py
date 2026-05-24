import numpy as np
import matplotlib.pyplot as plt
from perceptron import Perceptron, generate_and_prepare_data

# Данные
X_train, X_test, y_train, y_test, X_val, y_val = generate_and_prepare_data(random_state=42)

def run_experiment(params, param_name, param_values):
    """
    Проводит эксперимент с изменением одного параметра.
    Параметры:
    - params: dict с фиксированными параметрами (learning_rate, n_epochs, batch_size)
    - param_name: имя изменяемого параметра ('learning_rate', 'batch_size', 'init_type')
    - param_values: список значений для перебора
    """
    results = []
    fixed = params.copy()
    
    for val in param_values:
        print(f"\n>>> Эксперимент: {param_name} = {val}")
        
        # Создаём модель с фиксированными параметрами
        if param_name == 'learning_rate':
            model = Perceptron(
                n_features=2,
                learning_rate=val,
                n_epochs=fixed['n_epochs'],
                batch_size=fixed['batch_size']
            )
        elif param_name == 'batch_size':
            model = Perceptron(
                n_features=2,
                learning_rate=fixed['learning_rate'],
                n_epochs=fixed['n_epochs'],
                batch_size=val
            )
        elif param_name == 'init_type':
            model = Perceptron(
                n_features=2,
                learning_rate=fixed['learning_rate'],
                n_epochs=fixed['n_epochs'],
                batch_size=fixed['batch_size']
            )
            # Инициализация весов (переопределение)
            if val == 'zero':
                model.w = np.zeros(2)
                model.b = 0.0
            elif val == 'small_random':
                model.w = np.random.randn(2) * 0.01
                model.b = 0.0
            elif val == 'large_random':
                model.w = np.random.randn(2) * 10.0
                model.b = 0.0
            else:
                raise ValueError(f"Unknown init_type: {val}")
        else:
            raise ValueError(f"Unknown param_name: {param_name}")
        
        # Обучение
        model.fit(X_train, y_train, X_val, y_val)
        
        # Оценка
        train_acc = model.accuracy(X_train, y_train)
        test_acc = model.accuracy(X_test, y_test)
        train_loss_final = model.train_loss_history[-1]
        val_loss_final = model.val_loss_history[-1]
        
        # Сохранение результата
        results.append({
            'param_value': val,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'train_loss_final': train_loss_final,
            'val_loss_final': val_loss_final,
            'train_loss_history': model.train_loss_history,
            'val_loss_history': model.val_loss_history,
            'final_weights': model.w.copy(),
            'final_bias': model.b
        })
        
        # Вывод краткой информации
        print(f"  Train acc: {train_acc:.4f}, Test acc: {test_acc:.4f}")
        print(f"  Final loss: train={train_loss_final:.4f}, val={val_loss_final:.4f}")
    
    return results

def print_table(results, param_name):
    """Выводит таблицу результатов в консоль."""
    print(f"\n{'='*60}")
    print(f"Результаты эксперимента: {param_name}")
    print(f"{'='*60}")
    print(f"{param_name:15} | Train Acc | Test Acc | Train Loss | Val Loss")
    print("-" * 60)
    for r in results:
        print(f"{str(r['param_value']):15} | {r['train_acc']:.4f}    | {r['test_acc']:.4f}   | {r['train_loss_final']:.4f}    | {r['val_loss_final']:.4f}")
    print(f"{'='*60}\n")

def plot_loss_curves(results, param_name, title_prefix="Loss curves"):
    """Строит графики потерь для разных значений параметра."""
    plt.figure(figsize=(12, 5))
    
    # График train loss
    plt.subplot(1, 2, 1)
    for r in results:
        label = f"{param_name}={r['param_value']}"
        plt.plot(r['train_loss_history'], label=label)
    plt.xlabel('Эпоха')
    plt.ylabel('Train loss (BCE)')
    plt.title(f'{title_prefix} - Train')
    plt.legend()
    plt.grid(True)
    
    # График val loss
    plt.subplot(1, 2, 2)
    for r in results:
        label = f"{param_name}={r['param_value']}"
        plt.plot(r['val_loss_history'], label=label)
    plt.xlabel('Эпоха')
    plt.ylabel('Validation loss (BCE)')
    plt.title(f'{title_prefix} - Validation')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# ------------------------------
# Эксперимент 1: влияние скорости обучения
# ------------------------------
print("\n" + "="*80)
print("ЭКСПЕРИМЕНТ 1: Влияние скорости обучения (learning rate)")
print("="*80)
learning_rates = [0.001, 0.01, 0.1, 0.5, 1.0]
results_lr = run_experiment(
    params={'learning_rate': 0.1, 'n_epochs': 100, 'batch_size': 32},
    param_name='learning_rate',
    param_values=learning_rates
)
print_table(results_lr, 'learning_rate')
plot_loss_curves(results_lr, 'learning_rate', 'Влияние learning rate')

# ------------------------------
# Эксперимент 2: влияние размера батча
# ------------------------------
print("\n" + "="*80)
print("ЭКСПЕРИМЕНТ 2: Влияние размера батча (batch size)")
print("="*80)
batch_sizes = [1, 16, 64, 256]
results_bs = run_experiment(
    params={'learning_rate': 0.1, 'n_epochs': 100, 'batch_size': 32},
    param_name='batch_size',
    param_values=batch_sizes
)
print_table(results_bs, 'batch_size')
plot_loss_curves(results_bs, 'batch_size', 'Влияние batch size')

# ------------------------------
# Эксперимент 3: влияние инициализации весов
# ------------------------------
print("\n" + "="*80)
print("ЭКСПЕРИМЕНТ 3: Влияние инициализации весов")
print("="*80)
init_types = ['zero', 'small_random', 'large_random']
results_init = run_experiment(
    params={'learning_rate': 0.1, 'n_epochs': 100, 'batch_size': 32},
    param_name='init_type',
    param_values=init_types
)
print_table(results_init, 'init_type')
plot_loss_curves(results_init, 'init_type', 'Влияние инициализации весов')

# Доп анализ
print("\nФинальные значения весов при разных инициализациях:")
for r in results_init:
    print(f"{r['param_value']:12} : w = {r['final_weights']}, b = {r['final_bias']:.4f}")