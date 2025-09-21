import sys
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QFormLayout, QSpinBox, QDoubleSpinBox,
    QCheckBox, QPushButton, QMessageBox, QProgressBar
)
from PyQt6.QtCore import Qt

import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from math import radians, sin, cos, sqrt, atan2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from tqdm import trange
from datetime import datetime, timedelta
from RungeKuttaHelpers import *
#torch.autograd.set_detect_anomaly(True)

    


class ParameterEditor(QWidget):

    def __init__(self):
        super().__init__()

        self.num_ep = 5
        self.lr = 1e-3
        self.weight_decay = 1e-5
        self.patience = 5
        self.factor = 0.5
        self.visualize = True
        self.forced_close = False

        self.progress_bar = QProgressBar()


        self.init_ui()

    def run_validation(self):
        try:
            subprocess.run(["python", ""], check=True)
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось запустить validation.py:\n{e}")

    def run_visualization(self):
        try:
            subprocess.run(["python", ""], check=True)
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось запустить visualization.py:\n{e}")

    def init_ui(self):
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)

        layout = QVBoxLayout()

        form_layout = QFormLayout()

        self.num_ep_spin = QSpinBox()
        self.num_ep_spin.setValue(self.num_ep)
        self.num_ep_spin.setMinimumHeight(25)
        form_layout.addRow("Количество эпох:", self.num_ep_spin)

        self.lr_checkbox = QCheckBox("Использовать скорость обучения (lr)")
        self.lr_checkbox.setChecked(False)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setMinimumHeight(25)
        self.lr_spin.setValue(self.lr)
        self.lr_spin.setDecimals(6)
        self.lr_spin.setSingleStep(1e-4)
        self.lr_spin.setEnabled(self.lr_checkbox.isChecked())
        self.lr_checkbox.toggled.connect(self.toggle_lr_input)
        form_layout.addRow(self.lr_checkbox, self.lr_spin)

        self.weight_decay_checkbox = QCheckBox("Использовать весовое декрементирование")
        self.weight_decay_checkbox.setChecked(False)
        self.weight_decay_spin = QDoubleSpinBox()
        self.weight_decay_spin.setMinimumHeight(25)
        self.weight_decay_spin.setValue(self.weight_decay)
        self.weight_decay_spin.setDecimals(6)
        self.weight_decay_spin.setSingleStep(1e-6)
        self.weight_decay_spin.setEnabled(self.weight_decay_checkbox.isChecked())
        self.weight_decay_checkbox.toggled.connect(self.toggle_weight_decay_input)
        form_layout.addRow(self.weight_decay_checkbox, self.weight_decay_spin)

        self.patience_spin = QSpinBox()
        self.patience_spin.setValue(self.patience)
        self.patience_spin.setMinimumHeight(25)
        form_layout.addRow("Терпимость (patience):", self.patience_spin)

        self.factor_spin = QDoubleSpinBox()
        self.factor_spin.setValue(self.factor)
        self.factor_spin.setDecimals(2)
        self.factor_spin.setSingleStep(0.1)
        self.factor_spin.setMinimumHeight(25)
        form_layout.addRow("Фактор (factor):", self.factor_spin)

        self.visualize_checkbox = QCheckBox("Визуализировать")
        self.visualize_checkbox.setChecked(self.visualize)
        form_layout.addRow(self.visualize_checkbox)

        layout.addLayout(form_layout)

        apply_button = QPushButton("Применить")
        apply_button.clicked.connect(self.apply_changes)
        layout.addWidget(apply_button)

        close_button = QPushButton("Закрыть")
        close_button.clicked.connect(self.close)
        layout.addWidget(close_button)

        validate_button = QPushButton("Валидация")
        validate_button.clicked.connect(self.run_validation)
        layout.addWidget(validate_button)

        visualize_button = QPushButton("Визуализация")
        visualize_button.clicked.connect(self.run_visualization)
        layout.addWidget(visualize_button)


        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        layout.addWidget(self.progress_bar)


        self.setLayout(layout)
        self.setWindowTitle("Параметры обучения")

        self.setStyleSheet("""
            QWidget {
                background-color: #2b2b2b;
                color: #ffffff;
            }
            QSpinBox, QDoubleSpinBox, QCheckBox, QPushButton {
                background-color: #3c3f41;
                color: #ffffff;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 4px;
            }
            QPushButton:hover {
                background-color: #505357;
            }
            QPushButton:pressed {
                background-color: #606467;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
            }
            QCheckBox::indicator:unchecked {
                background-color: #3c3f41;
                border: 1px solid #555555;
                border-radius: 4px;
            }
            QCheckBox::indicator:checked {
                background-color: #4caf50;
                border: 1px solid #555555;
                border-radius: 4px;
            }
        """)

    def toggle_lr_input(self):
        self.lr_spin.setEnabled(self.lr_checkbox.isChecked())

    def toggle_weight_decay_input(self):
        self.weight_decay_spin.setEnabled(self.weight_decay_checkbox.isChecked())

    def apply_changes(self):
        self.num_ep = self.num_ep_spin.value()
        self.lr = self.lr_spin.value() if self.lr_checkbox.isChecked() else 1e-3
        self.weight_decay = self.weight_decay_spin.value() if self.weight_decay_checkbox.isChecked() else 1e-5
        self.patience = self.patience_spin.value()
        self.factor = self.factor_spin.value()
        self.visualize = self.visualize_checkbox.isChecked()

        print(f"Параметры обновлены:\n"
              f"Количество эпох: {self.num_ep}\n"
              f"Скорость обучения: {self.lr}\n"
              f"Весовое декрементирование: {self.weight_decay}\n"
              f"Терпимость: {self.patience}\n"
              f"Фактор: {self.factor}\n"
              f"Визуализация: {self.visualize}")

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        self.set_inputs_enabled(False)

        mainTrain(self, self.num_ep, self.lr, self.weight_decay, self.patience, self.factor, self.visualize)
        

    def set_inputs_enabled(self, enabled):
        self.num_ep_spin.setEnabled(enabled)
        self.lr_checkbox.setEnabled(enabled)
        self.lr_spin.setEnabled(enabled)
        self.weight_decay_checkbox.setEnabled(enabled)
        self.weight_decay_spin.setEnabled(enabled)
        self.patience_spin.setEnabled(enabled)
        self.factor_spin.setEnabled(enabled)
        self.visualize_checkbox.setEnabled(enabled)

    
    def closeEvent(self, event):
        if self.forced_close:
            event.accept()
            return
        
        msg_box = QMessageBox(self)
        msg_box.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Dialog)
        msg_box.setWindowTitle("Подтверждение")
        msg_box.setText("Вы уверены, что хотите выйти?")
        msg_box.setStyleSheet("""
            QMessageBox {
                background-color: #2b2b2b;
                color: #ffffff;
                border: 3px solid #4caf50;
                border-radius: 10px;   
            }
            QMessageBox QPushButton {
                background-color: #3c3f41;
                color: #ffffff;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 6px;
            }
            QMessageBox QPushButton:hover {
                background-color: #505357;
            }
            QMessageBox QPushButton:pressed {
                background-color: #606467;
            }
        """)
        yes_button = msg_box.addButton("Да", QMessageBox.ButtonRole.YesRole)
        no_button = msg_box.addButton("Нет", QMessageBox.ButtonRole.NoRole)
        
        msg_box.exec()
        if msg_box.clickedButton() == yes_button:
            event.accept()
        else:
            event.ignore()



# Проверка наличия CUDA
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print(f"Используем устройство: {device}")

# Параметры моделирования
time_steps = 352  # Количество временных шагов для моделирования
grid_size = 500   # Размер сетки для моделирования


def load_spiral_points(filename='spiral_points.txt'):
    spiral_points = []
    try:
        with open(filename, 'r') as f:
            for line in f:
                coords = line.strip().split()
                if len(coords) >= 2:  # хотя бы x,y
                    x, y = map(float, coords[:2])
                    # z можно использовать при необходимости
                    # Но если нужны только x,y, то игнорируем z
                    # z = float(coords[2]) # при необходимости
                    spiral_points.append((x, y))
    except FileNotFoundError:
        print(f"Файл {filename} не найден. Используем модельную спираль без пользовательских точек.")
    return spiral_points

def apply_user_spiral_points(pressure, lat_range, lon_range, grid_size, spiral_points, initial_lat, initial_lon):
    # Допустим, мы интерпретируем x,y из файла как смещения от центра в условных единицах
    # Преобразуем их в градусы:
    deg_per_unit = 0.01  # масштабный коэффициент, можно настроить
    # Формируем точки в координатах широта/долгота
    user_spiral_lat_lon = [(initial_lat + y*deg_per_unit, initial_lon + x*deg_per_unit) for (x,y) in spiral_points]

    # Вносим изменения в поле давления вокруг этих точек
    # Например, понижаем давление вблизи каждой точки, чтобы сформировать спираль.
    for (lat_sp, lon_sp) in user_spiral_lat_lon:
        lat_idx, lon_idx = lat_lon_to_index(lat_sp, lon_sp, lat_range, lon_range, grid_size)
        radius = 5
        for i in range(lat_idx - radius, lat_idx + radius + 1):
            for j in range(lon_idx - radius, lon_idx + radius + 1):
                if 0 <= i < grid_size and 0 <= j < grid_size:
                    dist = ((i - lat_idx)**2 + (j - lon_idx)**2)**0.5
                    if dist <= radius:
                        # Чем ближе к точке, тем сильнее понижаем давление
                        with torch.no_grad():
                            pressure[i,j] -= (radius - dist)*0.2
    return pressure

# def apply_user_spiral_points(pressure, lat_range, lon_range, grid_size, spiral_points, initial_lat, initial_lon):
#     # Допустим, мы интерпретируем x, y из файла как смещения от центра в условных единицах
#     # Преобразуем их в градусы:
#     deg_per_unit = 0.01  # масштабный коэффициент, можно настроить
    
#     # Формируем точки в координатах широты/долготы
#     user_spiral_lat_lon = [(initial_lat + y*deg_per_unit, initial_lon + x*deg_per_unit) for (x, y) in spiral_points]
    
#     # Параметры свертки
#     radius = 5  # Радиус области, в которой будем изменять давление
#     kernel_size = 2 * radius + 1  # Размер ядра свертки

#     # Создаем ядро, которое моделирует влияние на давление в зависимости от расстояния от центра
#     kernel = torch.zeros((1, 1, kernel_size, kernel_size), device=pressure.device)

#     for i in range(kernel_size):
#         for j in range(kernel_size):
#             dist = ((i - radius)**2 + (j - radius)**2)**0.5
#             if dist <= radius:
#                 kernel[0, 0, i, j] = (radius - dist) * 0.2  # Чем ближе, тем сильнее влияние

#     # Применяем ядро к каждому (lat_sp, lon_sp) в user_spiral_lat_lon
#     for (lat_sp, lon_sp) in user_spiral_lat_lon:
#         # Индексы в сетке
#         lat_idx, lon_idx = lat_lon_to_index(lat_sp, lon_sp, lat_range, lon_range, grid_size)

#         # Определяем область для применения свертки (размер kernel_size x kernel_size)
#         # Поддержка граничных условий: если индексы выходят за пределы, то мы просто игнорируем эти точки
#         pad_lat = max(radius - lat_idx, 0)
#         pad_lon = max(radius - lon_idx, 0)
#         pad_height = max(lat_idx + radius + 1 - grid_size, 0)
#         pad_width = max(lon_idx + radius + 1 - grid_size, 0)

#         # Применяем свертку с ядром, учитывая паддинг
#         padded_pressure = F.pad(pressure, (pad_lon, pad_width, pad_lat, pad_height), value=0)
#         pressure_slice = padded_pressure[0, 0, lat_idx - radius + pad_lat:lat_idx + radius + 1 + pad_lat, lon_idx - radius + pad_lon:lon_idx + radius + 1 + pad_lon]
        
#         pressure_slice -= F.conv2d(pressure_slice.unsqueeze(0).unsqueeze(0), kernel, padding=radius).squeeze(0).squeeze(0)

#     return pressure



# Загрузка данных IBTrACS
real_data = pd.read_csv('')

# Предобработка данных: удаление всех символов, кроме цифр и точки
real_data['WMO_PRES'] = real_data['WMO_PRES'].replace(r'[^0-9.]', '', regex=True)

# Удаляем все строки, где давление пустое или содержит пробелы
real_data = real_data.dropna(subset=['WMO_PRES'])

# Преобразуем давление в числовой формат (float)
real_data['WMO_PRES'] = pd.to_numeric(real_data['WMO_PRES'], errors='coerce')

# Удаляем строки с NaN после преобразования
real_data = real_data.dropna(subset=['WMO_PRES'])

# Преобразуем дату в формат datetime
real_data['ISO_TIME'] = pd.to_datetime(real_data['ISO_TIME'], errors='coerce')
real_data = real_data.dropna(subset=['ISO_TIME'])
# Удаляем строки с некорректными данными
real_data = real_data.dropna(subset=['WMO_PRES', 'WMO_WIND', 'LAT', 'LON', 'ISO_TIME'])

# Выбираем один конкретный циклон для моделирования
# Сначала посмотрим, какие есть уникальные идентификаторы циклонов

# Сортируем данные по времени
real_data = real_data.sort_values('ISO_TIME').reset_index(drop=True)

# Проверяем количество доступных временных шагов
print(f"Количество доступных временных шагов для выбранного циклона: {len(real_data)}")

# Получаем начальные условия из первых строк данных IBTrACS
initial_conditions = real_data.iloc[0]
initial_lat = float(initial_conditions['LAT'])
initial_lon = float(initial_conditions['LON'])
initial_pressure_center = initial_conditions['WMO_PRES']
initial_wind_speed = initial_conditions['WMO_WIND']
initial_time = initial_conditions['ISO_TIME']
selected_sid = initial_conditions['SID']

# Инициализация состояния атмосферы
def initialize_atmosphere(grid_size, initial_pressure_center, initial_lat, initial_lon):
    delta_lat = 140  # Диапазон широт, например, ±5 градусов от начальной широты
    delta_lon = 140  # Диапазон долгот, например, ±5 градусов от начальной долготы

    lat_range = np.linspace(initial_lat - delta_lat/2, initial_lat + delta_lat/2, grid_size)
    lon_range = np.linspace(initial_lon - delta_lon/2, initial_lon + delta_lon/2, grid_size)

    lon_grid, lat_grid = np.meshgrid(lon_range, lat_range)
    # Преобразуем в тензоры
    lat_range = torch.tensor(lat_range, dtype=torch.float32, device=device)
    lon_range = torch.tensor(lon_range, dtype=torch.float32, device=device)
    
    lat_grid = torch.tensor(lat_grid, dtype=torch.float32, device=device)
    lon_grid = torch.tensor(lon_grid, dtype=torch.float32, device=device)

    # Инициализация остальных переменных, как было ранее
    pressure = torch.full((grid_size, grid_size), 1010.0, dtype=torch.float32, device=device)
    pressure[grid_size // 2, grid_size // 2] = initial_pressure_center
    pressure.requires_grad = True

    temperature = torch.full((grid_size, grid_size), 300.0, dtype=torch.float32, device=device)
    temperature.requires_grad = True

    humidity = torch.full((grid_size, grid_size), 0.85, dtype=torch.float32, device=device)
    humidity.requires_grad = True

    cyclone_center = [grid_size // 2, grid_size // 2]

    return pressure, temperature, humidity, cyclone_center, lat_grid, lon_grid, lat_range, lon_range

# Обновление центра циклона с учетом движения в направлении реальных данных
def update_cyclone_center(real_lat, real_lon, lat_range, lon_range, cyclone_center, residuals, grid_size):
    # Преобразуем real_lat и real_lon в тензоры на нужном устройстве
    device = lat_range.device
    real_lat = torch.tensor(real_lat, device=device)
    real_lon = torch.tensor(real_lon, device=device)
    
    # Находим ближайшие индексы
    target_lat_index, target_lon_index = lat_lon_to_index(real_lat, real_lon, lat_range, lon_range, grid_size)
    
    
    # Вычисляем разницу
    delta_lat = target_lat_index - cyclone_center[0]
    delta_lon = target_lon_index - cyclone_center[1]
    
    # Адаптивная скорость движения
    movement_speed = 0.1  # базовая скорость
    distance = np.sqrt(delta_lat**2 + delta_lon**2)
    if distance < 1:
        movement_speed = 1  # увеличиваем скорость при малой дистанции
    
    # Обновляем положение с учётом остатка
    movement_lat = movement_speed * delta_lat + residuals[0]
    movement_lon = movement_speed * delta_lon + residuals[1]
    
    cyclone_center[0] += int(np.round(movement_lat))
    cyclone_center[1] += int(np.round(movement_lon))
    
    # Обновляем остатки
    residuals[0] = movement_lat - int(np.round(movement_lat))
    residuals[1] = movement_lon - int(np.round(movement_lon))
    
    # Ограничиваем индексы границами сетки
    cyclone_center[0] = max(0, min(cyclone_center[0], grid_size - 1))
    cyclone_center[1] = max(0, min(cyclone_center[1], grid_size - 1))
    
    
    # print(f"Шаг {step}:")
    # print(f"  delta_lat: {delta_lat}, delta_lon: {delta_lon}")
    # print(f"  movement_lat: {movement_lat}, movement_lon: {movement_lon}")
    # print(f"  residuals: {residuals}")
    # print(f"  cyclone_center: {cyclone_center}")
    
    return cyclone_center, residuals

def compute_pressure_gradient(pressure, cyclone_center):
    # Используем центральную разность для аппроксимации градиента
    x, y = cyclone_center
    dx = dy = 1  # Пространственный шаг, можно установить в зависимости от сетки

    # Проверяем границы сетки
    x_minus = max(x - 1, 0)
    x_plus = min(x + 1, grid_size - 1)
    y_minus = max(y - 1, 0)
    y_plus = min(y + 1, grid_size - 1)

    # Вычисляем градиенты по x и y
    dp_dx = (pressure[x_plus, y] - pressure[x_minus, y]) / (2 * dx)
    dp_dy = (pressure[x, y_plus] - pressure[x, y_minus]) / (2 * dy)

    # Вычисляем величину градиента давления
    pressure_gradient = torch.sqrt(torch.clamp(dp_dx**2 + dp_dy**2, min=1e-8))

    return pressure_gradient


def update_wind_speed(current_wind_speed, real_wind_speed):
    # Простая модель обновления скорости ветра
    # Здесь мы можем добавить более сложную модель
    updated_wind_speed = current_wind_speed + 0.1 * (real_wind_speed - current_wind_speed)
    return updated_wind_speed


# Функция для динамического изменения спиральной структуры циклона
def apply_dynamic_spiral_structure(pressure, humidity, cyclone_center, step, spiral_a, spiral_b):
    a = spiral_a + 0.05 * step  # Радиус спирали увеличивается с каждым шагом
    b = spiral_b  # Коэффициент закрученности спирали# Коэффициент, определяющий закрученность спирали
    # Создаем сетку индексов
    i_indices = torch.arange(grid_size, device=device).unsqueeze(1).repeat(1, grid_size)
    j_indices = torch.arange(grid_size, device=device).unsqueeze(0).repeat(grid_size, 1)

    # Вычисление расстояния и угла до центра циклона
    distance = torch.sqrt((i_indices - cyclone_center[0])**2 + (j_indices - cyclone_center[1])**2)
    angle = torch.atan2(j_indices - cyclone_center[1], i_indices - cyclone_center[0])

    # Спиральное влияние на давление и влажность
    spiral_radius = a + b * angle
    spiral_influence = torch.exp(-distance / spiral_radius)

    # Обновление значений давления и влажности с учётом спиральной структуры
    pressure_diff = pressure - pressure[cyclone_center[0], cyclone_center[1]]
    pressure = pressure - spiral_influence * pressure_diff
    humidity_diff = humidity[cyclone_center[0], cyclone_center[1]] - humidity
    humidity = humidity + spiral_influence * humidity_diff

    return pressure, humidity


def lat_lon_to_index(lat, lon, lat_range, lon_range, grid_size):
    lat_min, lat_max = lat_range[0], lat_range[-1]
    lon_min, lon_max = lon_range[0], lon_range[-1]
    
    lat_index = int((lat - lat_min) / (lat_max - lat_min) * (grid_size - 1))
    lon_index = int((lon - lon_min) / (lon_max - lon_min) * (grid_size - 1))
    
    # Ограничиваем индексы границами сетки
    lat_index = max(0, min(lat_index, grid_size - 1))
    lon_index = max(0, min(lon_index, grid_size - 1))
    
    return lat_index, lon_index

def compute_wind_vectors(current_wind_speed, pressure, cyclone_center):
    # Вычисляем градиент давления
    x, y = cyclone_center
    x_minus = max(x - 1, 0)
    x_plus = min(x + 1, grid_size - 1)
    y_minus = max(y - 1, 0)
    y_plus = min(y + 1, grid_size - 1)

    dp_dx = (pressure[x_plus, y] - pressure[x_minus, y]) / 2
    dp_dy = (pressure[x, y_plus] - pressure[x, y_minus]) / 2

    # Направление ветра перпендикулярно градиенту давления (с учётом Кориолиса)
    wind_direction_x = -dp_dy
    wind_direction_y = dp_dx

    # Нормализуем направление ветра
    magnitude = torch.sqrt(torch.clamp(wind_direction_x.clone()**2 + wind_direction_y.clone()**2, min=1e-6)) + 1e-8  # Добавляем малое число для избежания деления на ноль
    wind_direction_x /= magnitude
    wind_direction_y /= magnitude

    # Масштабируем по текущей скорости ветра
    wind_speed_x = wind_direction_x * current_wind_speed
    wind_speed_y = wind_direction_y * current_wind_speed

    return wind_speed_x, wind_speed_y


# Функция для обновления состояния циклона
def update_cyclone_state(pressure, temperature, humidity, diffusion_rate, wind_influence, noise_intensity,
                         cyclone_center, lat_grid, lon_grid, lat_range, lon_range, grid_size, step, real_lat, real_lon,
                         real_wind_speed, current_wind_speed, spiral_a, spiral_b, coriolis_coeff, latent_heat_coeff,
                         wind_update_coeff, residuals, use_spiral_points=False):
    # Копирование тензоров для изменения
    # Копирование тензоров для изменения
    new_pressure = pressure.clone().detach().requires_grad_(True)
    new_temperature = temperature.clone().detach().requires_grad_(True)
    new_humidity = humidity.clone().detach().requires_grad_(True)
    
    # Параметры для тепловых вычислений
    L = 2.5e6  # Скрытая теплота испарения воды (в Дж/кг)
    cp_air = 1005  # Теплоёмкость воздуха (Дж/(кг·K))
    rho_air = 1.225  # Плотность воздуха (кг/м³)
    epsilon = 1e-8  # Малое число для избежания деления на ноль
    
    # Обновляем скорость ветра на основе реальных данных
    current_wind_speed = current_wind_speed + wind_update_coeff * (real_wind_speed - current_wind_speed)
    # Ограничиваем значение скорости ветра
    max_wind_speed = 100.0  # Максимально допустимая скорость ветра (м/с)
    current_wind_speed = torch.clamp(current_wind_speed, 0.0, max_wind_speed)
    
    # Извлекаем скалярное значение из current_wind_speed
    wind_speed_value = current_wind_speed.item()
    
    # Вектор скорости ветра (случайные начальные значения)
    wind_speed_x = torch.empty((grid_size, grid_size), device=device).uniform_(-wind_speed_value, wind_speed_value)
    wind_speed_y = torch.empty((grid_size, grid_size), device=device).uniform_(-wind_speed_value, wind_speed_value)
    
    # Вычисляем градиент давления
    pressure_gradient = compute_pressure_gradient(pressure, cyclone_center)
    
    # Эффект Кориолиса
    omega = 7.2921e-5  # Угловая скорость вращения Земли (рад/с)
    latitude = lat_range[cyclone_center[0]]
    f = 2 * omega * torch.sin(torch.deg2rad(latitude))
    coriolis_effect = coriolis_coeff * f
    
    # Избегаем очень малых значений coriolis_effect
    coriolis_effect = coriolis_effect + epsilon
    
    # Вычисляем геострофический ветер
    geostrophic_wind = pressure_gradient.clone() / (rho_air * torch.abs(coriolis_effect).clone())
    geostrophic_wind = torch.clamp(geostrophic_wind, 0.0, max_wind_speed)
    
    # Обновляем текущую скорость ветра
    current_wind_speed = current_wind_speed + wind_update_coeff * (geostrophic_wind - current_wind_speed)
    current_wind_speed = torch.clamp(current_wind_speed, 0.0, max_wind_speed)
    
    # Обновляем wind_speed_value после изменения current_wind_speed
    wind_speed_value = current_wind_speed.item()
    
    # Вычисляем векторы скорости ветра
    wind_speed_x, wind_speed_y = compute_wind_vectors(current_wind_speed, pressure, cyclone_center)
    
    
    delta_t = 0.1
    
    # Шаг 1: Вычисляем k1
    k1_P = dP_dt(pressure, temperature, humidity, diffusion_rate, wind_influence, noise_intensity, wind_speed_x, wind_speed_y)
    k1_T = dT_dt(pressure, temperature, humidity, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, cp_air, rho_air)
    k1_H = dH_dt(pressure, temperature, humidity, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, rho_air)

     # Шаг 2: Вычисляем k2
    pressure_k2 = pressure.clone() + 0.5 * delta_t * k1_P
    temperature_k2 = temperature.clone() + 0.5 * delta_t * k1_T
    humidity_k2 = humidity.clone() + 0.5 * delta_t * k1_H

    k2_P = dP_dt(pressure_k2, temperature_k2, humidity_k2, diffusion_rate, wind_influence, noise_intensity, wind_speed_x, wind_speed_y)
    k2_T = dT_dt(pressure_k2, temperature_k2, humidity_k2, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, cp_air, rho_air)
    k2_H = dH_dt(pressure_k2, temperature_k2, humidity_k2, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, rho_air)

    # Шаг 3: Вычисляем k3
    pressure_k3 = pressure.clone() + 0.5 * delta_t * k2_P
    temperature_k3 = temperature.clone() + 0.5 * delta_t * k2_T
    humidity_k3 = humidity.clone() + 0.5 * delta_t * k2_H

    k3_P = dP_dt(pressure_k3, temperature_k3, humidity_k3, diffusion_rate, wind_influence, noise_intensity, wind_speed_x, wind_speed_y)
    k3_T = dT_dt(pressure_k3, temperature_k3, humidity_k3, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, cp_air, rho_air)
    k3_H = dH_dt(pressure_k3, temperature_k3, humidity_k3, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, rho_air)

    # Шаг 4: Вычисляем k4
    pressure_k4 = pressure.clone() + delta_t * k3_P
    temperature_k4 = temperature.clone() + delta_t * k3_T
    humidity_k4 = humidity.clone() + delta_t * k3_H

    k4_P = dP_dt(pressure_k4, temperature_k4, humidity_k4, diffusion_rate, wind_influence, noise_intensity, wind_speed_x, wind_speed_y)
    k4_T = dT_dt(pressure_k4, temperature_k4, humidity_k4, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, cp_air, rho_air)
    k4_H = dH_dt(pressure_k4, temperature_k4, humidity_k4, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y,
          latent_heat_coeff, L, rho_air)
    
    
    
    # Обновляем значения давления, температуры и влажности
    new_pressure = pressure + (delta_t / 6.0) * (k1_P + 2 * k2_P + 2 * k3_P + k4_P)
    new_temperature = temperature + (delta_t / 6.0) * (k1_T + 2 * k2_T + 2 * k3_T + k4_T)
    new_humidity = humidity + (delta_t / 6.0) * (k1_H + 2 * k2_H + 2 * k3_H + k4_H)

    # Применяем ограничения и дополнительные процессы (как и ранее)
    # Ограничиваем значения давления, температуры и влажности в физически допустимых пределах
    new_pressure = torch.clamp(new_pressure, 870, 1024)
    new_temperature = torch.clamp(new_temperature, -77, 40)
    new_humidity = torch.clamp(new_humidity, 0.0, 1.0)

    
    # Влияние ветра - перенос значений
    wind_x = wind_speed_x.long()
    wind_y = wind_speed_y.long()
    i_indices = (torch.arange(grid_size, device=device).unsqueeze(1).repeat(1, grid_size) + wind_x) % grid_size
    j_indices = (torch.arange(grid_size, device=device).unsqueeze(0).repeat(grid_size, 1) + wind_y) % grid_size

    new_pressure = new_pressure + wind_influence * pressure[i_indices, j_indices]
    new_temperature = new_temperature + wind_influence * temperature[i_indices, j_indices]
    new_humidity = new_humidity + wind_influence * humidity[i_indices, j_indices]

    delta_humidity = torch.clamp(humidity - new_humidity, min=0)
    heat_release = latent_heat_coeff * L * delta_humidity
    temperature_increase = heat_release / (cp_air * rho_air)
    new_temperature = new_temperature + temperature_increase
    
    # Взаимосвязь давления и температуры
    temp_effect = -0.01 * (pressure - 1010.0)  # Понижение давления приводит к повышению температуры
    new_temperature = new_temperature + temp_effect

    # Взаимосвязь влажности и давления
    new_pressure = torch.where(new_humidity > 0.9, new_pressure - 0.5, new_pressure)

    # Добавление стохастического шума для большей динамичности
    new_pressure = new_pressure + noise_intensity * torch.empty((grid_size, grid_size), device=device).uniform_(-1, 1)
    new_temperature = new_temperature + noise_intensity * torch.empty((grid_size, grid_size), device=device).uniform_(-1, 1)
    new_humidity = new_humidity + noise_intensity * torch.empty((grid_size, grid_size), device=device).uniform_(-0.05, 0.05)

    # Обновление центра циклона с учетом реальных данных
    cyclone_center, residuals = update_cyclone_center(real_lat, real_lon, lat_range, lon_range, cyclone_center, residuals, grid_size)

    # Динамическое изменение спиральной структуры циклона
    if not use_spiral_points: # NEW условие
        new_pressure, new_humidity = apply_dynamic_spiral_structure(new_pressure, new_humidity, cyclone_center, step, spiral_a, spiral_b)
        
    return new_pressure, new_temperature, new_humidity, cyclone_center, lat_grid, lon_grid, current_wind_speed, residuals


def compute_total_loss(predicted_pressures, real_pressures, predicted_positions, real_positions, predicted_wind_speeds, real_wind_speeds):
    criterion = nn.MSELoss()
    pressure_loss = criterion(predicted_pressures, real_pressures)
    position_loss = criterion(predicted_positions, real_positions)
    wind_loss = criterion(predicted_wind_speeds, real_wind_speeds)
    total_loss = pressure_loss + position_loss + wind_loss
    return total_loss


# Создание модели для подбора гиперпараметров с использованием PyTorch
class CycloneHyperparameterModel(nn.Module):
    def __init__(self):
        super(CycloneHyperparameterModel, self).__init__()
        self.diffusion_rate = nn.Parameter(torch.tensor(0.1, device=device))
        self.wind_influence = nn.Parameter(torch.tensor(0.1, device=device))
        self.wind_influence = nn.Parameter(torch.clamp(self.wind_influence, min=0.01))
        self.noise_intensity = nn.Parameter(torch.tensor(0.1, device=device))
        # Новые параметры
        self.spiral_a = nn.Parameter(torch.tensor(20.0, device=device))
        self.spiral_b = nn.Parameter(torch.tensor(3.0, device=device))
        self.coriolis_coeff = nn.Parameter(torch.tensor(1.0, device=device))
        self.latent_heat_coeff = nn.Parameter(torch.tensor(1.0, device=device))
        self.wind_update_coeff = nn.Parameter(torch.tensor(0.1, device=device))

    def forward(self):
        return (self.diffusion_rate, self.wind_influence, self.noise_intensity,
                self.spiral_a, self.spiral_b, self.coriolis_coeff,
                self.latent_heat_coeff, self.wind_update_coeff)

def mainTrain(gui, num_ep=5, lr=1e-3, weight_decay=1e-5, patience=5, factor=0.5, visualize=True):
    # Инициализация модели, оптимизатора и функции потерь
    model = CycloneHyperparameterModel().to(device)

    optimizer = optim.Adam(model.parameters(), lr = lr, weight_decay = weight_decay)  # Уменьшенная скорость обучения для более точной адаптации
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience = patience, factor = factor)


    # Перевод реальных данных давления в формат тензора для PyTorch
    real_pressure_data = torch.tensor(real_data['WMO_PRES'].values, dtype=torch.float32, device=device)
    real_wind_data = torch.tensor(real_data['WMO_WIND'].values, dtype=torch.float32, device=device)
    real_lat_data = torch.tensor(real_data['LAT'].astype(float).values, dtype=torch.float32, device=device)
    real_lon_data = torch.tensor(real_data['LON'].astype(float).values, dtype=torch.float32, device=device)
    real_time_data = real_data['ISO_TIME'].values




    # Обучение модели для подбора гиперпараметров
    num_epochs = num_ep # Количество эпох для обучения
    dataset_length = min(len(real_pressure_data), time_steps)

    loss_history = []  # История изменения функции потерь
    parameter_history = {'diffusion_rate': [], 'wind_influence': [], 'noise_intensity': []}  # История изменения параметров


    for epoch in tqdm(range(num_epochs), desc="Обучение модели", unit="эпоха"):
        optimizer.zero_grad()

        # Получаем текущие значения гиперпараметров из модели
        (diffusion_rate, wind_influence, noise_intensity, spiral_a, spiral_b, coriolis_coeff, latent_heat_coeff, wind_update_coeff) = model()

        # Инициализация состояния атмосферы
        pressure, temperature, humidity, cyclone_center, lat_grid, lon_grid, lat_range, lon_range = initialize_atmosphere(grid_size, initial_pressure_center, initial_lat, initial_lon)
        
        # Загружаем точки спирали
        spiral_points = load_spiral_points('spiral_points3.txt')
        use_spiral_points = (len(spiral_points) > 0)  # NEW логика

        if use_spiral_points:
            # Масштабируем точки, как прежде
            xs = [p[0] for p in spiral_points]
            ys = [p[1] for p in spiral_points]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            x_c, y_c = spiral_points[0]
            
            xs_shifted = [x - x_c for x in xs]
            ys_shifted = [y - y_c for y in ys]
            
            R = 10.0
            x_range = x_max - x_min
            y_range = y_max - y_min
            max_range = max(x_range, y_range)
            
            if max_range == 0:
                scale = 1.0
            else:
                scale = (2*R) / max_range

            center_lat = lat_range[grid_size//2].item()
            center_lon = lon_range[grid_size//2].item()
            
            xs_scaled = [x * scale for x in xs_shifted]
            ys_scaled = [y * scale for y in ys_shifted]
            
            final_xs = [center_lon + x for x in xs_scaled]
            final_ys = [center_lat + y for y in ys_scaled]
            
            spiral_points = [(fx, fy) for fx, fy in zip(final_xs, final_ys)]

            # Применяем пользовательскую спираль к pressure
            pressure = apply_user_spiral_points(pressure, lat_range, lon_range, grid_size, spiral_points, initial_lat, initial_lon)
            
        
        current_wind_speed = initial_wind_speed
        residuals = [0.0, 0.0]  # [residual_lat, residual_lon]
        # Обновление состояния циклона в течение time_steps и расчёт ошибки
        predicted_pressures = []
        predicted_positions = []
        predicted_wind_speeds = []
        real_pressures = []
        real_positions = []
        real_wind_speeds = []
        
        
        for step in trange(dataset_length, desc="Обновление состояния", unit="шаг", leave=False):
            real_lat = real_lat_data[step].cpu().item()
            real_lon = real_lon_data[step].cpu().item()
            real_pressure = real_pressure_data[step]
            real_wind_speed = real_wind_data[step].cpu().item()
            current_time = real_time_data[step]
            
            pressure, temperature, humidity, cyclone_center, lat_grid, lon_grid, current_wind_speed, residuals = update_cyclone_state(
                pressure, temperature, humidity,
                diffusion_rate, wind_influence, noise_intensity,
                cyclone_center, lat_grid, lon_grid, lat_range, lon_range, grid_size, step, real_lat, real_lon,
                real_wind_speed, current_wind_speed, spiral_a, spiral_b, coriolis_coeff, latent_heat_coeff, wind_update_coeff, residuals, use_spiral_points=use_spiral_points
            )
            
            predicted_pressure = pressure[cyclone_center[0], cyclone_center[1]]
            predicted_pressures.append(predicted_pressure)
            predicted_positions.append(torch.tensor([lat_range[cyclone_center[0]], lon_range[cyclone_center[1]]], device=device))
            predicted_wind_speeds.append(current_wind_speed.clone().detach())
            
            # Сохраняем реальные значения
            real_pressures.append(real_pressure)
            real_positions.append(torch.tensor([real_lat, real_lon], device=device))
            real_wind_speeds.append(torch.tensor(real_wind_speed, device=device))
            
            
            
        
        # Преобразуем списки в тензоры
        predicted_pressures = torch.stack(predicted_pressures)
        predicted_positions = torch.stack(predicted_positions)
        predicted_wind_speeds = torch.stack(predicted_wind_speeds)
        real_pressures = torch.stack(real_pressures)
        real_positions = torch.stack(real_positions)
        real_wind_speeds = torch.stack(real_wind_speeds)

        # Вычисляем функцию потерь
        total_loss = compute_total_loss(predicted_pressures, real_pressures, predicted_positions, real_positions, predicted_wind_speeds, real_wind_speeds)
        
        
        total_loss.backward()
        optimizer.step()
        scheduler.step(total_loss)
        
        # Сохраняем значения функции потерь и гиперпараметров
        loss_history.append(total_loss.item())
        parameter_history['diffusion_rate'].append(diffusion_rate.item())
        parameter_history['wind_influence'].append(wind_influence.item())
        parameter_history['noise_intensity'].append(noise_intensity.item())

        gui.progress_bar.setValue(gui.progress_bar.value() + 100//num_epochs)

        

    pressure, temperature, humidity, cyclone_center, lat_grid, lon_grid, lat_range, lon_range = initialize_atmosphere(
        grid_size, initial_pressure_center, initial_lat, initial_lon)
    current_wind_speed = initial_wind_speed  # Начальная скорость ветра

    # Получаем оптимизированные параметры из модели
    (diffusion_rate, wind_influence, noise_intensity, spiral_a, spiral_b, coriolis_coeff, latent_heat_coeff, wind_update_coeff) = model()

    # Инициализация состояния атмосферы
    pressure, temperature, humidity, cyclone_center, lat_grid, lon_grid, lat_range, lon_range = initialize_atmosphere(
        grid_size, initial_pressure_center, initial_lat, initial_lon)
    current_wind_speed = initial_wind_speed

    simulation_results = []
    residuals = [0.0, 0.0]

    pressure_evolution = []
    temperature_evolution = []
    humidity_evolution = []


    for step in trange(dataset_length, desc="Моделирование циклона", unit="шаг"):
        
        # Обновляем состояние циклона без обновления по реальным данным
        pressure, temperature, humidity, cyclone_center, lat_grid, lon_grid, current_wind_speed, residuals = update_cyclone_state(
            pressure, temperature, humidity,
            diffusion_rate, wind_influence, noise_intensity,
            cyclone_center, lat_grid, lon_grid, lat_range, lon_range, grid_size, step, real_lat_data[step].cpu().item(), real_lon_data[step].cpu().item(),
            real_wind_data[step].cpu().item(), current_wind_speed, spiral_a, spiral_b, coriolis_coeff, latent_heat_coeff, wind_update_coeff, residuals
        )


        # Save grid data for this time step
        pressure_evolution.append(pressure.clone().detach().cpu().numpy())
        temperature_evolution.append(temperature.clone().detach().cpu().numpy())
        humidity_evolution.append(humidity.clone().detach().cpu().numpy())

        # Сохраняем результаты моделирования
        model_lat = lat_range[cyclone_center[0]].item()
        model_lon = lon_range[cyclone_center[1]].item()
        model_pressure = pressure[cyclone_center[0], cyclone_center[1]].item()
        model_wind_speed = current_wind_speed.item()

        simulation_results.append({
            'SID': selected_sid,
            'ISO_TIME': real_time_data[step],
            'LAT': model_lat,
            'LON': model_lon,
            'WMO_PRES': model_pressure,
            'WMO_WIND': model_wind_speed
        })
        

    np.savez_compressed('',
                        pressure=np.array(pressure_evolution),
                        temperature=np.array(temperature_evolution),
                        humidity=np.array(humidity_evolution))

    # Сохранение результатов моделирования в CSV файл
    model_results_df = pd.DataFrame(simulation_results)
    model_results_df.to_csv('', index=False)

    # Проверяем размеры списков
    print(f"Количество значений функции потерь: {len(loss_history)}")
    #print(f"Количество сохраненных полей давления: {len(all_pressure_fields)}")

    # Визуализация изменения функции потерь по эпохам
    
    gui.forced_close = True
    gui.close()
    if not visualize: return

    plt.figure(figsize=(10, 6), num="График функции потерь")
    plt.plot(loss_history, marker='o')
    plt.xlabel('Эпоха')
    plt.ylabel('Функция потерь')
    plt.title('Изменение функции потерь по эпохам')
    plt.grid(True)

    plt.gcf().set_facecolor('#d3d3d3')

    plt.show()

    # # Визуализация эволюции тропического циклона
    # fig, ax = plt.subplots(figsize=(6, 6))
    # cax = ax.imshow(all_pressure_fields[0], cmap='viridis', vmin=np.min(all_pressure_fields), vmax=np.max(all_pressure_fields))
    # fig.colorbar(cax)

    # def animate(i):
    #     cax.set_data(all_pressure_fields[i])
    #     ax.set_title(f'Шаг времени {i}')
    #     return cax,

    # ani = animation.FuncAnimation(fig, animate, frames=len(all_pressure_fields), interval=200, blit=False)
    # plt.show()

    # # Сохранение анимации (при необходимости)
    # # ani.save('cyclone_evolution.gif', writer='imagemagick')


app = QApplication(sys.argv)
window = ParameterEditor()
window.show()
sys.exit(app.exec())