import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd

# 1. Загрузка данных из файлов
# Загрузка эволюции полей давления, температуры и влажности
data = np.load('C:/Users/Петр/Documents/Программирование/7сем/циклоны/full_grid_evolution_data.npz')
pressure_evolution = data['pressure']
temperature_evolution = data['temperature']
humidity_evolution = data['humidity']

# Загрузка данных о положении центра циклона
simulation_results = pd.read_csv('C:/Users/Петр/Documents/Программирование/7сем/циклоны/model_cyclone_simulation_resultsCUSTOM.csv')

# 2. Подготовка сетки координат
grid_size = pressure_evolution.shape[1]  # Размер сетки (предполагается квадратная сетка)

# Получаем начальные значения широты и долготы из результатов моделирования
initial_lat = simulation_results['LAT'].iloc[0]
initial_lon = simulation_results['LON'].iloc[0]

delta_lat = 140 
delta_lon = 140

lat_range = np.linspace(initial_lat - delta_lat/2, initial_lat + delta_lat/2, grid_size)
lon_range = np.linspace(initial_lon - delta_lon/2, initial_lon + delta_lon/2, grid_size)

lon_grid, lat_grid = np.meshgrid(lon_range, lat_range)

# 3. Подготовка фигуры и осей для анимации
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Вычисляем минимальные и максимальные значения для нормализации цветовых шкал
pressure_min, pressure_max = pressure_evolution.min(), pressure_evolution.max()
temperature_min, temperature_max = temperature_evolution.min(), temperature_evolution.max()
humidity_min, humidity_max = humidity_evolution.min(), humidity_evolution.max()

# Создаем начальные графики
pressure_plot = axes[0].imshow(pressure_evolution[0], cmap='viridis', 
                               extent=[lon_range[0], lon_range[-1], lat_range[0], lat_range[-1]],
                               vmin=pressure_min, vmax=pressure_max, origin='lower')
axes[0].set_title('Давление')
axes[0].set_xlabel('Долгота')
axes[0].set_ylabel('Широта')
pressure_cbar = fig.colorbar(pressure_plot, ax=axes[0])

temperature_plot = axes[1].imshow(temperature_evolution[0], cmap='hot', 
                                  extent=[lon_range[0], lon_range[-1], lat_range[0], lat_range[-1]],
                                  vmin=temperature_min, vmax=temperature_max, origin='lower')
axes[1].set_title('Температура')
axes[1].set_xlabel('Долгота')
axes[1].set_ylabel('Широта')
temperature_cbar = fig.colorbar(temperature_plot, ax=axes[1])

humidity_plot = axes[2].imshow(humidity_evolution[0], cmap='Blues', 
                               extent=[lon_range[0], lon_range[-1], lat_range[0], lat_range[-1]],
                               vmin=humidity_min, vmax=humidity_max, origin='lower')
axes[2].set_title('Влажность')
axes[2].set_xlabel('Долгота')
axes[2].set_ylabel('Широта')
humidity_cbar = fig.colorbar(humidity_plot, ax=axes[2])

# Инициализируем пути движения центра циклона
pressure_cyclone_path, = axes[0].plot([], [], 'r-', lw=2)
pressure_cyclone_point, = axes[0].plot([], [], 'ro')

temperature_cyclone_path, = axes[1].plot([], [], 'r-', lw=2)
temperature_cyclone_point, = axes[1].plot([], [], 'ro')

humidity_cyclone_path, = axes[2].plot([], [], 'r-', lw=2)
humidity_cyclone_point, = axes[2].plot([], [], 'ro')

# Списки для хранения позиций центра циклона
cyclone_path_lon = []
cyclone_path_lat = []

# 4. Определение функции для обновления кадров анимации
def animate(i):
    # Обновляем данные для каждого графика
    pressure_plot.set_data(pressure_evolution[i])
    temperature_plot.set_data(temperature_evolution[i])
    humidity_plot.set_data(humidity_evolution[i])

    # Обновляем позиции центра циклона
    cyclone_lat = simulation_results['LAT'].iloc[i]
    cyclone_lon = simulation_results['LON'].iloc[i]

    cyclone_path_lon.append(cyclone_lon)
    cyclone_path_lat.append(cyclone_lat)

    # Обновляем пути движения и текущую позицию
    pressure_cyclone_path.set_data(cyclone_path_lon, cyclone_path_lat)
    pressure_cyclone_point.set_data([cyclone_lon], [cyclone_lat])  # Изменение здесь

    temperature_cyclone_path.set_data(cyclone_path_lon, cyclone_path_lat)
    temperature_cyclone_point.set_data([cyclone_lon], [cyclone_lat])  # И здесь

    humidity_cyclone_path.set_data(cyclone_path_lon, cyclone_path_lat)
    humidity_cyclone_point.set_data([cyclone_lon], [cyclone_lat])  # И здесь

    # Обновляем заголовки с указанием времени
    time_str = simulation_results['ISO_TIME'].iloc[i]
    axes[0].set_title(f'Давление на временном шаге {i}\n{time_str}')
    axes[1].set_title(f'Температура на временном шаге {i}\n{time_str}')
    axes[2].set_title(f'Влажность на временном шаге {i}\n{time_str}')

    return (pressure_plot, temperature_plot, humidity_plot,
            pressure_cyclone_path, pressure_cyclone_point,
            temperature_cyclone_path, temperature_cyclone_point,
            humidity_cyclone_path, humidity_cyclone_point)

# 5. Создание и отображение анимации
anim = animation.FuncAnimation(fig, animate, frames=pressure_evolution.shape[0], interval=200, blit=False)

plt.tight_layout()
plt.show()

# 6. (Опционально) Сохранение анимации в файл

anim.save('cyclone_evolution_animation170RK.gif', writer='pillow', fps=10)
