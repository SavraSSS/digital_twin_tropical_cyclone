import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

# Загрузка данных IBTrACS и результатов моделирования
ibtracs_data = pd.read_csv('C:/Users/Петр/Documents/Программирование/7сем/циклоны/preprocessed_data1979042S05170.csv', skiprows=[1], low_memory=False)
model_data = pd.read_csv('C:/Users/Петр/Documents/Программирование/7сем/циклоны/model_cyclone_simulation_resultsCUSTOM.csv', low_memory=False)

# Предобработка данных
# Убираем все строки, где широта, долгота, давление или скорость ветра не являются числовыми
numeric_columns = ['LAT', 'LON', 'WMO_PRES', 'WMO_WIND']
for col in numeric_columns:
    ibtracs_data[col] = pd.to_numeric(ibtracs_data[col], errors='coerce')
    model_data[col] = pd.to_numeric(model_data[col], errors='coerce')

# Преобразуем колонку ISO_TIME в формат datetime для обоих наборов данных
date_format = "%Y-%m-%d %H:%M:%S"
ibtracs_data['ISO_TIME'] = pd.to_datetime(ibtracs_data['ISO_TIME'], format=date_format, errors='coerce')
model_data['ISO_TIME'] = pd.to_datetime(model_data['ISO_TIME'], format=date_format, errors='coerce')

# Удаление строк с некорректными данными (NaN)
ibtracs_data = ibtracs_data.dropna(subset=['ISO_TIME', 'LAT', 'LON', 'WMO_PRES', 'WMO_WIND'])
model_data = model_data.dropna(subset=['ISO_TIME', 'LAT', 'LON', 'WMO_PRES', 'WMO_WIND'])

# Удаление дубликатов временных меток
ibtracs_data = ibtracs_data.drop_duplicates(subset=['ISO_TIME'])
model_data = model_data.drop_duplicates(subset=['ISO_TIME'])

# Приведение временных шагов к единому масштабу
common_start_time = max(ibtracs_data['ISO_TIME'].min(), model_data['ISO_TIME'].min())
common_end_time = min(ibtracs_data['ISO_TIME'].max(), model_data['ISO_TIME'].max())

# Создание временного диапазона с шагом 9 часов (или другим, соответствующим вашим данным)
time_step_hours = 6  # Измените на соответствующее значение
common_time_range = pd.date_range(start=common_start_time, end=common_end_time, freq=f'{time_step_hours}H')

# Применение интерполяции для обоих наборов данных
ibtracs_data = ibtracs_data.set_index('ISO_TIME').reindex(common_time_range).interpolate(method='time').reset_index().rename(columns={'index': 'ISO_TIME'})
model_data = model_data.set_index('ISO_TIME').reindex(common_time_range).interpolate(method='time').reset_index().rename(columns={'index': 'ISO_TIME'})

# Убедимся, что у нас есть совпадающие временные шаги
common_times = pd.merge(ibtracs_data[['ISO_TIME']], model_data[['ISO_TIME']], on='ISO_TIME', how='inner')
if common_times.empty:
    print("Не найдено совпадающих временных шагов после интерполяции. Проверьте правильность данных и формат даты.")
else:
    print(f"Совпадающие временные шаги после интерполяции: {len(common_times)}")
    
    # Отфильтровываем только совпадающие временные шаги
    ibtracs_data = ibtracs_data[ibtracs_data['ISO_TIME'].isin(common_times['ISO_TIME'])].reset_index(drop=True)
    model_data = model_data[model_data['ISO_TIME'].isin(common_times['ISO_TIME'])].reset_index(drop=True)
    
    
    
    # Визуализация треков циклона
    plt.figure(figsize=(10, 6))
    plt.plot(ibtracs_data['LON'], ibtracs_data['LAT'], 'bo-', label='Реальный циклон')
    plt.plot(model_data['LON'], model_data['LAT'], 'ro-', label='Модельный циклон')
    plt.xlabel('Долгота')
    plt.ylabel('Широта')
    plt.title('Сравнение треков циклона')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Визуализация давления в центре циклона
    plt.figure(figsize=(10, 6))
    plt.plot(ibtracs_data['ISO_TIME'], ibtracs_data['WMO_PRES'], 'b-', label='Реальный циклон')
    plt.plot(model_data['ISO_TIME'], model_data['WMO_PRES'], 'r--', label='Модельный циклон')
    plt.xlabel('Время')
    plt.ylabel('Давление (гПа)')
    plt.title('Сравнение давления в центре циклона')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Визуализация скорости ветра
    plt.figure(figsize=(10, 6))
    plt.plot(ibtracs_data['ISO_TIME'], ibtracs_data['WMO_WIND'], 'b-', label='Реальный циклон')
    plt.plot(model_data['ISO_TIME'], model_data['WMO_WIND'], 'r--', label='Модельный циклон')
    plt.xlabel('Время')
    plt.ylabel('Скорость ветра (узлы)')
    plt.title('Сравнение скорости ветра')
    plt.legend()
    plt.grid(True)
    plt.show()
    pressure_difference = ibtracs_data['WMO_PRES'] - model_data['WMO_PRES']
    
    plt.figure(figsize=(10, 6))
    plt.plot(ibtracs_data['ISO_TIME'], pressure_difference, 'k-')
    plt.xlabel('Время')
    plt.ylabel('Разница в давлении (гПа)')
    plt.title('Разница в давлении между реальным и модельным циклонами')
    plt.grid(True)
    plt.show()
    
    # Вычисление расстояния между реальным и модельным положением циклона на каждом шаге
    from math import radians, sin, cos, sqrt, atan2

    def haversine(lat1, lon1, lat2, lon2):
        # Радиус Земли в километрах
        R = 6371.0
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        return R * c  # Расстояние в километрах

    distances = []
    for idx in range(len(ibtracs_data)):
        real_lat = ibtracs_data.loc[idx, 'LAT']
        real_lon = ibtracs_data.loc[idx, 'LON']
        model_lat = model_data.loc[idx, 'LAT']
        model_lon = model_data.loc[idx, 'LON']
        distance = haversine(real_lat, real_lon, model_lat, model_lon)
        distances.append(distance)
    
    plt.figure(figsize=(10, 6))
    plt.plot(ibtracs_data['ISO_TIME'], distances, 'g-')
    plt.xlabel('Время')
    plt.ylabel('Расстояние (км)')
    plt.title('Расстояние между реальным и модельным положением циклона')
    plt.grid(True)
    plt.show()

    # Вычисление средней ошибки
    mean_distance = np.mean(distances)
    print(f"Среднее расстояние между реальным и модельным положением циклона: {mean_distance:.2f} км")
     # Вычисление разницы в давлении
    pressure_difference = ibtracs_data['WMO_PRES'] - model_data['WMO_PRES']
    mean_pressure_difference = pressure_difference.abs().mean()
    print(f"Средняя разница в давлении между реальным и модельным циклонами: {mean_pressure_difference:.2f} гПа")

    # Вычисление разницы в скорости ветра
    wind_difference = ibtracs_data['WMO_WIND'] - model_data['WMO_WIND']
    mean_wind_difference = wind_difference.abs().mean()
    print(f"Средняя разница в скорости ветра между реальным и модельным циклонами: {mean_wind_difference:.2f} узлов")
