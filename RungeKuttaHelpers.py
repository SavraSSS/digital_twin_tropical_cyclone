import torch
import torch.nn.functional as F

def laplacian(field):
    return (
        field[2:, 1:-1] + field[:-2, 1:-1] +
        field[1:-1, 2:] + field[1:-1, :-2] - 4 * field[1:-1, 1:-1]
    )

def gradient_x(field):
    return (field[2:, 1:-1] - field[:-2, 1:-1]) / 2

def gradient_y(field):
    return (field[1:-1, 2:] - field[1:-1, :-2]) / 2


def dH_dt(pressure, temperature, humidity, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y, latent_heat_coeff, L, rho_air):
    target_shape = pressure.shape
    humidity = torch.clamp(humidity, min=0.0, max=1.0)
    # Диффузия влажности
    diffusion_humidity = diffusion_rate * laplacian(humidity)
    
    # Адвекия (перенос) влажности ветром
    advection_humidity = -wind_influence * (wind_speed_x * gradient_x(humidity) + wind_speed_y * gradient_y(humidity))
    
    # Испарение и конденсация
    # Предположим, что при относительной влажности выше 100% происходит конденсация
    # При относительной влажности ниже некоторого порога происходит испарение
    saturation_humidity = 1.0  # 100% относительной влажности
    condensation_rate = torch.zeros_like(humidity)
    evaporation_rate = torch.zeros_like(humidity)
    
    # Конденсация при превышении насыщения
    supersaturation = humidity - saturation_humidity
    condensation_rate = torch.where(supersaturation > 0, -supersaturation, condensation_rate)
    
    # Испарение при низкой влажности (например, ниже 80%)
    evaporation_threshold = 0.8
    undersaturation = evaporation_threshold - humidity
    evaporation_rate = torch.where(undersaturation > 0, undersaturation * 0.1, evaporation_rate)
    
    
    diffusion_humidity = F.interpolate(diffusion_humidity.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    advection_humidity = F.interpolate(advection_humidity.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    condensation_rate = F.interpolate(condensation_rate.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    evaporation_rate = F.interpolate(evaporation_rate.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    
    # Общая скорость изменения влажности
    rate_of_change_humidity = diffusion_humidity + advection_humidity + condensation_rate + evaporation_rate
    
    return rate_of_change_humidity


def dT_dt(pressure, temperature, humidity, diffusion_rate, wind_influence, wind_speed_x, wind_speed_y, latent_heat_coeff, L, cp_air, rho_air):
    
    # Ограничение значений для предотвращения некорректных расчетов
    temperature = torch.clamp(temperature, min=-77.0, max=40.0)  # Температура в допустимых пределах
    humidity = torch.clamp(humidity, min=0.0, max=1.0)
    # Диффузия температуры
    diffusion_temperature = diffusion_rate * laplacian(temperature)
    
    #Приведение всех тензоров к одному размеру через интерполяцию
    target_shape = pressure.shape
    diffusion_temperature = F.interpolate(temperature.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    humidity = F.interpolate(humidity.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    
    
    # Адвекия (перенос) температуры ветром
    advection_temperature = -wind_influence * (wind_speed_x * gradient_x(temperature) + wind_speed_y * gradient_y(temperature))
    advection_temperature = F.interpolate(temperature.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    
    # Выделение скрытой теплоты при конденсации
    saturation_humidity = 1.0  # 100% относительной влажности
    supersaturation = humidity - saturation_humidity
    condensation_rate = torch.where(supersaturation > 0, supersaturation, torch.zeros_like(humidity))
    
    # Вычисляем тепловой эффект от конденсации
    heat_release = latent_heat_coeff * L * condensation_rate  # Вт/м²
    temperature_increase = heat_release / (cp_air * rho_air)
    
    # Общая скорость изменения температуры
    rate_of_change_temperature = diffusion_temperature + advection_temperature + temperature_increase
    
    return rate_of_change_temperature

def dP_dt(pressure, temperature, humidity, diffusion_rate, wind_influence, noise_intensity, wind_speed_x, wind_speed_y):
    # Приведение всех тензоров к одному размеру через интерполяцию
    target_shape = pressure.shape
    temperature = F.interpolate(temperature.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze()
    humidity = F.interpolate(humidity.unsqueeze(0).unsqueeze(0), size=target_shape, mode='bilinear', align_corners=False).squeeze()
    pressure = torch.clamp(pressure, min=1e-6)
    
    # Вычисление изменений давления
    diffusion_pressure = diffusion_rate * torch.gradient(pressure)[0]  # Пример вычисления диффузии
    wind_pressure = wind_influence * (wind_speed_x + wind_speed_y)
    noise_pressure = noise_intensity * torch.randn_like(pressure)



    # Убедимся, что все тензоры имеют одинаковую форму
    assert diffusion_pressure.shape == noise_pressure.shape, "Тензоры имеют различные размеры после интерполяции"

    rate_of_change_pressure = diffusion_pressure + wind_pressure + noise_pressure
    return rate_of_change_pressure