"""
A harder version of ThermalEnv, with the same controls and observations.

What is new: electricity prices that change through the day, people who come and go,
seasons, and a heat pump that works harder in extreme weather. Planning ahead
(such as pre-cooling before the evening price peak) can therefore pay off.
"""
import numpy as np

from thermal_env import ThermalEnv


def cooling_load_factor(outdoor):
    """Electricity per unit of cooling, relative to a 35C day."""
    return 3.5 / np.clip(3.5 - 0.1 * (outdoor - 35), 2.0, 6.0)


def heating_load_factor(outdoor):
    """Electricity per unit of heating, on the same scale as cooling."""
    return 3.5 / np.clip(3.5 + 0.08 * (outdoor - 7), 1.5, 5.0)


class ThermalEnvV2(ThermalEnv):
    # (from hour, price)
    TARIFF = [(0, 0.10), (6, 0.18), (16, 0.40), (21, 0.18), (23, 0.10)]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        rng = self.np_random
        day = (options or {}).get("day_of_year", rng.uniform(0, 365))
        self.mean_outdoor = 20 - 10 * np.cos(2 * np.pi * (day - 15) / 365)
        self.weather_noise = rng.normal(0, 2.0)
        self.weather_condition = rng.choice([0, 1, 2])
        self._new_day()
        self._set_outside()
        return self._get_obs(), {}

    def _new_day(self):
        self.price_level = self.np_random.uniform(0.8, 1.2)
        self.arrive = np.clip(self.np_random.normal(8.5, 0.75), 6, 10.5)
        self.leave = np.clip(self.np_random.normal(18.0, 1.0), 15.5, 21)

    def _set_outside(self):
        hour = self.time_of_day
        daily = 6 * np.sin(2 * np.pi * (hour - 9) / 24)  # hottest at 15:00
        self.outdoor_temp = np.clip(self.mean_outdoor + daily + self.weather_noise, 5, 45)
        self.energy_price = self.price_level * [p for start, p in self.TARIFF if hour >= start][-1]
        self.occupancy = int(self.arrive <= hour < self.leave)
        clouds = [1.0, 0.4, 0.15][self.weather_condition]
        self.solar_gen = 4.0 * clouds * max(0.0, np.sin(np.pi * (hour - 6) / 12))

    def _update_weather(self):
        # Always the same number of random draws, so the weather never depends on the controller.
        self.weather_noise = 0.98 * self.weather_noise + self.np_random.normal(0, 0.4)
        change, new = self.np_random.random(), self.np_random.choice([0, 1, 2])
        if change < 0.05:
            self.weather_condition = new
        if self.time_of_day == 0:
            self._new_day()
        self._set_outside()

    def _hvac_load(self, modes, fans):
        cool, heat = cooling_load_factor(self.outdoor_temp), heating_load_factor(self.outdoor_temp)
        # Eco cools half as much, so here it also uses half the electricity.
        factor = [0.0, cool, heat, 0.5 * cool]
        return sum((fans[k] + 1) * factor[modes[k]] for k in range(3))
