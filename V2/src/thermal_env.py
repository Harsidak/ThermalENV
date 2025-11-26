import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import csv
import os
import time

class ThermalEnv(gym.Env):
    """
    Next-Generation Intelligent Building Control Environment
    
    State Space (19 dims):
    - Indoor: Temp (3 zones), Humidity, CO2, AQI
    - Outdoor: Temp, Humidity, Weather Condition (Sunny/Cloudy/Rainy), Solar Irradiance
    - Energy: Price, Battery Level, Grid Status
    - System: Occupancy, Time of Day
    
    Action Space (MultiDiscrete):
    - HVAC Mode (3 zones): [Off, Cool, Heat, Eco]
    - Fan Speed (3 zones): [Off, Low, Medium, High]
    - Ventilation: [Off, Low, High]
    - Air Purifier: [Off, On]
    - Dehumidifier: [Off, On]
    """

    def __init__(self, user_comfort_profile=None, enable_comfort_signal=False, safety_shield=False):
        super(ThermalEnv, self).__init__()

        # --- New Features Config ---
        self.user_comfort_profile = user_comfort_profile or {}
        self.enable_comfort_signal = enable_comfort_signal
        self.safety_shield = safety_shield
        
        # Default Comfort Profile if not provided but enabled
        if self.user_comfort_profile:
            self.target_temp = self.user_comfort_profile.get('target_temp', 22.0)
            self.target_humidity = self.user_comfort_profile.get('target_humidity', 45.0)
        else:
            self.target_temp = 22.0
            self.target_humidity = 45.0  # %
        self.max_co2 = 800.0  # ppm
        self.max_aqi = 50.0
        self.battery_capacity = 10.0  # kWh
        
        # --- Observation Space ---
        # 0-2: Zone Temps (15-35)
        # 3: Indoor Humidity (20-90%)
        # 4: CO2 Level (400-2000 ppm)
        # 5: AQI (0-500)
        # 6: Outdoor Temp (5-45)
        # 7: Outdoor Humidity (20-100%)
        # 8: Weather Condition (0: Sunny, 1: Cloudy, 2: Rainy)
        # 9: Solar Generation (kW)
        # 10: Energy Price ($/kWh)
        # 11: Battery Level (0-100%)
        # 12: Occupancy (0 or 1)
        # 13: Time of Day (0-24)
        # 14: Comfort Signal (0-1) - Optional
        
        base_low = [15]*3 + [20, 400, 0, 5, 20, 0, 0, 0.05, 0, 0, 0]
        base_high = [35]*3 + [90, 2000, 500, 45, 100, 2, 5.0, 1.0, 100, 1, 24]
        
        if self.enable_comfort_signal:
            base_low.append(0)
            base_high.append(1)
            
        low_bounds = np.array(base_low, dtype=np.float32)
        high_bounds = np.array(base_high, dtype=np.float32)
        
        self.observation_space = spaces.Box(low=low_bounds, high=high_bounds, dtype=np.float32)

        # --- Action Space ---
        # Zones 1-3: Mode (0:Off, 1:Cool, 2:Heat, 3:Eco)
        # Zones 1-3: Fan (0:Off, 1:Low, 2:Med, 3:High)
        # Ventilation (0:Off, 1:Low, 2:High)
        # Purifier (0:Off, 1:On)
        # Dehumidifier (0:Off, 1:On)
        self.action_space = spaces.MultiDiscrete([4, 4, 4, 4, 4, 4, 3, 2, 2])

        self.seed(42)
        self.state = None
        self.steps_count = 0

    def seed(self, seed=None):
        self.np_random = np.random.RandomState(seed)
        random.seed(seed)
        return [seed]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.seed(seed)
            
        self.steps_count = 0
        self.time_of_day = 8.0  # Start at 8 AM
        
        # Initialize State
        self.indoor_temps = self.np_random.uniform(20, 26, size=3)
        self.indoor_humidity = self.np_random.uniform(40, 60)
        self.co2_level = 420.0
        self.aqi = 25.0
        
        self.outdoor_temp = self.np_random.uniform(20, 30)
        self.outdoor_humidity = self.np_random.uniform(30, 70)
        self.weather_condition = 0 # Sunny
        
        self.battery_level = 50.0 # %
        self.energy_price = 0.15
        self.solar_gen = 0.0
        self.occupancy = 1
        
        self.solar_gen = 0.0
        self.occupancy = 1
        
        # Domain Randomization (if enabled externally, can be called here)
        # self.apply_domain_randomization() 
        
        return self._get_obs(), {}

    def apply_domain_randomization(self):
        """
        Apply domain randomization for robustness.
        """
        # Randomize target temp slightly
        self.target_temp += self.np_random.uniform(-1, 1)
        # Randomize insulation/thermal properties (simulated by noise in dynamics later)
        # Randomize initial conditions more aggressively
        self.indoor_temps = self.np_random.uniform(18, 28, size=3)
        self.co2_level = self.np_random.uniform(400, 600)

    def _get_obs(self):
        obs = [
            *self.indoor_temps,
            self.indoor_humidity, self.co2_level, self.aqi,
            self.outdoor_temp, self.outdoor_humidity, self.weather_condition,
            self.solar_gen, self.energy_price, self.battery_level,
            self.occupancy, self.time_of_day
        ]
        
        if self.enable_comfort_signal:
            # Simple comfort signal: 1.0 if all good, decays with distance
            temp_dist = np.mean([abs(t - self.target_temp) for t in self.indoor_temps])
            comfort = max(0, 1.0 - (temp_dist / 5.0))
            obs.append(comfort)
            
        return np.array(obs, dtype=np.float32)

    def step(self, action):
        # --- Safety Shield ---
        if self.safety_shield:
            action, override_info = self._apply_safety_shield(action)
            if override_info:
                self._log_safety_violation(override_info)

        self.steps_count += 1
        self.time_of_day = (self.time_of_day + 0.25) % 24 # 15 min steps
        
        # Unpack Actions
        modes = action[0:3] # Zone modes
        fans = action[3:6]  # Zone fans
        vent_mode = action[6]
        purifier_on = action[7]
        dehumidifier_on = action[8]
        
        # --- Dynamics Update ---
        self._update_weather()
        self._update_indoor_climate(modes, fans, vent_mode, purifier_on, dehumidifier_on)
        energy_cost, battery_delta = self._manage_energy(modes, fans, vent_mode, purifier_on, dehumidifier_on)
        
        # --- Reward Calculation ---
        reward, info = self._calculate_reward(energy_cost, battery_delta)
        
        # --- Terminate ---
        done = False # Continuous task usually, but can end on severe violations
        truncated = False
        
        return self._get_obs(), reward, done, truncated, info

    def _update_weather(self):
        # Simple stochastic weather drift
        self.outdoor_temp += self.np_random.normal(0, 0.5)
        # Day/Night cycle effect
        if 6 <= self.time_of_day <= 18:
            self.outdoor_temp += 0.2
            self.solar_gen = max(0, self.np_random.normal(3.0, 1.0)) if self.weather_condition == 0 else 0.5
        else:
            self.outdoor_temp -= 0.2
            self.solar_gen = 0.0
            
        # Weather events
        if self.np_random.random() < 0.05: # 5% chance to change weather
            self.weather_condition = self.np_random.choice([0, 1, 2])
            
        self.outdoor_temp = np.clip(self.outdoor_temp, 5, 45)

    def _update_indoor_climate(self, modes, fans, vent, purifier, dehumidifier):
        # Temperature Dynamics per Zone
        for i in range(3):
            mode = modes[i]
            fan = fans[i]
            
            # Heat transfer with outside
            insulation = 0.05
            delta = (self.outdoor_temp - self.indoor_temps[i]) * insulation
            
            # HVAC Effect
            hvac_power = (fan + 1) * 0.5
            if mode == 1: # Cool
                delta -= hvac_power
            elif mode == 2: # Heat
                delta += hvac_power
            elif mode == 3: # Eco
                delta -= hvac_power * 0.5 # Less powerful
            
            self.indoor_temps[i] += delta
            self.indoor_temps[i] = np.clip(self.indoor_temps[i], 15, 35)

        # Humidity & Air Quality
        # Ventilation brings outdoor air
        vent_rate = [0, 0.1, 0.3][vent]
        self.indoor_humidity += (self.outdoor_humidity - self.indoor_humidity) * vent_rate
        self.co2_level += (400 - self.co2_level) * vent_rate # Dilute CO2
        self.aqi += (self.outdoor_humidity/10.0 - self.aqi) * vent_rate * 0.5 # Pollution ingress
        
        # Occupancy effects
        if self.occupancy:
            self.co2_level += 20.0 # Breathing
            self.indoor_temps += 0.1 # Body heat
            
        # Dehumidifier
        if dehumidifier:
            self.indoor_humidity -= 2.0
            
        # Purifier
        if purifier:
            self.aqi -= 5.0
            
        # Natural decay/drift
        self.co2_level = np.clip(self.co2_level, 400, 2000)
        self.aqi = np.clip(self.aqi, 0, 500)
        self.indoor_humidity = np.clip(self.indoor_humidity, 20, 90)

    def _manage_energy(self, modes, fans, vent, purifier, dehumidifier):
        # Calculate Load (kW)
        hvac_load = np.sum([(fans[k]+1)*1.0 for k in range(3) if modes[k] != 0]) # Simplified
        aux_load = (vent * 0.2) + (purifier * 0.1) + (dehumidifier * 0.5)
        total_load = hvac_load + aux_load
        
        # Net Energy
        net_energy = total_load - self.solar_gen
        
        # Battery Logic
        battery_delta = 0
        if net_energy > 0:
            # Need power, draw from battery first
            available = self.battery_level / 10.0 # Convert % to kWh approx
            draw = min(net_energy, available)
            self.battery_level -= draw * 10.0
            net_energy -= draw
            battery_delta = -draw
        else:
            # Surplus, charge battery
            surplus = -net_energy
            space = 100 - self.battery_level
            charge = min(surplus, space / 10.0)
            self.battery_level += charge * 10.0
            net_energy = 0 # All used or stored
            battery_delta = charge
            
        self.battery_level = np.clip(self.battery_level, 0, 100)
        
        # Cost
        cost = net_energy * self.energy_price
        return cost, battery_delta

    def _calculate_reward(self, cost, battery_delta):
        # 1. Thermal Comfort (Penalty for deviation)
        temp_penalties = [abs(t - self.target_temp) for t in self.indoor_temps]
        thermal_score = -np.mean(temp_penalties)
        
        # 2. Air Quality & Humidity
        aq_score = 0
        if self.co2_level > 1000: aq_score -= 1.0
        if self.aqi > 50: aq_score -= 1.0
        if not (40 <= self.indoor_humidity <= 60): aq_score -= 0.5
        
        # 3. Energy Efficiency
        energy_score = -cost * 10.0 # Weight cost heavily
        
        # 4. Battery Usage (Encourage charging, discourage deep discharge)
        battery_score = 0.1 if battery_delta > 0 else 0
        
        # Total
        reward = (thermal_score * 1.0) + (aq_score * 0.5) + (energy_score * 1.0) + battery_score
        
        # Comfort Bonus (Human-Centric)
        if self.user_comfort_profile:
            # Bonus if within strict preference range
            pref_temp_range = self.user_comfort_profile.get('temp_range', (21, 23))
            in_comfort_zone = all(pref_temp_range[0] <= t <= pref_temp_range[1] for t in self.indoor_temps)
            if in_comfort_zone:
                reward += 2.0
        
        # Safety Constraints (Hard Penalties)
        info = {"energy_cost": cost}
        if any(t > 30 or t < 16 for t in self.indoor_temps):
            reward -= 10.0
            info["violation"] = "temp_safety"
            
        return reward, info

    def _apply_safety_shield(self, action):
        """
        Override action if safety thresholds are violated.
        """
        override_info = None
        new_action = list(action)
        
        # 1. Temperature Safety
        if any(t > 32 for t in self.indoor_temps):
            # Force Max Cool
            new_action[0:3] = [1, 1, 1] # Cool mode
            new_action[3:6] = [3, 3, 3] # High fan
            override_info = "Temp > 32C: Forced Max Cool"
        elif any(t < 16 for t in self.indoor_temps):
            # Force Max Heat
            new_action[0:3] = [2, 2, 2] # Heat mode
            new_action[3:6] = [3, 3, 3] # High fan
            override_info = "Temp < 16C: Forced Max Heat"
            
        # 2. CO2 Safety
        if self.co2_level > 1500:
            new_action[6] = 2 # High Ventilation
            override_info = "CO2 > 1500ppm: Forced High Vent"
            
        # 3. AQI Safety
        if self.aqi > 150:
            new_action[7] = 1 # Purifier On
            new_action[6] = 0 # Vent Off (don't bring in bad air)
            override_info = "AQI > 150: Forced Purifier On, Vent Off"
            
        return new_action, override_info

    def _log_safety_violation(self, reason):
        """
        Log safety overrides to CSV.
        """
        log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "metrics", "advanced")
        os.makedirs(log_dir, exist_ok=True)
        file_path = os.path.join(log_dir, "safety_override_log.csv")
        
        file_exists = os.path.isfile(file_path)
        
        with open(file_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Step", "Reason"])
            
            writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), self.steps_count, reason])
