"""Advanced Building Physics, Thermal Comfort (ASHRAE 55),
and Dynamic Energy Optimization Engine for Digital Twin.

Includes:
1. Thermodynamic Heat Balance (occupants, envelope, appliances, lighting)
2. Dynamic Inverter HVAC Power with Temperature-dependent COP curve
3. ASHRAE 55 Thermal Comfort (PMV index) optimizer
4. Peak Demand Limiting & Multi-stage Load Shedding (Cost reduction)
5. Time-of-Day (ToD) Dynamic Tariffs and Carbon Accounting
"""
import math
from datetime import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class EnergyLimitConfig(BaseModel):
    max_demand_limit_kw: float = 4.0      # Hard ceiling for demand charge avoidance
    target_eco_setpoint_c: float = 24.5   # ASHRAE-55 recommended energy-optimal setpoint
    envelope_u_value: float = 1.8         # W/m2-K overall heat transfer coefficient
    zone_surface_area_m2: float = 120.0   # Room envelope surface area
    nominal_cop: float = 3.6              # Rated COP at standard rating conditions (35C ambient / 24C indoor)
    lighting_rated_kw: float = 0.9        # Baseline lighting power
    fan_rated_kw: float = 0.35            # Baseline ventilation power
    plug_loads_base_kw: float = 0.4       # Base plug loads (PCs, displays)
    emission_factor_kg_kwh: float = 0.82  # India CEA grid carbon emission factor


class ThermalState(BaseModel):
    zone_id: str
    ambient_temp_c: float = 32.0          # Outdoor temperature
    room_temp_c: float = 25.0             # Current indoor temperature
    setpoint_temp_c: float = 22.0         # Current AC thermostat setting
    occupancy_count: int = 0
    lights_active: bool = True
    fan_active: bool = True
    hvac_state: str = "MED"               # OFF, ECO, LOW, MED, HIGH
    solar_irradiance_w_m2: float = 450.0  # Daylight solar radiation
    time_of_day_hour: int = 14            # 0-23 hour for ToD tariffs


class OptimizationResult(BaseModel):
    zone_id: str
    timestamp: str
    current_load_kw: float
    optimized_load_kw: float
    potential_savings_kw: float
    burn_rate_inr_hr: float
    optimized_burn_rate_inr_hr: float
    hourly_savings_inr: float
    monthly_projected_savings_inr: float
    carbon_emissions_kg_hr: float
    carbon_avoided_kg_hr: float
    demand_limit_status: str              # NOMINAL, APPROACHING_LIMIT, EXCEEDED
    demand_utilization_pct: float
    thermal_comfort_pmv: float            # -3 (cold) to +3 (hot), target [-0.5, +0.5]
    recommended_setpoint_c: float
    recommended_actions: List[Dict[str, Any]]
    bacnet_commands: List[str]


class AdvancedEnergyEngine:
    """Physics-informed building energy and cost optimization engine."""

    def __init__(self, config: Optional[EnergyLimitConfig] = None):
        self.cfg = config or EnergyLimitConfig()

    def get_tod_tariff(self, hour: int) -> float:
        """Time-of-Day (ToD) tariff in INR/kWh based on Indian commercial tariffs.
        - Peak hours (18:00 - 22:00): ₹12.50 / kWh
        - Normal day hours (06:00 - 18:00): ₹7.80 / kWh
        - Off-peak night hours (22:00 - 06:00): ₹4.80 / kWh
        """
        if 18 <= hour < 22:
            return 12.50
        elif 6 <= hour < 18:
            return 7.80
        else:
            return 4.80

    def compute_cooling_load(self, state: ThermalState) -> float:
        """Calculates total thermal heat load (sensible + latent) in Watts.
        Q_total = Q_occupants + Q_envelope + Q_lighting + Q_plug_loads
        """
        # 1. Occupant heat gain (sensible ~ 75W, latent ~ 55W per person for light office activity)
        q_occupancy = state.occupancy_count * 130.0

        # 2. Envelope heat conduction: Q = U * A * (T_ambient - T_room)
        delta_t = max(0.0, state.ambient_temp_c - state.room_temp_c)
        q_envelope = self.cfg.envelope_u_value * self.cfg.zone_surface_area_m2 * delta_t

        # 3. Solar & daylight radiative heat gain through windows
        q_solar = (state.solar_irradiance_w_m2 * 0.15 * 12.0)  # assume 12m2 fenestration

        # 4. Internal appliance heat dissipation
        q_lighting = (self.cfg.lighting_rated_kw * 1000.0 * 0.85) if state.lights_active else 0.0
        q_appliances = (self.cfg.plug_loads_base_kw * 1000.0) + ((self.cfg.fan_rated_kw * 1000.0) if state.fan_active else 0.0)

        total_watts = q_occupancy + q_envelope + q_solar + q_lighting + q_appliances
        return max(500.0, total_watts)

    def calculate_cop(self, ambient_c: float, setpoint_c: float) -> float:
        """Dynamic Inverter Compressor COP (Coefficient of Performance).
        COP degrades as ambient temperature rises and setpoint drops (higher Carnot lift).
        """
        base_cop = self.cfg.nominal_cop
        temp_lift = ambient_c - setpoint_c
        degradation = 0.032 * (ambient_c - 32.0) + 0.045 * (24.0 - setpoint_c)
        actual_cop = max(1.8, min(4.8, base_cop - degradation))
        return round(actual_cop, 2)

    def calculate_hvac_power_kw(self, state: ThermalState) -> float:
        """Determines realistic inverter HVAC compressor power in kW."""
        if state.hvac_state == "OFF":
            return 0.0

        cop = self.calculate_cop(state.ambient_temp_c, state.setpoint_temp_c)
        cooling_load_w = self.compute_cooling_load(state)
        electrical_kw = (cooling_load_w / cop) / 1000.0

        # Scale by operating mode
        multipliers = {"ECO": 0.55, "LOW": 0.70, "MED": 1.0, "HIGH": 1.35}
        mod = multipliers.get(state.hvac_state, 1.0)
        return round(max(0.4, min(4.5, electrical_kw * mod)), 2)

    def calculate_pmv(self, room_temp_c: float, setpoint_c: float, occupancy: int) -> float:
        """Simplified ASHRAE-55 Predicted Mean Vote (PMV) thermal comfort estimation.
        Range: -3.0 (cold) to +3.0 (hot). Comfortable band is [-0.5, +0.5].
        """
        neutral_temp = 24.2  # Optimal comfort neutral point
        effective_temp = 0.7 * setpoint_c + 0.3 * room_temp_c
        pmv = (effective_temp - neutral_temp) * 0.38
        if occupancy > 20:
            pmv += 0.25  # heat buildup perception
        return round(max(-3.0, min(3.0, pmv)), 2)

    def optimize(self, state: ThermalState) -> OptimizationResult:
        """Performs full energy audit, demand limiting, and thermal optimization."""
        hour = state.time_of_day_hour or datetime.now().hour
        tariff = self.get_tod_tariff(hour)

        # Baseline Current Consumption
        current_hvac_kw = self.calculate_hvac_power_kw(state)
        current_lights_kw = self.cfg.lighting_rated_kw if state.lights_active else 0.0
        current_fan_kw = self.cfg.fan_rated_kw if state.fan_active else 0.0
        current_plug_kw = self.cfg.plug_loads_base_kw
        total_current_kw = round(current_hvac_kw + current_lights_kw + current_fan_kw + current_plug_kw, 2)

        # Demand Limit Evaluation
        demand_pct = round((total_current_kw / self.cfg.max_demand_limit_kw) * 100.0, 1)
        if total_current_kw > self.cfg.max_demand_limit_kw:
            demand_status = "EXCEEDED"
        elif total_current_kw > 0.82 * self.cfg.max_demand_limit_kw:
            demand_status = "APPROACHING_LIMIT"
        else:
            demand_status = "NOMINAL"

        # Thermal Comfort
        pmv = self.calculate_pmv(state.room_temp_c, state.setpoint_temp_c, state.occupancy_count)

        # Optimization & Load Shedding Logic
        actions: List[Dict[str, Any]] = []
        bacnet: List[str] = []
        optimized_hvac_kw = current_hvac_kw
        optimized_lights_kw = current_lights_kw
        optimized_fan_kw = current_fan_kw

        # Case 1: Room Unoccupied (Phantom Waste Cutoff)
        if state.occupancy_count == 0:
            if state.lights_active:
                delta = current_lights_kw
                optimized_lights_kw = 0.0
                actions.append({
                    "device": "LIGHTING_ZONE_PRIMARY",
                    "command": "RELAY_OFF",
                    "reason": "Zone unoccupied - phantom lighting load eliminated",
                    "delta_kw": -delta,
                    "priority": "HIGH"
                })
                bacnet.append(f"WRITE {state.zone_id}:LIGHTING_RELAY = 0")

            if state.fan_active:
                delta = current_fan_kw
                optimized_fan_kw = 0.0
                actions.append({
                    "device": "VENTILATION_EXHAUST",
                    "command": "FAN_OFF",
                    "reason": "Zone unoccupied - mechanical ventilation halted",
                    "delta_kw": -delta,
                    "priority": "MEDIUM"
                })
                bacnet.append(f"WRITE {state.zone_id}:FAN_RELAY = 0")

            if state.hvac_state != "OFF":
                # Put HVAC into ECO setback mode (28°C standby)
                delta = round(current_hvac_kw * 0.75, 2)
                optimized_hvac_kw = round(current_hvac_kw - delta, 2)
                actions.append({
                    "device": "HVAC_VAV_COMPRESSOR",
                    "command": "SET_STANDBY_ECO_28C",
                    "reason": "Zone unoccupied - thermostat relaxed to 28°C setback mode",
                    "delta_kw": -delta,
                    "priority": "HIGH"
                })
                bacnet.append(f"WRITE {state.zone_id}:TEMP_SETPOINT_C = 28.0; WRITE {state.zone_id}:VFD_FREQ_HZ = 25.0")

        # Case 2: Room Occupied, but Energy Demand Exceeded or Over-Cooling (Low Setpoint)
        else:
            # Over-cooling remediation (e.g. thermostat set <= 22°C when 24.5°C is comfortable)
            if state.setpoint_temp_c < self.cfg.target_eco_setpoint_c:
                optimal_target = self.cfg.target_eco_setpoint_c
                # Rule of thumb: every 1°C increase in AC setpoint saves ~6-9% compressor energy
                deg_increase = optimal_target - state.setpoint_temp_c
                hvac_savings_ratio = min(0.35, deg_increase * 0.075)
                delta = round(current_hvac_kw * hvac_savings_ratio, 2)
                optimized_hvac_kw = max(0.8, round(current_hvac_kw - delta, 2))
                actions.append({
                    "device": "HVAC_CHILLER_SETPOINT",
                    "command": f"RESET_SETPOINT_{optimal_target:.1f}C",
                    "reason": f"ASHRAE-55 comfort alignment: raise thermostat from {state.setpoint_temp_c}°C to {optimal_target}°C",
                    "delta_kw": -delta,
                    "priority": "HIGH"
                })
                bacnet.append(f"WRITE {state.zone_id}:TEMP_SETPOINT_C = {optimal_target:.1f}; WRITE {state.zone_id}:INVERTER_MOD = 0.82")

            # Demand Limit Exceeded - Apply Smart Load Shedding
            if demand_status == "EXCEEDED":
                # Dim perimeter lighting by 30% (Daylight harvesting)
                dim_delta = round(current_lights_kw * 0.35, 2)
                optimized_lights_kw = max(0.2, round(current_lights_kw - dim_delta, 2))
                actions.append({
                    "device": "LIGHTING_PERIMETER_DIMMER",
                    "command": "DIM_HARVEST_65PCT",
                    "reason": "Peak demand limit exceeded - daylight harvesting dimming active",
                    "delta_kw": -dim_delta,
                    "priority": "CRITICAL"
                })
                bacnet.append(f"WRITE {state.zone_id}:LIGHTING_PWM_DUTY = 65")

        # Calculate final optimized metrics
        total_optimized_kw = round(optimized_hvac_kw + optimized_lights_kw + optimized_fan_kw + current_plug_kw, 2)
        potential_savings_kw = round(max(0.0, total_current_kw - total_optimized_kw), 2)

        burn_rate = round(total_current_kw * tariff, 2)
        opt_burn_rate = round(total_optimized_kw * tariff, 2)
        hourly_saved = round(potential_savings_kw * tariff, 2)
        # 8 idle/operating hours * 24 working days/month
        monthly_proj = round(potential_savings_kw * 8 * 24 * tariff, 2)

        carbon_current = round(total_current_kw * self.cfg.emission_factor_kg_kwh, 2)
        carbon_avoided = round(potential_savings_kw * self.cfg.emission_factor_kg_kwh, 2)

        return OptimizationResult(
            zone_id=state.zone_id,
            timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
            current_load_kw=total_current_kw,
            optimized_load_kw=total_optimized_kw,
            potential_savings_kw=potential_savings_kw,
            burn_rate_inr_hr=burn_rate,
            optimized_burn_rate_inr_hr=opt_burn_rate,
            hourly_savings_inr=hourly_saved,
            monthly_projected_savings_inr=monthly_proj,
            carbon_emissions_kg_hr=carbon_current,
            carbon_avoided_kg_hr=carbon_avoided,
            demand_limit_status=demand_status,
            demand_utilization_pct=demand_pct,
            thermal_comfort_pmv=pmv,
            recommended_setpoint_c=self.cfg.target_eco_setpoint_c if state.occupancy_count > 0 else 28.0,
            recommended_actions=actions,
            bacnet_commands=bacnet
        )
