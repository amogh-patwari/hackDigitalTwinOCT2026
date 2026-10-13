# Green Building Digital Twin (n's part)

Takes s's CV detections, works out utilisation, energy, cost, CO2 and alerts,
shows them on a dashboard and writes JSON for a (GenAI).

## Run (Windows)

1. Put this folder where your project is (your existing `codeclash` folder is fine).
2. Open a terminal in the folder and install once:
   `pip install -r requirements.txt`
3. Start:
   `python -m streamlit run app.py`
   If `python` opens the Python Install Manager, use the full path instead:
   `& "C:\Users\Nishanth M\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run app.py`

## How it works

```
s's CV JSON  ->  input/ folder (or upload in the page)
              ->  validate  ->  utilisation, energy, cost, CO2, alerts
              ->  dashboard
              ->  output/twin_<room>.json, output/twin_all.json, output/history.json  ->  a
```

- Folder mode: s saves files into `input/`. Tick "Auto-refresh" to pick up new files.
- Upload mode: drag s's files into the sidebar.
- A file can hold one reading (an object) or many (a list).
- Same `room_id` + `timestamp` is processed once, so reruns never double count.

## Input from s (per reading)

```
room_id          text, e.g. "CR-101"
timestamp        ISO time, e.g. "2026-10-11T12:30:00"
people_count     whole number
seats_total      whole number (0 if unknown)
seats_occupied   whole number
objects          list of { type, x, y, confidence, state }
                   type        any label, e.g. "light", "ceiling fan", "Air Conditioner"
                   x, y        0 to 1 across the image (0,0 = top-left)
                   confidence  0 to 1
                   state       "on" / "off" / "unknown" (true/false also accepted)
measured_energy_kwh   OPTIONAL. If a real meter value is present it replaces the estimate
```

Appliance labels are matched by words (light, lamp, fan, ac / air conditioner,
projector, tv / monitor / screen, computer / laptop). Anything else is ignored for
energy. A "person" object is drawn on the plan; the count comes from `people_count`.

## Inputs you set in the page (not detected)

- Room type and room area (per room, saved in `data/room_settings.json`)
- Tariff (Rs per kWh), assumed duration of the detected state, minimum confidence

## Output for a (exactly these fields)

```
room_id, timestamp, utilisation_pct, energy_kwh_est, cost_inr_est,
co2_kg_est, alerts[], data_source
```

- `utilisation_pct` = seats_occupied / seats_total x 100, or `null` if seats_total is 0
- `energy_kwh_est` = rated watts of appliances detected ON x assumed hours / 1000
- `cost_inr_est` = energy x tariff; `co2_kg_est` = energy x 0.71 (approx. India grid average)
- `alerts` = list of plain-text sentences (empty list if none)
- `data_source` = `"estimated"`, or `"measured"` only if the input had `measured_energy_kwh`

`history.json` holds every stored reading with two extra fields
(`waste_kwh_est`, `waste_cost_inr_est`) used for the "money wasted" numbers.

## Alerts raised

- Appliances on with nobody in the room (with estimated kWh and Rs wasted)
- Low utilisation (under 20% of seats), and AC on at low utilisation
- Seats occupied above seats total, or more people than seats (CV check)
- Crowding (under 1 m2 per person, needs room area)
- Appliances with unknown on/off state (not counted in energy)

## What is real and what is estimated

- Real (from the camera): people, seats, objects, on/off states
- Estimated: energy, cost, CO2 (rated watts in `config.py`, tariff and hours you enter)
- Not available without sensors: temperature, CO2 ppm, actual power draw

Edit `config.py` to change appliance wattages, the CO2 factor and alert thresholds.

## Tests

`python -m unittest discover tests -v`

The test readings are made up to check the maths. They are not used by the app.
