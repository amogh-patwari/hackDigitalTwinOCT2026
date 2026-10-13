import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engine  # noqa: E402


def reading(**kw):
    r = {"room_id": "R1", "timestamp": "2026-10-11T10:00:00", "people_count": 0,
         "seats_total": 10, "seats_occupied": 0, "objects": []}
    r.update(kw)
    return r


def obj(t, state, conf=0.9):
    return {"type": t, "x": 0.5, "y": 0.5, "confidence": conf, "state": state}


def run(r, **kw):
    errors, warnings, clean = engine.validate_reading(r)
    assert not errors, errors
    args = dict(settings={}, tariff=8.0, duration_h=1.0, min_conf=0.4)
    args.update(kw)
    return engine.compute_twin(clean, args.pop("settings"), args.pop("tariff"),
                               args.pop("duration_h"), args.pop("min_conf"), **args)


class TestCategorise(unittest.TestCase):
    def test_cv_labels(self):
        for label, cat in [("ceiling_fan", "fan"), ("table_fan", "fan"),
                           ("air_conditioner", "ac"), ("Ceiling Light", "light"),
                           ("laptop", "computer"), ("tv", "screen")]:
            self.assertEqual(engine.categorise(label), cat)


class TestValidation(unittest.TestCase):
    def test_missing_room(self):
        errors, _, clean = engine.validate_reading(reading(room_id=""))
        self.assertTrue(errors)
        self.assertIsNone(clean)


class TestEnergy(unittest.TestCase):
    def test_lights_and_fan_on_empty_room(self):
        r = run(reading(objects=[obj("light", "on"), obj("light", "on"), obj("ceiling_fan", "on")]))
        self.assertEqual(r["details"]["power_w"], 115)
        self.assertEqual(r["output"]["energy_kwh_est"], 0.115)
        self.assertTrue(any("nobody" in a for a in r["output"]["alerts"]))

    def test_unknown_not_counted_by_default(self):
        r = run(reading(people_count=5, objects=[obj("ceiling_fan", "unknown")]))
        self.assertEqual(r["output"]["energy_kwh_est"], 0.0)

    def test_unknown_assumed_on(self):
        r = run(reading(people_count=5, objects=[obj("ceiling_fan", "unknown")]),
                assume_unknown_on=True)
        self.assertEqual(r["details"]["power_w"], 75)
        self.assertTrue(any("ASSUMED" in a for a in r["output"]["alerts"]))

    def test_low_conf_fan_and_light_kept(self):
        r = run(reading(objects=[obj("ceiling_fan", "on", 0.22), obj("light", "on", 0.25),
                                 obj("laptop", "on", 0.25)]), min_conf=0.4)
        self.assertEqual(r["details"]["power_w"], 95)  # fan + light kept, laptop dropped

    def test_measured_overrides(self):
        r = run(reading(measured_energy_kwh=2.0, objects=[obj("light", "on")]))
        self.assertEqual(r["output"]["data_source"], "measured")
        self.assertEqual(r["output"]["energy_kwh_est"], 2.0)


if __name__ == "__main__":
    unittest.main()
