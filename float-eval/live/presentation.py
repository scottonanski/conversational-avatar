"""Opt-in native Qt speaking presentation measurements."""
import os
import time
from collections import defaultdict, deque


class Profile:
    def __init__(self):
        self.enabled = os.environ.get("AVATAR_PRESENTATION_PROFILE") == "1"
        self.samples = defaultdict(lambda: deque(maxlen=8192))
        self.slots = deque(maxlen=8192)
        self.paint_times = deque(maxlen=8192)
        self.painted_slots = set()
        self.submitted_slots = set()

    def now(self):
        return time.perf_counter_ns() if self.enabled else 0

    def record(self, name, start):
        if not self.enabled:
            return 0
        end = self.now()
        self.samples[name].append((end - start) / 1e6)
        return end

    def tick(self, slot, samples):
        if self.enabled:
            self.slots.append((self.now(), slot, samples))

    def submitted(self, slot, position):
        if self.enabled:
            self.submitted_slots.add(slot)
            self.samples["slot_submit_offset"].append((position - slot / 25) * 1000)

    def paint(self, slot, position):
        if slot not in self.painted_slots and position is not None:
            self.painted_slots.add(slot)
            self.paint_times.append(self.now())
            self.samples["slot_paint_offset"].append((position - slot / 25) * 1000)

    def summary(self):
        def stats(values):
            values = sorted(values)
            if not values:
                return {}
            return {"count": len(values), "p50_ms": round(values[len(values) // 2], 3),
                    "p95_ms": round(values[int((len(values) - 1) * .95)], 3),
                    "max_ms": round(values[-1], 3)}

        times = [event[0] for event in self.slots]
        result = {name: stats(values) for name, values in self.samples.items()}
        result["painted_slots"] = len(self.painted_slots)
        result["submitted_slots"] = len(self.submitted_slots)
        result["tick_interval"] = stats((b - a) / 1e6 for a, b in zip(times, times[1:]))
        result["paint_interval"] = stats((b - a) / 1e6 for a, b in
                                         zip(self.paint_times, list(self.paint_times)[1:]))
        callbacks = [event[2] for event in self.slots]
        result["submitted_audio_step_samples"] = sorted(set(b - a for a, b in
                                                            zip(callbacks, callbacks[1:])))
        return result
