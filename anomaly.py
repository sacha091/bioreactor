"""Anomaly detector for the ENGF0001 simulated bioreactor streams (team CSEEE 01).

It learns what normal looks like from the fault-free stream, then watches another stream and
says when a fault is present and which one. It never looks at the fault labels to decide. If
labels are present it uses them afterwards, to keep score.

Setup, once:   pip install paho-mqtt        (this computer must be on eduroam or the UCL VPN)

  python anomaly.py collect                     save all four streams at once for 40 minutes
  python anomaly.py train --from data/FILE.jsonl    learn the baseline from a saved nofaults file
  python anomaly.py train                       or listen to nofaults for 10 minutes and learn from that
  python anomaly.py directions data/A.jsonl data/B.jsonl   work out which way faults begin (see below)
  python anomaly.py replay data/FILE.jsonl      run the detector over a saved stream and print the score
  python anomaly.py replay data/FILE.jsonl --sweep    try a range of thresholds on a saved stream
  python anomaly.py run three_faults            watch a stream live, print alarms and the running score
  python anomaly.py record three_faults         just save one stream to the data folder

Streams: nofaults, single_fault, three_faults, variable_setpoints. Stop anything with Ctrl+C.

Method. The first version scored how far the errors and the actuator levels were from normal.
On the real streams that failed: after a fault ends the reactor takes minutes to recover, and
all that time it still looks abnormal, so the alarm stayed on (precision 0.28 to 0.46). This
version watches three quantities that go back to normal the moment the fault itself ends:

  1. Temperature step. The liquid cannot change temperature by degrees within a second, so a
     step that large is the sensor, not the liquid. A step starts a sensor bias and the equal
     and opposite step ends it. Names therm_voltage_bias.
  2. pH step. The same idea for the pH sensor. Only steps away from the setpoint count, because
     the controller pulling the reading back can also be fast. Names ph_offset_bias.
  3. Heater energy per unit of drive. Energy delivered divided by the drive asked for is steady
     in normal running and drops when the heater loses power. Names heater_power_loss.

Baseline (from nofaults): the largest value of each quantity seen in fault-free running.
Decision: a quantity is abnormal when it is more than THRESHOLD_MARGIN times that largest value.
The alarm is up while any of the three is abnormal.

A step only says that a bias has changed, not whether it began or ended. Started in the middle
of a fault, the detector would take the fault ending for a fault beginning. Two things deal
with that, both resting on one fact from the task sheet: faults are short (about 60 s) and the
gaps between them are long (about 300 s).

  - Directions. "directions" reads saved faulted streams WITHOUT their labels, finds every step,
    and asks which direction of step begins the short periods. That direction is where faults
    begin; it is stored in the baseline. A step the other way with no fault on record is then
    read as a fault ending that began before the detector was watching, and is ignored.
  - Swap. If the detector still finds it has spent more time "in a bias fault" than out of
    one, it has the two the wrong way round and swaps them.
"""
import argparse
import json
import math
import statistics
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

BROKER = "engf0001.cs.ucl.ac.uk"
PORT = 1883
TOPIC = "bioreactor_sim/{}/telemetry/summary"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASELINE_FILE = HERE / "baseline.json"

# ---- Settings you can tune ---------------------------------------------------------------
# The three quantities the detector watches, and the fault each one points to.
FEATURES = {
    "temp_step": "therm_voltage_bias",
    "ph_step": "ph_offset_bias",
    "heater_power": "heater_power_loss",
}
PLACES = {"temp_step": "temperature sensor", "ph_step": "pH sensor", "heater_power": "heater"}
WARMUP = 3                # samples ignored at the start
THRESHOLD_MARGIN = 2.0    # abnormal = more than this x the largest value seen in nofaults
MEAN_FAULT_SECONDS = 60   # from the task sheet (mean time to repair), used by the swap rule
MEAN_GAP_SECONDS = 300    # from the task sheet (mean time between faults)
DIRECTION_EVIDENCE = 3.0  # how sure "directions" must be before it stores a direction (about 20 to 1)
QUIET_SECONDS = 20        # this long at the setpoint with the heater at its usual level = no temperature bias
QUIET_SIGMAS = 8.0        # how close to usual counts as "at its usual level"
MIN_HEATER_DRIVE = 0.05   # below this the energy-per-drive ratio is too noisy to use


# ---- Reading messages --------------------------------------------------------------------
def fault_labels(message):
    """The names of the active faults in a message, or None if the stream has labels switched off."""
    faults = message.get("faults")
    if not isinstance(faults, dict) or "last_active" not in faults:
        return None
    return [item.get("name", "?") if isinstance(item, dict) else str(item)
            for item in (faults["last_active"] or [])]


def message_time(message):
    return message.get("window", {}).get("end") or time.time()


def reading(message, key):
    """Mean, lowest and highest value of one sensor in this one-second window."""
    block = message[key]
    mean = float(block["mean"])
    return mean, float(block.get("min", mean)), float(block.get("max", mean))


def step_size(previous_mean, low, high):
    """How far the reading moved from the last window's mean to the far end of this window."""
    far = low if abs(low - previous_mean) > abs(high - previous_mean) else high
    return far - previous_mean, far


def heater_efficiency(message):
    """Energy delivered per unit of heater drive per sample, or None if it cannot be worked out."""
    try:
        drive = float(message["actuators_avg"]["heater_pwm"])
        energy = float(message["heater_energy_Wh"])
        samples = float(message.get("window", {}).get("samples") or 1)
    except (KeyError, TypeError, ValueError):
        return None
    if drive < MIN_HEATER_DRIVE:
        return None
    return energy / drive / samples


def percentile(values, percent):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100.0
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


# ---- Learning the baseline ---------------------------------------------------------------
def learn_baseline(messages):
    temp_steps, ph_steps, efficiencies, heater, temp_errors, setpoints = [], [], [], [], [], []
    previous = None
    for message in messages:
        try:
            temp, ph = reading(message, "temperature_C"), reading(message, "pH")
            heater.append(float(message["actuators_avg"]["heater_pwm"]))
            setpoints.append(float(message["setpoints"]["temperature_C"]))
        except (KeyError, TypeError, ValueError):
            continue                          # a message with something missing is skipped
        temp_errors.append(temp[0] - setpoints[-1])
        if previous:
            temp_steps.append(abs(step_size(previous[0], temp[1], temp[2])[0]))
            ph_steps.append(abs(step_size(previous[1], ph[1], ph[2])[0]))
        previous = (temp[0], ph[0])
        efficiency = heater_efficiency(message)
        if efficiency is not None:
            efficiencies.append(efficiency)
    if len(temp_steps) < 120:
        sys.exit(f"Only {len(temp_steps)} usable samples. Collect at least a few minutes of nofaults.")

    units = {"temp_step": max(max(temp_steps), 1e-6), "ph_step": max(max(ph_steps), 1e-6)}
    baseline = {"created": datetime.now().isoformat(timespec="seconds"), "samples": len(temp_steps),
                "units": units, "threshold_high": THRESHOLD_MARGIN, "threshold_low": THRESHOLD_MARGIN,
                "temp_setpoint": statistics.median(setpoints),
                "temp_error_sigma": max(statistics.pstdev(temp_errors), 1e-6),
                "heater_median": statistics.median(heater),
                "heater_sigma": max(statistics.pstdev(heater), 1e-6),
                "efficiency_median": None}
    if len(efficiencies) >= 120:
        middle = statistics.median(efficiencies)
        baseline["efficiency_median"] = middle
        units["heater_power"] = max(max(abs(value - middle) for value in efficiencies), 1e-12)
    scores = sorted(max(t / units["temp_step"], p / units["ph_step"]) for t, p in zip(temp_steps, ph_steps))
    baseline["typical_score"] = statistics.median(scores)
    return baseline


def print_baseline(baseline):
    units, margin = baseline["units"], baseline["threshold_high"]
    print(f"Baseline from {baseline['samples']} samples, made {baseline['created']}")
    print(f"  temperature step   largest in nofaults {units['temp_step']:.3f} C,  abnormal above "
          f"{margin * units['temp_step']:.3f} C")
    print(f"  pH step            largest in nofaults {units['ph_step']:.3f},    abnormal above "
          f"{margin * units['ph_step']:.3f}")
    if baseline.get("efficiency_median"):
        share = units["heater_power"] / baseline["efficiency_median"] * 100
        print(f"  heater power       varies by up to {share:.1f}% in nofaults,  abnormal when more than "
              f"{margin * share:.1f}% low")
    else:
        print("  heater power       not available (these messages carry no heater energy)")
    directions = baseline.get("onset_direction") or {}
    words = {1: "upward step", -1: "downward step", 0: "not known"}
    print(f"  faults begin with  temperature: {words[directions.get('temp_step', 0)]},  "
          f"pH: {words[directions.get('ph_step', 0)]}")


# ---- The detector ------------------------------------------------------------------------
class StepLatch:
    """Remembers whether a sensor has stepped away from the truth and not yet stepped back."""

    def __init__(self, threshold, outward_only, onset_sign=0):
        self.threshold = threshold
        self.outward_only = outward_only      # only count steps that move away from the setpoint
        self.onset_sign = onset_sign          # +1 or -1 = the direction faults begin in, 0 = not known
        self.events = []                      # (time, direction) of every step counted
        self.previous = None
        self.bias = 0.0                       # the sensor's current offset, 0 = none
        self.last_step = 0.0                  # this window's step, for display
        self.hold, self.hold_sign = 0, 0
        self.last_time = None
        self.time_biased = self.time_clear = 0.0

    def swap(self):
        """The 'biased' and 'clear' states were the wrong way round: start again from clear."""
        self.bias = 0.0
        self.time_biased, self.time_clear = self.time_clear, self.time_biased

    def update(self, mean, low, high, setpoint, when):
        if self.last_time is not None:
            passed = min(max(when - self.last_time, 0.0), 5.0)
            if self.bias:
                self.time_biased += passed
            else:
                self.time_clear += passed
        self.last_time = when
        self.last_step = 0.0
        if self.previous is not None:
            step, far = step_size(self.previous, low, high)
            self.last_step = step
            outward = abs(far - setpoint) > abs(self.previous - setpoint)
            sign = 1 if step > 0 else -1
            if (abs(step) > self.threshold and (outward or not self.outward_only)
                    and not (self.hold > 0 and sign == self.hold_sign)):
                self.events.append((when, sign))
                self.hold, self.hold_sign = 2, sign   # the same step can show in the next window too
                if not self.bias and self.onset_sign and sign == -self.onset_sign:
                    pass      # a fault that began before the detector was watching has just ended
                else:
                    total = self.bias + step
                    # A step that undoes most of the bias ends the fault
                    self.bias = 0.0 if abs(total) < 0.3 * max(abs(self.bias), abs(step)) else total
            elif self.hold > 0:
                self.hold -= 1
        # Faults are the rarer state. More time biased than clear means the two are swapped.
        if self.bias and self.time_biased > self.time_clear + MEAN_FAULT_SECONDS:
            self.swap()
        self.previous = mean


class Detector:
    def __init__(self, baseline, scale=1.0):
        self.b = baseline
        self.high = baseline["threshold_high"] * scale
        self.low = baseline["threshold_low"] * scale
        units = baseline["units"]
        directions = baseline.get("onset_direction") or {}
        self.temp = StepLatch(self.high * units["temp_step"], False, directions.get("temp_step", 0))
        self.ph = StepLatch(self.high * units["ph_step"], True, directions.get("ph_step", 0))
        self.seen = 0
        self.quiet = 0
        self.alarm = False

    def update(self, message):
        """Returns None during warm-up, otherwise what the detector thinks of this sample."""
        try:
            temp, ph = reading(message, "temperature_C"), reading(message, "pH")
            temp_setpoint = float(message["setpoints"]["temperature_C"])
            ph_setpoint = float(message["setpoints"]["pH"])
            drive = float(message["actuators_avg"]["heater_pwm"])
        except (KeyError, TypeError, ValueError):
            return None                       # a message with something missing is skipped
        when = message_time(message)
        units = self.b["units"]
        self.temp.update(*temp, temp_setpoint, when)
        self.ph.update(*ph, ph_setpoint, when)

        heater_z = 0.0
        efficiency = heater_efficiency(message)
        if efficiency is not None and self.b.get("efficiency_median"):
            heater_z = (efficiency - self.b["efficiency_median"]) / units["heater_power"]

        # Sitting at the setpoint with the heater at its usual level is only possible with a
        # truthful temperature sensor, so it clears a temperature bias whatever the steps said.
        settled = (temp_setpoint == self.b["temp_setpoint"]
                   and abs(temp[0] - temp_setpoint) < QUIET_SIGMAS * self.b["temp_error_sigma"]
                   and abs(drive - self.b["heater_median"]) < QUIET_SIGMAS * self.b["heater_sigma"]
                   and abs(heater_z) < self.high)
        self.quiet = self.quiet + 1 if settled else 0
        if self.quiet >= QUIET_SECONDS and self.temp.bias:
            self.temp.bias = 0.0

        self.seen += 1
        if self.seen <= WARMUP:
            return None
        zs = {"temp_step": (self.temp.bias or self.temp.last_step) / units["temp_step"],
              "ph_step": (self.ph.bias or self.ph.last_step) / units["ph_step"],
              "heater_power": heater_z}
        abnormal = [name for name in FEATURES
                    if (name == "temp_step" and self.temp.bias) or (name == "ph_step" and self.ph.bias)
                    or (name == "heater_power" and heater_z < -self.high)]
        score = max(abs(zs["temp_step"]), abs(zs["ph_step"]), max(-heater_z, 0.0))

        changed = None
        if abnormal and not self.alarm:
            self.alarm, changed = True, "raised"
        elif self.alarm and not abnormal:
            self.alarm, changed = False, "cleared"
        return {"score": score, "z": zs, "alarm": self.alarm, "changed": changed,
                "faults": [FEATURES[name] for name in abnormal],
                "where": [f"{PLACES[name]} ({FEATURES[name]})" for name in abnormal]}


# ---- Working out which way faults begin, without labels ----------------------------------
def learn_directions(baseline, streams):
    """Each stream is a list of messages. Labels are never read.

    Every stretch between two opposite steps is either a fault or a gap between faults. Faults
    last about 60 s and gaps about 300 s, so a short stretch is probably a fault and the step
    that opened it is probably the direction faults begin in. Each stretch adds its evidence
    (the log of how much more likely its length is for a fault than for a gap)."""
    plain = dict(baseline, onset_direction={})
    evidence = {"temp_step": 0.0, "ph_step": 0.0}
    counted = {"temp_step": 0, "ph_step": 0}
    for messages in streams:
        detector = Detector(plain)
        for message in messages:
            detector.update(message)
        for name, latch in (("temp_step", detector.temp), ("ph_step", detector.ph)):
            for (start, sign), (end, next_sign) in zip(latch.events, latch.events[1:]):
                if next_sign == sign:
                    continue
                length = end - start
                evidence[name] += sign * (math.log(MEAN_GAP_SECONDS / MEAN_FAULT_SECONDS)
                                          - length * (1 / MEAN_FAULT_SECONDS - 1 / MEAN_GAP_SECONDS))
                counted[name] += 1
    directions = {name: (1 if value > 0 else -1) if abs(value) >= DIRECTION_EVIDENCE else 0
                  for name, value in evidence.items()}
    return directions, evidence, counted


# ---- Keeping score against the labels ----------------------------------------------------
class Score:
    def __init__(self):
        self.tp = self.tn = self.fp = self.fn = 0
        self.fault_started = None
        self.caught = False
        self.delays = []
        self.episodes = 0
        self.caught_episodes = 0
        self.named = self.named_right = 0
        self.by_fault = {fault: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for fault in FEATURES.values()}

    def add(self, alarm, labels, when, named=None):
        faulty = bool(labels)
        if alarm and faulty: self.tp += 1
        elif alarm: self.fp += 1
        elif faulty: self.fn += 1
        else: self.tn += 1
        if faulty and self.fault_started is None:          # a fault episode begins
            self.fault_started, self.caught = when, False
            self.episodes += 1
        if faulty and alarm and not self.caught:
            self.caught = True
            self.caught_episodes += 1
            self.delays.append(when - self.fault_started)
        if not faulty:                                      # the episode, if any, has ended
            self.fault_started = None
        if named is not None:                               # was each fault named correctly?
            self.named += 1
            self.named_right += set(named) == set(labels)
            for fault, counts in self.by_fault.items():
                said, true = fault in named, fault in labels
                counts["tp" if said and true else "fp" if said else "fn" if true else "tn"] += 1

    def summary(self):
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else float("nan")
        return precision, recall, f1

    def line(self):
        precision, recall, f1 = self.summary()
        return (f"TP {self.tp}  TN {self.tn}  FP {self.fp}  FN {self.fn}   "
                f"precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}")

    def report(self):
        print("\nScore, one decision per sample (alarm against any fault being active):")
        print("  " + self.line())
        if self.episodes:
            print(f"  fault episodes: {self.episodes}, alarm raised during {self.caught_episodes} of them")
        if self.delays:
            print(f"  delay from fault start to alarm: median {statistics.median(self.delays):.0f} s, "
                  f"longest {max(self.delays):.0f} s")
        if self.named:
            print(f"  exactly the right set of faults named in {self.named_right / self.named:.1%} of samples")
            for fault, c in self.by_fault.items():
                if c["tp"] + c["fp"] + c["fn"]:
                    print(f"    {fault:20} TP {c['tp']:5}  FP {c['fp']:5}  FN {c['fn']:5}  TN {c['tn']:5}")


# ---- Running over a stream, live or saved ------------------------------------------------
def clock(seconds):
    return datetime.fromtimestamp(seconds).strftime("%H:%M:%S")


class Watcher:
    """Feeds messages to the detector and prints what happens."""

    def __init__(self, baseline, quiet=False):
        self.detector = Detector(baseline)
        self.score = Score()
        self.quiet = quiet
        self.count = 0
        self.labelled = None

    def handle(self, message):
        self.count += 1
        result = self.detector.update(message)
        when = message_time(message)
        if result is None:
            if not self.quiet and self.count == 1:
                print(f"Warming up for {WARMUP} s...")
            return
        labels = fault_labels(message)
        if self.labelled is None:
            self.labelled = labels is not None
            print("This stream carries fault labels, so the score is kept." if self.labelled
                  else "This stream has no fault labels, so there is no score, only alarms.")
        if labels is not None:
            self.score.add(result["alarm"], labels, when, result["faults"])

        if result["changed"] == "raised":
            where = ", ".join(result["where"]) or "not clear which part"
            print(f"{clock(when)}  *** ALARM RAISED ***  score {result['score']:.1f}  looks like: {where}")
        elif result["changed"] == "cleared":
            print(f"{clock(when)}  --- alarm cleared ---  score {result['score']:.1f}")
        if self.quiet:
            return
        state = "ALARM" if result["alarm"] else "ok   "
        said = ", ".join(result["faults"]) or "no fault"
        truth = "" if labels is None else ("   label: " + (", ".join(labels) if labels else "no fault"))
        print(f"{clock(when)}  {state}  score {result['score']:6.1f} / {self.detector.high:.1f}   "
              f"detector: {said}{truth}")
        if labels is not None and self.count % 60 == 0:
            print("          " + self.score.line())


def load_messages(path):
    messages = []
    with open(path) as file:
        for line in file:
            line = line.strip()
            if line:
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return messages


def listen(stream, on_message, seconds=None, save_as=None):
    """Subscribes to one stream and calls on_message for each JSON message until time runs out."""
    import paho.mqtt.client as mqtt
    topic = TOPIC.format(stream)
    state = {"count": 0, "file": None}
    if save_as:
        DATA.mkdir(exist_ok=True)
        state["file"] = open(save_as, "w")
        print(f"Saving every message to {save_as}")

    def connected(client, userdata, flags, reason_code, properties=None):
        print(f"Connected to {BROKER}, listening to {topic}")
        client.subscribe(topic)

    def received(client, userdata, msg):
        try:
            message = json.loads(msg.payload.decode(errors="replace"))
        except json.JSONDecodeError:
            return
        state["count"] += 1
        if state["file"]:
            state["file"].write(json.dumps(message) + "\n")
            state["file"].flush()
        on_message(message)

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho-mqtt 2.x
    except AttributeError:
        client = mqtt.Client()                                   # paho-mqtt 1.x
    client.on_connect, client.on_message = connected, received
    connect(client)
    client.loop_start()
    started = warned = time.time()
    try:
        while seconds is None or time.time() - started < seconds:
            time.sleep(1)
            if state["count"] == 0 and time.time() - warned > 10:
                print("Nothing has arrived yet. Check the stream name and the network.")
                warned = time.time()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        client.loop_stop()
        client.disconnect()
        if state["file"]:
            state["file"].close()
    return state["count"]


def connect(client):
    """Connects to the broker, trying again for a minute before giving up."""
    client.connect_timeout = 15
    for attempt in range(1, 9):
        try:
            client.connect(BROKER, PORT, keepalive=30)
            return
        except OSError as error:
            print(f"Could not reach {BROKER} ({error}). Trying again, attempt {attempt} of 8...")
            time.sleep(5)
    sys.exit(f"Still could not reach {BROKER}. Check with:  nc -vz {BROKER} {PORT}\n"
             "If that also fails, the broker is down or this network cannot see it.")


def stamp(stream):
    return DATA / f"{stream}_{datetime.now():%Y-%m-%d_%H%M%S}.jsonl"


def load_baseline(path):
    if not Path(path).exists():
        sys.exit(f"No baseline at {path}. Run:  python anomaly.py train")
    return json.loads(Path(path).read_text())


# ---- Commands ----------------------------------------------------------------------------
def command_train(args):
    if args.source:
        messages = load_messages(args.source)
        print(f"Read {len(messages)} messages from {args.source}")
    else:
        messages = []
        print(f"Collecting nofaults for {args.seconds} s. Leave it running.")

        def collect(message):
            messages.append(message)
            if len(messages) % 30 == 0:
                print(f"  {len(messages)} samples")
        listen("nofaults", collect, seconds=args.seconds, save_as=stamp("nofaults"))
    if any(fault_labels(m) for m in messages):
        sys.exit("These messages have active fault labels, so they are not a fault-free baseline.")
    baseline = learn_baseline(messages)
    Path(args.baseline).write_text(json.dumps(baseline, indent=2))
    print_baseline(baseline)
    print(f"Saved to {args.baseline}")


def command_directions(args):
    baseline = load_baseline(args.baseline)
    streams = [load_messages(path) for path in args.files]
    directions, evidence, counted = learn_directions(baseline, streams)
    words = {1: "an upward step", -1: "a downward step", 0: "not clear, left unknown"}
    for name, place in (("temp_step", "temperature"), ("ph_step", "pH")):
        print(f"  {place:12} {counted[name]:3} stretches between steps, evidence {evidence[name]:+.1f}  ->  "
              f"faults begin with {words[directions[name]]}")
    baseline["onset_direction"] = directions
    Path(args.baseline).write_text(json.dumps(baseline, indent=2))
    print(f"Saved to {args.baseline}. The fault labels in these files were not read.")


def command_run(args):
    baseline = load_baseline(args.baseline)
    print_baseline(baseline)
    watcher = Watcher(baseline)
    listen(args.stream, watcher.handle, seconds=args.seconds, save_as=stamp(args.stream))
    if watcher.labelled:
        watcher.score.report()


def command_record(args):
    count = listen(args.stream, lambda message: None, seconds=args.seconds, save_as=stamp(args.stream))
    print(f"Saved {count} messages.")


def command_collect(args):
    """Saves every stream at the same time, so one sitting gives training and test data."""
    import paho.mqtt.client as mqtt
    DATA.mkdir(exist_ok=True)
    streams = ["nofaults", "single_fault", "three_faults", "variable_setpoints"]
    files = {TOPIC.format(name): open(stamp(name), "w") for name in streams}
    counts = {topic: 0 for topic in files}

    def connected(client, userdata, flags, reason_code, properties=None):
        print(f"Connected to {BROKER}")
        for topic in files:
            client.subscribe(topic)

    def received(client, userdata, msg):
        if msg.topic in files:
            try:
                message = json.loads(msg.payload.decode(errors="replace"))
            except json.JSONDecodeError:
                return
            files[msg.topic].write(json.dumps(message) + "\n")
            files[msg.topic].flush()
            counts[msg.topic] += 1

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho-mqtt 2.x
    except AttributeError:
        client = mqtt.Client()                                   # paho-mqtt 1.x
    client.on_connect, client.on_message = connected, received
    connect(client)
    client.loop_start()
    print(f"Saving all four streams into {DATA} for {args.seconds // 60} minutes. Leave it running.")
    started = time.time()
    try:
        while time.time() - started < args.seconds:
            time.sleep(60)
            minutes = int((time.time() - started) // 60)
            print(f"  {minutes} min: " + ", ".join(f"{name} {counts[TOPIC.format(name)]}" for name in streams))
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        client.loop_stop()
        client.disconnect()
        for file in files.values():
            file.close()
    print("Saved: " + ", ".join(f"{name} {counts[TOPIC.format(name)]} messages" for name in streams))
    if not any(counts.values()):
        print("Nothing arrived. Check this computer is on eduroam.")


def command_replay(args):
    baseline = load_baseline(args.baseline)
    messages = load_messages(args.file)
    print(f"Read {len(messages)} messages from {args.file}")
    if args.sweep:
        print("\nThreshold sweep. Margin = how many times the largest nofaults value counts as abnormal.")
        print("  margin  precision  recall   F1     TP    TN    FP    FN   median delay")
        for scale in (0.55, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0):
            detector, score = Detector(baseline, scale), Score()
            for message in messages:
                result, labels = detector.update(message), fault_labels(message)
                if result and labels is not None:
                    score.add(result["alarm"], labels, message_time(message), result["faults"])
            precision, recall, f1 = score.summary()
            delay = f"{statistics.median(score.delays):.0f} s" if score.delays else "-"
            print(f"  {detector.high:<6.2f}  {precision:8.3f}  {recall:6.3f}  {f1:5.3f}  "
                  f"{score.tp:4}  {score.tn:4}  {score.fp:4}  {score.fn:4}   {delay}")
        print("\nTo adopt a margin, set THRESHOLD_MARGIN at the top of this file to it and retrain.")
        return
    print_baseline(baseline)
    watcher = Watcher(baseline, quiet=not args.verbose)
    for message in messages:
        watcher.handle(message)
    if watcher.labelled:
        watcher.score.report()


def main():
    parser = argparse.ArgumentParser(description="Anomaly detector for the simulated bioreactor streams")
    parser.add_argument("--baseline", default=str(BASELINE_FILE), help="where the baseline is kept")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="learn the baseline from nofaults")
    train.add_argument("--seconds", type=int, default=600)
    train.add_argument("--from", dest="source", help="learn from a saved file instead of listening")
    train.set_defaults(run=command_train)

    directions = commands.add_parser("directions", help="work out which way faults begin, from saved streams")
    directions.add_argument("files", nargs="+")
    directions.set_defaults(run=command_directions)

    run = commands.add_parser("run", help="watch a stream live")
    run.add_argument("stream")
    run.add_argument("--seconds", type=int, default=None)
    run.set_defaults(run=command_run)

    record = commands.add_parser("record", help="save a stream to the data folder")
    record.add_argument("stream")
    record.add_argument("--seconds", type=int, default=None)
    record.set_defaults(run=command_record)

    collect = commands.add_parser("collect", help="save all four streams at once")
    collect.add_argument("--seconds", type=int, default=2400)
    collect.set_defaults(run=command_collect)

    replay = commands.add_parser("replay", help="run the detector over a saved stream")
    replay.add_argument("file")
    replay.add_argument("--sweep", action="store_true", help="try a range of thresholds")
    replay.add_argument("--verbose", action="store_true", help="print every sample")
    replay.set_defaults(run=command_replay)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
