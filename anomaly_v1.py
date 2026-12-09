"""Anomaly detector for the ENGF0001 simulated bioreactor streams (team CSEEE 01).

It learns what normal looks like from the fault-free stream, then watches another stream and
raises an alarm when the readings stop looking normal. It never looks at the fault labels to
decide. If labels are present it uses them afterwards, to keep score.

Setup, once:   pip install paho-mqtt        (this computer must be on eduroam or the UCL VPN)

  python anomaly.py train                       listen to nofaults for 10 minutes, save baseline.json
  python anomaly.py run three_faults            watch a stream live, print alarms and the running score
  python anomaly.py collect                     save all four streams at once for 40 minutes, for tuning
  python anomaly.py record three_faults         just save one stream to the data folder
  python anomaly.py replay data/FILE.jsonl      run the detector over a saved stream, quickly
  python anomaly.py replay data/FILE.jsonl --sweep    try a range of thresholds on a saved stream

Streams: nofaults, single_fault, three_faults, variable_setpoints. Stop anything with Ctrl+C.

Method, following the anomaly detection lecture:
  1. Features. Seven numbers per second: how far temperature, pH and speed are from their
     setpoints, and how hard the heater, motor, acid pump and base pump are working. Each is
     averaged over a few seconds to calm the noise.
  2. Baseline. From nofaults, the median of each feature and a robust spread
     (sigma = 1.4826 x median absolute deviation).
  3. Score. z = (value - median) / sigma for each feature, pooled as s = sqrt(sum of z squared).
  4. Decision. Two thresholds with a short window: the alarm is raised when most recent scores
     are above the high threshold, and cleared when all recent scores are below the low one.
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
# Each feature: (how to read it from one message, how many seconds to average it over).
# The pumps fire in short bursts, so they need a longer average than the sensors do.
FEATURES = {
    "temp_error": (lambda m: m["temperature_C"]["mean"] - m["setpoints"]["temperature_C"], 3),
    "ph_error":   (lambda m: m["pH"]["mean"] - m["setpoints"]["pH"], 3),
    "rpm_error":  (lambda m: m["rpm"]["mean"] - m["setpoints"]["rpm"], 3),
    "heater":     (lambda m: m["actuators_avg"]["heater_pwm"], 10),
    "motor":      (lambda m: m["actuators_avg"]["motor_pwm"], 10),
    "acid_pump":  (lambda m: m["actuators_avg"]["acid_pwm"], 30),
    "base_pump":  (lambda m: m["actuators_avg"]["base_pwm"], 30),
}
# The smallest spread worth believing for each feature. Without this, a feature that barely
# moves in nofaults (a pump that hardly fired) would make any tiny change look enormous.
MIN_SIGMA = {"temp_error": 0.005, "ph_error": 0.005, "rpm_error": 0.5,
             "heater": 0.002, "motor": 0.002, "acid_pump": 0.002, "base_pump": 0.002}
# Which features point to which part of the reactor, used to say where a fault is
GROUPS = {
    "temperature": ["temp_error", "heater"],
    "pH": ["ph_error", "acid_pump", "base_pump"],
    "stirring": ["rpm_error", "motor"],
}
WARMUP = 30              # samples ignored at the start, while the averages fill up
THRESHOLD_MARGIN = 1.25  # high threshold = this x the 99.5th percentile of the nofaults scores
LOW_FRACTION = 0.6       # low threshold = this x the high threshold
RAISE_WINDOW = 5         # raise the alarm when RAISE_COUNT of the last RAISE_WINDOW scores are high
RAISE_COUNT = 3
CLEAR_WINDOW = 10        # clear the alarm when all of the last CLEAR_WINDOW scores are low
JUMP_SIGMAS = 6.0        # a temperature step this many times the usual second-to-second change


# ---- Reading messages --------------------------------------------------------------------
def fault_labels(message):
    """The labels in a message, or None if the stream has labels switched off."""
    faults = message.get("faults")
    if not isinstance(faults, dict) or "last_active" not in faults:
        return None
    return list(faults["last_active"] or [])


def message_time(message):
    return message.get("window", {}).get("end") or time.time()


class Smoother:
    """Turns each message into the seven averaged features."""

    def __init__(self):
        self.recent = {name: deque(maxlen=seconds) for name, (_, seconds) in FEATURES.items()}
        self.seen = 0

    def add(self, message):
        try:
            for name, (read, _) in FEATURES.items():
                self.recent[name].append(float(read(message)))
        except (KeyError, TypeError, ValueError):
            return None                       # a message with something missing is skipped
        self.seen += 1
        if self.seen <= WARMUP:
            return None
        return {name: sum(values) / len(values) for name, values in self.recent.items()}


def percentile(values, percent):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100.0
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


# ---- Learning the baseline ---------------------------------------------------------------
def learn_baseline(messages):
    smoother, rows, raw_temp = Smoother(), [], []
    for message in messages:
        row = smoother.add(message)
        if row:
            rows.append(row)
            raw_temp.append(message["temperature_C"]["mean"] - message["setpoints"]["temperature_C"])
    if len(rows) < 120:
        sys.exit(f"Only {len(rows)} usable samples. Collect at least a few minutes of nofaults.")

    features = {}
    for name in FEATURES:
        values = [row[name] for row in rows]
        median = statistics.median(values)
        mad = statistics.median(abs(v - median) for v in values)
        # The pumps sit at zero and fire in bursts, which makes the MAD far too small for them,
        # so the ordinary standard deviation is used whenever it is the larger of the two.
        sigma = max(1.4826 * mad, statistics.pstdev(values), MIN_SIGMA[name])
        features[name] = {"median": median, "sigma": sigma}

    def pooled(row, names):
        return math.sqrt(sum(((row[n] - features[n]["median"]) / features[n]["sigma"]) ** 2
                             for n in names if n in features))

    scores = [pooled(row, FEATURES) for row in rows]
    high = THRESHOLD_MARGIN * percentile(scores, 99.5)
    groups = {group: THRESHOLD_MARGIN * percentile([pooled(row, names) for row in rows], 99.5)
              for group, names in GROUPS.items()}
    steps = [abs(b - a) for a, b in zip(raw_temp, raw_temp[1:])]
    return {"created": datetime.now().isoformat(timespec="seconds"), "samples": len(rows),
            "features": features, "threshold_high": high, "threshold_low": LOW_FRACTION * high,
            "group_thresholds": groups, "temp_step_sigma": max(statistics.pstdev(steps), 1e-6),
            "typical_score": statistics.median(scores)}


def print_baseline(baseline):
    print(f"Baseline from {baseline['samples']} samples, made {baseline['created']}")
    for name, stats in baseline["features"].items():
        print(f"  {name:11} median {stats['median']:+.4f}   sigma {stats['sigma']:.4f}")
    print(f"  typical score {baseline['typical_score']:.2f}, alarm raised above "
          f"{baseline['threshold_high']:.2f}, cleared below {baseline['threshold_low']:.2f}")


# ---- The detector ------------------------------------------------------------------------
class Detector:
    def __init__(self, baseline, scale=1.0):
        self.b = baseline
        self.high = baseline["threshold_high"] * scale
        self.low = baseline["threshold_low"] * scale
        self.smoother = Smoother()
        self.scores = deque(maxlen=max(RAISE_WINDOW, CLEAR_WINDOW))
        self.raw_temp = deque(maxlen=6)
        self.alarm = False
        self.thermal_guess = None

    def z(self, row, name):
        stats = self.b["features"][name]
        return (row[name] - stats["median"]) / stats["sigma"]

    def update(self, message):
        """Returns None during warm-up, otherwise what the detector thinks of this sample."""
        row = self.smoother.add(message)
        try:
            self.raw_temp.append(message["temperature_C"]["mean"] - message["setpoints"]["temperature_C"])
        except (KeyError, TypeError):
            pass
        if row is None:
            return None
        zs = {name: self.z(row, name) for name in self.b["features"]}
        score = math.sqrt(sum(value ** 2 for value in zs.values()))
        self.scores.append(score)

        changed = None
        recent = list(self.scores)
        if not self.alarm and sum(s >= self.high for s in recent[-RAISE_WINDOW:]) >= RAISE_COUNT:
            self.alarm, changed = True, "raised"
        elif self.alarm and len(recent) >= CLEAR_WINDOW and all(s <= self.low for s in recent[-CLEAR_WINDOW:]):
            self.alarm, changed = False, "cleared"
            self.thermal_guess = None

        return {"score": score, "z": zs, "alarm": self.alarm, "changed": changed,
                "where": self.locate(zs) if self.alarm else []}

    def locate(self, zs):
        """Says which part of the reactor looks wrong, and makes a best guess at the fault name."""
        found = []
        for group, names in GROUPS.items():
            group_score = math.sqrt(sum(zs[n] ** 2 for n in names if n in zs))
            if group_score < self.b["group_thresholds"][group]:
                if group == "temperature":
                    self.thermal_guess = None
                continue
            if group == "pH":
                found.append("pH (ph_offset_bias)")
            elif group == "stirring":
                found.append("stirring")
            else:
                if self.thermal_guess is None:
                    # A sensor bias makes the reading step within a second, and can push the
                    # heater down. A weak heater can only make the temperature sag slowly.
                    steps = [abs(b - a) for a, b in zip(self.raw_temp, list(self.raw_temp)[1:])]
                    jumped = steps and max(steps) >= JUMP_SIGMAS * self.b["temp_step_sigma"]
                    heater_down = zs.get("heater", 0) < 0
                    reading_high = zs.get("temp_error", 0) > 0
                    self.thermal_guess = ("therm_voltage_bias" if jumped or heater_down or reading_high
                                          else "heater_power_loss")
                found.append(f"temperature ({self.thermal_guess})")
        return found


# ---- Keeping score against the labels ----------------------------------------------------
class Score:
    def __init__(self):
        self.tp = self.tn = self.fp = self.fn = 0
        self.fault_started = None
        self.caught = False
        self.delays = []
        self.episodes = 0
        self.caught_episodes = 0

    def add(self, alarm, labels, when):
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

    def summary(self):
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else float("nan")
        return precision, recall, f1

    def line(self):
        precision, recall, f1 = self.summary()
        return (f"TP {self.tp}  TN {self.tn}  FP {self.fp}  FN {self.fn}   "
                f"precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}")

    def report(self):
        print("\nScore, one decision per sample:")
        print("  " + self.line())
        if self.episodes:
            print(f"  fault episodes: {self.episodes}, alarm raised during {self.caught_episodes} of them")
        if self.delays:
            print(f"  delay from fault start to alarm: median {statistics.median(self.delays):.0f} s, "
                  f"longest {max(self.delays):.0f} s")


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
            self.score.add(result["alarm"], labels, when)

        if result["changed"] == "raised":
            where = ", ".join(result["where"]) or "not clear which part"
            print(f"{clock(when)}  *** ALARM RAISED ***  score {result['score']:.1f}  looks like: {where}")
        elif result["changed"] == "cleared":
            print(f"{clock(when)}  --- alarm cleared ---  score {result['score']:.1f}")
        if self.quiet:
            return
        worst = max(result["z"], key=lambda name: abs(result["z"][name]))
        state = "ALARM" if result["alarm"] else "ok   "
        truth = "" if labels is None else ("   label: " + (", ".join(labels) if labels else "no fault"))
        print(f"{clock(when)}  {state}  score {result['score']:5.1f} / {self.detector.high:.1f}   "
              f"furthest from normal: {worst} ({result['z'][worst]:+.1f} sigma){truth}")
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
        print("\nThreshold sweep (multiplier on the saved thresholds):")
        print("  x      high   precision  recall   F1     median delay")
        for scale in (0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0):
            detector, score = Detector(baseline, scale), Score()
            for message in messages:
                result, labels = detector.update(message), fault_labels(message)
                if result and labels is not None:
                    score.add(result["alarm"], labels, message_time(message))
            precision, recall, f1 = score.summary()
            delay = f"{statistics.median(score.delays):.0f} s" if score.delays else "-"
            print(f"  {scale:<5}  {detector.high:5.1f}  {precision:8.2f}  {recall:6.2f}  {f1:5.2f}   {delay}")
        print("\nTo adopt a multiplier, multiply THRESHOLD_MARGIN at the top of this file by it and retrain.")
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
