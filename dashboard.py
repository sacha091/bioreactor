"""Bioreactor dashboard for team CSEEE 01.

Two pages in one browser window:
  Bioreactor         live temperature, pH and stirring speed from our own reactor, with setpoint
                     controls. Every reading is logged to a CSV file in the logs folder.
  Anomaly detection  the detector from anomaly.py running live on one of the staff's simulated
                     streams, with its alarm, its score and how it compares with the fault labels.

Setup, once:   pip install paho-mqtt
Run:           python dashboard.py            (this computer must be on eduroam or the UCL VPN)
Try it out:    python dashboard.py --demo     (made-up data, no broker or hardware needed)

The anomaly page needs a baseline first:   python anomaly.py train
The page opens in your browser at http://localhost:8000. Stop with Ctrl+C.

How it fits together:
  controller Nano -> bridge Nano -> MQTT broker -> this script -> the web page
  the web page -> this script -> MQTT broker -> bridge Nano -> controller Nano   (setpoints)
  staff simulator -> MQTT broker -> this script -> anomaly.py detector -> the web page
"""
import argparse
import csv
import json
import queue
import random
import statistics
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anomaly

BROKER = "engf0001.cs.ucl.ac.uk"
MQTT_PORT = 1883
ROOT = "cseee01"          # must match TOPIC_ROOT in bridge.ino
WEB_PORT = 8000
HERE = Path(__file__).resolve().parent
STREAMS = ["nofaults", "single_fault", "three_faults", "variable_setpoints"]

# The names in the controller's report line, in the order they go into the log file
FIELDS = ["T", "PH", "RPM", "SET_T", "SET_PH", "SET_RPM",
          "HEAT", "MOTOR", "ACID", "BASE", "RUN", "FAULT", "PHV"]

# What the page is allowed to change: topic name -> (lowest, highest). The controller checks again.
CONTROLS = {"temperature": (25.0, 35.0), "ph": (3.0, 7.0), "rpm": (500.0, 1500.0), "run": (0.0, 1.0)}

# How far each reading may be from its setpoint and still count as in range
TOLERANCE = {"T": 0.5, "PH": 0.3, "RPM": 20.0}


class Feed:
    """Passes events to every open copy of a page."""

    def __init__(self):
        self.listeners = []
        self.lock = threading.Lock()
        self.broker_ok = False

    def send(self, event):
        with self.lock:
            for listener in self.listeners:
                listener.put(event)


class Hub(Feed):
    """Our own bioreactor: holds recent readings and writes the log."""

    def __init__(self, log_path):
        super().__init__()
        self.samples = deque(maxlen=3600)      # one hour at one reading a second
        self.log_path = log_path
        self.rows = 0
        self.log_file = None
        self.writer = None
        if log_path:
            log_path.parent.mkdir(exist_ok=True)
            self.log_file = open(log_path, "w", newline="")
            self.writer = csv.writer(self.log_file)
            self.writer.writerow(["time"] + FIELDS)
            self.log_file.flush()

    def state(self):
        return {"type": "state", "broker": self.broker_ok, "rows": self.rows}

    def add_sample(self, values, when=None, log=True):
        when = when or time.time()
        sample = {"type": "sample", "time": when, **values}
        self.samples.append(sample)
        if self.writer and log:
            stamp = datetime.fromtimestamp(when).isoformat(timespec="seconds")
            self.writer.writerow([stamp] + [values.get(name, "") for name in FIELDS])
            self.log_file.flush()              # so the file grows as you watch it
            self.rows += 1
        self.send(sample)
        self.send(self.state())


class SimWatch(Feed):
    """The anomaly page: runs the detector from anomaly.py on one simulated stream."""

    def __init__(self, baseline, log_path):
        super().__init__()
        self.baseline = baseline
        self.stream = "three_faults"
        self.samples = deque(maxlen=3600)
        self.events = deque(maxlen=40)         # alarms raised and cleared
        self.log_file = self.writer = None
        if log_path:
            log_path.parent.mkdir(exist_ok=True)
            self.log_file = open(log_path, "w", newline="")
            self.writer = csv.writer(self.log_file)
            self.writer.writerow(["time", "stream", "score", "alarm", "labels", "looks_like"]
                                 + list(anomaly.FEATURES))
        self.reset()

    def reset(self):
        self.detector = anomaly.Detector(self.baseline) if self.baseline else None
        self.score = anomaly.Score()
        self.samples.clear()
        self.events.clear()
        self.seen = 0
        self.labelled = None

    def state(self):
        score = self.score
        precision, recall, f1 = score.summary()
        clean = lambda value: None if value != value else round(value, 3)     # NaN -> empty
        return {"type": "state", "broker": self.broker_ok, "stream": self.stream,
                "has_baseline": self.baseline is not None, "labelled": self.labelled,
                "seen": self.seen, "warmup": anomaly.WARMUP,
                "high": self.detector.high if self.detector else None,
                "low": self.detector.low if self.detector else None,
                "counts": {"tp": score.tp, "tn": score.tn, "fp": score.fp, "fn": score.fn},
                "precision": clean(precision), "recall": clean(recall), "f1": clean(f1),
                "episodes": score.episodes, "caught": score.caught_episodes,
                "delay": statistics.median(score.delays) if score.delays else None,
                "events": list(self.events)}

    def handle(self, message, when=None, log=True):
        when = when or time.time()
        self.seen += 1
        if not self.detector:
            return
        result = self.detector.update(message)
        if result is None:                      # still warming up
            self.send(self.state())
            return
        labels = anomaly.fault_labels(message)
        if self.labelled is None:
            self.labelled = labels is not None
        if labels is not None:
            self.score.add(result["alarm"], labels, anomaly.message_time(message), result.get("faults"))
        if result["changed"]:
            self.events.append({"time": when, "what": result["changed"], "where": result["where"],
                                "score": round(result["score"], 1)})
            print(f"{datetime.fromtimestamp(when):%H:%M:%S}  anomaly detector: alarm {result['changed']}"
                  + (f", looks like {', '.join(result['where'])}" if result["where"] else ""))
        sample = {"type": "sample", "time": when, "score": round(result["score"], 2),
                  "alarm": result["alarm"], "labels": labels, "where": result["where"],
                  "z": {name: round(value, 2) for name, value in result["z"].items()}}
        self.samples.append(sample)
        if self.writer and log:
            self.writer.writerow([datetime.fromtimestamp(when).isoformat(timespec="seconds"), self.stream,
                                  sample["score"], int(result["alarm"]),
                                  "" if labels is None else "+".join(labels), "; ".join(result["where"])]
                                 + [sample["z"].get(name, "") for name in anomaly.FEATURES])
            self.log_file.flush()
        self.send(sample)
        self.send(self.state())


def parse_status(text):
    """Turns 'T=30.12,PH=5.03,RPM=798,...' into {'T': 30.12, 'PH': 5.03, 'RPM': 798.0, ...}."""
    values = {}
    for pair in text.strip().split(","):
        name, _, number = pair.partition("=")
        try:
            values[name] = float(number)
        except ValueError:
            pass
    return values if all(key in values for key in ("T", "PH", "RPM")) else None


# ---------------------------------------------------------------- MQTT
def start_mqtt(hub, sim):
    import paho.mqtt.client as mqtt
    status_topic = f"{ROOT}/status"

    def on_connect(client, userdata, flags, reason_code, properties=None):
        hub.broker_ok = sim.broker_ok = True
        client.subscribe(status_topic)
        client.subscribe(anomaly.TOPIC.format(sim.stream))
        hub.send(hub.state())
        sim.send(sim.state())
        print(f"Connected to {BROKER}")

    def on_disconnect(client, userdata, *details):
        hub.broker_ok = sim.broker_ok = False
        hub.send(hub.state())
        sim.send(sim.state())
        print("Lost the broker, trying again...")

    def on_message(client, userdata, msg):
        text = msg.payload.decode(errors="replace").strip()
        if msg.topic == status_topic:
            print(f"{datetime.now():%H:%M:%S}  {msg.topic}  {text}")   # our reactor, as it arrives
            values = parse_status(text)
            if values:
                hub.add_sample(values)
            else:
                print("          ^ could not read that line, so it was not plotted or logged")
        elif msg.topic == anomaly.TOPIC.format(sim.stream):
            try:
                sim.handle(json.loads(text))
            except json.JSONDecodeError:
                pass

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho-mqtt 2.x
    except AttributeError:
        client = mqtt.Client()                                   # paho-mqtt 1.x
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.connect_async(BROKER, MQTT_PORT, keepalive=30)        # keeps retrying in the background
    client.loop_start()

    def watch():
        """Says so in the terminal when nothing is arriving, and which side to look at."""
        while True:
            time.sleep(10)
            quiet = not hub.samples or time.time() - hub.samples[-1]["time"] > 10
            if not hub.broker_ok:
                print(f"{datetime.now():%H:%M:%S}  not connected to {BROKER}. Is this computer on eduroam?")
            elif quiet:
                print(f"{datetime.now():%H:%M:%S}  connected, but nothing has arrived on {status_topic} "
                      "for 10 s. Is the bridge's LED solid?")
    threading.Thread(target=watch, daemon=True).start()

    def send_setpoint(name, value):
        text = f"{value:g}"
        client.publish(f"{ROOT}/set/{name}", text)
        print(f"{datetime.now():%H:%M:%S}  sent {text} to {ROOT}/set/{name}"
              + ("" if hub.broker_ok else "  (NOT delivered, no broker connection)"))
        return hub.broker_ok

    def change_stream(name):
        client.unsubscribe(anomaly.TOPIC.format(sim.stream))
        sim.stream = name
        sim.reset()
        client.subscribe(anomaly.TOPIC.format(name))
        print(f"{datetime.now():%H:%M:%S}  anomaly detector now watching {anomaly.TOPIC.format(name)}")
        sim.send({"type": "reset"})
        sim.send(sim.state())
    return send_setpoint, change_stream


# ---------------------------------------------------------------- Made-up data for --demo
def start_demo(hub):
    target = {"temperature": 30.0, "ph": 5.0, "rpm": 800.0, "run": 1.0}
    model = {"t": 21.0, "ph": 6.8, "rpm": 0.0, "acid": 0, "base": 0, "tick": 0}

    def step():
        on = target["run"] >= 0.5
        heat = max(0.0, min(159.0, 80.0 * (target["temperature"] - model["t"]))) if on else 0.0
        model["t"] += heat / 159.0 * 0.12 - (model["t"] - 20.0) * 0.004 + random.gauss(0, 0.01)
        model["rpm"] += ((target["rpm"] if on else 0.0) - model["rpm"]) * 0.6 + random.gauss(0, 3)
        model["rpm"] = max(0.0, model["rpm"])
        model["tick"] += 1
        if on and model["tick"] % 10 == 0:
            if model["ph"] > target["ph"] + 0.3:
                model["ph"] -= 0.12
                model["acid"] += 1
            elif model["ph"] < target["ph"] - 0.3:
                model["ph"] += 0.12
                model["base"] += 1
        model["ph"] += random.gauss(0, 0.004)
        return {"T": round(model["t"], 2), "PH": round(model["ph"], 2), "RPM": round(model["rpm"]),
                "SET_T": target["temperature"], "SET_PH": target["ph"], "SET_RPM": target["rpm"],
                "HEAT": round(heat), "MOTOR": round(model["rpm"] / 10.0) if on else 0,
                "ACID": model["acid"], "BASE": model["base"], "RUN": 1 if on else 0, "FAULT": 0,
                "PHV": round(1.845 + (model["ph"] - 7.0) * 0.418, 3)}

    start = time.time() - 300
    for second in range(300):                  # five minutes of history so the charts start full
        hub.add_sample(step(), when=start + second, log=False)

    def run():
        while True:
            time.sleep(1)
            hub.add_sample(step(), log=False)
    threading.Thread(target=run, daemon=True).start()

    def send_setpoint(name, value):
        target[name] = value
        return True
    return send_setpoint


class FakeSimulator:
    """A crude stand-in for the staff simulator, used only by --demo. Its faults are made up."""

    def __init__(self, faults):
        self.faults = {name: False for name in faults}
        self.size = {"therm_voltage_bias": 0.8, "ph_offset_bias": 1.0}
        self.temp, self.integral, self.ph, self.tick = 35.0, 0.6, 6.9, 0

    def step(self):
        for name in self.faults:
            if not self.faults[name] and random.random() < 1 / 150:
                self.faults[name] = True
                if name in self.size:
                    self.size[name] = abs(self.size[name]) * random.choice([-1, 1])
            elif self.faults[name] and random.random() < 1 / 60:
                self.faults[name] = False
        self.tick += 1
        strength = 0.6 if self.faults.get("heater_power_loss") else 1.0
        temp = self.temp + (self.size["therm_voltage_bias"] if self.faults.get("therm_voltage_bias") else 0)
        temp += random.gauss(0, 0.02)
        error = 35.0 - temp
        self.integral = min(1.0, max(0.0, self.integral + 0.05 * error))
        duty = min(1.0, max(0.0, 1.5 * error + self.integral))
        self.temp += (30 * duty * strength - 1.2 * (self.temp - 20)) / 150
        ph = self.ph + (self.size["ph_offset_bias"] if self.faults.get("ph_offset_bias") else 0)
        ph += random.gauss(0, 0.03)
        acid = min(0.2, max(0.0, 0.05 * (ph - 6.9))) if random.random() < 0.5 else 0.0
        base = min(0.2, max(0.0, 0.05 * (6.9 - ph))) if random.random() < 0.5 else 0.0
        self.ph += 0.002 - 0.6 * acid + 0.6 * base + random.gauss(0, 0.002)
        rpm = 300 + random.gauss(0, 6)
        return {"window": {"end": time.time(), "samples": 10},
                "heater_energy_Wh": 0.04 * duty * strength * random.gauss(1, 0.01),
                "temperature_C": {"mean": temp}, "pH": {"mean": ph}, "rpm": {"mean": rpm},
                "actuators_avg": {"heater_pwm": duty, "motor_pwm": 0.32 + random.gauss(0, 0.01),
                                  "acid_pwm": acid, "base_pwm": base},
                "setpoints": {"temperature_C": 35.0, "pH": 6.9, "rpm": 300.0},
                "faults": {"last_active": [name for name, on in self.faults.items() if on], "counts": {}}}


DEMO_FAULTS = {"nofaults": [], "single_fault": ["therm_voltage_bias"],
               "three_faults": ["therm_voltage_bias", "ph_offset_bias", "heater_power_loss"],
               "variable_setpoints": ["therm_voltage_bias", "ph_offset_bias", "heater_power_loss"]}


def start_demo_sim(sim):
    clean = FakeSimulator([])
    sim.baseline = anomaly.learn_baseline([clean.step() for _ in range(900)])
    holder = {}

    def begin(name):
        sim.stream = name
        sim.reset()
        holder["source"] = FakeSimulator(DEMO_FAULTS.get(name, DEMO_FAULTS["three_faults"]))
        start = time.time() - 600
        for second in range(600):               # ten minutes of history so the page starts full
            sim.handle(holder["source"].step(), when=start + second, log=False)

    begin(sim.stream)
    sim.broker_ok = True

    def run():
        while True:
            time.sleep(1)
            sim.handle(holder["source"].step(), log=False)
    threading.Thread(target=run, daemon=True).start()

    def change_stream(name):
        begin(name)
        sim.send({"type": "reset"})
        sim.send(sim.state())
    return change_stream


# ---------------------------------------------------------------- Web pages
def snapshot(readings):
    """A copy of the recent readings, taken safely while another thread may be adding to them."""
    while True:
        try:
            return list(readings)
        except RuntimeError:
            pass


def make_handler(hub, sim, send_setpoint, change_stream, demo):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass                                # keep the terminal quiet

        def reply(self, body, kind="application/json", code=200):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply((HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/anomaly":
                self.reply((HERE / "anomaly.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/history":
                self.reply({"samples": snapshot(hub.samples), "state": hub.state(), "demo": demo,
                            "log": hub.log_path.name if hub.log_path else None,
                            "tolerance": TOLERANCE, "controls": CONTROLS, "team": ROOT})
            elif self.path == "/anomaly/history":
                self.reply({"samples": snapshot(sim.samples), "state": sim.state(), "demo": demo,
                            "streams": STREAMS, "features": list(anomaly.FEATURES), "team": ROOT})
            elif self.path == "/events":
                self.stream(hub)
            elif self.path == "/anomaly/events":
                self.stream(sim)
            else:
                self.reply({"error": "not found"}, code=404)

        def stream(self, feed):
            """Keeps the connection open and pushes each new event to the page as it arrives."""
            mine = queue.Queue()
            with feed.lock:
                feed.listeners.append(mine)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                while True:
                    try:
                        event = mine.get(timeout=10)
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": still here\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with feed.lock:
                    feed.listeners.remove(mine)

        def read_json(self):
            try:
                return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except (ValueError, TypeError):
                return None

        def do_POST(self):
            request = self.read_json()
            if self.path == "/set":
                try:
                    name, value = request["name"], float(request["value"])
                    low, high = CONTROLS[name]
                except (ValueError, KeyError, TypeError):
                    return self.reply({"ok": False, "message": "That is not a setting I know."}, code=400)
                if not low <= value <= high:
                    return self.reply({"ok": False, "message": f"Must be between {low:g} and {high:g}."}, code=400)
                if send_setpoint(name, value):
                    self.reply({"ok": True, "message": "Sent."})
                else:
                    self.reply({"ok": False, "message": "Not connected to the broker, so it was not sent."}, code=503)
            elif self.path == "/anomaly/stream":
                name = str((request or {}).get("stream", "")).strip()
                if not name or not all(c.isalnum() or c in "_-" for c in name) or len(name) > 40:
                    return self.reply({"ok": False, "message": "Stream names use letters, digits and underscores."}, code=400)
                change_stream(name)
                self.reply({"ok": True, "message": f"Now watching {name}."})
            else:
                self.reply({"error": "not found"}, code=404)
    return Handler


def main():
    parser = argparse.ArgumentParser(description="Bioreactor dashboard")
    parser.add_argument("--demo", action="store_true", help="made-up data, no broker needed")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    parser.add_argument("--port", type=int, default=WEB_PORT)
    parser.add_argument("--stream", default="three_faults", help="simulated stream the anomaly page starts on")
    args = parser.parse_args()

    stamp = f"{datetime.now():%Y-%m-%d_%H%M%S}"
    log_path = None if args.demo else HERE / "logs" / f"bioreactor_{stamp}.csv"
    hub = Hub(log_path)

    baseline = None
    if not args.demo and anomaly.BASELINE_FILE.exists():
        baseline = json.loads(anomaly.BASELINE_FILE.read_text())
    sim = SimWatch(baseline, None if args.demo else HERE / "logs" / f"anomaly_{stamp}.csv")
    sim.stream = args.stream

    if args.demo:
        send_setpoint = start_demo(hub)
        change_stream = start_demo_sim(sim)
    else:
        send_setpoint, change_stream = start_mqtt(hub, sim)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(hub, sim, send_setpoint, change_stream, args.demo))
    server.daemon_threads = True
    address = f"http://localhost:{args.port}"
    print(f"Dashboard at {address}   (Ctrl+C to stop)")
    print("Showing made-up data." if args.demo else f"Logging to {log_path}")
    if not args.demo and baseline is None:
        print("No baseline.json yet, so the anomaly page is idle. Run:  python anomaly.py train")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        for file in (hub.log_file, sim.log_file):
            if file:
                file.close()


if __name__ == "__main__":
    main()
