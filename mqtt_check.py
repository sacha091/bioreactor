"""Checks that bioreactor data is reaching the MQTT broker.

Setup, once:      pip install paho-mqtt
Listen:           python mqtt_check.py
Send a setpoint:  python mqtt_check.py temperature 31      (or: ph 5.2 / rpm 900 / run 0)

The UCL broker only answers on the UCL network, so this computer must be on eduroam or the VPN.
Stop with Ctrl+C.
"""
import sys
import time

import paho.mqtt.client as mqtt

BROKER = "engf0001.cs.ucl.ac.uk"
PORT = 1883
ROOT = "cseee01"

last_status = 0.0    # when the last status line arrived
other_topics = 0     # single-value messages (cseee01/temperature and so on) since then


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"Connected to {BROKER}. Listening on {ROOT}/# ...")
    client.subscribe(f"{ROOT}/#")
    if len(sys.argv) == 3:
        topic = f"{ROOT}/set/{sys.argv[1]}"
        client.publish(topic, sys.argv[2])
        print(f"Sent {sys.argv[2]} to {topic}. Watch the next status line for the change.")


def on_message(client, userdata, msg):
    global last_status, other_topics
    text = msg.payload.decode(errors="replace")
    if msg.topic == f"{ROOT}/status":
        print(f"{time.strftime('%H:%M:%S')}  {text}   (+{other_topics} single-value messages)")
        last_status = time.time()
        other_topics = 0
    elif "/set/" in msg.topic:
        print(f"{time.strftime('%H:%M:%S')}  setpoint command seen: {msg.topic} = {text}")
    else:
        other_topics += 1


try:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho-mqtt 2.x
except AttributeError:
    client = mqtt.Client()                                   # paho-mqtt 1.x
client.on_connect = on_connect
client.on_message = on_message

try:
    client.connect(BROKER, PORT, keepalive=30)
except OSError as error:
    sys.exit(f"Could not reach {BROKER}: {error}\nIs this computer on eduroam or the UCL VPN?")

client.loop_start()
try:
    while True:
        time.sleep(5)
        if time.time() - last_status > 5:
            print("No status line in the last 5 s. Check the bridge's LED is solid "
                  "and the controller is powered.")
except KeyboardInterrupt:
    print("Stopped.")
finally:
    client.loop_stop()
    client.disconnect()
