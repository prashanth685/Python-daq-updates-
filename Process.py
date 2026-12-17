
import paho.mqtt.client as mqtt
import random
import json
import time

# MQTT Configuration
BROKER = "192.168.1.231"
PORT = 1883
TOPIC = "sarayu/d1/Processingdata"

# Generate 500 random values
data = [round(random.uniform(0, 100), 2) for _ in range(500)]

# MQTT Client
client = mqtt.Client(
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    client_id="Sarayu_Processingdata"
)

# Connection callback
def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connected to MQTT Broker successfully!")
    else:
        print("Connection failed:", reason_code)

# Publish callback
def on_publish(client, userdata, mid, reason_code, properties):
    print("Data published successfully!")

# Assign callbacks
client.on_connect = on_connect
client.on_publish = on_publish

try:
    # Connect to MQTT broker
    print("Connecting to MQTT Broker...")
    client.connect(BROKER, PORT, 60)

    # Start MQTT loop
    client.loop_start()

    time.sleep(2)

    # Convert array into JSON
    payload = json.dumps({
        "device": "Sarayu",
        "topic": TOPIC,
        "total_values": len(data),
        "values": data
    })

    # Publish 500 random values
    result = client.publish(TOPIC, payload, qos=1)

    if result.rc == mqtt.MQTT_ERR_SUCCESS:
        print("\nPublished 500 random values!")
        print("Topic:", TOPIC)
        print("Total values:", len(data))
        print("Published Array:")
        print(data)
    else:
        print("Publishing failed!")

    time.sleep(2)

except Exception as e:
    print("MQTT Error:", e)

finally:
    client.loop_stop()
    client.disconnect()
    print("MQTT Disconnected.")
