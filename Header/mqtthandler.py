import paho.mqtt.client as mqtt
import paho.mqtt.publish as mqtt_publish
import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal
import json
import logging
from datetime import datetime
import threading
import queue
from collections import defaultdict

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

MAX_QUEUE = 500
TOPIC_HEADER = "sarayu/d1/header"
HEADER_FIELDS = 100


class MQTTHandler(QObject):
    data_received = pyqtSignal(str, str, str, object, list, int, int)
    tacho_data_received = pyqtSignal(str, str, int, object, object)
    connection_status = pyqtSignal(str)
    gap_values_received = pyqtSignal(str, str, list)
    measured_dc_values = pyqtSignal(list)
    header_received = pyqtSignal(int, int, int, int, int, int, list)

    def __init__(self, broker="192.168.1.231", port=1883,
                 model_name="DefaultModel", tag_name="sarayu/d1/Samplingdata",
                 tacho_topic="sarayu/d1/tacho1", tacho_samples=2048,
                 tacho2_topic="sarayu/d1/tacho2",
                 header_topic=TOPIC_HEADER):
        super().__init__()
        self.broker = broker
        self.port = port
        self.model_name = model_name
        self.tag_name = tag_name
        self.header_topic = header_topic

        self.tacho_topic = tacho_topic
        self.tacho2_topic = tacho2_topic
        self.tacho_topics = [tacho_topic, tacho2_topic]
        self.tacho_samples = tacho_samples

        self.client = None
        self.connected = False
        self.subscribed_topics = []
        self.data_queue = queue.Queue()

        self.processing_thread = None
        self.running = False

        self.active_features = defaultdict(lambda: defaultdict(set))
        self.feature_mapping = {
            "Time View": ["TimeWave", "TimeReport"],
            "Tabular View": ["TabularView"],
            "FFT": ["FFT"],
            "Waterfall": ["WaterFall"],
            "Orbit": ["OrbitView"],
            "Trend View": ["TrendView"],
            "Multiple Trend View": ["MultiTrendView"],
            "Bode Plot": ["BodePlot"],
            "Centerline": ["CenterLinePlot"],
            "History Plot": ["HistoryPlot"],
            "Polar Plot": ["PolarPlot"],
            "Report": ["Report"]
        }
        self.all_channels_features = [
            "Time View", "Time Report", "Tabular View",
            "Trend View", "Multiple Trend View",
            "Waterfall", "Orbit", "Bode Plot", "Centerline"
        ]

        self.main_channels = 4
        self.tacho_channels_count = 0
        self.last_sample_rate = 10240

        self.header = {
            "frame_index": 0,
            "num_channels": self.main_channels,
            "sample_rate": self.last_sample_rate,
            "block_size": 0,
            "samples_per_channel": 0,
            "tacho_channels": 0,
            "raw": [],
        }

        logging.debug(f"MQTTHandler initialized → broker={broker}:{port}, "
                      f"model={model_name}, topic={tag_name}, header={header_topic}, "
                      f"tacho1={tacho_topic}, tacho2={tacho2_topic}")

    def apply_io_settings(self, broker, tag_name):
        self.broker = broker
        self.tag_name = tag_name
        self.subscribed_topics = []
        logging.info(f"IO settings applied → broker={broker}, topic={tag_name}")

    def add_active_feature(self, feature_name, model_name, channel=None):
        if feature_name in self.feature_mapping:
            self.active_features[feature_name][model_name].add(channel)
            logging.debug(f"Added active feature: {feature_name}/{model_name}/{channel or 'None'}")

    def remove_active_feature(self, feature_name, model_name, channel=None):
        if feature_name in self.feature_mapping:
            if model_name in self.active_features[feature_name]:
                self.active_features[feature_name][model_name].discard(channel)
                if not self.active_features[feature_name][model_name]:
                    del self.active_features[feature_name][model_name]
                if not self.active_features[feature_name]:
                    del self.active_features[feature_name]
                logging.debug(f"Removed active feature: {feature_name}/{model_name}/{channel or 'None'}")

    # ------------------------------------------------------------------ header parsing
    def _handle_header(self, payload):
        try:
            text = payload.decode('utf-8', errors='ignore').strip()
            fields = [int(float(x)) for x in text.split(',') if x.strip() != '']
            if len(fields) < 7:
                logging.warning(f"Header too short: {len(fields)} fields")
                return
            if len(fields) < HEADER_FIELDS:
                fields.extend([0] * (HEADER_FIELDS - len(fields)))

            frame_lsw = fields[0]
            frame_msw = fields[1]
            num_channels = fields[2]
            sample_rate = fields[3]
            block_size = fields[4]
            samples_per_ch = fields[5]
            tacho_ch = fields[6]

            frame_index = ((frame_msw & 0xFFFF) << 16) | (frame_lsw & 0xFFFF)

            self.header.update({
                "frame_index": frame_index,
                "num_channels": num_channels,
                "sample_rate": sample_rate,
                "block_size": block_size,
                "samples_per_channel": samples_per_ch,
                "tacho_channels": tacho_ch,
                "raw": fields,
            })

            if num_channels > 0:
                self.main_channels = num_channels
            if tacho_ch >= 0:
                self.tacho_channels_count = tacho_ch
            if sample_rate > 0:
                self.last_sample_rate = sample_rate

            self.header_received.emit(
                frame_index, num_channels, sample_rate,
                block_size, samples_per_ch, tacho_ch, fields)

            logging.info(f"Header: frame={frame_index} ch={num_channels} "
                         f"rate={sample_rate} block={block_size} "
                         f"spc={samples_per_ch} tacho={tacho_ch}")
        except Exception as e:
            logging.error(f"Header parse error: {e}")

    # ------------------------------------------------------------------ MQTT callbacks
    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.connected = True
            self.connection_status.emit("Connected to MQTT Broker")
            logging.info("Connected to MQTT Broker")
            self.subscribe_to_topics()
        else:
            self.connected = False
            self.connection_status.emit(f"Connection failed with code {rc}")
            logging.error(f"Failed to connect with code {rc}")

    def on_disconnect(self, client, userdata, rc):
        self.connected = False
        self.connection_status.emit("Disconnected from MQTT Broker")
        self.subscribed_topics = []
        logging.info("Disconnected from MQTT Broker")

    def on_message(self, client, userdata, msg):
        try:
            if msg.topic == self.header_topic:
                self._handle_header(msg.payload)
                return
            if msg.topic in self.tacho_topics:
                self._handle_tacho(self.tacho_topics.index(msg.topic), msg.payload)
            else:
                if self.data_queue.qsize() > MAX_QUEUE:
                    try:
                        self.data_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.data_queue.put((msg.topic, msg.payload))
        except Exception as e:
            logging.error(f"Error queuing MQTT message: {e}")

    # ------------------------------------------------------------------ tacho
    def _handle_tacho(self, tacho_idx, payload):
        nbytes = len(payload)
        if nbytes < 4 or nbytes % 2 != 0:
            logging.warning(f"Invalid tacho{tacho_idx + 1} payload length: {nbytes}")
            return

        arr = np.frombuffer(payload, dtype='<u2')
        half = arr.size // 2
        freq = arr[:half].astype(np.float32)
        trig = arr[half:2 * half].astype(np.float32)

        if freq.size == 0:
            return

        self.tacho_data_received.emit(self.tag_name, self.model_name, tacho_idx, freq, trig)

    # ------------------------------------------------------------------ main data
    def _decode(self, payload):
        sample_rate = self.last_sample_rate
        frame_index = 0

        if payload[:1] in (b'{', b' ', b'\n'):
            try:
                data = json.loads(payload.decode('utf-8'))
                values = data.get("values", [])
                sample_rate = data.get("sample_rate", self.last_sample_rate)
                frame_index = data.get("frame_index", 0)
                if not isinstance(values, list) or len(values) == 0:
                    return None
                return values, sample_rate, frame_index
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                pass

        n_bytes = len(payload)
        if n_bytes < 2 or n_bytes % 2 != 0:
            logging.warning(f"Invalid payload length: {n_bytes}")
            return None

        raw = np.frombuffer(payload, dtype='<u2')
        ch = self.main_channels
        if ch <= 0 or raw.size % ch != 0:
            logging.warning(f"Bad payload size: {raw.size} samples, not divisible by {ch}")
            return None

        per_ch = raw.reshape(-1, ch).T.astype(np.float32)
        return [per_ch[c] for c in range(ch)], sample_rate, frame_index

    def process_data(self):
        while self.running:
            try:
                topic, payload = self.data_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                decoded = self._decode(payload)
                if decoded is None:
                    continue
                values, sample_rate, frame_index = decoded
                if not values:
                    continue

                if sample_rate and sample_rate > 0:
                    self.last_sample_rate = sample_rate
                sample_rate = int(sample_rate or self.last_sample_rate)

                for feature_name in list(self.active_features.keys()):
                    if self.model_name not in self.active_features[feature_name]:
                        continue
                    active_channels = self.active_features[feature_name][self.model_name]

                    if feature_name in self.all_channels_features:
                        self.data_received.emit(
                            feature_name, self.tag_name, self.model_name,
                            None, values, sample_rate, int(frame_index))
                    else:
                        for ch_idx, ch_data in enumerate(values):
                            ch_key = f"Channel_{ch_idx + 1}"
                            if ch_key in active_channels or None in active_channels:
                                self.data_received.emit(
                                    feature_name, self.tag_name, self.model_name,
                                    ch_key, ch_data, sample_rate, int(frame_index))

            except Exception as e:
                logging.error(f"Error in data processing loop: {e}")
                self.connection_status.emit(f"Data processing error: {e}")

    # ------------------------------------------------------------------ lifecycle
    def subscribe_to_topics(self):
        topics = [self.tag_name, self.header_topic, self.tacho_topic, self.tacho2_topic]
        for topic in topics:
            if topic and topic not in self.subscribed_topics:
                try:
                    self.client.subscribe(topic)
                    self.subscribed_topics.append(topic)
                    logging.info(f"Subscribed to topic: {topic}")
                except Exception as e:
                    logging.error(f"Subscribe failed ({topic}): {e}")
                    self.connection_status.emit(f"Subscribe failed: {e}")

    def start(self):
        try:
            try:
                self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
            except AttributeError:
                self.client = mqtt.Client()
            self.client.on_connect = self.on_connect
            self.client.on_disconnect = self.on_disconnect
            self.client.on_message = self.on_message

            self.client.connect_async(self.broker, self.port, 60)
            self.client.loop_start()

            self.running = True
            self.processing_thread = threading.Thread(
                target=self.process_data, daemon=True)
            self.processing_thread.start()

            logging.info("MQTT client + processing thread started")
        except Exception as e:
            logging.error(f"Failed to start MQTT: {e}")
            self.connection_status.emit(f"Failed to start MQTT: {e}")

    def stop(self):
        try:
            self.running = False
            if self.processing_thread:
                self.processing_thread.join(timeout=1.0)
                self.processing_thread = None

            while not self.data_queue.empty():
                try:
                    self.data_queue.get_nowait()
                except queue.Empty:
                    break

            if self.client:
                self.client.loop_stop()
                self.client.disconnect()
                self.connected = False
                self.subscribed_topics = []

            logging.info("MQTT client stopped")
        except Exception as e:
            logging.error(f"Error stopping MQTT: {e}")

    def publish(self, topic, payload, qos=0, retain=False):
        try:
            if isinstance(payload, dict):
                payload = json.dumps(payload)

            if not self.connected or not self.client:
                try:
                    mqtt_publish.single(topic, payload, qos=qos, retain=retain,
                                        hostname=self.broker, port=self.port, keepalive=10)
                    logging.info(f"Published to {topic} via one-shot connection to {self.broker}:{self.port}")
                    return True, "Message published successfully"
                except Exception as e:
                    return False, f"Cannot reach broker {self.broker}:{self.port} ({e})"

            result = self.client.publish(topic, payload, qos=qos, retain=retain)
            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                logging.info(f"Published to {topic}")
                return True, "Message published successfully"
            else:
                return False, f"Publish failed: MQTT error {result.rc}"
        except Exception as e:
            return False, f"Error: {e}"

    def send_sensitivity_values(self, ip_address, tag_name, sensitivity_values):
        try:
            if not self.connected or not self.client:
                return False, "MQTT client not connected"

            sensitivity_csv = ",".join(str(v) for v in sensitivity_values)
            payload = {
                "ip_address": ip_address,
                "tag_name": tag_name,
                "sensitivity_values": sensitivity_csv,
                "timestamp": datetime.now().isoformat()
            }
            result = self.client.publish(tag_name, json.dumps(payload))
            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                return True, "Sensitivity values sent successfully"
            return False, f"Failed to publish: {result.rc}"
        except Exception as e:
            return False, f"Error: {e}"