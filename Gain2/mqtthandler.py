import paho.mqtt.client as mqtt
import paho.mqtt.publish as mqtt_publish
import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal
import json
import logging
import time
from datetime import datetime
import threading
import queue
from collections import defaultdict

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

MAX_QUEUE = 500   # safety cap on raw message backlog


class MQTTHandler(QObject):
    data_received = pyqtSignal(str, str, str, object, list, int, int)
    tacho_data_received = pyqtSignal(str, str, int, object, object)
    connection_status = pyqtSignal(str)
    gap_values_received = pyqtSignal(str, str, list)
    measured_dc_values = pyqtSignal(list)
    # device replied to read_gain_request → current gain value (float OR dict per channel)
    gain_response_received = pyqtSignal(object)

    def __init__(self, broker="192.168.1.231", port=1883,
                 model_name="DefaultModel", tag_name="sarayu/d1/Samplingdata",
                 tacho_topic="sarayu/d1/tacho1", tacho_samples=2048,
                 tacho2_topic="sarayu/d1/tacho2"):
        super().__init__()
        self.broker = broker
        self.port = port
        self.model_name = model_name
        self.tag_name = tag_name

        self.tacho_topic = tacho_topic
        self.tacho2_topic = tacho2_topic
        self.tacho_topics = [tacho_topic, tacho2_topic]
        self.tacho_samples = tacho_samples

        self.gain_response_topic = "sarayu/d1/read_gain_response"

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

        logging.debug(f"MQTTHandler initialized → broker={broker}:{port}, "
                      f"model={model_name}, topic={tag_name}, tacho1={tacho_topic}, tacho2={tacho2_topic}")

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
            if msg.topic in self.tacho_topics:
                self._handle_tacho(self.tacho_topics.index(msg.topic), msg.payload)
            elif msg.topic == self.gain_response_topic:
                self._handle_gain_response(msg.payload)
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

    def _handle_gain_response(self, payload):
        """Parse gain response. Supports:
          - comma-separated per channel: "1,2,0.5,8"  (CH1,CH2,CH3,CH4)
          - plain float: "1", "0.5"
          - key=value: "gain=1"
          - JSON: {"gain": 1}
          - multi-line per channel:
                CH1_GAIN:2
                CH2_GAIN:1
                ...
            or single line "ALL_CHANNELS:4"
          - binary little-endian float32/float64/uint16
        Emits either a float (all channels) or dict {CH1: x, CH2: y, ...}.
        """
        try:
            if payload is None:
                logging.warning("Gain response: empty payload")
                return

            raw_bytes = bytes(payload)
            logging.info(f"Gain response bytes ({len(raw_bytes)}): {raw_bytes!r}")

            # ---- try text first ----
            try:
                text = raw_bytes.decode('utf-8', errors='strict').strip()
            except UnicodeDecodeError:
                text = None

            if text:
                logging.info(f"Gain response text: {text!r}")

                # --- comma-separated per-channel format: "1,2,0.5,8" ---
                parts = [p.strip() for p in text.split(',')]
                if len(parts) == 4:
                    try:
                        vals = [float(p) for p in parts]
                        gain_dict = {f"CH{i+1}": v for i, v in enumerate(vals)}
                        self.gain_response_received.emit(gain_dict)
                        logging.info(f"Gain response (CSV per channel) → {gain_dict}")
                        self.connection_status.emit(f"Gain response: {gain_dict}")
                        return
                    except ValueError:
                        pass

                # --- multi-line per-channel format ---
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if len(lines) >= 1:
                    parsed_multi = {}
                    for ln in lines:
                        if ':' in ln:
                            k, v = ln.split(':', 1)
                            key = k.strip().upper()
                            try:
                                val = float(v.strip())
                            except ValueError:
                                parsed_multi = {}
                                break
                            if key == "ALL_CHANNELS":
                                parsed_multi = {"ALL_CHANNELS": val}
                                break
                            elif key.startswith("CH") and key.endswith("_GAIN"):
                                ch = key[:-5]  # "CH1"
                                parsed_multi[ch] = val
                            else:
                                parsed_multi = {}
                                break
                    if parsed_multi:
                        if "ALL_CHANNELS" in parsed_multi:
                            g = float(parsed_multi["ALL_CHANNELS"])
                            self.gain_response_received.emit(g)
                            logging.info(f"Gain response (ALL_CHANNELS) → {g:g}")
                            self.connection_status.emit(f"Gain response: ALL_CHANNELS={g:g}")
                            return
                        self.gain_response_received.emit(dict(parsed_multi))
                        logging.info(f"Gain response (per channel) → {parsed_multi}")
                        self.connection_status.emit(f"Gain response: {parsed_multi}")
                        return

                # --- single float or JSON ---
                gain = None
                if text.startswith('{'):
                    try:
                        data = json.loads(text)
                        if isinstance(data, dict):
                            for key in ('gain', 'value', 'Gain', 'GAIN', 'g'):
                                if key in data:
                                    gain = float(data[key])
                                    break
                        elif isinstance(data, (int, float)):
                            gain = float(data)
                    except (json.JSONDecodeError, ValueError, TypeError):
                        pass

                if gain is None:
                    for sep in ('=', ':'):
                        if sep in text:
                            parts = text.split(sep, 1)
                            if len(parts) == 2:
                                try:
                                    gain = float(parts[1].strip().split()[0].rstrip(',;'))
                                    break
                                except (ValueError, IndexError):
                                    pass

                if gain is None:
                    token = text.replace(',', ' ').split()[0] if text else ''
                    try:
                        gain = float(token)
                    except ValueError:
                        pass

                if gain is not None:
                    self.gain_response_received.emit(float(gain))
                    logging.info(f"Gain response → {gain:g}")
                    self.connection_status.emit(f"Gain response: {gain:g}")
                    return

            # ---- binary forms ----
            gain = None
            if len(raw_bytes) >= 4:
                try:
                    gain = float(np.frombuffer(raw_bytes[:4], dtype='<f4')[0])
                    if not np.isfinite(gain) or gain <= 0 or gain > 1000:
                        gain = None
                except Exception:
                    gain = None
            if gain is None and len(raw_bytes) >= 8:
                try:
                    gain = float(np.frombuffer(raw_bytes[:8], dtype='<f8')[0])
                    if not np.isfinite(gain) or gain <= 0 or gain > 1000:
                        gain = None
                except Exception:
                    gain = None
            if gain is None and len(raw_bytes) >= 2:
                try:
                    v = int(np.frombuffer(raw_bytes[:2], dtype='<u2')[0])
                    known = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16]
                    if v in (1, 2, 4, 8, 16):
                        gain = float(v)
                    elif 0 <= v < len(known):
                        gain = float(known[v])
                    elif 0 < v <= 16:
                        gain = float(v)
                except Exception:
                    pass

            if gain is not None:
                self.gain_response_received.emit(float(gain))
                logging.info(f"Gain response (binary) → {gain:g}")
                self.connection_status.emit(f"Gain response: {gain:g}")
                return

            logging.error(f"Could not parse gain from payload: {raw_bytes!r}")
            self.connection_status.emit(f"Gain response unparsed: {raw_bytes[:32]!r}")
        except Exception as e:
            logging.error(f"Failed to parse gain response {payload!r}: {e}", exc_info=True)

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
        for topic in (self.tag_name, self.tacho_topic, self.tacho2_topic, self.gain_response_topic):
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

            logging.info("MQTT client + processing thread started (4 channels + tacho1 + tacho2)")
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

    def request_gain(self, payload="2", timeout=4.0):
        req_topic = "sarayu/d1/read_gain_request"
        rsp_topic = self.gain_response_topic
        payload = str(payload)

        if self.connected and self.client:
            try:
                if rsp_topic not in self.subscribed_topics:
                    self.client.subscribe(rsp_topic, qos=1)
                    self.subscribed_topics.append(rsp_topic)
                    logging.info(f"Subscribed to {rsp_topic} for gain response")
                else:
                    self.client.subscribe(rsp_topic, qos=1)
                result = self.client.publish(req_topic, payload, qos=1)
                if result.rc == mqtt.MQTT_ERR_SUCCESS:
                    logging.info(f"Gain request published on {req_topic} (connected client)")
                    return True, "sent – waiting for response…"
                return False, f"Publish failed: MQTT error {result.rc}"
            except Exception as e:
                return False, f"Error: {e}"

        try:
            try:
                tmp = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
            except AttributeError:
                tmp = mqtt.Client()

            got = {"payload": None}

            def _on_connect(client, userdata, flags, rc):
                if rc == 0:
                    client.subscribe(rsp_topic, qos=1)
                    client.publish(req_topic, payload, qos=1)
                    logging.info(f"Temp client: subscribed + published gain request")

            def _on_message(client, userdata, msg):
                if msg.topic == rsp_topic:
                    got["payload"] = msg.payload
                    logging.info(f"Temp client: gain response {msg.payload!r}")

            tmp.on_connect = _on_connect
            tmp.on_message = _on_message
            tmp.connect(self.broker, self.port, 30)
            tmp.loop_start()

            deadline = time.time() + timeout
            while got["payload"] is None and time.time() < deadline:
                time.sleep(0.05)

            tmp.loop_stop()
            try:
                tmp.disconnect()
            except Exception:
                pass

            if got["payload"] is None:
                return False, f"No response on {rsp_topic} within {timeout:.0f}s (is device online?)"

            self._handle_gain_response(got["payload"])
            return True, "response received"
        except Exception as e:
            logging.error(f"request_gain temp client failed: {e}", exc_info=True)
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