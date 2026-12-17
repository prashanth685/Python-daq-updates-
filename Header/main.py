import sys
import logging
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QStatusBar
from PyQt5.QtCore import Qt
from mqtthandler import MQTTHandler
from time_view import TimeViewFeature

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Time View – 4 Channels + 2 Tacho MQTT")
        self.resize(1400, 900)

        BROKER = "192.168.1.231"
        PORT = 1883
        MODEL_NAME = "DefaultModel"
        TAG_NAME = "sarayu/d1/Samplingdata"
        TACHO_TOPIC = "sarayu/d1/tacho1"
        TACHO2_TOPIC = "sarayu/d1/tacho2"
        HEADER_TOPIC = "sarayu/d1/header"      # NEW

        self.mqtt = MQTTHandler(
            broker=BROKER,
            port=PORT,
            model_name=MODEL_NAME,
            tag_name=TAG_NAME,
            tacho_topic=TACHO_TOPIC,
            tacho_samples=2048,
            tacho2_topic=TACHO2_TOPIC,
            header_topic=HEADER_TOPIC,          # NEW
        )

        self.time_view = TimeViewFeature(model_name=MODEL_NAME)

        self.mqtt.data_received.connect(self._on_mqtt_data, Qt.DirectConnection)
        self.mqtt.tacho_data_received.connect(self._on_tacho_data, Qt.DirectConnection)
        self.mqtt.header_received.connect(self._on_header)     # NEW
        self.mqtt.connection_status.connect(self._on_status)

        self.time_view.connect_requested.connect(self._connect_mqtt)
        self.time_view.disconnect_requested.connect(self._disconnect_mqtt)
        self.time_view.clear_requested.connect(self._on_clear)
        self.time_view.sample_rate_changed.connect(self._on_sample_rate_changed)

        self.time_view.set_io_settings("", BROKER, TAG_NAME)
        self.time_view.io_settings_changed.connect(self._on_io_settings_changed)

        self.time_view.publish_callback = self.mqtt.publish

        self.mqtt.add_active_feature("Time View", MODEL_NAME)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.time_view)
        self.setCentralWidget(central)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready – click Connect to start")

    def _connect_mqtt(self):
        self.status.showMessage("Connecting to MQTT...")
        self.mqtt.start()
        self.time_view.set_connection_state(True)

    def _disconnect_mqtt(self):
        self.mqtt.stop()
        self.time_view.set_connection_state(False)
        self.status.showMessage("Disconnected")

    def _on_mqtt_data(self, feature_name, tag_name, model_name, channel, values, sample_rate, frame_index):
        if feature_name == "Time View":
            self.time_view.on_data_received(tag_name, model_name, values, sample_rate, frame_index)

    def _on_tacho_data(self, tag_name, model_name, tacho_idx, freq, trig):
        self.time_view.on_tacho_data(tag_name, model_name, tacho_idx, freq, trig)

    # NEW: runs in the paho thread – only forwards to the widget (which just stores it)
    def _on_header(self, frame_index, num_channels, sample_rate,
                   block_size, samples_per_ch, tacho_channels, raw):
        self.time_view.on_header(frame_index, num_channels, sample_rate,
                                 block_size, samples_per_ch, tacho_channels, raw)
        self.status.showMessage(
            f"Header: frame={frame_index} ch={num_channels} rate={sample_rate} "
            f"block={block_size} spc={samples_per_ch} tacho={tacho_channels}")

    def _on_status(self, msg):
        self.status.showMessage(msg)
        print(msg)
        if "Connected" in msg and "Disconnected" not in msg:
            self.time_view.set_connection_state(True)
        elif "Disconnected" in msg or "failed" in msg.lower():
            self.time_view.set_connection_state(False)

    def _on_io_settings_changed(self, ip_address, broker_ip, topic):
        was_connected = self.time_view.is_connected
        if was_connected:
            self.mqtt.stop()
        self.mqtt.apply_io_settings(broker_ip, topic)
        self.status.showMessage(f"IO settings updated – broker {broker_ip}, topic {topic}")
        if was_connected:
            self.mqtt.start()

    def _on_clear(self):
        self.status.showMessage("Plot data cleared")

    def _on_sample_rate_changed(self, rate: int):
        self.mqtt.last_sample_rate = rate
        logging.info(f"MQTTHandler.last_sample_rate updated to {rate} Hz")
        self.status.showMessage(f"Sample rate set to {rate} Hz")

    def closeEvent(self, event):
        self.mqtt.stop()
        self.time_view.cleanup()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())