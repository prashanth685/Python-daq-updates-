import time
import collections
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                             QScrollArea, QPushButton, QComboBox, QGridLayout,
                             QSpinBox, QDialog, QFormLayout, QTabWidget,
                             QLineEdit, QDialogButtonBox)
from PyQt5.QtCore import (QObject, QEvent, Qt, QTimer, pyqtSignal, QThread, QPoint, QRect,
                          QRegExp)
from PyQt5.QtGui import QFont, QRegExpValidator
from pyqtgraph import PlotWidget, mkPen, AxisItem, SignalProxy, InfiniteLine
from datetime import datetime
import logging
import queue

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

NUM_TACHOS = 2
MAX_SAMPLE_RATE = 1000000             # any sampling rate 1..MAX can be typed (Settings / System)
TOPIC_SET_CONFIG = "sarayu/d1/set_sampling_config"   # single topic: payload "<frequency>,<adc_chunk>"
TOPIC_SET_GAIN = "sarayu/d1/set_gain"                # payload "<gain>" (selected from dropdown)
GAIN_OPTIONS = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16]    # gain dropdown choices
DEFAULT_GAIN = 1                                     # default gain
TOPIC_SET_DAQ_IP = "sarayu/d1/set_daq_ip"           # payload "<ip address>" (IO Settings tab)
TOPIC_SET_BROKER_IP = "sarayu/d1/set_broker_ip"      # payload "<broker ip>" (IO Settings tab)
MAX_PLOT_POINTS = 4000      # max points handed to pyqtgraph per curve (min/max decimated)
EMIT_INTERVAL = 0.04        # worker -> GUI at most ~25 fps
MAX_QUEUE = 200             # protection against unbounded backlog

# IPv4 validator used by the IO tab
_IP_REGEX = QRegExp(r"^((25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(25[0-5]|2[0-4]\d|1?\d?\d)$")


# ---------------------------------------------------------------------- helpers
def decimate_minmax(x, y, max_points=MAX_PLOT_POINTS):
    """Reduce (x, y) to ~max_points keeping the min and max of each bin (peaks are preserved)."""
    n = len(y)
    if n <= max_points:
        return x, y
    bins = max_points // 2
    k = n // bins
    used = bins * k
    off = n - used
    yy = y[off:].reshape(bins, k)
    xx = x[off:].reshape(bins, k)
    imin = yy.argmin(axis=1)
    imax = yy.argmax(axis=1)
    lo = np.minimum(imin, imax)
    hi = np.maximum(imin, imax)
    rows = np.arange(bins)
    ox = np.empty(bins * 2, dtype=x.dtype)
    oy = np.empty(bins * 2, dtype=y.dtype)
    ox[0::2] = xx[rows, lo]
    ox[1::2] = xx[rows, hi]
    oy[0::2] = yy[rows, lo]
    oy[1::2] = yy[rows, hi]
    return ox, oy


class TimeAxisItem(AxisItem):
    def tickStrings(self, values, scale, spacing):
        labels = []
        for v in values:
            try:
                if isinstance(v, (int, float)) and v > 0:
                    dt = datetime.fromtimestamp(v)
                    centi = int(round(dt.microsecond / 10000.0))
                    date_str = dt.strftime('%m-%d-%Y')
                    time_str = f"{dt.strftime('%H:%M')}:{dt.strftime('%S')}:{centi:02d}"
                    labels.append(f"{date_str}\n{time_str}")
                else:
                    labels.append("")
            except Exception:
                labels.append("")
        return labels


class LeftAxisItem(AxisItem):
    def __init__(self, *args, decimals=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.decimals = decimals

    def tickStrings(self, values, scale, spacing):
        labels = []
        for v in values:
            try:
                if isinstance(v, (int, float)):
                    labels.append(f"{v:.{self.decimals}f}" if self.decimals is not None else f"{v}")
                else:
                    labels.append("")
            except Exception:
                labels.append("")
        return labels


class MouseTracker(QObject):
    def __init__(self, parent, idx, feature):
        super().__init__(parent)
        self.idx = idx
        self.feature = feature

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Enter:
            self.feature.mouse_enter(self.idx)
        elif event.type() == QEvent.Leave:
            self.feature.mouse_leave(self.idx)
        return False


# ---------------------------------------------------------------------- System configuration (widget)
class SystemConfigWidget(QWidget):
    """The former "System" dialog content, now a plain widget so it can live in the
    'Advanced Settings' tab. Takes sampling frequency + ADC chunk (published as "freq,chunk"
    on one topic) and the gain (chosen from a dropdown, published on its own topic).
    One Publish button sends both."""
    published = pyqtSignal(int, int)     # (frequency, adc_chunk) after a successful publish
    gain_published = pyqtSignal(float)   # gain after a successful publish

    def __init__(self, parent, publish_fn, freq=4096, chunk=2048, gain=DEFAULT_GAIN):
        super().__init__(parent)
        self.publish_fn = publish_fn
        self.freq = freq
        self.chunk = chunk
        self.gain = gain

        layout = QVBoxLayout(self)
        title = QLabel("System Configuration")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        layout.addWidget(title)

        form = QFormLayout()
        self.freq_spin = QSpinBox()          # typed manually by the user
        self.freq_spin.setRange(1, MAX_SAMPLE_RATE)
        self.freq_spin.setValue(freq)
        self.freq_spin.setKeyboardTracking(True)
        form.addRow("Frequency (Hz)", self.freq_spin)

        self.chunk_spin = QSpinBox()
        self.chunk_spin.setRange(1, 1000000)
        self.chunk_spin.setValue(chunk)
        form.addRow("ADC Chunk", self.chunk_spin)

        # gain: fixed choices, default = 1
        self.gain_combo = QComboBox()
        self.gain_combo.setMinimumWidth(140)
        # explicit colours so the list is readable even if the app stylesheet makes it white-on-white
        self.gain_combo.setStyleSheet(
            "QComboBox { color: black; background-color: white; padding: 4px 8px; }"
            "QComboBox QAbstractItemView { color: black; background-color: white;"
            " selection-background-color: #2196F3; selection-color: white; }")
        for g in GAIN_OPTIONS:
            self.gain_combo.addItem(f"{g:g}", float(g))      # text shown, float stored as data
        try:
            idx = [float(g) for g in GAIN_OPTIONS].index(float(gain))
        except ValueError:                                    # unknown value -> default (1)
            idx = [float(g) for g in GAIN_OPTIONS].index(float(DEFAULT_GAIN))
        self.gain_combo.setCurrentIndex(idx)
        form.addRow("Gain", self.gain_combo)
        layout.addLayout(form)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_publish = QPushButton("Publish")
        self.btn_publish.setStyleSheet(
            "background-color: #4CAF50; color: white; padding: 8px 18px; border-radius: 4px;")
        self.btn_publish.clicked.connect(self._publish)
        btn_row.addWidget(self.btn_publish)
        layout.addLayout(btn_row)
        layout.addStretch()

    def _publish(self):
        if self.publish_fn is None:
            self.status_label.setStyleSheet("color: #c62828;")
            self.status_label.setText("Publisher not available")
            return

        freq = int(self.freq_spin.value())
        chunk = int(self.chunk_spin.value())
        gain = float(self.gain_combo.currentData())

        # 1) sampling config: "freq,chunk"  e.g. "4096,2048"
        cfg_payload = f"{freq},{chunk}"
        cfg_ok, cfg_msg = self.publish_fn(TOPIC_SET_CONFIG, cfg_payload, qos=1)
        if cfg_ok:
            self.freq = freq
            self.chunk = chunk
            self.published.emit(freq, chunk)

        # 2) gain: plain number, "2" for whole values, "0.125" otherwise
        gain_payload = f"{gain:g}"
        gain_ok, gain_msg = self.publish_fn(TOPIC_SET_GAIN, gain_payload, qos=1)
        if gain_ok:
            self.gain = gain
            self.gain_published.emit(gain)

        all_ok = cfg_ok and gain_ok
        self.status_label.setStyleSheet("color: #2e7d32;" if all_ok else "color: #c62828;")
        self.status_label.setText(
            f"{TOPIC_SET_CONFIG} ← {cfg_payload}: {'sent' if cfg_ok else cfg_msg}\n"
            f"{TOPIC_SET_GAIN} ← {gain_payload}: {'sent' if gain_ok else gain_msg}")
        logging.info(f"System publish: {TOPIC_SET_CONFIG}={cfg_payload} ok={cfg_ok} | "
                     f"{TOPIC_SET_GAIN}={gain_payload} ok={gain_ok}")


# ---------------------------------------------------------------------- System Settings dialog (3 tabs)
class SystemSettingsDialog(QDialog):
    """Modal dialog opened by the System Settings button.
        Tab 1  Channel Settings  – blank for now
        Tab 2  Advanced Settings – System Configuration (frequency, ADC chunk, gain, Publish)
        Tab 3  IO Settings       – IP address, broker IP, topic
    OK applies the IO settings (the System Configuration tab publishes with its own button)."""

    def __init__(self, parent, publish_fn, freq, chunk, gain,
                 ip_address="", broker_ip="", topic=""):
        super().__init__(parent)
        self.publish_fn = publish_fn
        self.setWindowTitle("System Settings")
        self.setModal(True)
        self.setMinimumSize(520, 420)

        self.tabs = QTabWidget()

        # ---- tab 1: channel settings (blank for now)
        self.channel_tab = QWidget()
        self.tabs.addTab(self.channel_tab, "Channel Settings")

        # ---- tab 2: advanced settings -> system configuration
        self.system_config = SystemConfigWidget(self, publish_fn, freq=freq, chunk=chunk, gain=gain)
        self.tabs.addTab(self.system_config, "Advanced Settings")

        # ---- tab 3: IO settings
        io_tab = QWidget()
        io_form = QFormLayout(io_tab)
        ip_validator = QRegExpValidator(_IP_REGEX)

        self.ip_edit = QLineEdit(ip_address)
        self.ip_edit.setPlaceholderText("e.g. 192.168.1.100")
        self.ip_edit.setValidator(ip_validator)

        self.broker_edit = QLineEdit(broker_ip)
        self.broker_edit.setPlaceholderText("e.g. 192.168.1.231")
        self.broker_edit.setValidator(ip_validator)

        self.topic_edit = QLineEdit(topic)
        self.topic_edit.setPlaceholderText("e.g. sarayu/d1/Samplingdata")

        io_form.addRow("IP Address", self.ip_edit)
        io_form.addRow("Broker IP", self.broker_edit)
        io_form.addRow("Topic", self.topic_edit)
        self.io_error = QLabel("")
        self.io_error.setStyleSheet("color: #c62828;")
        self.io_error.setWordWrap(True)
        io_form.addRow(self.io_error)

        io_btn_row = QHBoxLayout()
        io_btn_row.addStretch()
        self.btn_io_publish = QPushButton("Publish")
        self.btn_io_publish.setStyleSheet(
            "background-color: #4CAF50; color: white; padding: 8px 18px; border-radius: 4px;")
        self.btn_io_publish.clicked.connect(self._publish_io)
        io_btn_row.addWidget(self.btn_io_publish)
        io_form.addRow(io_btn_row)
        self.tabs.addTab(io_tab, "IO Settings")

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(buttons)

    def io_settings(self):
        return (self.ip_edit.text().strip(),
                self.broker_edit.text().strip(),
                self.topic_edit.text().strip())

    def _validate_io(self, need_topic=True):
        """Returns an error string, or None when the IO values are valid."""
        ip, broker, topic = self.io_settings()
        if ip and not self.ip_edit.hasAcceptableInput():
            return "IP Address is not a valid IPv4 address"
        if not broker or not self.broker_edit.hasAcceptableInput():
            return "Broker IP is required and must be a valid IPv4 address"
        if need_topic and not topic:
            return "Topic is required"
        return None

    def _publish_io(self):
        """Publish IP address -> TOPIC_SET_DAQ_IP and broker IP -> TOPIC_SET_BROKER_IP."""
        error = self._validate_io(need_topic=False)
        if error:
            self.io_error.setStyleSheet("color: #c62828;")
            self.io_error.setText(error)
            return
        if self.publish_fn is None:
            self.io_error.setStyleSheet("color: #c62828;")
            self.io_error.setText("Publisher not available")
            return

        ip, broker, _ = self.io_settings()
        lines = []
        all_ok = True
        for topic, value in ((TOPIC_SET_DAQ_IP, ip), (TOPIC_SET_BROKER_IP, broker)):
            if not value:
                continue          # IP address is optional
            ok, msg = self.publish_fn(topic, value, qos=1)
            all_ok = all_ok and ok
            lines.append(f"{topic} ← {value}: {'sent' if ok else msg}")
            logging.info(f"IO publish: {topic} ← {value}: {'sent' if ok else msg}")
        self.io_error.setStyleSheet("color: #2e7d32;" if all_ok else "color: #c62828;")
        self.io_error.setText("\n".join(lines))

    def _on_ok(self):
        error = self._validate_io()
        if error:
            self.tabs.setCurrentIndex(2)
            self.io_error.setStyleSheet("color: #c62828;")
            self.io_error.setText(error)
            return
        self.accept()


# ---------------------------------------------------------------------- worker: 4 main channels
class DataWorker(QObject):
    """Runs in its own QThread. Does ALL heavy numpy work (scaling, FIFO, time axis,
    decimation) and emits ready-to-plot arrays. Buffers are never modified in place, so
    arrays emitted to the GUI thread are safe to share."""
    processed = pyqtSignal(object)   # (xs[4], ys[4], x_min, x_max, sample_rate)

    def __init__(self):
        super().__init__()
        self.queue = queue.Queue()
        self.running = True
        self.scaling_factor = 3.3 / 65535
        self.off_set = 32768
        self.window_seconds = 1
        self.sample_rate = 4096
        self.user_sample_rate = 4096
        self.data = None          # np.ndarray (4, n) float32
        self.end_ts = None        # epoch seconds of newest sample
        self.filled = 0           # number of real (received) samples in the buffer
        self.dirty = False

    # ---- called from other threads (thread-safe: only touch the queue)
    def put(self, values, sample_rate):
        if self.queue.qsize() > MAX_QUEUE:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
        self.queue.put(('data', values, sample_rate))

    def configure(self, window_seconds=None, sample_rate=None):
        self.queue.put(('cfg', window_seconds, sample_rate))

    def clear(self):
        self.queue.put(('clear',))

    def stop(self):
        self.running = False

    # ---- worker thread
    def run(self):
        last_emit = 0.0
        while self.running:
            items = []
            try:
                items.append(self.queue.get(timeout=0.02))
                while True:
                    try:
                        items.append(self.queue.get_nowait())
                    except queue.Empty:
                        break
            except queue.Empty:
                pass

            for it in items:
                try:
                    self._handle(it)
                except Exception as e:
                    logging.error(f"DataWorker error: {e}")

            now = time.monotonic()
            if self.dirty and self.data is not None and now - last_emit >= EMIT_INTERVAL:
                try:
                    self._emit()
                except Exception as e:
                    logging.error(f"DataWorker emit error: {e}")
                self.dirty = False
                last_emit = now

    def _handle(self, item):
        kind = item[0]
        if kind == 'data':
            self._append(item[1], item[2])
        elif kind == 'cfg':
            _, win, rate = item
            if win:
                self.window_seconds = win
            if rate and rate > 0:
                self.user_sample_rate = rate
                self.sample_rate = rate
            self._reset()
            logging.info(f"DataWorker cfg → window={self.window_seconds}s rate={self.sample_rate}Hz")
        elif kind == 'clear':
            self._reset()

    def _reset(self):
        n = max(1, int(self.sample_rate * self.window_seconds))
        self.data = np.zeros((4, n), dtype=np.float32)
        self.end_ts = time.time()
        self.filled = 0
        self.dirty = True

    def _append(self, values, sample_rate):
        if not values or len(values) < 4:
            return
        if self.user_sample_rate and self.user_sample_rate > 0:
            rate = self.user_sample_rate
        elif sample_rate and sample_rate > 0:
            rate = sample_rate
        else:
            rate = self.sample_rate or 4096

        if rate != self.sample_rate:
            self.sample_rate = rate
            self.data = None
        if self.data is None:
            self._reset()

        m = min(len(values[c]) for c in range(4))
        if m == 0:
            return
        volts = np.empty((4, m), dtype=np.float32)
        for c in range(4):
            volts[c] = (np.asarray(values[c], dtype=np.float32)[:m] - self.off_set) * self.scaling_factor

        n = self.data.shape[1]
        if m >= n:
            self.data = volts[:, -n:].copy()
        else:
            self.data = np.concatenate((self.data[:, m:], volts), axis=1)
        self.end_ts += m / rate
        self.filled = min(n, self.filled + m)
        self.dirty = True

    def _emit(self):
        n = self.data.shape[1]
        dt = 1.0 / self.sample_rate
        x = self.end_ts - (n - 1 - np.arange(n, dtype=np.float64)) * dt
        xs, ys = [], []
        for c in range(4):
            dx, dy = decimate_minmax(x, self.data[c])
            xs.append(dx)
            ys.append(dy)

        # Channel 1 peak-to-peak (volts) over the real samples in the window (full, undecimated data)
        stats = None
        if self.filled > 0:
            ch1 = self.data[0][-self.filled:]
            v_max = float(ch1.max())
            v_min = float(ch1.min())
            stats = {'vpp': v_max - v_min, 'vmax': v_max, 'vmin': v_min}

        self.processed.emit((xs, ys, self.end_ts - float(self.window_seconds),
                             self.end_ts, self.sample_rate, stats))


# ---------------------------------------------------------------------- worker: 2 tachos
class TachoWorker(QObject):
    """Separate QThread for tacho streams: FIFO, pulse (rising edge) detection, y-range,
    decimation. Each tacho produces ONE merged plot: frequency curve + trigger pulses drawn
    as vertical lines over it. Only samples that were really received are plotted
    (no leading zeros). GUI only calls setData()."""
    processed = pyqtSignal(int, object)   # tacho_idx, payload dict

    def __init__(self):
        super().__init__()
        self.queue = queue.Queue()
        self.running = True
        self.sample_rate = 4096
        self.window_seconds = 1
        self.freq_divisor = 10
        self.y_margin = 0.5       # minimum y padding (Hz) around the frequency curve
        self.freq_fifo = [None] * NUM_TACHOS
        self.trig_fifo = [None] * NUM_TACHOS
        self.end_ts = [None] * NUM_TACHOS
        self.dirty = [False] * NUM_TACHOS
        # real (measured) sample rate of each tacho stream. The device may not sample at the
        # configured rate; if the window length / time axis assumed the wrong rate the graph
        # would show too little (or too much) time and therefore too few (or many) trigger pulses.
        self.eff_rate = [None] * NUM_TACHOS
        self.rx_log = [collections.deque() for _ in range(NUM_TACHOS)]   # (monotonic, n_samples)
        self.filled = [0] * NUM_TACHOS    # number of real (received) samples in each FIFO
        self.last_freq = [np.nan] * NUM_TACHOS   # last non-zero frequency seen (NaN = none yet)

    # ---- thread-safe API
    def put(self, k, freq, trig):
        if self.queue.qsize() > MAX_QUEUE:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
        self.queue.put(('data', k, freq, trig))

    def configure(self, sample_rate=None, window_seconds=None):
        self.queue.put(('cfg', sample_rate, window_seconds))

    def clear(self):
        self.queue.put(('clear',))

    def stop(self):
        self.running = False

    # ---- worker thread
    def run(self):
        last_emit = 0.0
        while self.running:
            items = []
            try:
                items.append(self.queue.get(timeout=0.02))
                while True:
                    try:
                        items.append(self.queue.get_nowait())
                    except queue.Empty:
                        break
            except queue.Empty:
                pass

            for it in items:
                try:
                    self._handle(it)
                except Exception as e:
                    logging.error(f"TachoWorker error: {e}")

            now = time.monotonic()
            if any(self.dirty) and now - last_emit >= EMIT_INTERVAL:
                for k in range(NUM_TACHOS):
                    if self.dirty[k] and self.freq_fifo[k] is not None:
                        try:
                            self._emit(k)
                        except Exception as e:
                            logging.error(f"TachoWorker emit error: {e}")
                        self.dirty[k] = False
                last_emit = now

    def _rate(self, k):
        return self.eff_rate[k] or self.sample_rate

    def _window(self, k=0):
        return max(1, int(self._rate(k) * self.window_seconds))

    def _measure_rate(self, k, n_new):
        """Estimate the real sample rate from how many samples arrive per second of wall-clock."""
        now = time.monotonic()
        log = self.rx_log[k]
        log.append((now, n_new))
        while log and now - log[0][0] > 4.0:
            log.popleft()
        if len(log) < 4:
            return
        span = log[-1][0] - log[0][0]
        if span < 1.5:
            return
        est = sum(n for _, n in list(log)[1:]) / span
        cur = self._rate(k)
        if abs(est - self.sample_rate) / self.sample_rate < 0.08:
            est = float(self.sample_rate)          # close to configured: trust the setting
        if abs(est - cur) / cur > 0.08:            # rate really differs -> rebuild window
            logging.info(f"Tacho{k + 1}: measured rate {est:.0f} Hz (configured {self.sample_rate} Hz)")
            self.eff_rate[k] = est
            self._reset(k)

    def _reset(self, k):
        n = self._window(k)
        self.freq_fifo[k] = np.zeros(n, dtype=np.float32)
        self.trig_fifo[k] = np.zeros(n, dtype=np.float32)
        self.end_ts[k] = time.time()
        self.filled[k] = 0
        self.dirty[k] = False      # nothing to draw until real data arrives

    def _handle(self, item):
        kind = item[0]
        if kind == 'data':
            self._append(item[1], item[2], item[3])
        elif kind == 'cfg':
            _, rate, win = item
            if rate and rate > 0:
                self.sample_rate = rate
            if win:
                self.window_seconds = win
            for k in range(NUM_TACHOS):
                self.eff_rate[k] = None
                self.rx_log[k].clear()
                self.last_freq[k] = np.nan
                self._reset(k)
        elif kind == 'clear':
            for k in range(NUM_TACHOS):
                self.last_freq[k] = np.nan
                self._reset(k)

    def _hold(self, k, f):
        """The device only reports a frequency value now and then (e.g. once per revolution /
        per second) and 0 in between. Hold the last non-zero value so the frequency plot shows
        a steady line (e.g. 1 Hz) instead of spikes between 0 and the value."""
        n = len(f)
        nz = f != 0
        idx = np.where(nz, np.arange(n), -1)
        idx = np.maximum.accumulate(idx)
        out = np.where(idx >= 0, f[np.clip(idx, 0, None)], np.float32(self.last_freq[k]))
        if nz.any():
            self.last_freq[k] = float(f[np.flatnonzero(nz)[-1]])
        return out.astype(np.float32)

    def _append(self, k, freq, trig):
        if not (0 <= k < NUM_TACHOS):
            return
        n_new = min(len(freq), len(trig))
        if n_new == 0:
            return
        self._measure_rate(k, n_new)
        n_win = self._window(k)
        if self.freq_fifo[k] is None or len(self.freq_fifo[k]) != n_win:
            self._reset(k)

        f = np.asarray(freq[:n_new], dtype=np.float32) / self.freq_divisor
        f = self._hold(k, f)
        t = np.asarray(trig[:n_new], dtype=np.float32)
        self.end_ts[k] += n_new / self._rate(k)

        if n_new >= n_win:
            self.freq_fifo[k] = f[-n_win:].copy()
            self.trig_fifo[k] = t[-n_win:].copy()
        else:
            self.freq_fifo[k] = np.concatenate((self.freq_fifo[k][n_new:], f))
            self.trig_fifo[k] = np.concatenate((self.trig_fifo[k][n_new:], t))

        self.filled[k] = min(n_win, self.filled[k] + n_new)
        self.dirty[k] = True

    def _emit(self, k):
        m = self.filled[k]
        if m <= 0:
            return
        freq = self.freq_fifo[k][-m:]          # only real received samples
        trig = self.trig_fifo[k][-m:]
        n_full = len(self.freq_fifo[k])
        dt = 1.0 / self._rate(k)
        # time axis of the valid part, ending at end_ts
        x = self.end_ts[k] - (m - 1 - np.arange(m, dtype=np.float64)) * dt

        # samples before the first reported frequency are NaN (unknown) -> do not plot them as 0
        valid = np.flatnonzero(~np.isnan(freq))
        if len(valid) > 0:
            v = int(valid[0])
            fv = freq[v:]
            f_min = float(fv.min())
            f_max = float(fv.max())
            pad = max(self.y_margin, 0.2 * (f_max - f_min), 0.1 * abs(f_max))
            y_min = f_min - pad
            y_max = f_max + pad
            fx, fy = decimate_minmax(x[v:], fv)
        else:
            fx = np.empty(0)
            fy = np.empty(0)
            y_min, y_max = 0.0, 1.0

        # trigger pulses (rising edges) drawn as vertical lines 0 -> 1 in the trigger plot
        high = trig >= 0.5
        rising = np.flatnonzero(high & ~np.concatenate(([False], high[:-1])))
        if len(rising) > 0:
            px = np.repeat(x[rising], 2)
            py = np.tile(np.array([0.0, 1.0]), len(rising))
        else:
            px = np.empty(0)
            py = np.empty(0)

        # full window on the x axis so the plot scrolls like the main channels
        x1 = float(self.end_ts[k])
        x0 = x1 - n_full * dt

        self.processed.emit(k, {
            'fx': fx, 'fy': fy, 'y_min': y_min, 'y_max': y_max,
            'px': px, 'py': py, 'x0': x0, 'x1': x1,
            'xs': float(x[0]),                  # first real sample (baseline start)
            'rate': float(self._rate(k)),
        })


# ---------------------------------------------------------------------- widget
class TimeViewFeature(QWidget):
    connect_requested = pyqtSignal()
    disconnect_requested = pyqtSignal()
    clear_requested = pyqtSignal()
    sample_rate_changed = pyqtSignal(int)
    # (ip_address, broker_ip, topic) – emitted when OK is pressed in the IO Settings tab
    io_settings_changed = pyqtSignal(str, str, str)

    def __init__(self, parent=None, model_name="DefaultModel", channel=None, console=None):
        super().__init__(parent)
        self.parent = parent
        self.model_name = model_name
        self.channel = channel
        self.console = console

        self.widget = self
        self.plot_widgets = []
        self.plots = []
        self.vlines = []
        self.proxies = []
        self.trackers = []

        # latest decimated, ready-to-plot data (produced by DataWorker thread)
        self.main_x = [None] * 4
        self.main_y = [None] * 4
        self.view_x0 = 0.0
        self.view_x1 = 1.0

        self.sample_rate = 4096
        self.user_sample_rate = 4096
        self.main_channels = 4
        self.tacho_channels_count = 0
        self.total_channels = 4
        self.num_plots = 4
        self.window_seconds = 1
        self.previous_window_seconds = 1

        # ---- tacho state (2 frequency plots + 2 trigger plots)
        self.tacho_sample_rate = 4096
        self.tacho_payload = [None] * NUM_TACHOS
        self.tacho_freq_dirty = [False] * NUM_TACHOS
        self.tacho_trig_dirty = [False] * NUM_TACHOS
        self.tacho_freq_widgets = [None] * NUM_TACHOS
        self.tacho_trig_widgets = [None] * NUM_TACHOS
        self.tacho_freq_curves = [None] * NUM_TACHOS
        self.tacho_trig_base_curves = [None] * NUM_TACHOS
        self.tacho_trig_pulse_curves = [None] * NUM_TACHOS

        # System Settings dialog: publish_callback(topic, payload, qos=..) -> (ok, message); set by main window
        self.publish_callback = None
        self.system_freq = 4096
        self.system_adc_chunk = 2048
        self.system_gain = float(DEFAULT_GAIN)

        # IO settings (IO Settings tab); main window overwrites these via set_io_settings()
        self.io_ip_address = ""
        self.io_broker_ip = "192.168.1.231"
        self.io_topic = "sarayu/d1/Samplingdata"

        # live-activity tracking (timestamps written from the MQTT thread, read by the GUI timer)
        self.last_main_rx = 0.0
        self.ch1_stats = None                          # {'vpp','vmax','vmin'} of channel 1, from DataWorker
        # data-per-second measurement: counters are incremented in the MQTT threads,
        # the GUI timer turns them into samples/second once a second
        self.rx_main_samples = 0                       # samples per channel received so far
        self.rx_tacho_samples = [0] * NUM_TACHOS       # samples per tacho received so far
        self._rate_t0 = time.time()
        self._rate_main0 = 0
        self._rate_tacho0 = [0] * NUM_TACHOS
        self.main_rate_sps = 0.0                       # measured samples/sec per channel
        self.tacho_rate_sps = [0.0] * NUM_TACHOS       # measured samples/sec per tacho
        self.last_tacho_rx = [0.0] * NUM_TACHOS
        self.indicator_labels = {}
        self._indicator_tick = 0

        self.settings_panel = None
        self.settings_button = None
        self.refresh_timer = None
        self.needs_refresh = []
        self.is_initialized = False
        self.is_scrolling = False
        self.active_line_idx = None
        self.is_connected = False

        self.plot_colors = [
            '#0000FF', '#FF0000', '#00FF00', '#800080',
            '#FFA500', '#A52A2A', "#C21532", '#008080'
        ]
        self.tacho_freq_colors = ['#E91E63', '#3F51B5']
        self.tacho_trig_colors = ['#009688', '#FF5722']

        self.worker = None
        self.worker_thread = None
        self.tacho_worker = None
        self.tacho_thread = None

        self.initUI()
        self.initialize_plots(4)
        self._start_workers()

    def _start_workers(self):
        # main channel processing thread
        self.worker = DataWorker()
        self.worker_thread = QThread()
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.processed.connect(self._on_processed_data)
        self.worker_thread.start()

        # tacho processing thread
        self.tacho_worker = TachoWorker()
        self.tacho_thread = QThread()
        self.tacho_worker.moveToThread(self.tacho_thread)
        self.tacho_thread.started.connect(self.tacho_worker.run)
        self.tacho_worker.processed.connect(self._on_tacho_processed)
        self.tacho_thread.start()

    def initUI(self):
        main_layout = QVBoxLayout(self)

        header = QLabel("TIME VIEW – 4 Channels + 2 Tachos")
        header.setStyleSheet("color: black; font-size: 26px; font-weight: bold; padding: 8px;")

        top_layout = QHBoxLayout()
        top_layout.addWidget(header)
        top_layout.addStretch()

        self.btn_connect = QPushButton("Connect")
        self.btn_connect.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50; color: white; border: none;
                padding: 8px 18px; border-radius: 4px; font-size: 14px; min-width: 100px;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:disabled { background-color: #a5d6a7; }
        """)
        self.btn_connect.clicked.connect(self._on_connect_clicked)
        top_layout.addWidget(self.btn_connect)

        self.btn_disconnect = QPushButton("Disconnect")
        self.btn_disconnect.setStyleSheet("""
            QPushButton {
                background-color: #f44336; color: white; border: none;
                padding: 8px 18px; border-radius: 4px; font-size: 14px; min-width: 100px;
            }
            QPushButton:hover { background-color: #d32f2f; }
            QPushButton:disabled { background-color: #ef9a9a; }
        """)
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self._on_disconnect_clicked)
        top_layout.addWidget(self.btn_disconnect)

        self.btn_clear = QPushButton("Clear Data")
        self.btn_clear.setStyleSheet("""
            QPushButton {
                background-color: #FF9800; color: white; border: none;
                padding: 8px 18px; border-radius: 4px; font-size: 14px; min-width: 100px;
            }
            QPushButton:hover { background-color: #F57C00; }
        """)
        self.btn_clear.clicked.connect(self.clear_data)
        top_layout.addWidget(self.btn_clear)

        self.settings_button = QPushButton("⚙️ Settings")
        self.settings_button.setStyleSheet("""
            QPushButton {
                background-color: #2196F3; color: white; border: none;
                padding: 8px 16px; border-radius: 4px; font-size: 14px; min-width: 110px;
            }
            QPushButton:hover { background-color: #1976D2; }
        """)
        self.settings_button.clicked.connect(self.toggle_settings)
        top_layout.addWidget(self.settings_button)

        self.system_button = QPushButton("🖥 System Settings")
        self.system_button.setStyleSheet("""
            QPushButton {
                background-color: #607D8B; color: white; border: none;
                padding: 8px 16px; border-radius: 4px; font-size: 14px; min-width: 130px;
            }
            QPushButton:hover { background-color: #455A64; }
        """)
        self.system_button.clicked.connect(self.open_system_dialog)
        top_layout.addWidget(self.system_button)

        main_layout.addLayout(top_layout)

        # ---- status row: current applied config + live "which source is plotting" indicators
        status_row = QHBoxLayout()
        self.info_label = QLabel()
        self.info_label.setStyleSheet(
            "color: #0d47a1; font-size: 15px; font-weight: 600; padding: 2px 10px;")
        status_row.addWidget(self.info_label)
        status_row.addStretch()
        for key in ("CH1", "CH2", "CH3", "CH4", "TACHO 1", "TACHO 2"):
            lbl = QLabel(f"● {key}")
            lbl.setStyleSheet("color: #9e9e9e; font-size: 13px; font-weight: 600; padding: 2px 8px;")
            status_row.addWidget(lbl)
            self.indicator_labels[key] = lbl
        main_layout.addLayout(status_row)

        # second line: measured data per second (samples/sec actually received)
        self.rate_label = QLabel()
        self.rate_label.setStyleSheet(
            "color: #1b5e20; font-size: 15px; font-weight: 600; padding: 2px 10px;")
        main_layout.addWidget(self.rate_label)
        self.update_info_label()
        self.update_rate_label()

        # Settings panel
        self.settings_panel = QWidget()
        self.settings_panel.setStyleSheet(
            "background-color: #f5f5f5; border: 1px solid #d0d0d0; border-radius: 4px; padding: 10px;")
        self.settings_panel.setVisible(False)
        self.settings_panel.setFixedWidth(350)
        settings_layout = QGridLayout(self.settings_panel)

        title = QLabel("Time View Settings")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        settings_layout.addWidget(title, 0, 0, 1, 2)

        settings_layout.addWidget(QLabel("Window Seconds"), 1, 0)
        window_combo = QComboBox()
        # window_combo.addItems([str(i) for i in range(1, 11)])
        # window_combo.setCurrentText(str(self.window_seconds))
        window_combo = QComboBox()
        window_combo.addItems([
            "0.1", "0.2", "0.5",
            "1", "2", "3", "4", "5",
            "6", "7", "8", "9", "10"
        ])
        window_combo.setCurrentText(str(self.window_seconds))
        settings_layout.addWidget(window_combo, 1, 1)

        settings_layout.addWidget(QLabel("Sample Rate (Hz)"), 2, 0)
        # free entry: any sampling rate can be typed (no fixed list)
        sample_rate_spin = QSpinBox()
        sample_rate_spin.setRange(1, MAX_SAMPLE_RATE)
        sample_rate_spin.setValue(int(self.user_sample_rate))
        sample_rate_spin.setKeyboardTracking(False)      # apply on Enter / focus-out, not per keystroke
        sample_rate_spin.setSuffix(" Hz")
        settings_layout.addWidget(sample_rate_spin, 2, 1)

        # one sample rate applies to the 4 channels AND both tachos
        self.settings_widgets = {
            "WindowSeconds": window_combo,
            "SampleRate": sample_rate_spin,
        }

        ok_button = QPushButton("OK")
        ok_button.setStyleSheet(
            "background-color: #2196F3; color: white; padding: 8px 16px; border-radius: 4px;")
        ok_button.clicked.connect(self.save_settings)
        cancel_button = QPushButton("Cancel")
        cancel_button.setStyleSheet(
            "background-color: #9e9e9e; color: white; padding: 8px 16px; border-radius: 4px;")
        cancel_button.clicked.connect(self.close_settings)
        settings_layout.addWidget(ok_button, 3, 0)
        settings_layout.addWidget(cancel_button, 3, 1)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setSpacing(24)
        self.scroll_layout.setContentsMargins(10, 10, 10, 14)
        self.scroll_area.setWidget(self.scroll_content)

        content_layout = QHBoxLayout()
        content_layout.addWidget(self.scroll_area, 1)
        content_layout.addWidget(self.settings_panel)
        main_layout.addLayout(content_layout)

        # GUI timer only pushes already-prepared arrays into pyqtgraph (~30 fps)
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self._on_refresh_timer)
        self.refresh_timer.start(33)

        self.scroll_debounce_timer = QTimer()
        self.scroll_debounce_timer.setInterval(200)
        self.scroll_debounce_timer.timeout.connect(self.stop_scrolling)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self.on_scroll_changed)

        logging.debug("TimeViewFeature UI initialized")

    def _on_connect_clicked(self):
        self.connect_requested.emit()
        self.btn_connect.setEnabled(False)
        self.btn_disconnect.setEnabled(True)
        self.is_connected = True

    def _on_disconnect_clicked(self):
        self.disconnect_requested.emit()
        self.btn_connect.setEnabled(True)
        self.btn_disconnect.setEnabled(False)
        self.is_connected = False

    def set_connection_state(self, connected: bool):
        self.is_connected = connected
        self.btn_connect.setEnabled(not connected)
        self.btn_disconnect.setEnabled(connected)

    def clear_data(self):
        try:
            if self.worker:
                self.worker.clear()
            if self.tacho_worker:
                self.tacho_worker.clear()
            # wipe the tacho plots immediately
            for k in range(NUM_TACHOS):
                self.tacho_payload[k] = None
                self.tacho_freq_dirty[k] = False
                self.tacho_trig_dirty[k] = False
                if self.tacho_freq_curves[k] is not None:
                    self.tacho_freq_curves[k].setData([], [])
                if self.tacho_trig_base_curves[k] is not None:
                    self.tacho_trig_base_curves[k].setData([], [])
                if self.tacho_trig_pulse_curves[k] is not None:
                    self.tacho_trig_pulse_curves[k].setData([], [])
            logging.info("Plot data cleared")
            self.clear_requested.emit()
        except Exception as e:
            logging.error(f"Error clearing data: {e}")

    def on_scroll_changed(self):
        self.is_scrolling = True
        self.scroll_debounce_timer.stop()
        self.scroll_debounce_timer.start()

    def stop_scrolling(self):
        self.is_scrolling = False
        self.scroll_debounce_timer.stop()

    # ------------------------------------------------------------------ plot creation
    def _make_plot_widget(self, left_label, min_height=280, left_decimals=3):
        plot_container = QWidget()
        container_layout = QVBoxLayout(plot_container)
        container_layout.setContentsMargins(6, 6, 6, 12)

        plot_widget = PlotWidget()
        plot_widget.setMinimumHeight(min_height)
        plot_widget.setBackground('#fff')
        plot_widget.showGrid(x=True, y=True)
        plot_widget.addLegend()

        axis = TimeAxisItem(orientation='bottom')
        left_axis = LeftAxisItem(orientation='left', decimals=left_decimals)
        plot_widget.setAxisItems({'bottom': axis, 'left': left_axis})

        try:
            tick_font = QFont()
            tick_font.setPointSize(6)
            tick_font.setBold(True)
            for ax_name in ('bottom', 'left'):
                ax = plot_widget.getAxis(ax_name)
                ax.setStyle(tickFont=tick_font, tickTextOffset=6)
        except Exception:
            pass

        container_layout.addWidget(plot_widget)
        self.scroll_layout.addWidget(plot_container)
        plot_widget.getAxis('left').setLabel(f"<b>{left_label}</b>", size='13pt')
        return plot_widget

    def initialize_plots(self, channel_count=4):
        while self.scroll_layout.count():
            item = self.scroll_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.plot_widgets = []
        self.plots = []
        self.vlines = []
        self.proxies = []
        self.trackers = []
        self.needs_refresh = []

        self.num_plots = 4
        self.total_channels = 4
        self.main_channels = 4
        self.tacho_channels_count = 0

        for i in range(4):
            plot_widget = self._make_plot_widget(f"Channel {i + 1}")

            # data is already decimated in the worker thread -> no auto-downsampling needed
            plot = plot_widget.plot([], [], pen=mkPen(color=self.plot_colors[i % len(self.plot_colors)], width=1))
            plot_widget.enableAutoRange(axis='y', enable=True)

            self.plot_widgets.append(plot_widget)
            self.plots.append(plot)
            self.needs_refresh.append(False)

            vline = InfiniteLine(pos=0, angle=90, movable=False,
                                 pen=mkPen('k', width=1, style=Qt.DashLine))
            vline.setVisible(False)
            plot_widget.addItem(vline)
            self.vlines.append(vline)

            tracker = MouseTracker(plot_widget, i, self)
            plot_widget.installEventFilter(tracker)
            self.trackers.append(tracker)

            proxy = SignalProxy(plot_widget.scene().sigMouseMoved, rateLimit=30,
                                slot=lambda evt, idx=i: self.mouse_moved(evt, idx))
            self.proxies.append(proxy)

        # ---- 2 tacho frequency plots + 2 tacho trigger plots (order: F1, T1, F2, T2)
        for k in range(NUM_TACHOS):
            n = k + 1

            freq_widget = self._make_plot_widget(f"Tacho {n} Frequency", min_height=240, left_decimals=2)
            freq_widget.enableAutoRange(axis='y', enable=False)
            freq_curve = freq_widget.plot([], [], pen=mkPen(color=self.tacho_freq_colors[k], width=1.5))
            self.tacho_freq_widgets[k] = freq_widget
            self.tacho_freq_curves[k] = freq_curve

            trig_widget = self._make_plot_widget(f"Tacho {n} Trigger", min_height=240, left_decimals=1)
            base_curve = trig_widget.plot([], [], pen=mkPen(color=self.tacho_trig_colors[k], width=1.5))
            pulse_curve = trig_widget.plot([], [], pen=mkPen(color=self.tacho_trig_colors[k], width=2),
                                           connect='pairs')
            trig_widget.setYRange(-0.1, 1.2, padding=0)
            trig_widget.setMouseEnabled(x=True, y=False)
            self.tacho_trig_widgets[k] = trig_widget
            self.tacho_trig_base_curves[k] = base_curve
            self.tacho_trig_pulse_curves[k] = pulse_curve

        self.is_initialized = True
        logging.debug("Initialized 4 channel plots + 2x (tacho frequency + tacho trigger) plots")

    # ------------------------------------------------------------------ System Settings dialog
    def set_io_settings(self, ip_address, broker_ip, topic):
        """Called by the main window to preload the IO Settings tab (does not emit the signal)."""
        self.io_ip_address = ip_address or ""
        self.io_broker_ip = broker_ip or ""
        self.io_topic = topic or ""

    def open_system_dialog(self):
        dlg = SystemSettingsDialog(self, self.publish_callback,
                                   freq=self.system_freq, chunk=self.system_adc_chunk,
                                   gain=self.system_gain,
                                   ip_address=self.io_ip_address,
                                   broker_ip=self.io_broker_ip,
                                   topic=self.io_topic)
        # frequency published from Advanced Settings -> becomes the sampling rate in Settings
        dlg.system_config.published.connect(self._on_system_published)
        dlg.system_config.gain_published.connect(self._on_gain_published)
        result = dlg.exec_()

        cfg = dlg.system_config
        self.system_freq = cfg.freq
        self.system_adc_chunk = cfg.chunk
        self.system_gain = cfg.gain
        self.update_info_label()

        if result == QDialog.Accepted:
            ip, broker, topic = dlg.io_settings()
            changed = (ip, broker, topic) != (self.io_ip_address, self.io_broker_ip, self.io_topic)
            self.io_ip_address, self.io_broker_ip, self.io_topic = ip, broker, topic

            if changed:
                logging.info(f"IO settings changed → ip={ip} broker={broker} topic={topic}")
                # small delay so any QoS-1 message sent with the Publish button is flushed
                # before the client is stopped / reconnected to the new broker
                QTimer.singleShot(500, lambda: self.io_settings_changed.emit(ip, broker, topic))

    def _on_gain_published(self, gain):
        self.system_gain = gain
        self.update_info_label()

    def toggle_settings(self):
        self.settings_panel.setVisible(not self.settings_panel.isVisible())

    def update_info_label(self):
        self.info_label.setText(
            f"Frequency: {self.user_sample_rate} Hz   |   ADC Chunk: {self.system_adc_chunk}   |   "
            f"Gain: {self.system_gain:g}   |   Window: {self.window_seconds} s")

    def update_vpp_text(self):
        """Channel 1 Vpp text, shown as the title of the Channel 1 plot."""
        if not self.plot_widgets:
            return
        s = self.ch1_stats
        if s is None:
            text = "Channel 1   Vpp: --"
        else:
            text = (f"Channel 1   Vpp: {s['vpp']:.3f} V   "
                    f"(Max: {s['vmax']:.3f} V, Min: {s['vmin']:.3f} V)")
        try:
            self.plot_widgets[0].setTitle(text, color='#0d47a1', size='12pt')
        except Exception as e:
            logging.error(f"Error updating Vpp text: {e}")

    def update_rates(self):
        """Turn the receive counters into samples/second (called by the GUI timer, ~1x per second)."""
        now = time.time()
        dt = now - self._rate_t0
        if dt < 1.0:
            return
        main = self.rx_main_samples
        self.main_rate_sps = (main - self._rate_main0) / dt
        self._rate_main0 = main
        for k in range(NUM_TACHOS):
            n = self.rx_tacho_samples[k]
            self.tacho_rate_sps[k] = (n - self._rate_tacho0[k]) / dt
            self._rate_tacho0[k] = n
        self._rate_t0 = now
        self.update_rate_label()

    def update_rate_label(self):
        m = self.main_rate_sps
        self.rate_label.setText(
            f"Data per second:   Channels: {m:,.0f} samples/s each ({m * 4:,.0f} total)   |   "
            f"Tacho 1: {self.tacho_rate_sps[0]:,.0f} samples/s   |   "
            f"Tacho 2: {self.tacho_rate_sps[1]:,.0f} samples/s")

    def update_indicators(self):
        now = time.time()
        states = {"CH1": self.last_main_rx, "CH2": self.last_main_rx,
                  "CH3": self.last_main_rx, "CH4": self.last_main_rx,
                  "TACHO 1": self.last_tacho_rx[0], "TACHO 2": self.last_tacho_rx[1]}
        for key, ts in states.items():
            active = self.is_connected and (now - ts) < 1.5
            color = "#2e7d32" if active else "#9e9e9e"
            self.indicator_labels[key].setStyleSheet(
                f"color: {color}; font-size: 13px; font-weight: 600; padding: 2px 8px;")
            self.indicator_labels[key].setToolTip("receiving data" if active else "no data")

    def _on_system_published(self, freq, chunk):
        self.system_freq = freq
        self.system_adc_chunk = chunk
        self.apply_sample_rate(freq)
        self.update_info_label()

    def apply_sample_rate(self, rate):
        """Apply a sampling rate to the 4 channels + both tachos and show it in Settings."""
        rate = int(rate)
        if rate <= 0:
            return
        # show the published rate in Settings (any value is accepted)
        self.settings_widgets["SampleRate"].setValue(min(rate, MAX_SAMPLE_RATE))

        self.user_sample_rate = rate
        self.sample_rate = rate
        self.tacho_sample_rate = rate
        self.sample_rate_changed.emit(rate)
        if self.worker:
            self.worker.configure(window_seconds=self.window_seconds, sample_rate=rate)
        if self.tacho_worker:
            self.tacho_worker.configure(sample_rate=rate, window_seconds=self.window_seconds)
        logging.info(f"Sampling rate {rate} Hz applied from System settings")

    def save_settings(self):
        try:
            # selected = int(self.settings_widgets["WindowSeconds"].currentText())
            # if 1 <= selected <= 10:
            #     self.window_seconds = selected
            selected = float(self.settings_widgets["WindowSeconds"].currentText())
            if 0.1 <= selected <= 10:
                self.window_seconds = selected

            self.settings_widgets["SampleRate"].interpretText()      # take a value still being typed
            rate = int(self.settings_widgets["SampleRate"].value())
            if rate > 0:
                self.user_sample_rate = rate
                self.sample_rate = rate
                self.tacho_sample_rate = rate      # same rate for tacho 1 and tacho 2
                self.system_freq = rate            # System dialog opens with the current rate
                self.sample_rate_changed.emit(rate)
                logging.info(f"User set sample rate → {rate} Hz (channels + tachos)")

            # workers apply the new settings (and reset their buffers) in their own threads
            if self.worker:
                self.worker.configure(window_seconds=self.window_seconds,
                                      sample_rate=self.user_sample_rate)
            if self.tacho_worker:
                self.tacho_worker.configure(sample_rate=self.tacho_sample_rate,
                                            window_seconds=self.window_seconds)

            self.update_window_size()
            self.update_info_label()
            self.settings_panel.setVisible(False)
        except Exception as e:
            logging.error(f"Error saving settings: {e}")

    def close_settings(self):
        # self.settings_widgets["WindowSeconds"].setCurrentText(str(self.window_seconds))
        self.settings_widgets["WindowSeconds"].setCurrentText(
        f"{self.window_seconds:g}")
        self.settings_widgets["SampleRate"].setValue(int(self.user_sample_rate))
        self.settings_panel.setVisible(False)

    def update_window_size(self):
        self.previous_window_seconds = self.window_seconds

    def get_widget(self):
        return self

    # ------------------------------------------------------------------ data in (thread-safe)
    def on_data_received(self, tag_name, model_name, values, sample_rate, frame_index):
        """May be called directly from the MQTT processing thread – it only enqueues."""
        if self.model_name != model_name or not self.is_connected:
            return
        if values is None or len(values) < 4:
            return
        self.last_main_rx = time.time()
        try:
            self.rx_main_samples += len(values[0])
        except Exception:
            pass
        self.worker.put(values[:4], sample_rate)

    def on_tacho_data(self, tag_name, model_name, tacho_idx, freq, trig):
        """May be called directly from the MQTT thread – it only enqueues."""
        if self.model_name != model_name or not self.is_connected:
            return
        if not (0 <= tacho_idx < NUM_TACHOS):
            return
        self.last_tacho_rx[tacho_idx] = time.time()
        self.rx_tacho_samples[tacho_idx] += min(len(freq), len(trig))
        self.tacho_worker.put(tacho_idx, freq, trig)

    # ------------------------------------------------------------------ data out (GUI thread)
    def _on_processed_data(self, payload):
        xs, ys, x0, x1, sample_rate, stats = payload
        self.ch1_stats = stats
        self.sample_rate = sample_rate
        self.main_x = xs
        self.main_y = ys
        self.view_x0 = x0
        self.view_x1 = x1
        self.needs_refresh = [True] * 4

    def _on_tacho_processed(self, k, payload):
        self.tacho_payload[k] = payload
        self.tacho_freq_dirty[k] = True
        self.tacho_trig_dirty[k] = True

    # ------------------------------------------------------------------ refresh (cheap: setData only)
    def _on_refresh_timer(self):
        self._indicator_tick += 1
        if self._indicator_tick % 15 == 0:      # ~2x per second
            self.update_indicators()
            self.update_info_label()
            self.update_rates()                 # measures over >= 1 s
            self.update_vpp_text()
        if self.is_scrolling:
            return
        self.refresh_plots()
        self.refresh_tacho_plots()

    def _is_hidden(self, widget):
        """True only when the plot is scrolled completely out of the scroll area's viewport.
        (visibleRegion() can be empty on some platforms even for visible widgets, which
        made the plots never draw - so compare geometry with the viewport instead.)"""
        try:
            if widget is None:
                return True
            vp = self.scroll_area.viewport()
            if not vp.isVisible() or vp.width() <= 0:
                return False      # not laid out yet: draw anyway
            top_left = widget.mapTo(vp, QPoint(0, 0))
            return not vp.rect().intersects(QRect(top_left, widget.size()))
        except Exception:
            return False

    def refresh_plots(self):
        if not self.is_initialized or self.main_x[0] is None:
            return
        try:
            for i in range(4):
                if not self.needs_refresh[i]:
                    continue
                if self._is_hidden(self.plot_widgets[i]):
                    continue    # off-screen: keep flag, draw when it becomes visible
                self.plots[i].setData(self.main_x[i], self.main_y[i])
                self.plot_widgets[i].setXRange(self.view_x0, self.view_x1, padding=0.0)
                self.needs_refresh[i] = False
        except Exception as e:
            logging.error(f"Error refreshing plots: {e}")

    def refresh_tacho_plots(self):
        """Separate plots: tacho frequency (2) and tacho trigger (2). Drawn as soon as data arrives."""
        try:
            for k in range(NUM_TACHOS):
                p = self.tacho_payload[k]
                if p is None:
                    continue

                fw = self.tacho_freq_widgets[k]
                if (self.tacho_freq_dirty[k] and fw is not None
                        and self.tacho_freq_curves[k] is not None and not self._is_hidden(fw)):
                    self.tacho_freq_curves[k].setData(p['fx'], p['fy'])
                    fw.setXRange(p['x0'], p['x1'], padding=0.0)
                    fw.setYRange(p['y_min'], p['y_max'], padding=0)
                    self.tacho_freq_dirty[k] = False

                tw = self.tacho_trig_widgets[k]
                if (self.tacho_trig_dirty[k] and tw is not None
                        and self.tacho_trig_pulse_curves[k] is not None and not self._is_hidden(tw)):
                    self.tacho_trig_pulse_curves[k].setData(p['px'], p['py'])
                    self.tacho_trig_base_curves[k].setData([p['xs'], p['x1']], [0.0, 0.0])
                    tw.setXRange(p['x0'], p['x1'], padding=0.0)
                    tw.setYRange(-0.1, 1.2, padding=0)
                    self.tacho_trig_dirty[k] = False
        except Exception as e:
            logging.error(f"Error refreshing tacho plots: {e}")

    # ------------------------------------------------------------------ mouse
    def mouse_enter(self, idx):
        self.active_line_idx = idx
        self.vlines[idx].setVisible(True)

    def mouse_leave(self, idx):
        self.active_line_idx = None
        for vline in self.vlines:
            vline.setVisible(False)

    def mouse_moved(self, evt, idx):
        if self.active_line_idx is None:
            return
        pos = evt[0]
        if not self.plot_widgets[idx].sceneBoundingRect().contains(pos):
            return
        mouse_point = self.plot_widgets[idx].plotItem.vb.mapSceneToView(pos)
        x = max(self.view_x0, min(mouse_point.x(), self.view_x1))
        for vline in self.vlines:
            vline.setPos(x)
            vline.setVisible(True)

    def cleanup(self):
        try:
            if self.refresh_timer and self.refresh_timer.isActive():
                self.refresh_timer.stop()
            for w in (self.worker, self.tacho_worker):
                if w:
                    w.stop()
            for t in (self.worker_thread, self.tacho_thread):
                if t:
                    t.quit()
                    t.wait(1500)

            for plot in self.plots:
                plot.setData([], [])
            for widget in self.plot_widgets:
                widget.clear()
            for w in (self.tacho_freq_widgets + self.tacho_trig_widgets):
                if w is not None:
                    w.clear()
            while self.scroll_layout.count():
                item = self.scroll_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            self.plot_widgets.clear()
            self.plots.clear()
            self.tacho_freq_curves = [None] * NUM_TACHOS
            self.tacho_trig_base_curves = [None] * NUM_TACHOS
            self.tacho_trig_pulse_curves = [None] * NUM_TACHOS
            self.tacho_freq_widgets = [None] * NUM_TACHOS
            self.tacho_trig_widgets = [None] * NUM_TACHOS
            logging.debug("TimeViewFeature cleaned up")
        except Exception as e:
            logging.error(f"Cleanup error: {e}")