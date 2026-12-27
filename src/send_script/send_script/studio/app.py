"""The window of the drawing interface (see __init__). Never import cv2 here."""
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from PyQt5.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PyQt5.QtGui import QFont, QFontDatabase, QKeySequence, QTextCursor
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout,
                             QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                             QScrollArea, QShortcut, QSizePolicy, QSlider, QStackedWidget, QVBoxLayout, QWidget)

from .. import params as P
from . import records
from .results import ResultsView
from .sheet import PhotoView, SheetView

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATUS_STALE_S = 4.0            # no word from status.py for this long = not connected
STOP_PATIENCE_S = 15.0          # STOP not done after this: tell them to use the emergency stop
PEN_HIGHER, PEN_LOWER = 1.0, 1.0    # the pen height may be changed by this much, mm (either way)
PRACTICE_S = 12.0               # a practice drawing takes this long

STYLE = """
* { font-family: 'Ubuntu', 'DejaVu Sans'; font-size: 14px; color: #17140f; }
QMainWindow, QScrollArea, #left { background: #f4f2ee; border: none; }
#title { font-size: 34px; }
#step { font-size: 16px; font-weight: bold; color: #1b3f94; }
#soft { color: #5f5b54; font-size: 13px; }
#warn { color: #a33a00; font-size: 13px; }
#banner { padding: 9px 12px; border-radius: 4px; background: #e6ebf8; }
#banner[kind="error"] { background: #fbe3e1; color: #8c1119; }
#banner[kind="ok"] { background: #def1e2; color: #14592a; }
#chip { padding: 6px 12px; border-radius: 4px; background: #e2dfd9; }
#chip[kind="ok"] { background: #def1e2; color: #14592a; }
#chip[kind="bad"] { background: #fbe3e1; color: #8c1119; }
QPushButton { background: white; border: 1px solid #b9b5ad; border-radius: 4px; padding: 7px 12px; min-height: 20px; }
QPushButton:hover { border-color: #1b3f94; }
QPushButton:focus { border: 2px solid #1b3f94; padding: 6px 11px; }
QPushButton:disabled { color: #a19d95; background: #eceae5; border-color: #d5d2cb; }
QPushButton:checked { background: #1b3f94; color: white; border-color: #1b3f94; }
#primary { background: #1b3f94; color: white; border-color: #1b3f94; font-weight: bold; padding: 10px; }
#primary:hover { background: #2450b8; }
#primary:disabled { background: #c9cfdf; color: #f4f5f9; border-color: #c9cfdf; }
#draw { background: #1d7f3c; color: white; border-color: #1d7f3c; font-size: 18px; font-weight: bold; padding: 13px; }
#draw:hover { background: #239648; }
#draw:disabled { background: #c6d6ca; color: #f2f6f3; border-color: #c6d6ca; }
#stop { background: #c4202b; color: white; border-color: #c4202b; font-size: 18px; font-weight: bold; padding: 13px; }
#stop:hover { background: #e02a37; }
#stop:disabled { background: #e6cccd; color: #f8f1f1; border-color: #e6cccd; }
QPlainTextEdit { background: white; border: 1px solid #b9b5ad; border-radius: 4px; padding: 5px; }
QComboBox, QDoubleSpinBox { min-height: 28px; }
QPlainTextEdit:focus { border: 2px solid #1b3f94; padding: 4px; }
QComboBox QAbstractItemView { background: white; selection-background-color: #1b3f94; selection-color: white; }
#what { font-size: 20px; }
#number { font-size: 30px; font-weight: bold; }
QTreeWidget, QTableWidget { background: white; border: 1px solid #b9b5ad; }
QTableWidget::item:selected { background: #d9e1f5; color: #17140f; }
#rule { background: #d5d2cb; max-height: 1px; min-height: 1px; }
QProgressBar { border: 1px solid #b9b5ad; border-radius: 4px; text-align: center; background: white; min-height: 22px; }
QProgressBar::chunk { background: #bfe3c8; }
#log { font-family: 'DejaVu Sans Mono'; font-size: 12px; }
"""


def child_env():
    env = dict(os.environ)
    env['PYTHONPATH'] = PKG_ROOT + os.pathsep + env.get('PYTHONPATH', '')
    env['PYTHONUNBUFFERED'] = '1'
    return env


def qt_env():
    q = QProcessEnvironment()
    for k, v in child_env().items():
        q.insert(k, v)
    return q


def other_drawings(ours=()):
    """Running `draw ...` programs (in other windows or terminals) that can move the robot: [(pid, command)]."""
    out = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit() or int(pid) == os.getpid() or int(pid) in ours:
            continue
        try:
            with open('/proc/%s/cmdline' % pid, 'rb') as f:
                argv = [a.decode('utf-8', 'replace') for a in f.read().split(b'\0') if a]
        except OSError:
            continue
        if not argv or 'python' not in os.path.basename(argv[0]):
            continue
        i = None                                   # python -m send_script.draw MODE | .../bin/draw MODE
        for j, a in enumerate(argv):
            if (a in ('send_script.draw', 'send_script.studio.runner') and argv[j - 1] == '-m') \
                    or (os.path.basename(a) in ('draw', 'draw.py') and j in (1, 2) and 'send_script' in a):
                i = j
                break
        if i is None or '--dry-run' in argv or (len(argv) > i + 1 and argv[i + 1] in ('preview', 'paper', 'jog', 'where')):
            continue
        out.append((int(pid), ' '.join(argv[i + 1:])))
    return out


def minutes(s):
    s = int(round(s))
    return '%d s' % s if s < 60 else '%d min %02d s' % (s // 60, s % 60)


def about(s):
    return 'about %d s' % (10 * max(1, round(s / 10))) if s < 100 else 'about %d min' % max(2, round(s / 60))


class Job:
    """One `draw ...` command that uses the robot. Its output goes to a file, so it goes on
    (and cleans up) even if this window dies."""

    def __init__(self, kind, args, folder, command=None):
        self.kind, self.args, self.text, self.t0, self.wall = kind, args, '', time.monotonic(), time.time()
        self.drawing_since = None              # when the pen began to draw
        self.stopping = None                   # when STOP was pressed
        self.path = os.path.join(folder, 'job_%d.log' % time.time_ns())
        cmd = command or [sys.executable, '-u', '-m', 'send_script.studio.runner'] + args
        with open(self.path, 'wb') as out:
            self.proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         env=child_env(), start_new_session=True)
        self._f = open(self.path, 'rb')

    def read(self):
        """New output (whole lines as they come)."""
        new = self._f.read().decode('utf-8', 'replace')
        self.text += new
        return new

    def stop(self):
        if self.stopping is None and self.proc.poll() is None:
            self.stopping = time.monotonic()
            try:
                os.kill(self.proc.pid, signal.SIGINT)       # draw stops the arm and clears its queue
            except ProcessLookupError:
                pass

    def abort_reason(self):
        m = re.findall(r'ABORT: (.*)', self.text)
        if m:
            return m[0].strip()
        lines = [ln.strip() for ln in self.text.splitlines() if ln.strip()]
        return lines[-1][:300] if lines else 'it ended without a message'


class Window(QMainWindow):
    def __init__(self, practice=False):
        super().__init__()
        self.practice = practice
        self.tmp = tempfile.mkdtemp(prefix='studio_')
        self.kind, self.u, self.v = 'letters', 145.0, 98.0
        self.sheet = self.plan = self.draft = self.job = None
        self.plan_proc = None
        self.picture = ''
        self.copy = None                       # the photographed drawing: its copy.json + 'run' (draw copy --look-only)
        self.photo_path = ''
        self.state, self.state_t = {}, 0.0
        self.find_failed = False
        self.record = None                     # the record of the drawing that is being made
        self.measure_proc = self.measure_rec = None
        self.measure_due = None                # photograph and measure as soon as the robot is free: (record, until)
        self.too_big = False                   # there is no draft because it is far too big
        self.replan = False                    # plan again as soon as the new sheet is known
        self.closing = False
        self._asked = {}                       # request -> seq of the last one sent
        self._seq, self._busy, self._want_draft, self._want_place = 0, False, False, False
        self._practice_t0 = None
        self._others, self._others_t = [], 0.0
        self._mtime, self._mtime_t = self.paper_mtime(), time.monotonic()
        self.setWindowTitle('Robot calligraphy')
        self.build()
        self.start_helpers()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(200)
        self.draft_timer = QTimer(self)
        self.draft_timer.setSingleShot(True)
        self.draft_timer.timeout.connect(self.ask_draft)
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.play_tick)
        self.refresh()

    # ---------------------------------------------------------------------------- the window
    def label(self, text='', name=None, wrap=True):
        w = QLabel(text)
        if name:
            w.setObjectName(name)
        w.setWordWrap(wrap)
        return w

    def button(self, text, slot, name=None, tip=None):
        b = QPushButton(text)
        if name:
            b.setObjectName(name)
        if tip:
            b.setToolTip(tip)
        b.clicked.connect(lambda _=False: slot())
        b.setAutoDefault(False)
        return b

    def rule(self):
        f = QFrame()
        f.setObjectName('rule')
        return f

    def choices(self, options, slot):
        """A row of buttons of which one is on."""
        box, group, buttons = QHBoxLayout(), QButtonGroup(self), {}
        box.setSpacing(6)
        group.setExclusive(True)
        for key, text in options:
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: slot(k))
            group.addButton(b)
            box.addWidget(b)
            buttons[key] = b
        return box, buttons

    def build(self):
        fid = QFontDatabase.addApplicationFont(P.data_path('fonts', 'UnifrakturMaguntia-Book.ttf'))
        fam = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
        root = QWidget()
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(16, 10, 16, 12)
        top = QHBoxLayout()
        title = self.label('Robot calligraphy', 'title', False)
        if fam:
            title.setStyleSheet("font-family: '%s'; font-size: 38px;" % fam[0])
        top.addWidget(title)
        top.addStretch(1)
        self.chip = self.label('', 'chip', False)
        top.addWidget(self.chip)
        page.addLayout(top)
        body = QHBoxLayout()
        body.setSpacing(16)
        page.addLayout(body, 1)

        # ---- left: the three steps
        left = QWidget()
        left.setObjectName('left')
        col = QVBoxLayout(left)
        col.setContentsMargins(0, 0, 8, 0)
        col.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(left)
        scroll.setFixedWidth(372)
        side = QVBoxLayout()                           # the steps scroll, Draw and STOP are always in sight
        side.addWidget(scroll, 1)
        foot = QVBoxLayout()
        foot.setContentsMargins(0, 0, 8, 0)
        side.addLayout(foot)
        body.addLayout(side)

        self.step1 = QWidget()
        c = QVBoxLayout(self.step1)
        c.setContentsMargins(0, 0, 0, 0)
        c.setSpacing(8)
        c.addWidget(self.label('1  What to draw', 'step'))
        row, self.kind_btn = self.choices((('letters', 'Letters'), ('picture', 'Picture'), ('copy', 'Copy a drawing')),
                                          self.set_kind)
        c.addLayout(row)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        c.addWidget(self.stack)
        w = QWidget()
        g = QVBoxLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        self.text = QPlainTextEdit('NTUCSIE')
        self.text.setObjectName('what')
        self.text.setFixedHeight(74)
        self.text.setTabChangesFocus(True)
        self.text.textChanged.connect(self.changed)
        g.addWidget(self.text)
        self.lettering = QComboBox()
        self.lettering.setMaxVisibleItems(18)
        self.lettering.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.lettering.currentIndexChanged.connect(self.lettering_changed)
        g.addWidget(self.lettering)
        self.stack.addWidget(w)
        w = QWidget()
        g = QVBoxLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        g.addWidget(self.button('Choose a picture…', self.choose_picture))
        self.picture_lbl = self.label('Dark lines on a light background work best.', 'soft')
        g.addWidget(self.picture_lbl)
        self.stack.addWidget(w)
        w = QWidget()
        g = QVBoxLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        g.addWidget(self.label('Someone draws on the sheet with a dark pen. The robot photographs it, '
                               'then you place the copy and plan it like letters.', 'soft'))
        self.look_btn = self.button('Photograph the drawing', self.photograph_drawing,
                                    tip='The arm moves over the table and takes photos. Nothing is drawn yet.')
        g.addWidget(self.look_btn)
        self.copy_lbl = self.label('Not photographed yet.', 'soft')
        g.addWidget(self.copy_lbl)
        row, self.where_btn = self.choices((('new', 'On a new sheet'), ('same', 'Beside it, same sheet')), self.set_where)
        self.where_btn['new'].setChecked(True)
        g.addLayout(row)
        self.copy_style = QComboBox()
        self.copy_style.addItem('Calligraphy (for bold drawings)', 'chisel')
        self.copy_style.addItem('Thin lines (for sketches)', 'line')
        self.copy_style.currentIndexChanged.connect(self.changed)
        g.addWidget(self.copy_style)
        self.stack.addWidget(w)
        self.size_box = QWidget()
        g = QHBoxLayout(self.size_box)
        g.setContentsMargins(0, 0, 0, 0)
        self.size_lbl = self.label('Letter height', None, False)
        g.addWidget(self.size_lbl)
        self.size = QSlider(Qt.Horizontal)
        self.size.setRange(8, 120)
        self.size.setValue(30)
        self.size.valueChanged.connect(self.size_changed)
        g.addWidget(self.size, 1)
        self.size_val = self.label('30 mm', None, False)
        self.size_val.setMinimumWidth(52)
        g.addWidget(self.size_val)
        c.addWidget(self.size_box)
        self.place_btn = self.button('Place it for me', self.place, tip='Move it to where it fits; smaller if it has to be')
        c.addWidget(self.place_btn)
        self.notes = self.label('', 'warn')
        c.addWidget(self.notes)
        col.addWidget(self.step1)
        col.addWidget(self.rule())

        col.addWidget(self.label('2  Plan', 'step'))
        self.plan_btn = self.button('Plan the strokes', self.plan_clicked, 'primary')
        col.addWidget(self.plan_btn)
        self.plan_lbl = self.label('', 'soft')
        col.addWidget(self.plan_lbl)
        col.addWidget(self.rule())

        col.addWidget(self.label('3  Draw', 'step'))
        self.quick_btn = self.button('Calibrate on one sheet', self.quick_calibration, 'primary',
                                     'Learn contact height as the wrist turns, then measure tilt, widths and XY. Optional brush photo.')
        col.addWidget(self.quick_btn)
        self.find_btn = self.button('Find the sheet', self.find_sheet, tip='The arm moves over the table and takes photos')
        self.calibrate_btn = self.button('Calibrate pen height', self.calibrate_height,
                                         tip='Find the sheet first. One ink ladder sets the height for flat paper.')
        row = QHBoxLayout()
        self.tilt_btn = self.button('Calibrate tilt (%.0f°)' % P.saved_pen_tilt(), self.calibrate_tilt,
                                    tip='Calibrate pen tilt by comparing the broad strokes at 10° and 20°.')
        row.addWidget(self.find_btn)
        row.addWidget(self.tilt_btn)
        col.addLayout(row)
        row = QHBoxLayout()
        self.width_btn = self.button('Calibrate pen width', self.calibrate_width,
                                     tip='Measure thin and broad strokes in a blank area, preferring a corner.')
        row.addWidget(self.calibrate_btn)
        row.addWidget(self.width_btn)
        col.addLayout(row)
        row = QHBoxLayout()
        self.surface_btn = self.button('Map table height', self.map_table,
                                       tip='Measure height across the sheet with a grid of ink ladders.')
        self.xy_btn = self.button('Calibrate pen XY', self.calibrate_xy,
                                  tip='Measure how the pen landing position changes as the wrist turns.')
        row.addWidget(self.surface_btn)
        row.addWidget(self.xy_btn)
        col.addLayout(row)
        self.sheet_lbl = self.label('', 'soft')
        col.addWidget(self.sheet_lbl)
        row = QHBoxLayout()
        row.addWidget(self.label('Pen height', None, False))
        self.pen = QDoubleSpinBox()
        self.pen.setRange(-PEN_LOWER, PEN_HIGHER)
        self.pen.setSingleStep(0.1)
        self.pen.setDecimals(1)
        self.pen.setSuffix(' mm')
        self.pen.setPrefix('')
        self.pen.setToolTip('Raise it if the lines are too heavy, lower it if the pen skips. 0 is the calibrated height.')
        row.addWidget(self.pen)
        row.addWidget(self.label('higher = lighter', 'soft', False))
        row.addStretch(1)
        col.addLayout(row)
        self.draw_btn = self.button('Draw', self.draw, 'draw')
        self.stop_btn = self.button('STOP', self.stop, 'stop', 'Esc also stops')
        row = QHBoxLayout()
        row.addWidget(self.draw_btn, 1)
        row.addWidget(self.stop_btn, 1)
        self.why = self.label('', 'warn')
        foot.addWidget(self.why)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        foot.addWidget(self.bar)
        foot.addLayout(row)                            # last, so that STOP never moves
        col.addWidget(self.rule())
        col.addWidget(self.label('4  Measure', 'step'))
        self.measure_btn = self.button('Photograph and measure', self.measure,
                                       tip='Compares the last drawing on the sheet with its plan')
        col.addWidget(self.measure_btn)
        self.auto = QCheckBox('Do this after every drawing')
        self.auto.setChecked(True)
        col.addWidget(self.auto)
        self.measure_lbl = self.label('', 'soft')
        col.addWidget(self.measure_lbl)
        col.addWidget(self.rule())
        g = QGridLayout()
        g.setSpacing(6)
        self.photo_btn = self.button('Photograph the sheet', self.photograph)
        self.lift_btn = self.button('Lift the pen', self.lift)
        self.grip_btn = self.button('Grip the pen', lambda: self.gripper(True))
        self.open_btn = self.button('Let go of the pen', lambda: self.gripper(False))
        for i, b in enumerate((self.photo_btn, self.lift_btn, self.grip_btn, self.open_btn)):
            g.addWidget(b, i // 2, i % 2)
        col.addLayout(g)
        col.addStretch(1)

        # ---- right: the sheet
        right = QVBoxLayout()
        right.setSpacing(8)
        body.addLayout(right, 1)
        self.banner = self.label('', 'banner')
        self.banner.setTextInteractionFlags(Qt.TextSelectableByMouse)
        keep = self.banner.sizePolicy()
        keep.setRetainSizeWhenHidden(True)             # so that the sheet does not jump
        self.banner.setSizePolicy(keep)
        self.banner.hide()
        right.addWidget(self.banner)
        row, self.mode_btn = self.choices((('letters', 'Original'), ('strokes', 'Strokes'), ('ink', 'Predicted ink'),
                                           ('match', 'Match'), ('photo', 'Photo'), ('results', 'Results')),
                                          self.set_mode)
        row.addStretch(1)
        self.zoom_btn = QPushButton('Zoom in')
        self.zoom_btn.setCheckable(True)
        self.zoom_btn.clicked.connect(lambda on: self.zoom(on))
        row.addWidget(self.zoom_btn)
        right.addLayout(row)
        self.views = QStackedWidget()
        self.view = SheetView()
        self.view.moved.connect(self.dragged)
        self.photo_view = PhotoView()
        self.views.addWidget(self.view)
        self.views.addWidget(self.photo_view)
        self.results = ResultsView()
        self.views.addWidget(self.results)
        right.addWidget(self.views, 1)
        self.play_box = QWidget()
        g = QHBoxLayout(self.play_box)
        g.setContentsMargins(0, 0, 0, 0)
        self.play_btn = self.button('Play', self.play)
        self.play_btn.setMinimumWidth(90)
        g.addWidget(self.play_btn)
        self.seek = QSlider(Qt.Horizontal)
        self.seek.valueChanged.connect(self.seeked)
        g.addWidget(self.seek, 1)
        self.seek_lbl = self.label('', 'soft', False)
        self.seek_lbl.setMinimumWidth(110)
        g.addWidget(self.seek_lbl)
        right.addWidget(self.play_box)
        self.caption = self.label('', 'soft')
        right.addWidget(self.caption)
        row = QHBoxLayout()
        self.log_btn = QPushButton('Show details')
        self.log_btn.setCheckable(True)
        self.log_btn.clicked.connect(lambda on: self.show_log(on))
        row.addStretch(1)
        row.addWidget(self.log_btn)
        right.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setObjectName('log')
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        self.log.setFixedHeight(120)
        self.log.hide()
        right.addWidget(self.log)
        esc = QShortcut(QKeySequence(Qt.Key_Escape), self)
        esc.setContext(Qt.ApplicationShortcut)
        esc.activated.connect(self.stop)
        full = QShortcut(QKeySequence(Qt.Key_F11), self)
        full.activated.connect(lambda: self.showNormal() if self.isFullScreen() else self.showFullScreen())
        self.kind_btn['letters'].setChecked(True)
        self.mode_btn['letters'].setChecked(True)
        self.setStyleSheet(STYLE)
        self.resize(1320, 860)
        self.setMinimumSize(980, 640)

    # ---------------------------------------------------------------------------- helpers
    def start_helpers(self):
        self.worker = QProcess(self)
        self.worker.setProcessEnvironment(qt_env())
        self.worker.readyReadStandardOutput.connect(self.worker_said)
        self.worker.readyReadStandardError.connect(
            lambda: self.say(bytes(self.worker.readAllStandardError()).decode('utf-8', 'replace')))
        self.worker.finished.connect(self.worker_died)
        self.worker.start(sys.executable, ['-u', '-m', 'send_script.studio.worker', 'serve'])
        self._buf, self._sbuf = b'', b''
        self.request('hello')
        self.request('sheet')
        self.watcher = QProcess(self)
        if not self.practice:
            self.watcher.setProcessEnvironment(qt_env())
            self.watcher.readyReadStandardOutput.connect(self.watcher_said)
            self.watcher.finished.connect(lambda *_: None if self.closing else QTimer.singleShot(3000, self.start_watcher))
            self.start_watcher()

    def start_watcher(self):
        if not self.closing and self.watcher.state() == QProcess.NotRunning:
            self._sbuf = b''
            self.watcher.start(sys.executable, ['-u', '-m', 'send_script.studio.status'])

    def worker_died(self, *_):
        if self.closing:
            return
        self._busy = False
        self._deaths = getattr(self, '_deaths', 0) + 1
        if self._deaths > 5:
            self.tell('The planner keeps stopping. Close this window, start it again, and look under Show details.', 'error')
            return
        self._buf = b''
        self.worker.start(sys.executable, ['-u', '-m', 'send_script.studio.worker', 'serve'])
        self.request('hello')
        self.request('sheet')
        self.changed()

    def request(self, op, **kw):
        self._seq += 1
        self._asked[op] = self._seq
        self.worker.write((json.dumps(dict(kw, op=op, seq=self._seq)) + '\n').encode())

    def worker_said(self):
        self._buf += bytes(self.worker.readAllStandardOutput())
        while b'\n' in self._buf:
            line, self._buf = self._buf.split(b'\n', 1)
            try:
                r = json.loads(line)
            except ValueError:
                self.say(line.decode('utf-8', 'replace') + '\n')
                continue
            getattr(self, 'got_' + r.get('op', ''), lambda _r: None)(r)

    def watcher_said(self):
        self._sbuf += bytes(self.watcher.readAllStandardOutput())
        while b'\n' in self._sbuf:
            line, self._sbuf = self._sbuf.split(b'\n', 1)
            try:
                self.state, self.state_t = json.loads(line), time.monotonic()
            except ValueError:
                pass

    def say(self, text):
        at_end = self.log.verticalScrollBar().value() >= self.log.verticalScrollBar().maximum() - 4
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        if at_end:
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def tell(self, text, kind='info'):
        self.banner.setText(text)
        self.banner.setProperty('kind', kind)
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        self.banner.setVisible(bool(text))

    def confirm(self, title, text, yes, check=None):
        """Ask before the arm moves -> False, or True (with check: (True, ticked))."""
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText('<b>%s</b>' % title)
        box.setInformativeText(text)
        ok = box.addButton(yes, QMessageBox.AcceptRole)
        no = box.addButton('Cancel', QMessageBox.RejectRole)
        box.setDefaultButton(no)
        box.setEscapeButton(no)
        cb = None
        if check:
            cb = QCheckBox(check[0])
            cb.setChecked(check[1])
            box.setCheckBox(cb)
        box.exec_()
        agreed = box.clickedButton() is ok
        return (agreed, cb.isChecked()) if check else agreed

    def show_log(self, on):
        self.log.setVisible(on)
        self.log_btn.setText('Hide details' if on else 'Show details')

    # ---------------------------------------------------------------------------- step 1
    def spec(self):
        s = {'kind': self.kind, 'text': self.text.toPlainText(), 'lettering': self.lettering.currentData() or 'glyphs',
             'height': float(self.size.value()), 'u': self.u, 'v': self.v, 'picture': self.picture}
        if self.kind == 'copy':
            s.update(run=(self.copy or {}).get('run'), copy_style=self.copy_style.currentData(), avoid=self.original_box())
        return s

    # ---------------------------------------------------------------------------- copying a drawing
    def where(self):
        return 'same' if self.where_btn['same'].isChecked() else 'new'

    def copy_sheet_same(self):
        """The sheet now is the one that was photographed (not found again since)."""
        return bool(self.copy and self.sheet and self.sheet['mtime'] == self.copy.get('paper_mtime'))

    def original(self):
        """The photographed drawing's corners on this sheet (paper mm), when the copy goes beside it."""
        if self.kind == 'copy' and self.where() == 'same' and self.copy_sheet_same():
            return self.copy.get('original_uv')
        return None

    def original_box(self):
        q = self.original()
        if not q:
            return None
        us, vs = [a[0] for a in q], [a[1] for a in q]
        return [min(us), min(vs), max(us), max(vs)]

    def copy_problem(self):
        """Why the copy cannot be planned / drawn yet, or None."""
        if self.kind != 'copy':
            return None
        if not self.copy:
            return 'Photograph the drawing first.'
        if self.where() == 'new' and self.sheet and self.sheet['mtime'] == self.copy.get('paper_mtime'):
            return 'Put a blank sheet on the board, then press Find the sheet.'
        if self.where() == 'same' and not self.copy_sheet_same():
            return ('The sheet was found again after the photo, so the drawing may have moved. '
                    'Photograph it again, or choose On a new sheet.')
        return None

    def set_where(self, where):
        self.changed()
        if self.copy:
            self.place_copy()

    def place_copy(self):
        """Put the copy where it goes: beside the drawing (same sheet) or in the middle of the new sheet."""
        if self.copy_problem():
            if self.where() == 'new' and self.sheet:      # until the new sheet is found: in the middle
                self.u, self.v = self.sheet['width'] / 2, self.sheet['height'] / 2
                self.changed()
            return
        beside = self.copy.get('beside')
        if self.where() == 'same' and beside and int(round(self.copy['ink_mm'][1])) == self.size.value():
            self.u, self.v = beside
            self.changed()
        else:
            self.place()

    def got_copy(self, run):
        """`draw copy --look-only` saved the drawing in run."""
        try:
            with open(os.path.join(run, 'copy.json')) as f:
                info = json.load(f)
        except (OSError, ValueError) as exc:
            self.tell('The photo of the drawing could not be read: %s' % exc, 'error')
            return
        self.copy = dict(info, run=run, placed_on=None)
        w, h = info['ink_mm']
        self.copy_lbl.setText('Photographed: %.0f × %.0f mm.' % (w, h))
        self.size.setMaximum(max(120, int(math.ceil(h))))
        self.size.blockSignals(True)
        self.size.setValue(max(self.size.minimum(), int(round(h))))     # the same size as the drawing
        self.size_val.setText('%d mm' % self.size.value())
        self.size.blockSignals(False)
        self.place_copy()
        if self.where() == 'new':
            self.tell('Photographed. Now put a blank sheet on the board and press Find the sheet.', 'ok')
        elif not info.get('beside'):
            self.tell('Photographed. There is no room for a same-size copy beside it, so it was made smaller.', 'ok')
        else:
            self.tell('Photographed. Drag the copy to move it, then plan it.', 'ok')

    def got_hello(self, r):
        if not r.get('ok'):
            self.tell('The planner did not start: %s' % r.get('error'), 'error')
            return
        keep = self.lettering.currentData()
        self.lettering.blockSignals(True)
        self.lettering.clear()
        for label, key in r['letterings']:
            self.lettering.addItem(label, key)
        i = self.lettering.findData(keep) if keep else 0
        self.lettering.setCurrentIndex(max(0, i))
        self.lettering.blockSignals(False)
        self.place_first()

    def got_sheet(self, r):
        if not r.get('ok'):
            self.tell('The sheet file could not be read: %s' % r.get('error'), 'error')
            return
        self.sheet = r['sheet']
        self.view.set_sheet(self.sheet)
        if self.plan and (not self.sheet or self.plan['paper_mtime'] != self.sheet['mtime']):
            self.drop_plan()
        self.place_first()
        if (self.kind == 'copy' and self.copy and self.where() == 'new' and self.sheet
                and self.copy.get('placed_on') != self.sheet['mtime'] and not self.copy_problem()):
            self.copy['placed_on'] = self.sheet['mtime']    # the new sheet: the copy goes where it fits
            self.replan = False
            self.place_copy()
        if self.replan:
            self.replan = False
            if not self.copy_problem():
                self.start_plan()
        self.refresh()

    def place_first(self):
        """Once the letterings and the sheet are known: put the first drawing in the middle."""
        if self.sheet and self.lettering.count() and not getattr(self, '_placed', False):
            self._placed = True
            self.u, self.v = self.sheet['width'] / 2, self.sheet['height'] / 2
            self.place()

    def set_kind(self, kind):
        if kind == self.kind:
            return
        self.kind = kind
        self.stack.setCurrentIndex({'letters': 0, 'picture': 1, 'copy': 2}[kind])
        self.size_lbl.setText('Letter height' if kind == 'letters' else 'Height')
        if kind != 'copy' and self.size.maximum() > 120:      # a large copy widened the range
            self.size.setMaximum(120)
        self.set_mode('letters')
        self.changed()

    def lettering_changed(self, *_):
        self.changed()

    def size_changed(self, v):
        self.size_val.setText('%d mm' % v)
        self.changed()

    def choose_picture(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose a picture', os.path.expanduser('~'),
                                              'Pictures (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)')
        if path:
            self.picture = path
            self.picture_lbl.setText(os.path.basename(path))
            self.changed()

    def changed(self, *_):
        """What to draw is different now: the plan is no longer for it."""
        self.drop_plan()
        self.notes.setText('')
        if not self.job:
            self.tell('')
        if (self.kind == 'copy' and not self.copy) or (self.kind == 'picture' and not self.picture):
            self.draft = None
            self.view.set_draft(None)
            self.view.hint = ('Press "Photograph the drawing" when the drawing is on the sheet.' if self.kind == 'copy'
                              else 'Choose a picture to draw.')
        else:
            self.view.hint = ''
            self.draft_timer.start(250)
        self.refresh()

    def drop_plan(self):
        if self.plan_proc is not None:
            self.cancel_plan()
        self.play_timer.stop()
        if self.plan is not None:
            self.plan = None
            self.view.set_plan(None)
            if self.views.currentIndex() == 0:
                self.set_mode('letters')

    def ask_draft(self):
        if self._busy:
            self._want_draft = True
            return
        if self.kind == 'copy' and not self.copy:
            return
        self._busy, self._want_draft = True, False
        self._draft_spec = self.spec()
        self.request('draft', spec=self._draft_spec, out=self.tmp)

    def got_draft(self, r):
        self._busy = False
        stale = self._draft_spec != self.spec()
        if stale:
            self.draft_timer.start(50)
        else:
            if r.get('ok'):
                self.draft, self.too_big = r, False
                self.view.hint = ''
                self.view.set_draft(r)
                self.check_place(r.get('notes', []))
            else:
                self.draft = None
                self.too_big = r.get('too_big', False)
                self.view.set_draft(None)
                self.view.hint = r['error']
                self.notes.setText('')
                self.view.update()
        self.next_request()
        self.refresh()

    def next_request(self):
        if self._want_place:
            self._want_place = False
            self.place()
        elif self._want_draft:
            self._want_draft = False
            self.ask_draft()

    def check_place(self, notes=()):
        """Warn while placing if it is off the sheet or out of reach."""
        self._notes = list(notes)
        out = list(notes)
        if self.draft and self.sheet:
            u0, v0, u1, v1 = self.draft['ink']
            g, rm = self.sheet['grid'], self.sheet['reach']
            if u0 < 0 or v0 < 0 or u1 > self.sheet['width'] or v1 > self.sheet['height']:
                out.append('It runs off the drawing area (the dashed line).')
            elif any(not rm[j][i] for j in range(int(v0 // g), min(int(v1 // g), len(rm) - 1) + 1)
                     for i in range(int(u0 // g), min(int(u1 // g), len(rm[0]) - 1) + 1)):
                out.append('Part of it is in the grey area, which the arm may not reach.')
            ob = self.original_box()
            if ob and u0 < ob[2] and u1 > ob[0] and v0 < ob[3] and v1 > ob[1]:
                out.append('It overlaps the drawing (the blue box). Drag it to a free part of the sheet.')
        self.notes.setText('\n'.join(out))

    def dragged(self, du, dv):
        if self.job:
            return
        self.u += du
        self.v += dv
        d = self.draft
        self.drop_plan()
        self.tell('')
        if d:
            mv = lambda b: [b[0] + du, b[1] + dv, b[2] + du, b[3] + dv]
            self.draft = dict(d, box=mv(d['box']), ink=mv(d['ink']))
            self.view.set_draft(self.draft)
            self.check_place(getattr(self, '_notes', []))
        self.refresh()

    def place(self):
        if not self.sheet or (self.kind == 'copy' and not self.copy):
            return
        if self._busy:
            self._want_place = True
            return
        self._busy = True
        self._place_spec = self.spec()
        self.request('place', spec=self._place_spec)

    def got_place(self, r):
        self._busy = False
        if self._place_spec == self.spec():
            if r.get('ok'):
                self.u, self.v = r['u'], r['v']
                if r['shrunk']:
                    self.size.setValue(int(math.floor(r['height'])))
                self.changed()
                if r['shrunk']:
                    self.tell('That was too big for the sheet, so I made it %d mm high.' % self.size.value())
            else:
                self.tell('')
                self.view.hint = r['error']
                self.view.update()
        self.next_request()
        self.refresh()

    # ---------------------------------------------------------------------------- step 2
    def plan_clicked(self):
        if self.plan_proc is not None:
            self.cancel_plan()
            self.tell('Planning cancelled.')
            self.refresh()
        else:
            why = self.copy_problem()
            if why:
                self.tell(why, 'error')
                return
            self.tell('')
            self.start_plan()

    def start_plan(self, spec=None):
        if self.plan_proc is not None or self.job:
            return
        self.drop_plan()
        self.plan_out = os.path.join(self.tmp, 'plan_%d' % time.time_ns())
        os.makedirs(self.plan_out)
        self.plan_spec = dict(spec or self.spec(), out=self.plan_out)
        path = os.path.join(self.plan_out, 'spec.json')
        with open(path, 'w') as f:
            json.dump(self.plan_spec, f)
        p = QProcess(self)
        p.setProcessEnvironment(qt_env())
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(lambda: self.plan_said(p))
        p.finished.connect(lambda *_: self.plan_done(p))
        self.plan_proc, self.plan_t0, self.plan_step = p, time.monotonic(), 'Planning'
        p.start(sys.executable, ['-u', '-m', 'send_script.studio.worker', 'plan', path])
        self.refresh()

    def plan_said(self, p):
        text = bytes(p.readAllStandardOutput()).decode('utf-8', 'replace')
        self.say(text)
        for ln in text.splitlines():
            if ln.startswith('step ') and p is self.plan_proc:
                self.plan_step = ln[5:]

    def cancel_plan(self):
        p, self.plan_proc = self.plan_proc, None
        if p is not None:
            p.kill()
            p.waitForFinished(2000)
            p.deleteLater()

    def plan_done(self, p):
        if p is not self.plan_proc:
            return                                     # cancelled
        self.plan_proc = None
        p.deleteLater()
        try:
            with open(os.path.join(self.plan_out, 'result.json')) as f:
                r = json.load(f)
        except (OSError, ValueError):
            r = {'ok': False, 'error': 'The planner stopped unexpectedly. Look under Show details.'}
        if not r.get('ok'):
            self.tell(r['error'], 'error')
        else:
            self.plan = r
            self.plan['time_plan'] = time.monotonic() - self.plan_t0
            self.view.set_plan(r)
            self.seek.blockSignals(True)
            self.seek.setRange(0, self.view.ink.n)
            self.seek.setValue(self.view.ink.n)
            self.seek.blockSignals(False)
            self.seeked(self.view.ink.n)
            if self.views.currentIndex() == 0:
                self.set_mode('strokes')
            if self.banner.property('kind') == 'info':     # keep "Sheet found..."
                self.tell('')
        self.refresh()

    # ---------------------------------------------------------------------------- the view
    def set_mode(self, mode):
        if mode not in self.mode_btn:
            return
        self.mode_btn[mode].setChecked(True)
        self.views.setCurrentIndex({'photo': 1, 'results': 2}.get(mode, 0))
        if mode not in ('photo', 'results'):
            self.view.mode = mode
            self.view.update()
        self.refresh()

    def mode(self):
        return next(k for k, b in self.mode_btn.items() if b.isChecked())

    def zoom(self, on):
        self.view.close_up = on
        self.zoom_btn.setChecked(on)
        self.zoom_btn.setText('Whole sheet' if on else 'Zoom in')
        self.view.update()

    def play(self):
        if not self.plan:
            return
        if self.play_timer.isActive():
            self.play_timer.stop()
        else:
            if self.seek.value() >= self.view.ink.n:
                self.seek.setValue(0)
            self.play_at = float(self.seek.value())
            self.play_timer.start(33)
        self.refresh()

    def play_tick(self):
        if not self.plan:
            self.play_timer.stop()
            return
        n = self.view.ink.n
        self.play_at += n * 0.033 / min(40.0, max(6.0, self.plan['pen_down'] / 2))
        self.seek.setValue(min(n, int(self.play_at)))
        if self.play_at >= n:
            self.play_timer.stop()
            self.refresh()

    def seeked(self, v):
        if not self.plan:
            return
        n = self.view.ink.n
        if self.play_timer.isActive() and abs(v - self.play_at) > max(3, n * 0.02):
            self.play_at = float(v)                    # moved by hand while playing
        self.view.progress = None if v >= n else v
        k = self.view.ink.stroke_of[max(0, min(n - 1, v - 1))] + 1
        self.seek_lbl.setText('Stroke %d of %d' % (k, len(self.plan['strokes'])))
        self.view.update()

    # ---------------------------------------------------------------------------- step 3: the robot
    def robot(self):
        """(ok, text for the user)."""
        if self.practice:
            return True, 'Practice: the robot will not move'
        s = self.state
        others = self.others()
        if time.monotonic() - self.state_t > STATUS_STALE_S:
            s = {}
        if s.get('problem'):
            return False, s['problem']
        if not s.get('robot'):
            return False, 'Robot not connected (start tm_driver)'
        if s['estop']:
            return False, 'The emergency stop is pressed'
        if s['error']:
            return False, 'Robot error %s %s' % (s.get('error_code', ''), s.get('error_text', ''))
        if not s['link']:
            return False, 'The robot controller is not linked'
        if not s['run']:
            return False, "The robot's program is not running"
        if s['pause']:
            return False, "The robot's program is paused"
        if not s['listen']:
            return False, 'The robot is not listening yet'
        if others:
            return False, 'Another program is using the robot (draw %s)' % others[0][1][:40]
        if self.job:
            return True, 'Robot working, speed %d%%' % s['speed']
        if not s['tcp_ok']:
            return False, "Restart the robot's program: its tool is still set to the pen tip"
        return True, 'Robot ready, speed %d%%' % s['speed']

    def speed(self):
        s = self.state.get('speed', 100) if not self.practice else 100
        return max(1, s) / 100.0

    def blocked(self, camera=False):
        """Why the robot cannot be used now, or None."""
        if self.job or self._practice_t0 is not None:
            return 'The robot is busy.'
        if self.plan_proc is not None:
            return 'Wait for the plan to finish.'
        ok, why = self.robot()
        if not ok:
            return why + '.'
        if camera and not self.practice and not self.state.get('camera'):
            return 'The camera is not running (start image_talker).'
        if camera and self.practice:
            return 'Not in practice mode.'
        return None

    def others(self):
        """Other programs that use the robot (looked up about once a second)."""
        if time.monotonic() - self._others_t > 1.0:
            self._others = other_drawings((self.job.proc.pid,) if self.job else ())
            self._others_t = time.monotonic()
        return self._others

    def paper_mtime(self):
        try:
            return os.path.getmtime(P.data_path('paper.json'))
        except OSError:
            return None

    def launch(self, kind, args):
        self._others_t = 0.0                            # look again, now
        why = self.blocked()
        if why:
            self.tell(why, 'error')
            self.refresh()
            return False
        self.measure_due = None
        self.say('\n$ draw %s\n' % ' '.join(args))
        try:
            self.job = Job(kind, args, self.tmp)
        except OSError as exc:
            self.tell('Could not start: %s' % exc, 'error')
            return False
        self.refresh()
        return True

    def quick_calibration(self):
        if self.blocked(camera=True):
            return
        agreed, photo = self.confirm(
            'Calibrate on one sheet?',
            'Mount the pen at the usual reach. Keep a blank A4 sheet still. The arm will map the corners, '
            'test contact at four wrist angles at both 10° and 20°, then measure widths and XY. '
            'Blank probes can repeat up to three times, 0.4 mm lower each time. '
            'If tilt checks fail, verified corner heights still allow upright lettering.\n\n'
            'Is everyone clear of the arm?', 'Calibrate',
            check=('Include a front photo for brush height, width and slope', False))
        if not agreed:
            return
        args = ['quick-cal', '--yes']
        if photo:
            path, _ = QFileDialog.getOpenFileName(
                self, '10 mm black square on left, upright brush tip on right, white background',
                '', 'Photos (*.png *.jpg *.jpeg *.bmp)')
            if not path:
                return
            args += ['--brush-photo', path]
            if not self.confirm('Start brush calibration?', 'The photo should show only the square and exposed '
                                'brush tip at the same scale, with the cutting edge down. The robot will move. '
                                'Is everyone clear?', 'Calibrate'):
                return
        if not self.blocked(camera=True) and self.launch('quick', args):
            self.find_failed = True
            self.tell('Calibrating on one sheet. Leave the paper in place until finished.')

    def map_table(self):
        if not self.sheet or self.blocked(camera=True):
            return
        if self.confirm('Map the table height?', 'Use a blank sheet and verify its yellow outline first. '
                        'The robot will draw up to nine ink ladders across it and photograph them. '
                        'A reliable map replaces the old surface for subsequent drawings. '
                        'Use the same board and paper thickness.\n\nIs everyone clear of the arm?', 'Map table'):
            if not self.blocked(camera=True) and self.launch('surface', ['autocal', '--map-table', '--yes']):
                self.tell('Measuring the surface across the sheet…')

    def calibrate_xy(self):
        if not self.sheet or self.blocked(camera=True):
            return
        if self.confirm('Calibrate pen position?', 'Use a fresh blank sheet. Find it first and check the height and tilt. '
                        'The arm will draw 73 test strokes and photograph them. This takes several minutes. '
                        'A reliable fit updates the pen offset at the current tilt.\n\nIs everyone clear of the arm?', 'Calibrate'):
            if not self.blocked(camera=True) and self.launch('position', ['position-cal', '--yes']):
                self.tell('Measuring pen position at 24 wrist angles…')

    def calibrate_tilt(self):
        if not self.sheet or self.blocked(camera=True):
            return
        if not self.confirm('Calibrate pen tilt?', 'Find the sheet and check pen height first. Leave a blank '
                            '48 × 80 mm area anywhere on the sheet. The arm will look for a clear corner first, '
                            'then try other reachable areas. It will photograph the sheet and draw a thin and a broad '
                            'line at both 10° and 20°. The widest broad line sets the tilt and both widths. '
                            'A tie keeps the current tilt.\n\nIs everyone clear of the arm?', 'Calibrate'):
            return
        args = ['tilt-cal', '--yes', '--press=%.2f' % (P.BROAD_PRESS_MM - self.pen.value())]
        if not self.blocked(camera=True) and self.launch('tilt', args):
            self.tell('Comparing pen tilt at 10° and 20°…')

    def calibrate_width(self):
        if not self.sheet or self.blocked(camera=True):
            return
        if not self.confirm('Calibrate pen width?', 'Check the sheet position and pen height first. Leave a blank '
                            '48 × 40 mm area anywhere on the sheet. The arm will look for a clear corner first, '
                            'then try other reachable areas. It will photograph the sheet, draw two 30 mm lines with a '
                            '90° nib turn between them, then photograph them again.\n\n'
                            'The measured widths will replace the saved widths. Is everyone clear of the arm?', 'Calibrate'):
            return
        args = ['width-cal', '--yes', '--press=%.2f' % (P.BROAD_PRESS_MM - self.pen.value())]
        if not self.blocked(camera=True) and self.launch('width', args):
            self.tell('Measuring thin and broad strokes…')

    def calibrate_height(self):
        if not self.sheet or self.blocked(camera=True):
            return
        if not self.confirm('Calibrate pen height?', 'Use the sheet in the position shown. If it moved, find it again first. '
                            'The arm will photograph the sheet and draw one test strip in ink. '
                            'A successful reading updates the height, preserves any table map, '
                            'and resets the manual adjustment.\n\nIs everyone clear of the arm?', 'Calibrate'):
            return
        if not self.blocked(camera=True) and self.launch('height', ['autocal', '--flat-height', '--keep-map', '--yes']):
            self.tell('Calibrating pen height with one ink ladder…')

    def find_sheet(self):
        if self.blocked(camera=True):
            return
        have = bool(self.sheet)
        r = self.confirm('Find the sheet?', 'The arm will move over the table and take photos.\n\nPut one sheet on the board, '
                         'and take other papers away. Is everyone clear of the arm?', 'Find it',
                         ('Look where the last sheet was', self.find_failed) if have else None)
        ok, last = r if have else (r, False)
        if not ok:
            return
        args = ['autocal', '--no-ladders', '--yes']
        if last:
            args.append('--at=%.0f,%.0f' % tuple(self.sheet['centre_base']))
        self._replan_after = self.plan is not None
        if self.launch('find', args):
            self.find_failed = True
            self.tell('Looking for the sheet…')

    def photograph(self):
        if self.blocked(camera=True):
            return
        if self.confirm('Photograph the sheet?', 'The arm will move over the table. Is everyone clear of it?', 'Take the photo'):
            if self.launch('photo', ['photo', '--yes']):
                self.tell('Taking a photo…')

    def photograph_drawing(self):
        why = self.blocked(camera=True)
        if why or not self.sheet:
            self.tell(why or 'No sheet yet: press Find the sheet.', 'error')
            return
        if self.confirm('Photograph the drawing?', 'The arm will move over the table and take photos. Nothing is drawn yet.\n\n'
                        'The drawing should be the largest ink on the sheet. Is everyone clear of the arm?', 'Photograph it'):
            self.drop_plan()
            if self.launch('look', ['copy', '--look-only', '--yes']):
                self.tell('Photographing the drawing…')

    def gripper(self, close):
        if self.blocked():
            return
        if not close and not self.confirm('Let go of the pen?', 'The gripper opens and the pen holder drops. '
                                          'Hold it first.', 'Let go'):
            return
        if self.launch('gripper', ['close' if close else 'open', '--yes']):
            self.tell('Closing the gripper…' if close else 'Opening the gripper…')

    def lift(self):
        if self.blocked():
            return
        if self.confirm('Lift the pen?', 'The pen moves straight up %d mm from where it is.' % P.PEN_SAFE_DZ, 'Lift it'):
            if self.launch('lift', ['lift', '--yes']):
                self.tell('Lifting the pen…')

    def draw_args(self):
        args = ['turn', 'layout:' + self.plan['name'], '--yes']
        if self.pen_matters() and abs(self.pen.value()) > 1e-6:
            args.append('--press=%.2f' % (P.BROAD_PRESS_MM - self.pen.value()))
        return args

    def why_not_draw(self):
        if self.find_failed and not self.practice:
            return 'Sheet detection failed. Find the sheet again before drawing.'
        why = self.copy_problem()
        if why:
            return why
        if not self.plan:
            return 'Plan the strokes first.'
        if self.paper_mtime() != self.plan['paper_mtime']:
            return 'The sheet was found again since: plan once more.'
        if 'layout' in self.plan:
            try:
                same = os.path.getmtime(self.plan['layout']) == self.plan['layout_mtime']
            except OSError:
                same = False
            if not same:
                return 'The plan was changed by another window: plan once more.'
        return self.blocked()

    def pen_matters(self):
        """Thin lines (pen upright) are drawn at their own height."""
        return not self.plan or any(s['tilt'] for s in self.plan['strokes'])

    def seconds(self):
        return self.plan['seconds'] / self.speed()

    def draw(self):
        why = self.why_not_draw()
        if why:
            self.tell(why, 'error')
            self.refresh()
            return
        if not self.practice:
            text = '%d strokes, %s.\n\n' % (len(self.plan['strokes']), about(self.seconds()))
            if self.plan.get('arcs'):
                text += 'Includes %d native circular arcs.\n' % self.plan['arcs']
            if self.kind == 'copy':
                text += ('•  The blank sheet is on the board, not the one with the drawing\n' if self.where() == 'new' else
                         '•  If the drawing is on a card, take the card away\n')
            if self.pen_matters() and abs(self.pen.value()) > 1e-6:
                text += '•  The pen is set %.1f mm %s than usual\n' % (abs(self.pen.value()),
                                                                     'higher' if self.pen.value() > 0 else 'lower')
            text += ('•  The pen is gripped and its cap is off\n•  The sheet has not moved since it was found\n•  That part of the sheet is empty\n'
                     '•  Everyone is clear of the arm\n•  Someone has a hand on the emergency stop')
            if self.auto.isChecked():
                text += '\n\nWhen it is done, the arm photographs the drawing to measure it.'
            if not self.confirm('Start drawing?', text, 'Draw'):
                return
            why = self.why_not_draw()                  # the dialog may have been open for a while
            if why:
                self.tell(why, 'error')
                return
        self.play_timer.stop()
        self.set_mode('ink')
        if self.practice:
            self._practice_t0 = time.monotonic()
            self.tell('Practice drawing: the robot does not move.')
            self.refresh()
        elif self.launch('draw', self.draw_args()):
            self._draw_s = self.seconds()
            self.keep_record()
            self.tell('The pen is on its way. Press STOP or Esc to stop the arm.')

    def keep_record(self):
        """Remember the plan that is being drawn now, so that the drawing can be measured."""
        self.measure_due = None
        text = self.plan_spec.get('text', '')
        if self.kind == 'letters':
            what, method = ' '.join(text.split()), self.lettering.currentText()
        elif self.kind == 'picture':
            what, method = os.path.splitext(os.path.basename(self.picture))[0], 'Picture'
        else:
            what, method = 'Copy of a drawing', self.copy_style.currentText().split(' (')[0]
        n = sum(not c.isspace() for c in text)
        if self.kind == 'letters' and (self.plan_spec.get('lettering') or '').startswith('glyphs'):
            n = sum(c.isascii() and c.isalpha() for c in text)
        try:
            self.record = records.create(self.plan, self.plan_out, {
                'kind': self.kind, 'what': what, 'method': method, 'letters': n if self.kind == 'letters' else None,
                'size': self.plan_spec.get('height'), 'spec': self.plan_spec, 'estimate': self._draw_s,
                'time_plan': self.plan.get('time_plan'), 'speed': 100 * self.speed(),
                'pen_height': self.pen.value() if self.pen_matters() else None}, self.job.wall)
        except OSError as exc:                         # never stop a drawing for this
            self.record = None
            self.say('This drawing cannot be measured: %s\n' % exc)

    # ---------------------------------------------------------------------------- step 4: measuring
    def to_measure(self):
        """The drawing that can be measured now: the last one, if it was finished."""
        rec = next(iter(self.results.all), None)
        return rec if records.can_measure(rec) else None

    def measure(self):
        rec = self.to_measure()
        if rec is None or self.blocked(camera=True):
            return
        if self.confirm('Photograph and measure?', '%s is measured. The sheet must still be where it was.\n\n'
                        'The arm will move over the table. Is everyone clear of it?' % rec['record']['what'], 'Take the photo'):
            self.photograph_to_measure(rec['path'])

    def photograph_to_measure(self, path):
        if self.launch('measure', ['photo', '--yes']):
            self.measure_rec = path
            self.tell('Photographing the drawing…')

    def start_measuring(self, photo):
        p = QProcess(self)
        p.setProcessEnvironment(qt_env())
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.finished.connect(lambda *_: self.measured(p))
        self.measure_proc = p
        p.start(sys.executable, ['-u', '-m', 'send_script.studio.measure', self.measure_rec, photo])
        self.tell('Measuring…')

    def measured(self, p):
        if p is not self.measure_proc:
            return
        text = bytes(p.readAllStandardOutput()).decode('utf-8', 'replace')
        self.say(text)
        self.measure_proc = None
        p.deleteLater()
        self.results.reload(self.measure_rec)
        if re.search(r'^result ', text, re.M):
            self.tell('Measured.', 'ok')
            self.set_mode('results')
        else:
            m = re.findall(r'^error (.*)', text, re.M)
            self.tell('The drawing could not be measured: %s' % (m[-1] if m else 'look under Show details.'), 'error')
        self.refresh()

    def stop(self):
        self.measure_due = None
        if self._practice_t0 is not None:
            self.practice_end('Practice stopped.')
        elif self.job and self.job.stopping is None:
            self.job.stop()
            self.tell('Stopping the arm…', 'error')
            self.refresh()

    def practice_end(self, text):
        self._practice_t0 = None
        self.view.progress = None
        self.seek.setValue(self.seek.maximum())
        self.view.update()
        self.tell(text, 'ok')
        self.refresh()

    def tick(self):
        now = time.monotonic()
        if self._practice_t0 is not None:
            t = (now - self._practice_t0) / PRACTICE_S
            if t >= 1.0:
                self.practice_end('Practice drawing finished.')
            else:
                self.show_progress(t, 'Practice')
        elif self.job:
            j = self.job
            ended = j.proc.poll()                      # before reading, so the last lines are not missed
            new = j.read()
            if new:
                self.say(new)
            if j.drawing_since is None and 'robot TCP = pen tip' in j.text:
                j.drawing_since = now
                if j.kind == 'draw' and not j.stopping:
                    self.tell('Drawing. Press STOP or Esc to stop the arm.')
            if ended is not None:
                self.job_done(j, ended)
            elif j.stopping and now - j.stopping > STOP_PATIENCE_S:
                self.tell('The arm has not confirmed that it stopped. Press the emergency stop if it is still moving.', 'error')
            elif j.kind == 'draw' and not j.stopping:
                t = 0.0 if j.drawing_since is None else min(0.99, (now - j.drawing_since) / self._draw_s)
                left = self._draw_s * (1 - t) if j.drawing_since else self._draw_s
                self.show_progress(t, about(left) + ' left' if j.drawing_since and t < 0.95 else
                                   'Nearly done' if j.drawing_since else 'Getting ready')
        if self.closing and not self.job:
            self.close()
            return
        if self.measure_due and not self.job:          # the robot needs a moment to be ready again
            path, until = self.measure_due
            why = self.blocked(camera=True)
            if why is None:
                self.measure_due = None
                self.photograph_to_measure(path)
            elif now > until:
                self.measure_due = None
                self.tell('The drawing is done, but was not measured: %s' % why, 'error')
        if now - self._mtime_t > 1.0:                  # the sheet was found again (here or elsewhere)
            self._mtime_t = now
            if self.paper_mtime() != self._mtime:
                self._mtime = self.paper_mtime()
                self.request('sheet')
        self.refresh()

    def show_progress(self, t, text):
        """The estimated position in the drawing, shown in the predicted ink."""
        self.bar.setValue(int(1000 * t))
        self.bar.setFormat(text)
        if self.plan and self.view.ink:
            self.seek.setValue(int(t * self.view.ink.n))

    def job_done(self, j, code):
        self.job = None
        ok = code == 0
        stopped = j.stopping is not None
        why = j.abort_reason()
        if j.kind == 'draw' and self.record:
            try:
                records.finish(self.record, ok)
                self.results.reload(self.record)
                if ok and self.auto.isChecked():
                    self.measure_due = (self.record, time.monotonic() + 20.0)
            except (OSError, ValueError, TypeError) as exc:
                self.say('This drawing cannot be measured: %s\n' % exc)
            self.record = None
        if j.kind == 'draw':
            self.view.progress = None
            self.seek.setValue(self.seek.maximum())
            if ok:
                m = re.search(r'done in (\d+) s', j.text)
                self.tell('Drawn%s. Press Photograph the sheet to see it.' % (' in ' + minutes(float(m.group(1))) if m else ''), 'ok')
            elif stopped:
                self.tell('Stopped. If the pen is still on the paper, press Lift the pen.', 'error')
            else:
                self.tell('The drawing stopped: %s' % why, 'error')
        elif stopped:
            self.tell('Stopped.', 'error')
        elif j.kind == 'quick':
            self.find_failed = not ok
            if ok:
                self.tilt_btn.setText('Calibrate tilt (%.0f°)' % P.saved_pen_tilt())
                self.pen.setValue(0)
                self.changed()
                self.request('sheet')
                result = re.search(r'One-sheet calibration saved: [^\n]+', j.text)
                message = result.group() if result else 'Calibration saved'
                self.tell(message + ' Use Find the sheet after changing paper.',
                          'warn' if 'upright lettering only' in message else 'ok')
            else:
                self.tell('One-sheet calibration failed: %s' % why, 'error')
        elif j.kind in ('position', 'surface'):
            if ok:
                if j.kind == 'surface':
                    self.pen.setValue(0)
                self.changed()
                self.request('sheet')
                msg = 'Table height mapped' if j.kind == 'surface' else 'Pen position calibrated'
                self.tell(msg + '. Find a fresh sheet before drawing.', 'ok')
            else:
                self.tell('Calibration failed: %s' % why, 'error')
        elif j.kind == 'tilt':
            if ok:
                self.tilt_btn.setText('Calibrate tilt (%.0f°)' % P.saved_pen_tilt())
                self.changed()
                self.request('sheet')
                result = re.search(r'Pen tilt saved: [^\n]+', j.text)
                self.tell((result.group() if result else 'Pen tilt saved') + '. Plan the strokes again.', 'ok')
            else:
                self.tell('Pen tilt calibration failed: %s' % why, 'error')
        elif j.kind == 'width':
            if ok:
                self.changed()
                result = re.search(r'Pen widths saved: thin [0-9.]+ mm, broad [0-9.]+ mm', j.text)
                self.tell((result.group() if result else 'Pen widths saved') + '. Plan the strokes again.', 'ok')
            else:
                self.tell('Pen width calibration failed: %s' % why, 'error')
        elif j.kind == 'height':
            if ok:
                self.pen.setValue(0)
                self.drop_plan()
                self.request('sheet')
                result = re.search(r'Pen height saved: Z [-0-9.]+ mm', j.text)
                self.tell((result.group() if result else 'Pen height saved') + '. Plan the strokes again.', 'ok')
            else:
                self.tell('Pen height calibration failed: %s' % why, 'error')
        elif j.kind == 'find':
            m = re.findall(r'(/[^\s()]+/sheet\.jpg)', j.text)
            if m and self.photo_view.load(m[-1]):
                self.set_mode('photo')
            self.find_failed = not ok
            if ok:
                self.tell('Sheet found. Check that the yellow outline follows the edge of your sheet.', 'ok')
                self.replan = self._replan_after
                self.request('sheet')
            else:
                self.tell('I could not find the sheet. Take other papers off the table and try again. (%s)' % why, 'error')
        elif j.kind == 'measure':
            m = re.findall(r'saved (/[^\s{]+)/\{raw', j.text)
            if ok and m:
                if self.photo_view.load(os.path.join(m[-1], 'undistorted.png')) and self.mode() != 'results':
                    self.set_mode('photo')
                self.start_measuring(m[-1])
            else:
                self.tell('The photo did not work: %s' % why, 'error')
        elif j.kind == 'photo':
            m = re.findall(r'saved (/[^\s{]+)/\{raw', j.text)
            if ok and m and self.photo_view.load(os.path.join(m[-1], 'undistorted.png')):
                self.set_mode('photo')
                self.tell('')
            else:
                self.tell('The photo did not work: %s' % why, 'error')
        elif j.kind == 'look':
            m = re.findall(r'copy photographed: (/\S+)', j.text)
            if ok and m:
                self.got_copy(m[-1])
            else:
                self.tell('The drawing could not be photographed: %s' % why, 'error')
        elif not ok:
            self.tell('That did not work: %s' % why, 'error')
        else:
            self.tell({'gripper': 'Done.', 'lift': 'The pen is up.'}.get(j.kind, 'Done.'), 'ok')
        self.refresh()

    # ---------------------------------------------------------------------------- what is on / off
    def refresh(self):
        ok, text = self.robot()
        if self.chip.text() != text:
            self.chip.setText(text)
        kind = 'ok' if ok else 'bad'
        if self.chip.property('kind') != kind:
            self.chip.setProperty('kind', kind)
            self.chip.style().unpolish(self.chip)
            self.chip.style().polish(self.chip)
        busy = self.job is not None or self._practice_t0 is not None
        planning = self.plan_proc is not None
        self.step1.setEnabled(not busy and not planning)
        self.view.locked = busy or planning
        self.place_btn.setEnabled(bool(self.sheet) and (self.draft is not None or self.too_big))
        self.look_btn.setEnabled(bool(self.sheet) and self.blocked(camera=True) is None)
        original = self.original()
        if self.view.original != original:
            self.view.original = original
            self.view.update()
        blocked = self.blocked()
        cam = self.blocked(camera=True)

        if planning:
            self.plan_btn.setText('Cancel')
            self.plan_lbl.setText('%s… %d s' % (self.plan_step, time.monotonic() - self.plan_t0))
        else:
            self.plan_btn.setText('Plan the strokes')
            if self.plan:
                t = '%d strokes, %s at this speed' % (len(self.plan['strokes']), about(self.seconds()))
                if self.plan.get('arcs'):
                    t += '\n%d circular arcs' % self.plan['arcs']
                if 'score' in self.plan:
                    t += '\nPredicted match: %d%%' % round(100 * self.plan['score'])
                self.plan_lbl.setText(t)
            elif self.kind == 'copy':
                self.plan_lbl.setText(self.copy_problem() or '')
            else:
                self.plan_lbl.setText('' if self.sheet else 'Find the sheet first.')
        can_plan = planning or (not busy and bool(self.sheet) and self.draft is not None and not self.copy_problem())
        self.plan_btn.setEnabled(bool(can_plan))

        if self.sheet:
            t = time.localtime(self.sheet['mtime'])
            today = time.strftime('%j %Y', t) == time.strftime('%j %Y')
            status = ('%d height points' % self.sheet['surface_points'] if self.sheet.get('surface_points') else 'Flat height')
            if not self.sheet.get('verified'):
                status += ' · Find the sheet to verify edges'
            self.sheet_lbl.setText(status + '\nLast found %s %s. Find it again if the sheet moved.'
                                   % ('today at' if today else time.strftime('%d %b,', t), time.strftime('%H:%M', t)))
        else:
            self.sheet_lbl.setText('Not found yet.')
        self.quick_btn.setEnabled(cam is None)
        self.find_btn.setEnabled(cam is None)
        can_calibrate = cam is None and bool(self.sheet) and not self.find_failed
        self.surface_btn.setEnabled(can_calibrate)
        self.xy_btn.setEnabled(can_calibrate)
        self.tilt_btn.setEnabled(can_calibrate)
        self.width_btn.setEnabled(can_calibrate)
        self.calibrate_btn.setEnabled(can_calibrate)
        self.photo_btn.setEnabled(cam is None)
        rec = self.to_measure()
        self.measure_btn.setEnabled(rec is not None and cam is None and self.measure_proc is None)
        if self.measure_proc is not None:
            self.measure_lbl.setText('Measuring…')
        elif rec is None:
            self.measure_lbl.setText('Nothing to measure: the last drawing was not finished.' if self.results.all else
                                     'Draw something first.')
        elif rec['reports']:
            v = rec['reports'][-1][1]['values']
            quality = records.show('similarity', v['similarity']) + ' ink overlap'
            if v.get('centreline') is not None:
                quality += ', ' + records.show('centreline', v['centreline']) + ' centreline within 1 mm'
            self.measure_lbl.setText('%s · %s · %s' % (rec['record']['what'], quality, records.show('time_draw', v['time_draw'])))
        else:
            self.measure_lbl.setText('%s, drawn at %s: not measured yet' % (
                rec['record']['what'], time.strftime('%H:%M', time.localtime(rec['record']['started']))))
        for b in (self.lift_btn, self.grip_btn, self.open_btn):
            b.setEnabled(blocked is None and not self.practice)
        why = self.why_not_draw()
        self.draw_btn.setEnabled(why is None)
        self.pen.setEnabled(not busy and self.pen_matters())
        stopping = bool(self.job and self.job.stopping)
        self.stop_btn.setEnabled(busy and not stopping)
        self.stop_btn.setText('Stopping…' if stopping else 'STOP')
        self.why.setText('' if busy or why is None else why)
        self.why.setVisible(bool(self.why.text()))
        drawing = self._practice_t0 is not None or bool(self.job and self.job.kind == 'draw')
        self.bar.setVisible(drawing)

        pics = (self.plan or {}).get('pictures', {})
        for k in ('strokes', 'ink'):
            self.mode_btn[k].setEnabled(bool(self.plan))
        self.mode_btn['match'].setEnabled('match' in pics)
        self.mode_btn['letters'].setEnabled(not self.plan or 'letters' in pics or self.draft is not None)
        self.mode_btn['photo'].setEnabled(self.photo_view.pm is not None)
        mode = self.mode()
        self.zoom_btn.setEnabled(mode not in ('photo', 'results') and bool(self.plan or self.draft))
        self.play_box.setVisible(mode == 'ink' and bool(self.plan))
        self.play_btn.setEnabled(not drawing)
        self.seek.setEnabled(not drawing)
        self.play_btn.setText('Pause' if self.play_timer.isActive() else 'Play')
        cap = ''
        if mode == 'letters' and not self.plan and self.draft:
            cap = 'Drag it to move it. The arm may not reach the grey part of the sheet.'
        elif mode == 'strokes' and self.plan:
            cap = 'Each colour is one stroke. The dot is where it starts.'
        elif mode == 'ink':
            cap = ('This is an estimate of how far the pen is, not a live view.' if drawing else
                   'What the pen should leave on the paper. The red bar is the pen tip.')
        elif mode == 'match' and 'score' in (self.plan or {}):
            cap = ('Grey: as planned. Orange: missed. Blue: spilled. Lines are first adjusted to widths the pen can draw: '
                   '%d%% match with those, %d%% with the original.'
                   % (round(100 * self.plan['score']), round(100 * self.plan['score_original'])))
        self.caption.setText(cap)

    # ---------------------------------------------------------------------------- closing
    def closeEvent(self, e):
        if self.job:
            if self.job.stopping is None:
                if not self.confirm('Stop the robot and quit?', 'The robot is still working.', 'Stop and quit'):
                    e.ignore()
                    return
                if self.job:
                    self.stop()
            if self.job and not (self.job.stopping and time.monotonic() - self.job.stopping > STOP_PATIENCE_S):   # close once the arm has really stopped
                self.closing = True
                e.ignore()
                return
        self.closing = True
        self.timer.stop()
        self.play_timer.stop()
        self.cancel_plan()
        if self.measure_proc is not None:
            p, self.measure_proc = self.measure_proc, None
            p.waitForFinished(8000)
            p.kill()
        for p in (self.worker, self.watcher):
            p.blockSignals(True)
            p.terminate()
            if not p.waitForFinished(1500):
                p.kill()
                p.waitForFinished(1000)
        shutil.rmtree(self.tmp, ignore_errors=True)
        e.accept()


def main():
    practice = '--practice' in sys.argv[1:]
    if 'cv2' in sys.modules:
        raise SystemExit('cv2 is loaded in the window program: Qt would crash')
    os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH', None)
    app = QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    app.setFont(QFont('Ubuntu', 10))
    w = Window(practice)
    signal.signal(signal.SIGINT, lambda *_: w.close())     # Ctrl-C in the terminal = closing the window
    w.show()
    return app.exec_()
