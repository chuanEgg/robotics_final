"""The Results view: how well each drawing came out. No cv2 here (see __init__)."""
import os
import time

from PyQt5.QtCore import QRectF, Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (QAbstractItemView, QButtonGroup, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import records

PICTURES = (('match', 'Match', 'Grey: as it should be. Orange: missed. Blue: ink outside the letters.'),
            ('strokes', 'Strokes', 'Each planned stroke by how well it was drawn. Grey: 60% or better. Yellow: 40–60%. '
                                   'Red: under 40%. Black outline: the real ink.'),
            ('paper', 'Photo', 'The photo, straightened and lined up with the plan.'))
COLUMNS = (('similarity', 'Similarity'), ('stroke_similarity', 'Stroke similarity'), ('time_draw', 'Time'),
           ('strokes', 'Strokes'), ('width_error', 'Width error'), ('ink_ratio', 'Ink'), ('offset', 'Off by'))


class Picture(QWidget):
    def __init__(self):
        super().__init__()
        self.pm = None
        self.setMinimumSize(200, 110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def load(self, path):
        img = QImage(path) if path else QImage()
        self.pm = None if img.isNull() else QPixmap.fromImage(img)
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.white)
        if self.pm is None:
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        s = min(self.width() / self.pm.width(), self.height() / self.pm.height())
        w, h = round(self.pm.width() * s), round(self.pm.height() * s)
        pm = self.pm.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        p.drawPixmap(QRectF((self.width() - pm.width()) / 2, (self.height() - pm.height()) / 2, pm.width(), pm.height()),
                     pm, QRectF(pm.rect()))


def same(a, b):
    return all(a['record'].get(k) == b['record'].get(k) for k in ('what', 'method', 'size'))


class ResultsView(QWidget):
    def __init__(self):
        super().__init__()
        self.all, self.shown, self.picture = [], None, 'match'
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(6)
        self.title = QLabel()
        self.title.setObjectName('step')
        self.title.setWordWrap(True)
        page.addWidget(self.title)
        row = QHBoxLayout()
        row.setSpacing(28)
        self.big = {}
        for key, text in (('similarity', 'area overlap (IoU)'), ('centreline', 'centreline within 1 mm'),
                          ('time_draw', 'drawing time'), ('strokes', 'strokes')):
            col = QVBoxLayout()
            col.setSpacing(0)
            number, name = QLabel('–'), QLabel(text)
            number.setObjectName('number')
            name.setObjectName('soft')
            tip = next(v[5] for v in records.VALUES if v[0] == key)
            number.setToolTip(tip)
            name.setToolTip(tip)
            col.addWidget(number)
            col.addWidget(name)
            row.addLayout(col)
            self.big[key] = (number, name)
        row.addStretch(1)
        page.addLayout(row)
        self.again = QLabel()
        self.again.setObjectName('soft')
        self.again.setWordWrap(True)
        page.addWidget(self.again)
        self.warn = QLabel()
        self.warn.setObjectName('warn')
        self.warn.setWordWrap(True)
        page.addWidget(self.warn)

        mid = QHBoxLayout()
        page.addLayout(mid, 3)
        left = QVBoxLayout()
        mid.addLayout(left, 3)
        row = QHBoxLayout()
        group = QButtonGroup(self)
        self.buttons = {}
        for key, text, _ in PICTURES:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, k=key: self.show_picture(k))
            group.addButton(b)
            row.addWidget(b)
            self.buttons[key] = b
        self.buttons['match'].setChecked(True)
        row.addStretch(1)
        left.addLayout(row)
        self.pic = Picture()
        left.addWidget(self.pic, 1)
        self.legend = QLabel()
        self.legend.setObjectName('soft')
        self.legend.setWordWrap(True)
        left.addWidget(self.legend)
        self.details = QTreeWidget()
        self.details.setColumnCount(2)
        self.details.setHeaderHidden(True)
        self.details.setRootIsDecorated(False)
        self.details.setFocusPolicy(Qt.NoFocus)
        self.details.setSelectionMode(QAbstractItemView.NoSelection)
        self.details.setIndentation(10)
        self.details.setMinimumWidth(300)
        mid.addWidget(self.details, 2)

        self.table = QTableWidget()
        head = ['Drawn', 'What', 'Method'] + [t for _, t in COLUMNS]
        self.table.setColumnCount(len(head))
        self.table.setHorizontalHeaderLabels(head)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setMinimumHeight(90)
        self.table.itemSelectionChanged.connect(self.picked)
        page.addWidget(self.table, 2)
        row = QHBoxLayout()
        row.addStretch(1)
        b = QPushButton('Open as a spreadsheet')
        b.setAutoDefault(False)
        b.clicked.connect(lambda _=False: self.spreadsheet())
        self.sheet_btn = b
        row.addWidget(b)
        page.addLayout(row)
        self.reload()

    # -- what is shown ---------------------------------------------------------------------
    def reload(self, path=None):
        """Read all results again and show the drawing `path` (default: the newest measured one)."""
        self.all = records.records()
        keep = path or (self.shown and self.shown['path'])
        rec = next((r for r in self.all if r['path'] == keep), None) or next((r for r in self.all if r['reports']), None) \
            or (self.all[0] if self.all else None)
        t = self.table
        t.blockSignals(True)
        t.setRowCount(len(self.all))
        for i, r in enumerate(self.all):
            q = r['record']
            rep = r['reports'][-1][1]['values'] if r['reports'] else None
            cells = [time.strftime('%d %b %H:%M', time.localtime(q['started'])), q['what'], q['method']]
            if rep:
                cells += [self.strokes(rep) if k == 'strokes' else records.show(k, rep[k]) for k, _ in COLUMNS]
            else:
                state = 'not measured' if q.get('ok') else 'stopped' if q.get('ok') is False else 'not finished'
                cells += [state] + [''] * (len(COLUMNS) - 1)
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c >= 3 and rep:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(i, c, it)
            if rec is r:
                t.selectRow(i)
        t.blockSignals(False)
        self.sheet_btn.setEnabled(any(r['reports'] for r in self.all))
        self.show_record(rec)

    @staticmethod
    def strokes(v):
        n = v.get('strokes_drawn')
        return '%d' % v['strokes'] if n is None or n == v['strokes'] else '%d of %d' % (n, v['strokes'])

    def picked(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.show_record(self.all[rows[0].row()])

    def show_record(self, rec):
        self.shown = rec
        rep = rec['reports'][-1] if rec and rec['reports'] else None
        v = rep[1]['values'] if rep else {}
        if rec is None:
            self.title.setText('Nothing measured yet. Draw something, then press Photograph and measure.')
        else:
            q = rec['record']
            size = ', %.0f mm high' % q['size'] if q.get('size') else ''
            self.title.setText('%s   (%s%s)' % (q['what'], q['method'], size)
                               + ('' if rep else '   Not measured.'))
        for key, (number, _) in self.big.items():
            number.setText('–' if v.get(key) is None else self.strokes(v) if key == 'strokes' else records.show(key, v[key]))
        done = [r['reports'][-1][1]['values']['similarity'] for r in self.all if rec and r['reports'] and same(r, rec)]
        self.again.setText('Drawn and measured %d times: similarity %.0f%% on average, from %.0f%% to %.0f%%.'
                           % (len(done), 100 * sum(done) / len(done), 100 * min(done), 100 * max(done)) if len(done) > 1 else '')
        self.again.setVisible(bool(self.again.text()))
        self.warn.setText('\n'.join(rep[1]['warnings']) if rep else '')
        self.warn.setVisible(bool(self.warn.text()))
        self.details.clear()
        group = None
        for key, name, _, _, g, tip in records.VALUES:
            if v.get(key) is None:
                continue
            if group is None or group.text(0) != g:
                group = QTreeWidgetItem(self.details, [g, ''])
                f = group.font(0)
                f.setBold(True)
                group.setFont(0, f)
            it = QTreeWidgetItem(group, [name, records.show(key, v[key])])
            it.setTextAlignment(1, Qt.AlignRight)
            it.setToolTip(0, tip)
            it.setToolTip(1, tip)
        self.details.expandAll()
        h = self.details.header()
        h.setStretchLastSection(False)
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        h.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        for b in self.buttons.values():
            b.setEnabled(bool(rep))
        self.show_picture(self.picture)

    def show_picture(self, key):
        self.picture = key
        rep = self.shown['reports'][-1] if self.shown and self.shown['reports'] else None
        self.pic.load(os.path.join(rep[0], key + '.png') if rep else None)
        self.legend.setText(next(t for k, _, t in PICTURES if k == key) if rep else '')

    def spreadsheet(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(records.write_csv()))
