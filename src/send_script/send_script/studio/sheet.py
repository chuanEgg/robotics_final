"""The sheet of paper in the window: where the drawing goes, its strokes, its ink. No cv2 here (see __init__)."""
import math

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF, QTransform
from PyQt5.QtWidgets import QSizePolicy, QWidget

INK, RED, LAPIS = QColor('#17140f'), QColor('#d3222e'), QColor('#1b3f94')
TABLE, LINE, SOFT = QColor('#dedbd5'), QColor('#b9b5ad'), QColor('#6b675f')
STROKES = ['#c4202b', '#1b3f94', '#1d7f3c', '#b3600a', '#7a2a96', '#0b7c8c', '#a3195b', '#5b6b0c']
ANIM_PPM = 6.0                  # px per mm of the ink being drawn
STEP_MM = 0.3                   # the nib is stamped this often along a stroke


class Ink:
    """The plan's ink, drawn bit by bit: at(i) = the first i of n stamps."""

    def __init__(self, plan):
        self.plan = plan
        self.box = plan['box']
        self.stamps, self.stroke_of = [], []
        for k, s in enumerate(plan['strokes']):
            p, n = s['pts'], s['nibs']
            for j in range(max(1, len(p) - 1)):
                a, b = p[j], p[min(j + 1, len(p) - 1)]
                na, nb = n[j], n[min(j + 1, len(p) - 1)]
                m = max(1, math.ceil(max(math.dist(a, b) / STEP_MM, abs(nb - na) / 2.0)))
                for i in range(0 if j == 0 else 1, m + 1):
                    t = i / m
                    self.stamps.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                                        na + t * (nb - na), s['tilt'] == 0.0))
                    self.stroke_of.append(k)
        self.n = len(self.stamps)
        W = max(1, int(round((self.box[2] - self.box[0]) * ANIM_PPM)))
        H = max(1, int(round((self.box[3] - self.box[1]) * ANIM_PPM)))
        self.img = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
        self.img.fill(Qt.transparent)
        self.done = 0

    def nib(self, i):
        """The mark of stamp i: (centre, QPolygonF in mm)."""
        u, v, nib, thin = self.stamps[i]
        if thin:
            r = self.plan['dot'] / 2
            q = [QPointF(u + r * math.cos(a * math.pi / 8), v + r * math.sin(a * math.pi / 8)) for a in range(16)]
        else:
            L, T = self.plan['mark']
            a = math.radians(nib)
            ax, ay = math.cos(a) * T / 2, math.sin(a) * T / 2          # the thin side, along the nib axis
            px, py = -math.sin(a) * L / 2, math.cos(a) * L / 2         # the long side, across it
            q = [QPointF(u + s * ax + t * px, v + s * ay + t * py) for s, t in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        return QPolygonF(q)

    def at(self, i):
        i = max(0, min(self.n, i))
        if i < self.done:
            self.img.fill(Qt.transparent)
            self.done = 0
        if i > self.done:
            p = QPainter(self.img)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(INK)
            p.setTransform(QTransform(ANIM_PPM, 0, 0, -ANIM_PPM, -self.box[0] * ANIM_PPM, self.box[3] * ANIM_PPM))
            for k in range(self.done, i):
                p.drawPolygon(self.nib(k))
            p.end()
            self.done = i
        return self.img


class SheetView(QWidget):
    moved = pyqtSignal(float, float)           # the drawing was dragged by (du, dv) mm

    def __init__(self):
        super().__init__()
        self.sheet = self.draft = self.plan = self.ink = None
        self.original = None                   # corners (paper mm) of a drawing being copied on this sheet
        self.mode, self.close_up, self.locked = 'letters', False, False
        self.progress = None                   # stamps drawn; None = the finished ink
        self.hint = ''
        self._pix, self._drag, self._shift = {}, None, (0.0, 0.0)
        self._reach_img = None
        self.setMinimumSize(300, 140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def sizeHint(self):
        return QSize(860, 600)

    # -- what is shown --------------------------------------------------------------------
    def set_sheet(self, sheet):
        self.sheet = sheet
        self._reach_img = None
        if sheet:
            g = sheet['reach']
            img = QImage(len(g[0]), len(g), QImage.Format_ARGB32)
            for j, row in enumerate(g):
                for i, ok in enumerate(row):
                    img.setPixel(i, len(g) - 1 - j, 0 if ok else 0xff000000)
            self._reach_img = img
        self.update()

    def set_draft(self, draft):
        self.draft = draft
        self._pix.clear()
        self.update()

    def set_plan(self, plan):
        self.plan = plan
        self.ink = Ink(plan) if plan else None
        self.progress = None
        self._pix.clear()
        self.update()

    def current(self):
        return self.plan or self.draft

    def pix(self, path):
        if path not in self._pix:
            img = QImage(path)                  # through QImage: never a stale pixmap of a rewritten file
            self._pix[path] = QPixmap.fromImage(img)
        return self._pix[path]

    # -- mm <-> screen ---------------------------------------------------------------------
    def view(self):
        """(px per mm, x of u = 0, y of v = 0)."""
        cur = self.current()
        if self.close_up and cur:
            u0, v0, u1, v1 = cur['box']
        elif self.sheet:
            u0, v0, u1, v1 = -12.0, -12.0, self.sheet['width'] + 12.0, self.sheet['height'] + 12.0
        elif cur:
            u0, v0, u1, v1 = cur['box']
        else:
            u0, v0, u1, v1 = 0.0, 0.0, 297.0, 210.0
        m = 14
        s = min((self.width() - 2 * m) / (u1 - u0), (self.height() - 2 * m) / (v1 - v0))
        s = max(s, 0.05)
        return (s, self.width() / 2 - s * (u0 + u1) / 2, self.height() / 2 + s * (v0 + v1) / 2)

    def rect(self, box):
        s, ox, oy = self.view()
        return QRectF(ox + s * box[0], oy - s * box[3], s * (box[2] - box[0]), s * (box[3] - box[1]))

    # -- painting --------------------------------------------------------------------------
    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        p.fillRect(self.rect_all(), QColor('white') if self.close_up and self.current() else TABLE)
        s, ox, oy = self.view()
        to = lambda q: QPointF(ox + s * q[0], oy - s * q[1])
        sh = self.sheet
        whole = not (self.close_up and self.current())
        if whole:
            W, H = (sh['width'], sh['height']) if sh else (297.0, 210.0)
            corners = (sh or {}).get('corners') or [(-10, -10), (W + 10, -10), (W + 10, H + 10), (-10, H + 10)]
            if not sh:
                corners = [(0, 0), (W, 0), (W, H), (0, H)]
            p.setPen(QPen(LINE, 1))
            p.setBrush(QColor('white'))
            p.drawPolygon(QPolygonF([to(q) for q in corners]))
            if sh and self._reach_img is not None:
                g = sh['grid']
                r = self.rect((0.0, 0.0, g * self._reach_img.width(), g * self._reach_img.height()))
                p.save()
                p.setClipRect(self.rect((0.0, 0.0, W, H)))
                mask = QPixmap.fromImage(self._reach_img)
                p.setOpacity(0.10)
                p.setRenderHint(QPainter.SmoothPixmapTransform, False)
                p.drawPixmap(r, mask, QRectF(mask.rect()))
                p.restore()
            if sh:
                p.setPen(QPen(LINE, 1, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawRect(self.rect((0.0, 0.0, W, H)))
        if whole and self.original:
            p.setPen(QPen(LAPIS, 1.5, Qt.DashLine))
            p.setBrush(QColor(27, 63, 148, 18))
            q = QPolygonF([to(a) for a in self.original])
            p.drawPolygon(q)
            p.setPen(LAPIS)
            p.drawText(q.boundingRect().adjusted(4, 2, 0, 0), Qt.AlignLeft | Qt.AlignTop, 'the drawing')
        cur = self.current()
        if cur:
            p.save()
            p.translate(self._shift[0] * s, -self._shift[1] * s)
            self.paint_drawing(p, cur, s, to)
            p.restore()
        text = '' if cur else self.hint
        if not sh and not text:
            text = 'No sheet yet. Press "Find the sheet".'
        if text:
            p.setPen(SOFT)
            f = QFont(self.font())
            f.setPointSize(13)
            p.setFont(f)
            p.drawText(QRectF(self.rect_all()).adjusted(20, 20, -20, -20), Qt.AlignCenter | Qt.TextWordWrap, text)
        p.end()

    def rect_all(self):
        return QRectF(0, 0, self.width(), self.height()).toRect()

    def paint_drawing(self, p, cur, s, to):
        pics = cur.get('pictures', {})
        mode = self.mode
        if not self.plan or mode == 'letters':
            path = pics.get('letters') or (self.draft or {}).get('picture')
            box = cur['box'] if pics.get('letters') else (self.draft or {}).get('box')
            if path and box:
                p.drawPixmap(self.rect(box), self.pix(path), QRectF(self.pix(path).rect()))
            return
        if mode == 'strokes':
            if pics.get('target'):
                p.drawPixmap(self.rect(cur['box']), self.pix(pics['target']), QRectF(self.pix(pics['target']).rect()))
            f = QFont(self.font())
            f.setPointSizeF(max(8.0, min(12.0, 2.6 * s)))
            f.setBold(True)
            p.setFont(f)
            labels = []
            for k, st in enumerate(cur['strokes']):
                col = QColor(STROKES[k % len(STROKES)])
                q = QPolygonF([to(a) for a in st['pts']])
                p.setPen(QPen(col, max(2.0, 0.6 * s), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setBrush(Qt.NoBrush)
                p.drawPolyline(q)
                p.setBrush(QBrush(col))
                p.setPen(Qt.NoPen)
                p.drawEllipse(q[0], max(3.0, 0.8 * s), max(3.0, 0.8 * s))
                labels.append((QPointF(q[0]), str(k + 1), col))      # a copy: q[0] points into q
            if s > 3.4:                        # zoomed in: there is room for numbers
                for pt, text, col in labels:
                    for d, c in ((1.5, QColor('white')), (0, col)):
                        p.setPen(c)
                        for dx, dy in ((-d, 0), (d, 0), (0, -d), (0, d)) if d else ((0, 0),):
                            p.drawText(pt + QPointF(s + dx, -s + dy), text)
            return
        if mode == 'match' and pics.get('match'):
            p.drawPixmap(self.rect(cur['box']), self.pix(pics['match']), QRectF(self.pix(pics['match']).rect()))
            return
        # the predicted ink, whole or as it is being drawn
        if self.progress is None:
            p.drawPixmap(self.rect(cur['box']), self.pix(pics['ink']), QRectF(self.pix(pics['ink']).rect()))
            return
        p.setOpacity(0.13)
        p.drawPixmap(self.rect(cur['box']), self.pix(pics['ink']), QRectF(self.pix(pics['ink']).rect()))
        p.setOpacity(1.0)
        img = self.ink.at(self.progress)
        p.drawImage(self.rect(cur['box']), img, QRectF(img.rect()))
        if 0 < self.progress < self.ink.n:
            q = self.ink.nib(self.progress - 1)
            p.setPen(QPen(QColor('white'), 1.5))
            p.setBrush(RED)
            p.drawPolygon(QPolygonF([to((a.x(), a.y())) for a in q]))

    # -- dragging --------------------------------------------------------------------------
    def can_drag(self, pos):
        cur = self.current()
        return bool(cur and self.sheet and not self.locked and self.rect(cur['box']).contains(QPointF(pos)))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.can_drag(e.pos()):
            self._drag = e.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            s = self.view()[0]
            self._shift = ((e.x() - self._drag.x()) / s, -(e.y() - self._drag.y()) / s)
            self.update()
        else:
            self.setCursor(Qt.OpenHandCursor if self.can_drag(e.pos()) else Qt.ArrowCursor)

    def mouseReleaseEvent(self, e):
        if self._drag is None or e.button() != Qt.LeftButton:
            return
        (du, dv), self._drag, self._shift = self._shift, None, (0.0, 0.0)
        self.setCursor(Qt.OpenHandCursor)
        self.update()
        if math.hypot(du, dv) > 0.3:
            self.moved.emit(du, dv)


class PhotoView(QWidget):
    """The last photo, upright (the wrist camera sees the sheet turned by 90 degrees)."""

    def __init__(self):
        super().__init__()
        self.pm = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def load(self, path):
        img = QImage(path)
        self.pm = None if img.isNull() else QPixmap.fromImage(img).transformed(QTransform().rotate(90))
        self.update()
        return self.pm is not None

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor('#1c1b19'))
        if self.pm is None:
            p.setPen(QColor('#d8d4cc'))
            p.drawText(self.rect(), Qt.AlignCenter, 'No photo yet.')
            return
        s = min(self.width() / self.pm.width(), self.height() / self.pm.height())
        w, h = self.pm.width() * s, self.pm.height() * s
        p.drawPixmap(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), self.pm, QRectF(self.pm.rect()))
