#!/usr/bin/env python3
"""Text layout UI for the drawing robot.

    ros2 run send_script draw_ui [NAME]

Type words, pick a font (any TrueType / OpenType font on the machine, or one
added with "Add font file..."), and place / turn / size them on the calibrated
sheet (data/paper.json). The layout is saved as data/layouts/NAME.json and
drawn with the same planner as everything else:

    ros2 run send_script draw preview layout:NAME      (the UI's "Check plan")
    ros2 run send_script draw run layout:NAME --yes    (the UI's "DRAW")

Mouse on the sheet: click a text to select it, drag to move, drag the round
handle to turn (5 deg steps; hold Shift for free), drag the square handle or
use the wheel to resize. Arrow keys nudge 1 mm (Shift: 10 mm), Delete removes.
"""
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np

from . import drawing as D
from . import fonts as F
from . import params as P
from . import task

STYLE_LABELS = {'faithful': 'Nib-faithful', 'centerline': 'Centre line', 'outline': 'Outline'}
GHOST = '#9ab8d8'
INK = '#111111'
SEL = '#1f5fd6'
BAD = '#d62f1f'


def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _inside_quad(q, p):
    s = [np.cross(q[(i + 1) % 4] - q[i], p - q[i]) for i in range(4)]
    return all(v >= 0 for v in s) or all(v <= 0 for v in s)


class App:
    def __init__(self, root, name=None):
        self.root = root
        self.fonts = F.list_fonts()
        self.font_keys = {lab: k for lab, k in self.fonts}
        self.items = []
        self.sel = None
        self.view_rot = 0
        self.proc = None
        self.proc_kind = None
        self.q = queue.Queue()
        self._loading = False
        self._redraw_job = None
        self._fit_busy, self._fit_wanted = False, None     # background nibfit (faithful_of)
        self._drag = None
        self._last_preview = None
        self.load_paper()
        self._build()
        if name and os.path.isfile(F.layout_path(name)):
            self.open_layout(F.layout_path(name))
        else:
            self.name_var.set(name or 'my_text')
            self.add_item('hello')
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------ paper
    def load_paper(self):
        p = D.Paper.load()
        self.paper = p if p is not None else D.Paper.default()
        self.paper_note = ('paper.json: %.0f x %.0f mm drawing area' % (self.paper.width, self.paper.height)
                           if p is not None else 'NO data/paper.json: placeholder sheet (calibrate first)')
        W, H = self.paper.width, self.paper.height
        sc = self.paper.d.get('sheet_corners_base')
        self.sheet_uv = self.paper.to_paper(np.array(sc, float)) if sc else None
        # unreachable cells (pen vertical: the tip is under the TCP)
        step = 5.0
        self.unreach = []
        if not self.paper.fake:
            for u in np.arange(0, W, step):
                for v in np.arange(0, H, step):
                    x, y = self.paper.to_base([u + step / 2, v + step / 2])
                    if not task.reachable(x, y)[0]:
                        self.unreach.append((u, v, min(u + step, W), min(v + step, H)))
        base_uv = self.paper.to_paper(np.zeros(2))
        d = base_uv - [W / 2, H / 2]
        self.robot_dir = d / max(np.hypot(*d), 1e-9)

    # ------------------------------------------------------------------ widgets
    def _build(self):
        r = self.root
        r.title('Robot pen - text layout')
        r.geometry('1500x1000')
        try:
            r.attributes('-zoomed', True)               # maximised (X11)
        except tk.TclError:
            pass
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        style.configure('Draw.TButton', foreground='white', background='#2e7d32', font=('TkDefaultFont', 10, 'bold'))
        style.map('Draw.TButton', background=[('disabled', '#9e9e9e'), ('active', '#388e3c')])
        style.configure('Stop.TButton', foreground='white', background='#c62828', font=('TkDefaultFont', 10, 'bold'))
        style.map('Stop.TButton', background=[('disabled', '#9e9e9e'), ('active', '#d32f2f')])

        pw = ttk.PanedWindow(r, orient='horizontal')
        pw.pack(fill='both', expand=True)
        left = ttk.Frame(pw)
        right = ttk.Frame(pw, padding=6)
        pw.add(left, weight=3)
        pw.add(right, weight=1)

        # --- canvas + status
        bar = ttk.Frame(left)
        bar.pack(fill='x')
        ttk.Button(bar, text='Rotate view 90°', command=self.rotate_view).pack(side='left', padx=2, pady=2)
        ttk.Button(bar, text='Reload paper.json', command=self.reload_paper).pack(side='left', padx=2)
        self.ink_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text='Simulate nib ink', variable=self.ink_var, command=self.redraw).pack(side='left', padx=8)
        self.paper_lbl = ttk.Label(bar, text=self.paper_note, foreground='#555')
        self.paper_lbl.pack(side='left', padx=10)
        self.cv = tk.Canvas(left, bg='#d9d9d9', highlightthickness=0)
        self.cv.pack(fill='both', expand=True)
        self.status = ttk.Label(left, text='', anchor='w', padding=(6, 3))
        self.status.pack(fill='x')
        self.cv.bind('<Configure>', lambda e: self.redraw())
        self.cv.bind('<ButtonPress-1>', self.on_press)
        self.cv.bind('<B1-Motion>', self.on_drag)
        self.cv.bind('<ButtonRelease-1>', self.on_release)
        self.cv.bind('<Button-4>', lambda e: self.on_wheel(e, 1))
        self.cv.bind('<Button-5>', lambda e: self.on_wheel(e, -1))
        self.cv.bind('<MouseWheel>', lambda e: self.on_wheel(e, 1 if e.delta > 0 else -1))
        for key, d in (('Left', (-1, 0)), ('Right', (1, 0)), ('Up', (0, 1)), ('Down', (0, -1))):
            self.cv.bind('<%s>' % key, lambda e, d=d: self.nudge(d, 1.0))
            self.cv.bind('<Shift-%s>' % key, lambda e, d=d: self.nudge(d, 10.0))
        self.cv.bind('<Delete>', lambda e: self.delete_item())

        # --- items
        f = ttk.LabelFrame(right, text='Text items', padding=4)
        f.pack(fill='x')
        b = ttk.Frame(f)
        b.pack(side='right', fill='y', padx=(4, 0))
        ttk.Button(b, text='+ Add', command=lambda: self.add_item('text')).pack(fill='x')
        ttk.Button(b, text='Duplicate', command=self.dup_item).pack(fill='x', pady=2)
        ttk.Button(b, text='Delete', command=self.delete_item).pack(fill='x')
        self.lst = tk.Listbox(f, height=4, exportselection=False)
        self.lst.pack(side='left', fill='both', expand=True)
        self.lst.bind('<<ListboxSelect>>', self.on_list)

        # --- selected item
        f = ttk.LabelFrame(right, text='Selected text', padding=4)
        f.pack(fill='x', pady=6)
        self.txt = tk.Text(f, height=2, width=34, font=('TkDefaultFont', 12), undo=True)
        self.txt.pack(fill='x')
        self.txt.bind('<<Modified>>', self.on_text)
        self.missing_lbl = ttk.Label(f, text='', foreground=BAD)
        self.missing_lbl.pack(anchor='w')

        g = ttk.Frame(f)
        g.pack(fill='x')
        g.columnconfigure(1, weight=1)
        row = 0
        ttk.Label(g, text='Font').grid(row=row, column=0, sticky='w')
        self.font_var = tk.StringVar()
        self.font_cb = ttk.Combobox(g, textvariable=self.font_var, values=[l for l, _ in self.fonts], height=25)
        self.font_cb.grid(row=row, column=1, sticky='ew', pady=2)
        ttk.Button(g, text='+ file', width=6, command=self.add_font_file).grid(row=row, column=2, sticky='w', padx=2)
        self.font_cb.bind('<<ComboboxSelected>>', self.on_font)
        self.font_cb.bind('<KeyRelease>', self.on_font_type)
        self.font_cb.bind('<Return>', self.on_font)
        row += 1
        ttk.Label(g, text='Style').grid(row=row, column=0, sticky='w')
        self.style_var = tk.StringVar(value='faithful')
        sf = ttk.Frame(g)
        sf.grid(row=row, column=1, columnspan=2, sticky='w')
        self.style_btns = [ttk.Radiobutton(sf, text=STYLE_LABELS[s], value=s, variable=self.style_var,
                                           command=self.on_field) for s in F.STYLES]
        for w in self.style_btns:
            w.pack(side='left', padx=(0, 6))
        row += 1

        self.vars = {}

        def spin(label, key, lo, hi, inc, unit='', fmt='%.1f'):
            nonlocal row
            ttk.Label(g, text=label).grid(row=row, column=0, sticky='w')
            v = tk.StringVar()
            s = ttk.Spinbox(g, from_=lo, to=hi, increment=inc, textvariable=v, width=8, format=fmt,
                            command=self.on_field)
            s.grid(row=row, column=1, sticky='w', pady=1)
            s.bind('<Return>', lambda e: self.on_field())
            s.bind('<FocusOut>', lambda e: self.on_field())
            ttk.Label(g, text=unit, foreground='#666').grid(row=row, column=2, sticky='w')
            self.vars[key] = v
            row += 1
            return s
        spin('Letter height', 'size_mm', 3, 200, 1, 'mm (capitals)')
        spin('Rotation (deg)', 'rotate', -180, 180, 5, '', '%.0f')
        rb = ttk.Frame(g)
        rb.grid(row=row - 1, column=2, sticky='w')
        for t, d in (('+90', 90), ('-90', -90), ('0', None)):
            ttk.Button(rb, text=t, width=3, command=lambda d=d: self.turn(d)).pack(side='left', padx=1)
        spin('Position u', 'u', -50, 400, 1, 'mm (o→x)')
        spin('Position v', 'v', -50, 400, 1, 'mm (o→y)')
        spin('Letter spacing', 'spacing', -0.3, 2, 0.02, '× height', '%.2f')
        spin('Line spacing', 'line_gap', 0.5, 3, 0.05, '× normal', '%.2f')
        ttk.Label(g, text='Align lines').grid(row=row, column=0, sticky='w')
        self.align_var = tk.StringVar(value='left')
        af = ttk.Frame(g)
        af.grid(row=row, column=1, columnspan=2, sticky='w')
        for a in ('left', 'center', 'right'):
            ttk.Radiobutton(af, text=a, value=a, variable=self.align_var, command=self.on_field).pack(side='left')
        row += 1
        cb = ttk.Frame(g)
        cb.grid(row=row, column=0, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Button(cb, text='Centre on sheet', command=self.center_item).pack(side='left')
        ttk.Button(cb, text='Largest that fits', command=self.fit_item).pack(side='left', padx=4)
        ttk.Button(cb, text='Match size to nib', command=self.match_nib).pack(side='left')
        self.fid_lbl = ttk.Label(f, text='', foreground='#355', wraplength=560)
        self.fid_lbl.pack(anchor='w', pady=(3, 0))

        # --- pen
        f = ttk.LabelFrame(right, text='Pen', padding=4)
        f.pack(fill='x')
        mf = ttk.Frame(f)
        mf.pack(fill='x')
        ttk.Label(mf, text='Mark widths (mm):', foreground='#444').pack(side='left')
        self.w_vars = {}
        dm = F.pen_model()
        for key, lab in (('w_thick', 'thick'), ('w_thin', 'thin'), ('w_vertical', 'vertical')):
            ttk.Label(mf, text='  ' + lab).pack(side='left')
            v = tk.StringVar(value='%.1f' % dm[key])
            sp = ttk.Spinbox(mf, from_=0.2, to=15, increment=0.1, textvariable=v, width=4, format='%.1f',
                             command=self.redraw)
            sp.pack(side='left', padx=2)
            sp.bind('<Return>', lambda e: self.redraw())
            self.w_vars[key] = v
        lf = ttk.Frame(f)
        lf.pack(fill='x', pady=(2, 0))
        ttk.Label(lf, text='Nib-faithful:  fewer lifts').pack(side='left')
        self.switch_var = tk.DoubleVar(value=math.log10(dm['switch']))
        ttk.Scale(lf, from_=2.0, to=-0.7, variable=self.switch_var, orient='horizontal', length=150,
                  command=lambda _v: self.schedule_redraw(80)).pack(side='left', padx=4)
        ttk.Label(lf, text='more faithful').pack(side='left')
        af = ttk.Frame(f)
        af.pack(fill='x', pady=(2, 0))
        ttk.Label(af, text='Nib-faithful analysis:').pack(side='left')
        self.analyzer_var = tk.StringVar(value=P.FAITHFUL_ANALYZER)
        ttk.Radiobutton(af, text='fit nib strokes to the ink', value='nibfit', variable=self.analyzer_var,
                        command=self.redraw).pack(side='left', padx=(4, 0))
        ttk.Radiobutton(af, text='centre line + width', value='skeleton', variable=self.analyzer_var,
                        command=self.redraw).pack(side='left', padx=(8, 0))
        ttk.Label(f, text='Centre-line / outline text:', foreground='#444').pack(anchor='w', pady=(4, 0))
        self.pen_var = tk.StringVar(value='vertical')
        pf = ttk.Frame(f)
        pf.pack(fill='x', padx=12)
        ttk.Radiobutton(pf, text='pen vertical', value='vertical', variable=self.pen_var,
                        command=self.redraw).pack(side='left')
        ttk.Radiobutton(pf, text='tilted %.0f\u00b0, fixed nib at' % P.BROAD_TILT, value='nib',
                        variable=self.pen_var, command=self.redraw).pack(side='left', padx=(8, 0))
        self.nib_var = tk.StringVar(value='130')
        sp = ttk.Spinbox(pf, from_=0, to=175, increment=5, textvariable=self.nib_var, width=4, command=self.redraw)
        sp.pack(side='left', padx=2)
        sp.bind('<Return>', lambda e: self.redraw())
        ttk.Label(pf, text='\u00b0').pack(side='left')
        self.thinv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(pf, text='thin parts vertical', variable=self.thinv_var,
                        command=self.redraw).pack(side='left', padx=(8, 0))

        # --- file + robot
        f = ttk.LabelFrame(right, text='Layout file and robot', padding=4)
        f.pack(fill='x', pady=6)
        nf = ttk.Frame(f)
        nf.pack(fill='x')
        ttk.Label(nf, text='Name').pack(side='left')
        self.name_var = tk.StringVar()
        ttk.Entry(nf, textvariable=self.name_var, width=18).pack(side='left', padx=4, fill='x', expand=True)
        ttk.Button(nf, text='Save', command=self.save).pack(side='left')
        ttk.Button(nf, text='Open...', command=self.open_dialog).pack(side='left', padx=2)
        bf = ttk.Frame(f)
        bf.pack(fill='x', pady=(6, 0))
        self.btn_check = ttk.Button(bf, text='Check plan', command=self.check_plan)
        self.btn_check.pack(side='left')
        self.btn_hover = ttk.Button(bf, text='Hover over box', command=self.hover)
        self.btn_hover.pack(side='left', padx=4)
        self.btn_lift = ttk.Button(bf, text='Lift pen', command=self.lift)
        self.btn_lift.pack(side='left')
        bf = ttk.Frame(f)
        bf.pack(fill='x', pady=(6, 0))
        self.btn_draw = ttk.Button(bf, text='DRAW on robot', style='Draw.TButton', command=self.draw)
        self.btn_draw.pack(side='left', fill='x', expand=True)
        self.btn_stop = ttk.Button(bf, text='STOP', style='Stop.TButton', command=self.stop, state='disabled')
        self.btn_stop.pack(side='left', fill='x', expand=True, padx=(4, 0))
        self.log = ScrolledText(right, height=6, font=('TkFixedFont', 9), wrap='word')
        self.log.pack(fill='both', expand=True)
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    # ------------------------------------------------------------------ items
    def new_item(self, text):
        fav = [k for _, k in self.fonts if k != F.BUILTIN]
        return {'text': text, 'font': fav[0] if fav else F.BUILTIN, 'style': 'faithful', 'size_mm': 20.0,
                'u': self.paper.width / 2, 'v': self.paper.height / 2, 'rotate': 0.0, 'spacing': 0.0,
                'line_gap': 1.0, 'align': 'left'}

    def add_item(self, text):
        it = self.new_item(text)
        if self.items:                                  # below the last one
            last = self.items[-1]
            it.update(font=last['font'], style=last['style'], size_mm=last['size_mm'], rotate=last['rotate'])
            it['u'], it['v'] = np.array([last['u'], last['v']]) + _rot(last['rotate']) @ [0, -1.6 * last['size_mm']]
            it['u'], it['v'] = float(it['u']), float(it['v'])
        self.items.append(it)
        self.select(len(self.items) - 1)
        self.txt.focus_set()
        self.txt.tag_add('sel', '1.0', 'end-1c')

    def dup_item(self):
        if self.sel is None:
            return
        it = dict(self.items[self.sel])
        it['u'] += 5.0
        it['v'] -= 5.0
        self.items.append(it)
        self.select(len(self.items) - 1)

    def delete_item(self):
        if self.sel is None:
            return
        del self.items[self.sel]
        self.select(min(self.sel, len(self.items) - 1) if self.items else None)

    def select(self, i):
        self.sel = i
        self._loading = True
        try:
            self.lst.delete(0, 'end')
            for it in self.items:
                self.lst.insert('end', (it['text'].replace('\n', ' / ') or '(empty)')[:40])
            if i is not None:
                it = self.items[i]
                self.lst.selection_set(i)
                self.txt.delete('1.0', 'end')
                self.txt.insert('1.0', it['text'])
                self.txt.edit_modified(False)
                self.font_var.set(F.font_label(it['font'], self.fonts))
                self.font_cb['values'] = [l for l, _ in self.fonts]
                self.style_var.set(it.get('style', 'centerline'))
                for k, v in self.vars.items():
                    v.set(('%.2f' if k in ('spacing', 'line_gap') else '%.1f') % it.get(k, 0.0))
                self.align_var.set(it.get('align', 'left'))
                st = 'disabled' if it['font'] == F.BUILTIN else 'normal'
                for w in self.style_btns:
                    w.configure(state=st)
        finally:
            self._loading = False
        self.redraw()

    def on_list(self, _e):
        s = self.lst.curselection()
        if s and s[0] != self.sel:
            self.select(s[0])

    def on_text(self, _e=None):
        if not self.txt.edit_modified():
            return
        self.txt.edit_modified(False)
        if self._loading or self.sel is None:
            return
        self.items[self.sel]['text'] = self.txt.get('1.0', 'end-1c')
        self.lst.delete(self.sel)
        self.lst.insert(self.sel, (self.items[self.sel]['text'].replace('\n', ' / ') or '(empty)')[:40])
        self.lst.selection_set(self.sel)
        self.schedule_redraw()

    def on_field(self, *_):
        if self._loading or self.sel is None:
            return
        it = self.items[self.sel]
        for k, v in self.vars.items():
            try:
                it[k] = float(v.get())
            except ValueError:
                pass
        it['size_mm'] = max(1.0, it['size_mm'])
        it['style'] = self.style_var.get()
        it['align'] = self.align_var.get()
        self.schedule_redraw()

    def on_font_type(self, e):
        if e.keysym in ('Return', 'Up', 'Down', 'Escape', 'Tab'):
            return
        t = self.font_var.get().lower()
        self.font_cb['values'] = [l for l, _ in self.fonts if t in l.lower()] or [l for l, _ in self.fonts]

    def on_font(self, _e=None):
        lab = self.font_var.get()
        if lab not in self.font_keys:
            vals = self.font_cb['values']
            if len(vals) >= 1 and vals[0] in self.font_keys and lab:
                lab = vals[0]
                self.font_var.set(lab)
            else:
                return
        if self.sel is None:
            return
        self.items[self.sel]['font'] = self.font_keys[lab]
        st = 'disabled' if self.font_keys[lab] == F.BUILTIN else 'normal'
        for w in self.style_btns:
            w.configure(state=st)
        self.font_cb['values'] = [l for l, _ in self.fonts]
        self.redraw()

    def add_font_file(self):
        path = filedialog.askopenfilename(title='Font file (.ttf / .otf)',
                                          filetypes=[('Fonts', '*.ttf *.otf *.TTF *.OTF'), ('All', '*')])
        if not path:
            return
        os.makedirs(F.user_font_dir(), exist_ok=True)
        dst = os.path.join(F.user_font_dir(), os.path.basename(path))
        if os.path.abspath(path) != os.path.abspath(dst):
            shutil.copy(path, dst)
        self.fonts = F.list_fonts()
        self.font_keys = {lab: k for lab, k in self.fonts}
        self.font_cb['values'] = [l for l, _ in self.fonts]
        lab = next((l for l, k in self.fonts if k == dst), None)
        if lab is None:
            messagebox.showerror('Font', '%s has no Latin or Chinese letters (or cannot be read)' % path)
            return
        self.font_var.set(lab)
        self.on_font()
        self.say('added font %s -> %s' % (lab, dst))

    def turn(self, d):
        if self.sel is None:
            return
        it = self.items[self.sel]
        it['rotate'] = 0.0 if d is None else ((it['rotate'] + d + 180.0) % 360.0) - 180.0
        self.vars['rotate'].set('%.0f' % it['rotate'])
        self.redraw()

    def center_item(self):
        if self.sel is None:
            return
        it = self.items[self.sel]
        it['u'], it['v'] = self.paper.width / 2, self.paper.height / 2
        self.select(self.sel)

    def fit_item(self):
        """Largest letter height that keeps the text inside the margin (same angle and centre)."""
        if self.sel is None:
            return
        it = dict(self.items[self.sel], size_mm=10.0)
        q, _ = F.item_box(it)
        ext = q - [it['u'], it['v']]
        m = P.PEN_MARGIN_MM
        lim = []
        for (du, dv) in ext:
            for d, lo, hi, c in ((du, m, self.paper.width - m, it['u']), (dv, m, self.paper.height - m, it['v'])):
                if d > 1e-9:
                    lim.append((hi - c) / d)
                elif d < -1e-9:
                    lim.append((lo - c) / d)
        if lim:
            self.items[self.sel]['size_mm'] = max(1.0, math.floor(10.0 * min(lim) * 0.98))
            self.select(self.sel)

    # ------------------------------------------------------------------ view
    def rotate_view(self):
        self.view_rot = (self.view_rot + 90) % 360
        self.redraw()

    def reload_paper(self):
        self.load_paper()
        self.paper_lbl.configure(text=self.paper_note)
        self.redraw()

    def _fit(self):
        W, H = self.paper.width, self.paper.height
        cw, ch = max(self.cv.winfo_width(), 50), max(self.cv.winfo_height(), 50)
        ext = (W, H) if self.view_rot in (0, 180) else (H, W)
        pad = 85
        self.s = min((cw - 2 * pad) / ext[0], (ch - 2 * pad) / ext[1])
        self.c_scr = np.array([cw / 2, ch / 2])
        self.c_uv = np.array([W / 2, H / 2])
        self.R = _rot(self.view_rot)

    def scr(self, uv):
        d = (np.atleast_2d(np.asarray(uv, float)) - self.c_uv) @ self.R.T * self.s
        return np.stack([self.c_scr[0] + d[:, 0], self.c_scr[1] - d[:, 1]], 1)

    def uv(self, x, y):
        d = np.array([x - self.c_scr[0], self.c_scr[1] - y]) / self.s
        return self.R.T @ d + self.c_uv

    def _poly(self, pts, **kw):
        return self.cv.create_line(*self.scr(pts).ravel().tolist(), **kw)

    def schedule_redraw(self, ms=120):
        if self._redraw_job:
            self.root.after_cancel(self._redraw_job)
        self._redraw_job = self.root.after(ms, self.redraw)

    def redraw(self, *_):
        self._redraw_job = None
        cv = self.cv
        cv.delete('all')
        self._fit()
        W, H = self.paper.width, self.paper.height
        if self.sheet_uv is not None:
            q = self.scr(self.sheet_uv)
            cv.create_polygon(*q.ravel().tolist(), fill='#f4f4f4', outline='#999')
        cv.create_polygon(*self.scr([[0, 0], [W, 0], [W, H], [0, H]]).ravel().tolist(), fill='white',
                          outline='#777')
        for (u0, v0, u1, v1) in self.unreach:
            q = self.scr([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
            cv.create_polygon(*q.ravel().tolist(), fill='#f2b8b0', outline='', stipple='gray50')
        m = P.PEN_MARGIN_MM
        self._poly([[m, m], [W - m, m], [W - m, H - m], [m, H - m], [m, m]], fill='#bbb', dash=(3, 3))
        for t, uv in (('o', (0, 0)), ('x', (W, 0)), ('y', (0, H))):
            p = self.scr(uv)[0]
            d = p - self.c_scr
            d = d / max(np.hypot(*d), 1) * 14
            cv.create_text(*(p + d), text=t, fill='#a00', font=('TkDefaultFont', 10, 'bold'))
        # arrow towards the robot base, from the edge of the sheet
        rd = self.robot_dir
        edge = self.c_uv + rd * (np.array([W, H]) / 2 / np.maximum(np.abs(rd), 1e-9)).min()
        a = self.scr(edge)[0]
        dirs = self.scr(edge + rd * 10)[0] - a
        dirs = dirs / max(np.hypot(*dirs), 1e-9)
        a = a + dirs * 26                                 # start outside the sheet outline
        p1 = a + dirs * 34
        cv.create_line(*a, *p1, arrow='last', width=3, fill='#666')
        perp = np.array([-dirs[1], dirs[0]])
        if perp[1] > 0:
            perp = -perp                                  # label above the arrow
        cv.create_text(*((a + p1) / 2 + dirs * 4 + perp * 12), text='robot', fill='#666')

        tot_len, n_strokes, problems, all_strokes = 0.0, 0, [], []
        n_lifts = 0
        nib_mode = self.pen_var.get() == 'nib'
        pen = self.pen_dict()
        pm = F.pen_model(pen)
        try:
            nib_letters = float(self.nib_var.get())
        except ValueError:
            nib_letters = 130.0
        ink = self.ink_var.get()
        fid = ''
        for i, it in enumerate(self.items):
            faithful = it.get('style') == 'faithful' and it.get('font') != F.BUILTIN
            try:
                box, missing = F.item_box(it)
                if faithful:
                    fa, fitting = self.faithful_of(it, pen)
                    strokes = [pc['pts'] for pc in fa['pieces']]
                else:
                    strokes = F.item_strokes(it)
            except Exception as exc:                     # bad font file etc.
                problems.append('item %d: %s' % (i + 1, exc))
                continue
            if i == self.sel:
                self.missing_lbl.configure(text=('no glyph for: ' + ' '.join(missing)) if missing else '')
                if faithful:
                    n_or = len({(pc['tilt'], pc['nib']) for pc in fa['pieces']})
                    if fitting:
                        fid = 'fitting nib strokes to the ink (shown meanwhile: centre line + width) ...'
                    elif fa.get('analyzer') == 'nibfit':
                        fid = ('nib strokes fitted to the ink (%s): IoU %.2f with the letters; %d pieces, '
                               '%d orientations' % (fa['mode'], fa['iou'], len(fa['pieces']), n_or))
                    else:
                        fid = ('width error %.2f mm on average, %.0f%% of the length wider than the thick nib; '
                               '%d pieces, %d orientations' % (fa['err_mm'], 100 * fa['too_wide'],
                                                               len(fa['pieces']), n_or))
                else:
                    fid = ''
            bad = None
            if strokes:
                lo, hi = D.bbox(strokes)
                if (lo < m - 1e-6).any() or hi[0] > W - m or hi[1] > H - m:
                    bad = 'outside the margin'
                elif not self.paper.fake:
                    pts = np.vstack(strokes)[::3]
                    xy = self.paper.to_base(pts)
                    if not all(task.reachable(x, y)[0] for x, y in xy):
                        bad = 'out of reach'
            if bad:
                problems.append('"%s" %s' % (it['text'].split('\n')[0][:16], bad))
            col = BAD if bad else (SEL if i == self.sel else INK)
            if faithful and ink:                         # the font's real shape under the simulated ink
                for c in F.item_outline(it):
                    self._poly(c, fill=GHOST, width=1)
            if faithful:
                pieces = fa['pieces']
            else:
                nib_p = (nib_letters + it['rotate']) % 180.0
                pieces = [{'pts': s_, 'nib': nib_p if nib_mode else None} for s_ in strokes]
            n_lifts += len(pieces) if (faithful or nib_mode) else 0
            for pc in pieces:
                s_ = np.asarray(pc['pts'], float)
                all_strokes.append(s_)
                n_strokes += 1
                tot_len += D.length(s_)
                if not ink:
                    if len(s_) == 1:
                        p_ = self.scr(s_)[0]
                        cv.create_oval(p_[0] - 2, p_[1] - 2, p_[0] + 2, p_[1] + 2, fill=col, outline='')
                    else:
                        self._poly(s_, fill=col, width=1.5)
                    continue
                self._ink(pc, pm, col)
            if i == self.sel:
                q = self.scr(box)
                cv.create_polygon(*q.ravel().tolist(), outline=SEL, fill='', dash=(4, 2))
                up = self.scr(box[3])[0] - self.scr(box[0])[0]
                up = up / max(np.hypot(*up), 1e-9)
                top = (q[2] + q[3]) / 2
                h = top + up * 22
                cv.create_line(*top, *h, fill=SEL)
                cv.create_oval(h[0] - 6, h[1] - 6, h[0] + 6, h[1] + 6, fill='white', outline=SEL, width=2)
                k = q[2]
                cv.create_rectangle(k[0] - 5, k[1] - 5, k[0] + 5, k[1] + 5, fill='white', outline=SEL, width=2)
                self._handles = {'rot': h, 'size': k}
        if self.sel is None:
            self._handles = {}
        # status
        est = ''
        if all_strokes:
            try:
                cl = [D.clean(s) for s in all_strokes]
                plan = D.build_plan(D.order_strokes(cl), self.paper)
                t = D.plan_summary(plan, self.paper)['est_time_s']
                t += n_lifts * 2 * P.BROAD_SAFE_DZ / P.PEN_UP_SPEED
                est = '  ~%.0f min at 100%% speed' % (t / 60.0) if t > 90 else '  ~%.0f s at 100%% speed' % t
            except Exception as exc:
                est = '  (%s)' % exc
        msg = '%d items, %d strokes, pen down %.0f mm%s' % (len(self.items), n_strokes, tot_len, est)
        if problems:
            msg += '   ⚠ ' + '; '.join(problems)
        self.status.configure(text=msg, foreground=BAD if problems else '#222')
        self.fid_lbl.configure(text=fid)
        self.problems = problems

    def _ink(self, pc, pm, col):
        """Simulated mark of one piece: the chisel (w_thick x w_thin rectangle, long
        side across the nib axis) swept along it, or a round vertical-pen line."""
        sh = F.mark_shapes(pc, pm)
        if sh[0] == 'line':
            pts = sh[1]
            w = max(1.0, sh[2] * self.s)
            if len(pts) == 1:
                p_ = self.scr(pts)[0]
                self.cv.create_oval(p_[0] - w / 2, p_[1] - w / 2, p_[0] + w / 2, p_[1] + w / 2, fill=col, outline='')
            else:
                self._poly(pts, fill=col, width=w, capstyle='round', joinstyle='round')
            return
        polys = sh[1]
        if len(polys) > 400:
            polys = [polys[j] for j in np.linspace(0, len(polys) - 1, 400).astype(int)]
        for q in polys:
            self.cv.create_polygon(*self.scr(q).ravel().tolist(), fill=col, outline=col, width=1)

    def faithful_of(self, it, pen):
        """item_faithful without blocking the window: a nibfit fit that is not
        cached yet runs in a thread; meanwhile the quick centre-line analysis is
        shown. -> (result, still fitting)."""
        if F.item_analyzer(it, pen) != 'nibfit':
            return F.item_faithful(it, pen), False
        from .nibfit import layout as NF
        if NF.is_cached(it, F.pen_model(pen), pen):
            return F.item_faithful(it, pen), False
        self._fit_wanted = (dict(it), dict(pen))
        if not self._fit_busy:
            self._start_fit()
        return F.item_faithful(dict(it, analyzer='skeleton'), pen), True

    def _start_fit(self):
        job, self._fit_wanted = self._fit_wanted, None
        if job is None:
            self._fit_busy = False
            return
        self._fit_busy = True

        def work(it=job[0], pen=job[1]):
            try:
                F.item_faithful(it, pen)
                msg = None
            except Exception as exc:                 # shown in the log, the window keeps working
                msg = 'nib stroke fit failed: %s' % exc
            self.q.put(('fit', msg))                    # handled by _poll in the Tk thread
        threading.Thread(target=work, daemon=True).start()

    def _fit_done(self, msg):
        if msg:
            self.say(msg)
        self._start_fit()
        self.schedule_redraw(10)

    def pen_dict(self):
        """The pen settings as stored in the layout (see fonts.pen_model)."""
        d = {'mode': self.pen_var.get(), 'thin_vertical': bool(self.thinv_var.get()),
             'switch': round(10 ** float(self.switch_var.get()), 3), 'analyzer': self.analyzer_var.get()}
        try:
            d['nib_deg'] = float(self.nib_var.get())
        except ValueError:
            d['nib_deg'] = 130.0
        for k, v in self.w_vars.items():
            try:
                d[k] = max(0.1, float(v.get()))
            except ValueError:
                pass
        return d

    def match_nib(self):
        """Letter height at which the font's thick strokes (90th percentile) are
        exactly as wide as the thick nib: the size where the pen can copy the font."""
        if self.sel is None:
            return
        it = self.items[self.sel]
        if it.get('font') == F.BUILTIN:
            return
        fa = F.item_faithful(dict(it, style='faithful', analyzer='skeleton'), self.pen_dict())
        if fa['p90_cap'] > 0:
            it['size_mm'] = round(F.pen_model(self.pen_dict())['w_thick'] / fa['p90_cap'], 1)
            it['style'] = 'faithful'
            self.select(self.sel)

    # ------------------------------------------------------------------ mouse
    def _hit(self, x, y):
        uv = self.uv(x, y)
        for i in reversed(range(len(self.items))):
            q, _ = F.item_box(self.items[i])
            if _inside_quad(q, uv):
                return i
        return None

    def on_press(self, e):
        self.cv.focus_set()
        p = np.array([e.x, e.y], float)
        h = getattr(self, '_handles', {})
        if self.sel is not None and 'rot' in h and np.hypot(*(p - h['rot'])) < 10:
            self._drag = ('rot', None)
            return
        if self.sel is not None and 'size' in h and np.hypot(*(p - h['size'])) < 10:
            it = self.items[self.sel]
            c = self.scr([it['u'], it['v']])[0]
            self._drag = ('size', (np.hypot(*(p - c)), it['size_mm']))
            return
        i = self._hit(e.x, e.y)
        if i is None:
            self._drag = None
            return
        if i != self.sel:
            self.select(i)
        it = self.items[i]
        self._drag = ('move', np.array([it['u'], it['v']]) - self.uv(e.x, e.y))

    def on_drag(self, e):
        if not self._drag or self.sel is None:
            return
        kind, d = self._drag
        it = self.items[self.sel]
        if kind == 'move':
            u, v = self.uv(e.x, e.y) + d
            it['u'], it['v'] = round(float(u), 1), round(float(v), 1)
        elif kind == 'rot':
            c = self.uv(*self.scr([it['u'], it['v']])[0])
            w = self.uv(e.x, e.y) - c
            a = math.degrees(math.atan2(w[1], w[0])) - 90.0
            if not e.state & 0x1:                       # Shift = free angle
                a = round(a / 5.0) * 5.0
            it['rotate'] = ((a + 180.0) % 360.0) - 180.0
        elif kind == 'size':
            r0, s0 = d
            c = self.scr([it['u'], it['v']])[0]
            r = np.hypot(e.x - c[0], e.y - c[1])
            it['size_mm'] = max(2.0, round(s0 * r / max(r0, 1e-9), 1))
        self._sync_fields()
        self.redraw()

    def on_release(self, _e):
        self._drag = None

    def on_wheel(self, e, d):
        i = self._hit(e.x, e.y)
        if i is None:
            return
        if i != self.sel:
            self.select(i)
        it = self.items[i]
        it['size_mm'] = max(2.0, round(it['size_mm'] * (1.05 if d > 0 else 1 / 1.05), 1))
        self._sync_fields()
        self.redraw()

    def nudge(self, d, mm):
        if self.sel is None:
            return
        # arrow keys move on the screen: turn the step into paper directions
        it = self.items[self.sel]
        step = self.R.T @ (np.array(d, float) * mm)
        it['u'] += float(step[0])
        it['v'] += float(step[1])
        self._sync_fields()
        self.redraw()

    def _sync_fields(self):
        if self.sel is None:
            return
        it = self.items[self.sel]
        self._loading = True
        try:
            for k in ('u', 'v', 'size_mm'):
                self.vars[k].set('%.1f' % it[k])
            self.vars['rotate'].set('%.0f' % it['rotate'])
        finally:
            self._loading = False

    # ------------------------------------------------------------------ files
    def layout(self):
        try:
            nib = float(self.nib_var.get())
        except ValueError:
            nib = 130.0
        del nib
        return {'version': 1, 'items': self.items, 'pen': self.pen_dict(),
                'view_rot': self.view_rot,
                'paper_when_made': {'width': self.paper.width, 'height': self.paper.height,
                                    'file_time': self.paper.d.get('time')}}

    def _name(self):
        n = ''.join(c if c.isalnum() or c in '-_' else '_' for c in self.name_var.get().strip()) or 'my_text'
        self.name_var.set(n)
        return n

    def save(self, quiet=False):
        self.on_field()
        path = F.save_layout(self._name(), self.layout())
        if not quiet:
            self.say('saved %s' % path)
        return self._name()

    def open_dialog(self):
        path = filedialog.askopenfilename(initialdir=P.data_path('layouts'), title='Open layout',
                                          filetypes=[('Layout', '*.json')])
        if path:
            self.open_layout(path)

    def open_layout(self, path):
        with open(path) as f:
            lay = json.load(f)
        self.items = [dict(self.new_item(''), **it) for it in lay.get('items', [])]
        pen = lay.get('pen', {})
        self.pen_var.set(pen.get('mode', 'vertical'))
        self.nib_var.set('%.0f' % pen.get('nib_deg', 130))
        self.thinv_var.set(bool(pen.get('thin_vertical', False)))
        self.analyzer_var.set(pen.get('analyzer') or P.FAITHFUL_ANALYZER)
        dm = F.pen_model(pen)
        for k, v in self.w_vars.items():
            v.set('%.1f' % dm[k])
        self.switch_var.set(math.log10(max(dm['switch'], 0.2)))
        self.view_rot = lay.get('view_rot', 0)
        self.name_var.set(os.path.splitext(os.path.basename(path))[0])
        for it in self.items:
            if it['font'] != F.BUILTIN and it['font'] not in self.font_keys.values():
                self.say('font %s is not installed here' % it['font'])
        self.select(0 if self.items else None)
        self.say('opened %s' % path)

    # ------------------------------------------------------------------ robot
    def say(self, text):
        self.log.insert('end', text + '\n')
        self.log.see('end')

    def _busy(self, on):
        for b in (self.btn_check, self.btn_hover, self.btn_lift, self.btn_draw):
            b.configure(state='disabled' if on else 'normal')
        self.btn_stop.configure(state='normal' if on else 'disabled')

    def _run(self, args, kind):
        if self.proc is not None:
            messagebox.showwarning('Busy', 'a command is still running')
            return
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env['PYTHONPATH'] = pkg_root + os.pathsep + env.get('PYTHONPATH', '')
        env['PYTHONUNBUFFERED'] = '1'
        cmd = [sys.executable, '-u', '-m', 'send_script.draw'] + args
        self.say('$ draw ' + ' '.join(args))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     env=env, start_new_session=True)
        self.proc_kind = kind
        self._busy(True)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc):
        for line in proc.stdout:
            self.q.put(('line', line.rstrip('\n')))
        self.q.put(('done', proc.wait()))

    def _poll(self):
        try:
            while True:
                kind, v = self.q.get_nowait()
                if kind == 'fit':
                    self._fit_done(v)
                elif kind == 'line':
                    self.say(v)
                    if 'saved ' in v and 'preview.png' in v:
                        d = v.split('saved ', 1)[1].split('/{')[0].strip()
                        self._last_preview = os.path.join(d, 'preview.png')
                else:
                    self.say('[%s finished, exit code %s]' % (self.proc_kind, v))
                    k = self.proc_kind
                    self.proc, self.proc_kind = None, None
                    self._busy(False)
                    if k == 'check' and v == 0 and self._last_preview:
                        self.show_image(self._last_preview)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def show_image(self, path):
        if not os.path.isfile(path):
            return
        top = tk.Toplevel(self.root)
        top.title('Planned strokes - ' + path)
        img = tk.PhotoImage(file=path)
        while img.width() > 1100 or img.height() > 800:
            img = img.subsample(2)
        lbl = ttk.Label(top, image=img)
        lbl.image = img
        lbl.pack()
        ttk.Label(top, text='black = pen down, red dashes = pen-up travel, green = stroke start').pack()

    def _ok_to_plan(self):
        if not any(it['text'].strip() for it in self.items):
            messagebox.showinfo('Nothing to draw', 'type some text first')
            return False
        if self.problems:
            return messagebox.askyesno('Problems', 'The layout has problems:\n\n%s\n\nContinue anyway? (the planner '
                                       'will refuse unsafe moves)' % '\n'.join(self.problems))
        return True

    def check_plan(self):
        if self._ok_to_plan():
            self._run(['preview', 'layout:' + self.save(quiet=True)], 'check')

    def hover(self):
        if not self._ok_to_plan():
            return
        if messagebox.askokcancel('Hover', 'The arm will MOVE and hover 5 mm above the box around the text '
                                  '(no ink).\n\nIs the area clear?'):
            self._run(['outline', 'layout:' + self.save(quiet=True), '--dz', '5', '--yes'], 'hover')

    def draw(self):
        if not self._ok_to_plan():
            return
        if self.paper.fake:
            messagebox.showerror('No paper', 'data/paper.json is missing: run `draw autocal` first')
            return
        pen = ('nib-faithful text: pen oriented piece by piece' if any(it.get('style') == 'faithful'
               for it in self.items) else 'calligraphy nib %s\u00b0' % self.nib_var.get()
               if self.pen_var.get() == 'nib' else 'pen vertical')
        if messagebox.askokcancel('DRAW', 'The arm will draw "%s" (%s).\n\n%s\n\nPen holder gripped, sheet in '
                                  'place, area clear, hand on the E-stop?'
                                  % (self._name(), pen, self.status.cget('text'))):
            self._run(['run', 'layout:' + self.save(quiet=True), '--yes'], 'draw')

    def lift(self):
        if messagebox.askokcancel('Lift', 'Move the pen straight up %.0f mm from where it is?' % P.PEN_SAFE_DZ):
            self._run(['lift', '--yes'], 'lift')

    def stop(self):
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGINT)    # draw stops the arm and clears the queue
                self.say('STOP sent (the arm is stopped and its queue cleared; use "Lift pen" if it is down)')
            except ProcessLookupError:
                pass

    def on_close(self):
        if self.proc is not None:
            if not messagebox.askyesno('Quit', 'A robot command is running. Stop it and quit?'):
                return
            self.stop()
        self.root.destroy()


def main(args=None):
    argv = sys.argv[1:] if args is None else args
    argv = [a for a in argv if not a.startswith('--ros-args') and not a.startswith('__')]
    root = tk.Tk()
    App(root, argv[0] if argv else None)
    root.mainloop()


if __name__ == '__main__':
    main()
