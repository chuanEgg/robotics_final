"""All numbers used by the Part E program, in one place.

Units: mm and degrees, robot BASE frame. Poses are TM (X, Y, Z, A, B, C).

Where a value was measured on the robot it says so. Values marked CHECK were
taken over from the earlier config but have not been confirmed on the robot.

Run `colcon build --symlink-install` so edits here take effect without a rebuild.
"""
import os

# ----------------------------------------------------------------------------
# Robot
# ----------------------------------------------------------------------------
ARM = 'left'                                   # we use arm2 (left)
ROBOT_IP = '192.168.1.103'                     # for reference; the driver connects

# Fixed poses given by the TA (do not change).
APPROACH_POSE = {                              # targetP1
    'left':  [350.0, 350.0, 730.0, -180.0, 0.0, 135.0],
    'right': [230.0, 230.0, 730.0, -180.0, 0.0, 135.0],
}
PHOTO_POSE = [250.0, 250.0, 500.0, -180.0, 0.0, 135.0]   # targetP2, same for both arms

# Tool orientation while working: tool Z straight down.
TOOL_A = -180.0
TOOL_B = 0.0
C_REF = 135.0                                  # C at the photo pose; grasps stay near it

# TM Euler convention, determined from calib_images/poses.json (2026-11-13):
# turning J6 by +25 deg changed the reported C by -25 deg with XYZ unchanged,
# i.e. R = Rz(C) * Ry(B) * Rx(A) (fixed axes X->Y->Z). With A=-180, B=0,
# increasing C by d rotates the gripper by +d about base +Z.
YAW_SIGN = +1.0
# Direction the jaws close along, relative to C (mod 90, because blocks are
# square). 0 means the fingers are lined up with the flange X/Y axes. CHECK
# with `send_script test-pick`: the fingers must be parallel to the block faces.
JAW_OFFSET_DEG = 0.0

# Heights (TCP Z in base frame)
TABLE_CONTACT_Z = 110.0     # measured: TCP Z when the closed fingers touch the table
GRASP_Z = 114.0             # measured: table_z (-6) + grasp offset (120); CHECK
BLOCK_SIZE = 24.0           # measured cube edge
PLACE_CLEARANCE = 3.0       # release this far above the support surface
TRAVEL_Z = 350.0            # safe height for sideways moves (clears an 8-block stack)
HOVER_DZ = 50.0             # slow linear motion only in the last HOVER_DZ above target
Z_MIN = TABLE_CONTACT_Z     # never command anything below this

# Speeds (percent of max, TM "CPP" format)
SPEED_TRAVEL = 30
SPEED_SLOW = 10
ACCEL_MS = 200

# Gripper on end-effector digital output (TA example values)
IO_MODULE = 1
IO_TYPE = 1
IO_PIN = 0
GRIP_CLOSE = 1.0
GRIP_OPEN = 0.0
PEN_CLOSE_GRIPPER = True    # close the gripper on the pen holder before writing
GRIP_WAIT_S = 1.2           # time for the fingers to finish moving

# Feedback units (/feedback_states tool_pose is in metres and radians)
FB_POS_TO_MM = 1000.0
FB_ANG_TO_DEG = 57.29577951308232

# Arrival check
POS_TOL_MM = 2.0
ANG_TOL_DEG = 1.5
STILL_JOINT_VEL = 0.01      # rad/s, every joint below this counts as stopped
STILL_TIME_S = 0.3
MOVE_TIMEOUT_S = 40.0

# ----------------------------------------------------------------------------
# Workspace limits (where we allow picks and places)
# ----------------------------------------------------------------------------
# Table corners measured in base frame (from the earlier config, verified flag set).
TABLE_CORNERS = [(484.63, -301.32), (910.28, 284.72), (354.79, 854.30), (-46.08, 589.04)]
# The corners are rough: in the P2 photo the cloth continues ~35 mm past the
# near (robot-side) edge, so no extra margin; this is only a coarse guard.
TABLE_MARGIN = 0.0
MIN_RADIUS = 200.0          # distance from the robot base axis
MAX_RADIUS = 650.0

# ----------------------------------------------------------------------------
# Camera / vision
# ----------------------------------------------------------------------------
VISION_JOB = 'job1'         # TMflow vision job that publishes techman_image
IMAGE_TIMEOUT_S = 15.0
PHOTO_SETTLE_S = 0.5        # wait after arriving at the photo pose before shooting

USE_UNDISTORT = True        # apply the Part A calibration (data/calib.npz) first
# The homography (pixel -> base XY on the block-top plane, camera at PHOTO_POSE)
# is read from data/homography.json; its "pixel_mode" must match USE_UNDISTORT.

# Block segmentation: union of HSV ranges (OpenCV H 0-179). Measured on the
# dark table cloth: coloured blocks (S,V >= 70) or bright blocks (V >= 170).
HSV_RANGES = [((0, 70, 70), (179, 255, 255)),
              ((0, 0, 170), (179, 255, 255))]
MORPH_KERNEL = 7
MIN_AREA_PX = 3000
MAX_AREA_PX = 100000
MAX_ASPECT = 2.0            # minAreaRect long/short side of a blob
MIN_SOLIDITY = 0.80

# ----------------------------------------------------------------------------
# Task
# ----------------------------------------------------------------------------
N_BLOCKS = 3

# Camera position from decomposing the 12-point homography with K (2026-11-20):
# 375.5 mm above the block-top plane, over this base XY, tilt 1.5 deg. A point h mm
# above that plane appears shifted away from the nadir by a factor D/(D-h).
CAM_NADIR_XY = (318.2, 272.6)
CAM_HEIGHT_ABOVE_TOP = 375.5
# tallest stack: the hover above the top must stay below TRAVEL_Z
MAX_STACK = int((TRAVEL_Z - HOVER_DZ - (GRASP_Z + PLACE_CLEARANCE)) // BLOCK_SIZE) + 1

STACK_SEARCH_CENTER = CAM_NADIR_XY     # stack under the camera: least parallax
STACK_SEARCH_RADIUS = 150.0
STACK_CLEARANCE = 70.0      # stack spot must be this far from every block centre
# On re-detection, a blob this close to the stack is the stack (its top is
# higher than the calibrated plane, so it appears shifted by up to ~15 mm).
STACK_MATCH_RADIUS = 45.0

# Gripper footprint for collision checks with neighbouring blocks
JAW_OPEN_MM = 30.0          # inner distance between the open fingers
FINGER_THICK_MM = 9.0
FINGER_WIDTH_MM = 29.5
FINGER_MARGIN_MM = 3.0


# ----------------------------------------------------------------------------
# Pen drawing (final project): baseline = pen perpendicular to the paper,
# fixed nib orientation. Used by `ros2 run send_script draw ...`.
# ----------------------------------------------------------------------------
# The paper is described by data/paper.json, made by `draw jog` + `draw paper`
# from TCP poses recorded while the pen tip touches the sheet. Because those
# poses are taken at the same tool orientation we draw with, any pen-tip
# offset from the TCP cancels out: no TCP calibration is needed for the baseline.
PEN_A = -180.0              # tool Z straight down -> pen perpendicular to a level sheet
PEN_B = 0.0
PEN_C = 135.0               # fixed nib orientation (TM C, base frame); same as C_REF
PEN_C_TOL_DEG = 0.5         # recorded paper touches must be at this C (tip offset!)

PEN_PRESS_MM = 0.50         # 2026-12-17: 0.35 -> 0.50, the holder spring has softened (was 0.35;
                            # 2026-11-27: surface known to ~+-0.2 mm (ink ladders); 0.2 skipped in places)
# The writing surface is taken as flat: TCP Z with the pen tip just touching
# it, anywhere on the sheet. 2026-11-27, side webcam at (374, 321): the height
# at which the tip's lowest point reaches the ink dot under it (no pressing);
# 232.46 +-0.2. (An earlier knee fit gave 231.94 but pressed ~1 mm.)
PEN_SURFACE_Z = 235.87            # value of the ink-ladder plane at (374, 321); drawings use the
                                # plane in paper.json (the board is tilted ~0.6 deg, higher towards +Y)
PEN_PRESS_MAX_MM = 2.0      # hard limit: never command deeper than this below the plane
XY_CROSS_PRESS_MM = PEN_PRESS_MM + 0.25  # the upright '+' references of the XY calibration (position-cal,
                                         # quick-cal step 4): a little harder so every cross inks fully
PEN_UP_DZ = 8.0             # pen-up travel height above the paper between strokes
PEN_SAFE_DZ = 60.0          # approach / leave height above the paper

# Motion (Line "CAR": absolute speed in mm/s, blend radius in whole mm)
PEN_DRAW_SPEED = 30         # mm/s along a stroke
PEN_UP_SPEED = 80           # mm/s pen-up travel between strokes
PEN_PLUNGE_SPEED = 15       # mm/s pen down / pen up
PEN_ACCEL_MS = 150
PEN_BLEND_MM = 1            # corner blend inside a stroke (0 = stop at every point)
# Line commands per send_script packet (CR LF separated); 1 if the robot
# rejects multi-line scripts
PEN_LINES_PER_SCRIPT = 10

# Path preparation
PEN_TOL_MM = 0.1            # max deviation when simplifying polylines (Douglas-Peucker)
PEN_MIN_SEG_MM = 0.4        # merge points closer than this
PEN_MARGIN_MM = 5.0         # keep drawings this far inside the touched paper rectangle

# Pen tip below the TCP along the tool Z axis (mm). Only matters when the pen
# is tilted. Measured with `draw tip-length` (side webcam); CHECK until then.
PEN_TIP_L = 238.5            # 2026-12-02: spring holder + new marker (probe 242.0, ladders 3.5 mm lower)
# `draw turn`: the nib turns while drawing, robot TCP at the pen tip (measured 2026-12-08)
TURN_LINE_MM = 2.0          # shortest Line inside a stroke (0.8 mm Lines did not blend: a stop at each)
TURN_DEG_PER_S_PER_MMS = 0.21   # the arm turns the tool ~0.21 deg/s per commanded mm/s (project speed 80%)
TURN_MAX_SPEED = 80.0       # commanded mm/s cap for Lines that turn the nib (tested with circles, 2026-12-08)
TURN_START_MM = 3.0          # `draw turn`: the first mm of every stroke ...
TURN_START_SPEED = 10.0      # ... at this speed: the felt starts dry (circle/S tests: first mm light)
PEN_MAX_TILT = 30.0         # never tilt the pen more than this (deg)
NIBCAL_HOVER_MM = 4.0       # `draw nib-cal`: model tip this far above the paper (nib bottom clear of the
                            # background seam ~7 mm up and of its own shadow)
NIBCAL_AT = (374.0, 321.0)  # where the side webcam looks (white card behind)

# Broad (tool-aware) strokes, `draw run ... --broad`: found 2026-11-27 with the
# tilt test - 20 deg tilt leaning +90 deg from the nib axis, stroke along the nib
# axis = the whole side of the chisel on the paper (thick line).
TILT_TIP_MARGIN_MM = 4.0    # tilted poses: model tip may be up to PEN_PRESS_MAX_MM + this below the
                            # vertical-pen surface (the real tip sits ~17 mm off the tool axis)
THIN_STROKE_MAX_MM = 18.0   # --thin-strokes-vertical: strokes shorter than this are drawn vertical
THIN_STROKE_ACROSS_SHARE = 0.5  # ... and strokes with this share of their length clearly across the nib
BROAD_TILT = 20.0
BROAD_LEAN = 90.0           # lean direction relative to the nib axis (deg)
BROAD_MAX_TURN_DEG = 8.0    # split strokes at sharper bends (pen lifts to re-orient)
BROAD_STEP_MM = 1.5         # resample strokes this fine (the nib turns a little per point)
BROAD_SAFE_DZ = 40.0        # re-orientation height above the paper
BROAD_AVOID_C = []          # C ranges (deg, mod 360) to avoid; empty: the error-9 stops were overlapping
                            # blends, not a pose problem
BROAD_PRESS_MM = 0.45       # 2026-12-17: 0.30 -> 0.45, the holder spring has softened (was: 0.0 hovered,
                            # 0.2 barely touched (old plane), 0.5 full but dragged/stuck a little)

# Nib-faithful fonts (draw_ui style 'faithful'): mark width model of the chisel.
# Pen tilted BROAD_TILT: width = W_THICK |cos(stroke - nib axis)| + W_THIN |sin(...)|;
# pen vertical: W_VERTICAL. ESTIMATES until measured on paper (draw the `angles`
# pattern with --fixed-nib and with the pen vertical, measure the lines with a ruler).
NIB_W_THICK_MM = 4.0
NIB_W_THIN_MM = 0.8
NIB_W_VERTICAL_MM = 1.0
INK_SPREAD_MM = 0.15        # the ink bleeds this far past the felt on every side (2026-12-08 photo of the
                            # width-mapped ROBOT: lines ~0.3 mm wider than planned); nibfit plans with
                            # the real mark, NIB_W_* + 2 x this (layout pen 'ink_spread_mm' overrides)
# PenGPT handwriting source `pengpt[...]:TEXT` (send_script/pengpt): model weights in data/pengpt/
# (downloaded from the PenGPT GitHub release on first use); per-source options override these
PENGPT_MODEL = 'hand.npz'
PENGPT_WRITER = ''          # '' = no particular writer; ids: `python -m send_script.pengpt writers`
PENGPT_SEED = 0
PENGPT_TEMPERATURE = 0.0    # 0 = the most likely ink (same every time); ~0.5 = livelier, seed matters
PENGPT_TOP_K = 5
PENGPT_WRAP = 24.0          # line width in x-heights before wrapping ('|' also breaks a line)
# `draw mimic` (pengpt/mimic.py): write in the hand of whoever wrote on the sheet
PENGPT_HOME = ''            # venv + PenGPT checkout + InkSight weights; '' = <workspace>/.pengpt
PENGPT_OVERVIEW_Z = 540.0   # overview photo: the whole A4 in view (it sits ~axis-aligned, long side along the
                            # image height; cut off at Z 450 on 2026-12-08), ~0.20 mm/px
PENGPT_OVERVIEW_PX_PER_MM = 5.0
PENGPT_CLOSE_Z_MIN = 350.0  # close-up of the writing from as low as this (~0.11 mm/px; pen tip still well clear)
PENGPT_CLOSE_MARGIN_PX = 300    # the writing must stay this far inside the close-up's frame (the camera
                                # mapping was ~25 mm off at Z 350 vs the sheet corners, 2026-12-08)
PENGPT_CLOSE_MATCH_MM = 40.0    # look for the writing in the close-up this far around the overview's box
PENGPT_CANVAS_PAD_MM = 15.0 # camera-mapping canvas reaches this far past the calibrated area
PENGPT_SHEET_SKEW = 0.04    # detected sheet rejected (-> camera mapping) if opposite sides differ more
PENGPT_SAMPLE_PX_PER_MM = 8.0   # the close-up is warped this fine for cutting out the handwriting
PENGPT_INK_THR = 0.25       # ink darkness (canvas.ink) that counts as writing
PENGPT_EDGE_MM = 8.0        # ignore this band along the sheet edges (shadows, tape)
PENGPT_MIN_MARK_MM2 = 0.4   # smaller specks are dirt
PENGPT_MIN_BLOCK_MM2 = 15.0 # blocks with less ink than this are not writing
PENGPT_MERGE_MM = (16.0, 12.0)  # letters/words/lines closer than this (along, across the writing) are one block
PENGPT_SAMPLE_PAD_MM = 4.0
PENGPT_DEFAULT_XH_MM = 12.0     # x-height when the human's is unknown
PENGPT_MIN_XH_MM = 12.0     # drawn letters' x-height at least this: the 4 mm chisel filled the o at ~8.6 (2026-12-08)
PENGPT_MAX_XH_MM = 25.0
PENGPT_REPLY_GAP_XH = 1.6   # gap between the human's lines and the reply (x-heights, at least ..._MM)
PENGPT_REPLY_GAP_MM = 10.0
PENGPT_PACK = True          # mimic: tighten the model's letter gaps to the human's spacing (pengpt.pack)
PENGPT_NIB_DEG = 130.0      # chisel nib axis relative to the writing (as --fixed-nib)
FAITHFUL_STEP_MM = 1.0       # centre lines resampled this fine for choosing the orientation
FAITHFUL_NIB_STEP_DEG = 15.0  # candidate nib axes: 0, 15, ..., 165 deg on the paper
FAITHFUL_SWITCH_COST = 4.0   # mm^3: a lift + re-orientation is worth this much width error
                             # (squared width error in mm^2 x stroke length in mm)
FAITHFUL_CAP_PX = 180        # glyph rasterisation for the width measurement (capital height, px)
TILT_CORRECTION_FILE = 'tilt_correction.json'  # tilted-tip landing error vs C (see drawing.tilt_shift)
FAITHFUL_FILL = True         # extra parallel passes where the font stroke is wider than the mark
FAITHFUL_IMAGE_PX = 1000     # image items (lettering pictures) are resampled to this height, px
# which analysis turns a nib-faithful item (picture / real font) into pen pieces:
#   'skeleton': centre lines + measured stroke width, orientation chosen per piece (fonts.orient_stroke)
#   'nibfit':   fits swept-nib strokes to the ink itself (nibfit/, from gothic_stroke_reconstruction)
# a layout item's 'analyzer' (or the layout pen's) overrides it
FAITHFUL_ANALYZER = 'nibfit'
NIBFIT_PX_PER_MM = 4.0       # the item is rasterised this fine for the fit
NIBFIT_MAX_PX = 1400         # ... but at most this many px along its longest side (fit time)
NIBFIT_ANGLE_RANGE = 0.0     # 0: one nib angle for the whole item, like a scribe (2026-12-08: fewer strokes,
                             # more human); else each stroke picks its angle within +- this (90 = any)
NIBFIT_AUTO_NIB = True       # range 0: choose that angle per item among NIBFIT_NIB_CANDIDATES ...
NIBFIT_NIB_CANDIDATES = (115, 120, 125, 130, 135, 140, 145)   # nib axis to the letters, deg (edge 25-55 deg)
NIBFIT_STROKE_COST = 0.003   # ... by IoU with the letters minus this per stroke
NIBFIT_TOLERANCE_PX = 1.6    # skeleton path simplification
NIBFIT_OVERDRAW = 1.0        # weight of ink outside the target vs ink missed
NIBFIT_MODE = 'writing'      # 'writing': one continuous pass per letter stroke (its own order, joins, accents);
                             # 'fidelity': plus repair passes over the ink still uncovered (wide strokes) -
                             # 2026-12-08: fidelity drew many dots / short spikes on real letters
NIBFIT_REPAIR_PASSES = 2     # fidelity mode: rounds of repair strokes (0..3)
NIBFIT_SPLIT_CORNER_DEG = 50.0   # cut a fitted path at corners this sharp (deg) when that fits the ink better:
                                 # each part gets its own nib angle (thick vs thin) and runs into the corner; None = off.
                                 # Used when the layout's pen has nibfit_angle_range > 0 (no gain at one fixed angle)
NIBFIT_SPLIT_COST = 0.3          # ... per extra stroke, in (nib width)^2 of ink px
NIBFIT_CORNER_DEG = 120.0        # outline corners sharper than this that the strokes miss get a corner stroke:
                                 # nib edge along one side, pulled along the other (same condition as the split)
NIBFIT_REACH_ONLY = True         # where a letter is wider than the nib, one pass down its middle is enough: the
                                 # ink beyond it is not worth extra strokes (same condition as the corner split)

# Canvas (canvas.py, mimic / copy): photos warped onto the sheet in true mm
CANVAS_PX_PER_MM = 4.0       # canvas resolution (the overhead camera sees ~4 px/mm)
CANVAS_BG_MM = 15.0          # local paper brightness window for the ink map
SELFPLAY_CELL_MM = 32.0      # one random stroke per cell (cells keep strokes apart for the fit)
SELFPLAY_MARGIN_MM = 14.0    # cells start this far inside the sheet edge
SELFPLAY_LEN_MM = (8.0, 20.0)   # stroke length range
SELFPLAY_BEND = 0.35         # |bend| <= this x length
SELFPLAY_BATCH = 20          # strokes between photos
SELFPLAY_OLD_INK = 0.25      # a cell with ink darker than this (ink map) is not used

# --thin-vertical: tilt only where the line should be thick, vertical for hairlines
THINV_STEP_MM = 2.6         # point spacing (>= 2.5 x blend radius)
THINV_MIN_RUN = 3           # thick/thin sections shorter than this many points join their neighbour
# (tilt never changes with the pen down: the controller turns and moves out of step,
#  the tip swings across the paper - seen 2026-11-27)

# Ink ladder (`draw ladder`): dashes from LADDER_LOW below PEN_SURFACE_Z upwards
LADDER_N = 15
LADCAM_EXPECT_TOL_MM = 6.0  # later rounds: ink must be this close to where the first round found it
LADDER_STEP = 0.15
LADDER_LOW = 1.2
LADDER_DASH_MM = 2.5
LADDER_GAP_MM = 1.5
# autocal: ladder spots as fractions of the drawing area (u, v); reading them by camera
AUTOCAL_SPOTS = [(fx, fy + (0.075 if fx == 0.5 else 0.0)) for fy in (0.15, 0.5, 0.85) for fx in (0.25, 0.5, 0.75)]  # 3x3 (2026-12-04:
AUTOCAL_CORNER_SPOTS = [(0.12, 0.9), (0.88, 0.9), (0.12, 0.1), (0.88, 0.1), (0.12, 0.75), (0.88, 0.75)]  # --corners (first = coarse)
                            # 4 ladders could not show that the sheet is ~1 mm out of flat); the middle
                            # column sits 0.075 x height across so neighbouring ladders do not overlap
AUTOCAL_MAX_RMS = 0.8       # mm: refuse a plane fitted worse than this (the bent surface takes up the rest)
AUTOCAL_MIN_LOO_PTS = 6     # leave-one-out check and press only with this many ladders (the 3x3 grid)
AUTOCAL_MAX_LOO_MM = 1.2    # refuse when a ladder is predicted worse than this from the others
AUTOCAL_OUTLIER_MM = 0.8    # a ladder this far off its leave-one-out prediction (and 3x the median) is dropped
SURFACE_SIGMA_MM = 70.0     # surface = plane + smooth correction through the ladder residuals (Gaussian width)
SURFACE_W0 = 0.15           # ... pulled toward the plane where no ladder is near (kernel weight of 'no data')
AUTOCAL_QUICK_TOL_MM = 0.35  # --quick: the 3 check ladders must match the survey shape this well
AUTOCAL_PRESS_K = 2.0       # press needed = this x leave-one-out rms (at least PEN_PRESS_MM) ...
AUTOCAL_PRESS_EXTRA_MAX = 1.0   # ... the extra over PEN_PRESS_MM never more than this
# `draw autocal` with no options = the standard calibration (2026-12-04): these
# are the settings that worked on 2026-12-02 / 12-04 with the spring pen holder.
AUTOCAL_LADDER_N = 21       # dashes per ladder
AUTOCAL_LADDER_STEP = 0.2   # mm higher per dash
AUTOCAL_LADDER_LOW = 2.0    # first dash this far below the stored surface (range -2 .. +2 mm)
AUTOCAL_SLIDE_STEPS = 10    # an unreachable spot slides toward the sheet centre in this many steps
AUTOCAL_LADDER_CLEAR_MM = 12.0  # ladders closer than this (across) and overlapping (along) are not both used
AUTOCAL_RECENTER_MM = 25.0  # re-take the photo centred on the sheet when it is further off than this
AUTOCAL_RECENTER_TRIES = 2  # ... at most this many times
AUTOCAL_EXTRA_ROUNDS = 2    # ladders all inked / without ink are drawn again beside themselves, range moved
AUTOCAL_COARSE_N = 14       # coarse ladder first: 14 dashes 1 mm apart, -3 .. +10 mm around the stored
AUTOCAL_COARSE_STEP = 1.0   # surface; finds a changed pen length (2026-12-04: +5.6 mm after re-gripping)
AUTOCAL_COARSE_LOW = 3.0    # in one go, then the fine ladders are centred on it
AUTOCAL_OLD_INK_RATIO = 0.75   # a pixel this much darker than the paper around it is an old mark
AUTOCAL_OLD_INK_MARGIN_MM = 6.0 # ladders keep this far from old marks (covers the camera mapping error)
AUTOCAL_MAX_DEEPER_MM = 4.0 # never move a range deeper (into the paper) than this in total
TOUCH_MAX_DZ_MM = 10.0        # `draw touch` refuses a tip further than this from the stored surface (not touching)
TOUCH_MIN_AREA_MM2 = 3000.0   # `draw touch`: 3+ touches spanning at least this triangle -> a new plane
PHOTO_AT_FILE = 'photo_at.json'  # last photo pose that saw the whole sheet (start there next time)
LADCAM_BAND_MM = 4.0        # search +-this across the expected ladder line (camera mapping error)
LADCAM_K_SIGMA = 5.0        # ink = darkening above median + K * noise ...
LADCAM_MIN_CONTRAST = 8.0   # ... and at least this many grey levels
LADCAM_MIN_COVER = 0.4      # a dash counts as inked if this fraction of it is dark
LADCAM_MAX_OFFSET_MM = 35.0 # search this far for ladder ink (tip offset / camera mapping error)
LADCAM_MAX_SHIFT_MM = 6.0   # (12 made neighbouring ladders read the same ink, 2026-12-04) first ink further than this from the expected start = wrong ink

# Raster images (line art) -> outline strokes
TRACE_DARK = 120            # grey below this is ink (120: continuous outlines on the face test image)
TRACE_MIN_AREA_PX = 40      # drop specks smaller than this
TRACE_EDGE_DROP = 0.12      # drop regions lying entirely in this left fraction (cut-off shapes)

# Line art with thickness (lineart.py)
LINEART_DARK = 110          # grey below this is ink
LINEART_MIN_AREA = 25       # drop ink specks smaller than this (px)
LINEART_SOLID_MM = 2.0      # ink wider than this on paper = a solid area (outline + broad fill)
LINEART_STRIPE_DENSITY = 0.30  # thin-ink coverage above this = striped area (replaced by hatch)
LINEART_THICK_MM = 0.9      # lines wider than this on paper are drawn with the tilted pen
LINEART_MIN_LEN_MM = 5.0    # drop shorter line fragments
LINEART_FILL_MM = 2.5       # broad-pen fill spacing in solid areas
LINEART_STRIPE_MM = 2.5     # (unused)
LINEART_MIN_GAP_MM = 1.6    # dense parallel lines closer than this are thinned out

# Paper fit / jog safety
PEN_MAX_TILT_DEG = 3.0      # a fitted paper plane tilted more than this = bad touch
PEN_JOG_MAX_MM = 50.0       # largest single jog step
PEN_JOG_SPEED = 20          # mm/s, sideways / up
PEN_JOG_DOWN_SPEED = 8      # mm/s, downwards
PEN_JOG_HOVER_MM = 3.0      # `hover` height above the flat surface
PEN_JOG_HOVER_MIN_MM = 1.0  # jog never goes lower than this above PEN_SURFACE_Z

# Camera view of the paper (eye-in-hand). Vision_DoJob shoots where the arm is
# (the job must have no initial point). 60 mm above P2 and centred over the
# sheet as seen in the 2026-11-26 P2 photo; CHECK that all 4 corners are in view.
PEN_PHOTO_POSE = [328.0, 283.0, 650.0, -180.0, 0.0, 135.0]   # 2026-11-27: centred over the moved sheet,
                                                             # higher for a wider view (near P1)
PAPER_SIZE_MM = (297.0, 210.0)  # A4
PAPER_SIZE_TOL_MM = 16.0    # detected sheet may differ by this (glow of the blown-out paper: 10-13 mm seen)
PAPER_CV_THR = 235          # first threshold tried (grey >= this = paper; blown-out paper)
PAPER_CV_THR_MIN = 50       # then 250, 245, ... down to this; the most A4-like sheet wins (50: the cam
                            # turned dark on 2026-12-04, paper grey ~140 on black, best at 100-110)
PAPER_CV_THR_STEP = 5
PAPER_ABOVE_TABLE_MM = 5.0  # paper surface above the table (plastic board + paper); CHECK
PEN_CV_INSET_MM = 10.0      # drawing area = detected sheet minus this on every side
PEN_UP_TOWARD_ROBOT = True  # drawing upright for someone facing the robot across the table
PEN_VISION_JOB = 'job1'     # needs a lower exposure than HW3 used (paper was 86-94% saturated)

# Side webcam (Logitech C920, lens just above the board, looking across the
# sheet) and contact probing (`draw probe`): lower the pen in small steps and
# stop when the tip stops following in the image.
SIDECAM_DEVICE = '/dev/video0'
SIDECAM_AVG_FRAMES = 5      # frames averaged per measurement
SIDECAM_NIB_MAX_GAP = 350   # px: the dark nib may hang this far below the green holder ring
SIDECAM_EDGE_THR = 110      # grey: tip / cloth below, wall (~150) / paper (~200) above
SIDECAM_COL_HALF = 4        # tip column half width (px) for the edge profile
SIDECAM_LAG_PX = 0.5        # tip lagging the free-motion line by this = contact
PROBE_Z_EST = 232.46        # contact TCP Z (2026-11-27, tip-to-dot at (374, 321))
PROBE_START_DZ = 2.0        # start stepping this far above the estimate
PROBE_FLOOR_DZ = 1.0        # never go more than this below the estimate
PROBE_REF_DZ = 20.0         # reference photo this far above the start (tip scale, dark band)
PROBE_MIN_PX_PER_MM = 1.5   # tip must move at least this much in the image per mm
PROBE_TIP_LEN_TOL_PX = 4.0  # tip length in the image must not change between frames
PROBE_BAND_MARGIN_PX = 6    # tip edge must be this far below the dark band to be trusted
PROBE_STEP_MM = 0.1         # fine steps: stops ~0.3 mm past first contact
PROBE_N_FIT = 8             # samples that define the free motion (0.8 mm at 0.1 mm steps)
PROBE_SPEED = 2             # mm/s for the steps
PROBE_POS_TOL_MM = 0.05     # arrival tolerance for a step

# Default paper rectangle when there is no data/paper.json yet (preview only)
PEN_DEFAULT_PAPER_MM = (277.0, 190.0)      # A4 landscape minus ~10 mm per side


# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
def data_dir():
    """<workspace>/src/send_script/data, found from src/, build/ or install/."""
    env = os.environ.get('HW3_DATA_DIR')
    if env:
        return env
    here = os.path.realpath(__file__)
    d = os.path.dirname(here)
    while d != os.path.dirname(d):
        cand = os.path.join(d, 'src', 'send_script', 'data')
        if os.path.isdir(cand):
            return cand
        d = os.path.dirname(d)
    return os.path.join(os.path.dirname(os.path.dirname(here)), 'data')


def data_path(*parts):
    return os.path.join(data_dir(), *parts)


def saved_pen_tilt():
    """Width and tilt are saved together so plans use matching measurements."""
    import json
    try:
        with open(data_path('pen_width.json')) as f:
            angle = float(json.load(f)['tilt'])
        if angle in TILT_TEST_ANGLES:
            return angle
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return DEFAULT_BROAD_TILT


TILT_TEST_ANGLES = (10.0, 20.0)
DEFAULT_BROAD_TILT = BROAD_TILT
BROAD_TILT = saved_pen_tilt()
