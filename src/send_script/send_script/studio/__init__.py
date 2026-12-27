"""The drawing interface: type letters (or pick a picture, or photograph a drawing), see the
strokes and the predicted ink, and let the robot draw it.

    ./interface.sh                        (from the workspace; sets up ROS and the paths)
    python3 -m send_script.studio         (add --practice: the robot never moves)

  app.py     the window (PyQt5)
  sheet.py   the sheet of paper in it
  worker.py  letters -> strokes -> predicted ink, in its own process
  status.py  the robot's state, in its own process
  runner.py  starts `draw ...` so that STOP (SIGINT) always reaches it

The window must never import cv2: cv2 brings its own Qt plugins, and Qt then aborts the
whole program ("could not load the Qt platform plugin xcb"). Everything with cv2 is in worker.py.
"""
