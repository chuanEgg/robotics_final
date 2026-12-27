# Twisting the Wrist: Tool-Aware Drawing with a Robotic Manipulator

Team 6 final project. A Techman TM5-900 arm draws with a chisel-tip marker. Starting from text or an image, the system plans both the strokes and the rotation of the nib along them. It also provides an ink preview, paper calibration, camera-based copying of drawings, and scoring of the finished result.

**Demo video:** [YouTube](https://www.youtube.com/watch?v=v8xBsLqmaM0)

<p align="center">
  <img src="robot_setup.png" width="320" alt="Hand-drawn concept art: a robot arm holding a marker, with a red arrow labelled DRAW pointing to a yellow scribble on a table">
  <br>
  <em>Original concept art. Actual robot may draw better than this.</em>
</p>

## Authors

| Name | Affiliation |
| --- | --- |
| Hung-An Chen | Dept. of Electrical Engineering, National Taiwan University |
| Yu-Jia Lin | Dept. of Computer Science and Information Engineering, National Taiwan University |
| Joel Lindgren | Dept. of Computer Science, Umeå University |
| Wei-Ting Weng | Dept. of Medicine, National Taiwan University |
| Karolina German | Institute of Photonics and Nanotechnology, Vilnius University |

## Ubuntu

Run all commands from the project root. Practice mode works offline: it plans strokes from text or images without ROS 2 or a robot.

```bash
sudo apt install python3-pyqt5 python3-numpy python3-scipy python3-opencv \
  python3-skimage python3-fonttools python3-matplotlib python3-tk fonts-urw-base35
bash interface.sh --practice
```

Drawing with the real robot uses ROS 2 Jazzy:

1. Source a Techman driver environment that provides `tm_msgs`. If the driver is installed in `~/colcon_ws`, `interface.sh` sources that workspace automatically.
2. Start `tm_driver` and the camera node `image_talker`.
3. Check the paper position and the pen-tip calibration.
4. Run `bash interface.sh`.

### ROS 2 command line

Source ROS 2 and the Techman driver environment, then build the package. This example only generates the drawing plan for `ROBOT`; it does not move the arm.

```bash
colcon build --symlink-install --packages-select send_script
source install/setup.bash
ros2 run send_script draw turn layout:caps_robot_big_w --dry-run
```

## Windows (practice mode only)

Requires Python 3 and PowerShell. Put the project in a folder whose full path contains only English (ASCII) characters, then run from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install PyQt5 numpy scipy opencv-python-headless scikit-image fonttools
$env:PYTHONPATH = (Resolve-Path 'src/send_script').Path
.\.venv\Scripts\python.exe -m send_script.studio --practice
```

## Code structure

Paths are relative to `src/send_script/`.

| Path | Purpose |
| --- | --- |
| `send_script/studio/` | Desktop interface: preview, drawing runs and scoring |
| `send_script/nibfit/`, `send_script/fonts.py` | Glyph processing, stroke planning and nib-rotation planning |
| `send_script/draw.py`, `send_script/robot.py` | Drawing commands, coordinate transforms and ROS 2 control |
| `send_script/papercv.py`, `send_script/quickcal.py`, `send_script/copydraw.py` | Paper detection, calibration and camera-based copying |
| `data/` | Calibration parameters, fonts, glyphs and example layouts |

The optional `draw mimic` feature also needs a PenGPT environment and the InkSight weights. Set their location with `PENGPT_HOME` in `send_script/params.py`.
