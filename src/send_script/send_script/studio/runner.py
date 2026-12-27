"""python3 -m send_script.studio.runner MODE ... = `draw MODE ...`, with Ctrl-C (SIGINT) always on.

A program started in the background can inherit "ignore SIGINT"; Python then never raises
KeyboardInterrupt and STOP would do nothing. Setting the handler here makes STOP reliable."""
import signal
import sys


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    from send_script import draw
    draw.main(sys.argv[1:])


if __name__ == '__main__':
    main()
