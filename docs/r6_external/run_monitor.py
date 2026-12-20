# -*- coding: utf-8 -*-
"""Run the R6 focus/monitor.py on an external video with injected onnxruntime libs."""
import sys, runpy, os

LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB)

video, view, px, py, report = sys.argv[1:6]
sys.argv = ["monitor.py", "--video", video, "--view", view, "--point", px, py, "--report", report]
runpy.run_path(LAB + "/focus/monitor.py", run_name="__main__")
