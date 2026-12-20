import sys, runpy
LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/r6_v11_proposal/lab"
sys.path.insert(0, LIB)
sys.path.insert(0, LAB + "/focus")
sys.path.insert(0, LAB + "/lock")
video, view, px, py, report = sys.argv[1:6]
sys.argv = ["monitor.py", "--video", video, "--view", view, "--point", px, py, "--report", report]
runpy.run_path(LAB + "/focus/monitor.py", run_name="__main__")
