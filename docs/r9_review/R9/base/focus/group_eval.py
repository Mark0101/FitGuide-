from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import score,arguments
from group import Grouped
if __name__=='__main__':
    score(arguments(),('base','local','group'),Grouped,('group.py','group_cache.py','group_eval.py'))
