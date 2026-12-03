import sys
from evaluator import freeze, check, holdout

a = sys.argv[1:]
if a[0] == "freeze":
    freeze()
elif a[0] == "check":
    check()
    print("check ok")
elif a[0] == "holdout":
    holdout(int(a[1]) if len(a) > 1 else 200)
