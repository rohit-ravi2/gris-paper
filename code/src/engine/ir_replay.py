"""Replay one generated task verbosely (diagnosis). usage: python -m engine.ir_replay <seed> <k> [dt] [mixed 0/1]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import task_ir as TI
seed, k = int(sys.argv[1]), int(sys.argv[2]); dt = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3; mixed = len(sys.argv) > 4 and sys.argv[4] == "1"
spec = TI.gen_task(k, seed, mixed=mixed); print("SPEC", json.dumps(spec), flush=True)
r = TI.run_ir(spec, dt, verbose=True); print("REPLAY", json.dumps(r, default=float), flush=True)
