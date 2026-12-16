"""Runs an evaluation in a separate process tree with a wall-clock timeout."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _kill_tree(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_evaluation(spec: dict, timeout_s: float) -> dict:
    with tempfile.TemporaryDirectory(prefix="malamea_eval_") as tmp:
        spec_path = os.path.join(tmp, "spec.json")
        out_path = os.path.join(tmp, "out.json")
        with open(spec_path, "w", encoding="utf-8") as fh:
            json.dump(spec, fh)
        kwargs = {"cwd": ROOT, "stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        t0 = time.time()
        proc = subprocess.Popen([sys.executable, "-m", "malamea.evaluate", spec_path, out_path], **kwargs)
        try:
            _, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.communicate()
            return {"valid": False, "timeout": True, "eval_time": time.time() - t0,
                    "error": f"The algorithm did not finish within the time limit of {timeout_s:.0f} s "
                             f"for the full benchmark. Reduce its computational cost per evaluation."}
        if not os.path.exists(out_path):
            msg = (err or b"").decode("utf-8", "replace")[-2500:]
            return {"valid": False, "eval_time": time.time() - t0,
                    "error": "Evaluation process crashed:\n" + msg}
        with open(out_path, encoding="utf-8") as fh:
            return json.load(fh)
