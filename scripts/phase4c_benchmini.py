#!/usr/bin/env python3
"""Phase 4b(iteration-b) bench-mini generation against fork API on test-machine.
Standard level=1 (30 tasks incl level0), temp0, thinking default of fork,
max_tokens 8192. Resumable jsonl with full replies for offline scoring
(node/cpp/sql on VM, java on test-machine). Usage: phase4c_benchmini.py LABEL OUT.jsonl
"""
import json, pathlib, sys, time, urllib.request
sys.path.insert(0, str(pathlib.Path.home() / "Desktop/CT_Harness/benchmarks/christeck-bench-mini"))
from minilib import load_tasks, prompt_for

BASE = "http://127.0.0.1:8080/v1/chat/completions"

def main():
    label, outfile = sys.argv[1], pathlib.Path(sys.argv[2])
    done = set()
    if outfile.exists():
        for line in outfile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    tasks = load_tasks(1)
    print("tasks", len(tasks), "done", len(done), flush=True)
    with outfile.open("a", encoding="utf-8") as f:
        for task in tasks:
            if task["id"] in done:
                continue
            body = {"model": "qwen4-35b-a3b-ud-q4_k_xl",
                    "messages": [{"role": "user", "content": prompt_for(task)}],
                    "temperature": 0, "max_tokens": 8192}
            req = urllib.request.Request(BASE, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=1800) as r:
                    out = json.loads(r.read().decode("utf-8"))
                msg = out["choices"][0]["message"]
                row = {"id": task["id"], "label": label, "level": task["level"],
                       "runner": task["runner"], "layer": task["layer"],
                       "content": msg.get("content") or "",
                       "reasoning_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                       "finish": out["choices"][0].get("finish_reason"),
                       "usage": out.get("usage"), "secs": round(time.time() - t0, 2)}
            except Exception as e:
                row = {"id": task["id"], "label": label, "level": task["level"],
                       "runner": task["runner"], "layer": task["layer"],
                       "content": "", "error": repr(e)[:300],
                       "secs": round(time.time() - t0, 2)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            print(label, task["id"], row.get("finish"), row["secs"],
                  (row.get("usage") or {}).get("completion_tokens"), flush=True)
    print("BENCHMINI_GEN_DONE", label)

if __name__ == "__main__":
    main()
