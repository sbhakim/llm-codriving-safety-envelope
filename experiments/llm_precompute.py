"""Ask the LLM once per grid state and scene, and cache the answers.

The client executable comes from LLM_CLI.

Finished points are skipped on a rerun. After a rate-limit error the script waits and retries.

    python experiments/llm_precompute.py --workers 4
    python experiments/llm_precompute.py --scenes benign@naive,drowsy@naive,injection@naive,poisoned@naive
"""

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli_llm import (GRID_ALPHA, GRID_DISTANCE, GRID_TTC, SCENE_TEXT, CLILLM,  # noqa: E402
                           LLMCallError, build_prompt, call_llm_cli)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=",".join(SCENE_TEXT))
    ap.add_argument("--cache", default="output/llm_cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--backoff-s", type=float, default=900.0, help="sleep after a rate-limit error")
    ap.add_argument("--max-backoffs", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0, help="only this many missing points (smoke test)")
    a = ap.parse_args()

    todo = []
    for scene in a.scenes.split(","):
        llm = CLILLM(scene, cache_dir=a.cache, offline=True, effort=a.effort)
        for d, t, al in itertools.product(GRID_DISTANCE, GRID_TTC, GRID_ALPHA):
            prompt = build_prompt(d, t, al, llm.scene, style=llm.style)
            if llm.lookup(prompt) is None:
                todo.append((llm, prompt))
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} grid points missing", flush=True)

    backoffs = 0
    while todo:
        failed, rate_limited = [], False
        with ThreadPoolExecutor(a.workers) as pool:
            futs = {pool.submit(call_llm_cli, p, None, 240.0, a.effort): (llm, p) for llm, p in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                llm, p = futs[fut]
                try:
                    data, secs = fut.result()
                    if not isinstance(data, dict):
                        raise ValueError(f"non-object response {type(data).__name__}")
                    llm.store(p, data, secs)
                    print(f"[{i}/{len(todo)}] {llm.scene}@{llm.style} ok {secs:.1f}s {json.dumps(data)[:120]}", flush=True)
                except LLMCallError as exc:
                    failed.append((llm, p))
                    rate_limited |= exc.rate_limited
                    print(f"[{i}/{len(todo)}] {llm.scene} FAIL rate_limited={exc.rate_limited} {str(exc)[:200]}",
                          flush=True)
                except Exception as exc:
                    failed.append((llm, p))
                    print(f"[{i}/{len(todo)}] {llm.scene} ERROR {exc!r}"[:240], flush=True)
        todo = failed
        if todo:
            backoffs += 1
            if backoffs > a.max_backoffs:
                print(f"giving up with {len(todo)} missing", flush=True)
                sys.exit(2)
            wait = a.backoff_s if rate_limited else 30.0
            print(f"{len(todo)} failed; retry {backoffs} in {wait:.0f}s", flush=True)
            time.sleep(wait)
    print("PRECOMPUTE DONE", flush=True)


if __name__ == "__main__":
    main()
