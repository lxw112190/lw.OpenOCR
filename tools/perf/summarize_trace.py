"""Summarize the last completed LWOCR_TRACE_FILE request, including CPU pool lanes."""
import argparse
import csv
import json
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

Event = namedtuple("Event", "lane op name start end size calls m k n")


def stats(events):
    end = wall = busy = size = calls = 0
    for e in sorted(events, key=lambda event: event.start):
        wall += max(0, e.end - max(end, e.start))
        end = max(end, e.end)
        busy += e.end - e.start
        size += e.size
        calls += e.calls
    return dict(count=len(events), wall_ms=wall / 1e6, summed_ms=busy / 1e6,
                lane_alloc_mib=size / 2**20, lane_alloc_calls=calls)


def det_balance(groups, threads):
    """Measure worker intervals inside synchronous DET dispatches, including lane zero."""
    workers = sorted(groups.get("worker", ()), key=lambda e: e.start)
    dispatches = sorted(groups.get("parallel", ()), key=lambda e: e.start)
    layers = defaultdict(list)
    cursor = 0
    for dispatch in dispatches:
        while cursor < len(workers) and workers[cursor].start < dispatch.start:
            cursor += 1
        lanes = []
        while cursor < len(workers) and workers[cursor].start < dispatch.end:
            event = workers[cursor]
            cursor += 1
            if event.end <= dispatch.end:
                lanes.append(event)
        if not lanes:
            continue
        for op in ("det.slice", "conv", "dcn", "det.expand", "det.residual_projection"):
            layer = next((e for e in groups.get(op, ())
                          if e.start <= dispatch.start and dispatch.end <= e.end), None)
            if layer:
                layers[op + "/" + layer.name].append((dispatch, lanes))
                break
    result = {}
    for name, jobs in layers.items():
        wall = sum(d.end - d.start for d, _ in jobs)
        busy = sum(w.end - w.start for _, lanes in jobs for w in lanes)
        # Mean per participating lane, summed across dispatches for this layer.
        tail = sum(sum(max(w.end for w in lanes) - w.end for w in lanes) / len(lanes)
                   for _, lanes in jobs)
        result[name] = dict(dispatches=len(jobs), dispatch_ms=wall / 1e6,
                            occupancy=busy / max(1, wall * threads), mean_tail_ms=tail / 1e6)
    return result


def summarize(path, threads):
    groups = defaultdict(list)
    layers = defaultdict(list)
    lanes = defaultdict(list)
    for row in csv.reader(path.read_text().split("request\n")[-1].splitlines()):
        event = Event(int(row[0]), *row[1:3], *map(int, row[3:]))
        groups[event.op].append(event)
        if event.name:
            layers[event.op + "/" + event.name].append(event)
        if event.op == "line":
            lanes[event.lane].append(event)
    total, = groups["total"]
    roots = [total] + [e for e in groups["worker"] if e.lane]
    if any(e.lane >= threads for e in roots):
        raise ValueError("thread count smaller than observed pool")
    modules = {key: stats(events) for key, events in groups.items()}
    jobs = []
    for rec in groups["rec"]:
        rows = {}
        for lane, events in lanes.items():
            lines = [e for e in events if rec.start <= e.start and e.end <= rec.end]
            if lines:
                rows[lane] = dict(busy_ms=stats(lines)["summed_ms"],
                                  tail_ms=(rec.end - max(e.end for e in lines)) / 1e6,
                                  lines=[[e.m, e.k, e.n, (e.end-e.start)/1e6] for e in lines])
        shapes = Counter(f"{h}x{w}" for row in rows.values() for _, h, w, _ in row["lines"])
        paired = [e for e in groups["rec.pair"] if rec.start <= e.start and e.end <= rec.end]
        shapes.update(f"{e.k}x{e.n}" for e in paired)
        busy = sum(r["busy_ms"] for r in rows.values())
        jobs.append(dict(lanes=rows, executed_pairs=len(paired), same_shape=dict(shapes),
                         possible_pairs=sum(count // 2 for count in shapes.values()),
                         line_occupancy=busy
                         * 1e6 / max(1, (rec.end-rec.start)*threads)))
    windows = {}
    for event in groups["det.windows"]:
        row = windows.setdefault(event.name, dict(checked=0, reused=0, total=0))
        row["checked"] += event.m
        row["reused"] += event.k
        row["total"] += event.n
    return dict(det_balance=det_balance(groups, threads), windows=windows,
                allocation_mib=stats(roots)["lane_alloc_mib"], modules=modules,
                rec_batches=jobs, layers={k: stats(v) for k, v in layers.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace, args.threads), indent=2))
