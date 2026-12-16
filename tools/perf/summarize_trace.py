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
        busy = sum(r["busy_ms"] for r in rows.values())
        jobs.append(dict(lanes=rows, same_shape=dict(shapes),
                         possible_pairs=sum(count // 2 for count in shapes.values()),
                         line_occupancy=busy
                         * 1e6 / max(1, (rec.end-rec.start)*threads)))
    return dict(allocation_mib=stats(roots)["lane_alloc_mib"], modules=modules,
                rec_batches=jobs, layers={k: stats(v) for k, v in layers.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace, args.threads), indent=2))
