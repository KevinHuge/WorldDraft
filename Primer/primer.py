#!/usr/bin/env python3
"""Prepare or verify first-frame visual hints for draft videos."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import fcntl
import json
import platform
import sys
import tempfile
import uuid
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from agent import Chat, encode_json, run_agent, save_json
from drawing import require
from video_io import ARMS, STEPS, check_input, digest, export_conditions, samples, sha

HERE = Path(__file__).resolve().parent
CASES = tuple(f"{letter}{k:02}" for letter in 'ABCDEF' for k in range(1, 9))
CELLS = tuple(f"P{k}_{a}" for k in range(3) for a in ('AN', 'AA', 'AC'))
SOURCES = ('primer.py', 'agent.py', 'drawing.py', 'video_io.py', 'primer_system.txt',
           'tool_protocol.txt')


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def binding(args):
    cfg = load(HERE / 'settings.json')
    require(cfg['sample_frames'] == list(STEPS) and cfg['max_turns'] == 8
            and cfg['max_crops'] == 2, "unexpected sampling or tool limits")
    versions = {m: version(m) for m in ('av', 'numpy', 'Pillow', 'resvg-py')}
    import cv2, av
    versions.update(opencv=cv2.__version__, python=platform.python_version(),
                    libav={k:list(v) for k,v in av.library_versions.items()})
    return {
        "schema": "primer.conditioning.v2",
        "method": "primer",
        "settings": cfg,
        "versions": versions, "source_sha256": {n:digest(HERE/n) for n in SOURCES},
        "driver": "replay" if args.replay else "live",
        "replay_run_sha256": digest(args.replay / "run.json") if args.replay else None,
    }


@contextmanager
def exclusive(lock):
    """Advisory lock released by the OS on crash. Never remove a live lock."""
    with lock.open('a') as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def init(args):
    require(args.drafts.is_dir(), "pass data/drafts as --drafts")
    args.drafts = args.drafts.resolve()
    args.out = args.out.resolve()
    require(not args.out.is_relative_to(args.drafts), "do not write into the source draft tree")
    config = binding(args)
    if args.replay:
        original = load(args.replay / "run.json")
        for k in ("settings", "schema", "versions", "source_sha256"):
            require(original[k] == config[k], f"replay {k} differs from recorded configuration")
        require(args.out != args.replay.resolve(), "choose a separate output root for replay")
    if args.command == "prepare":
        if args.resume:
            require((args.out / "run.json").exists(), "--resume needs a prior run.json")
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / '.attempts').mkdir()
            (args.out / '.locks').mkdir()
            save_json(args.out / 'run.json', config)
    require(load(args.out / 'run.json') == config,
            "code, environment or settings differ from run.json; start a fresh output directory")
    return config


def inputs(args, family, unit):
    source = args.drafts / family / 'target_prompt.txt'
    prompt = source.read_text(encoding="utf8").strip()
    require(prompt, "empty target prompt")
    metadata = {"case": family, "target_file_sha256": digest(source)}
    require(family in CASES and unit in CELLS, "invalid Primer unit")
    draft, video = check_input(args.drafts, family, unit, prompt)
    metadata.update(video)
    return prompt, draft, metadata


def validate_record(folder, expected, unit):
    manifest = load(folder / 'manifest.json')
    require(manifest['binding'] == expected, f"input/config mismatch for {folder}")
    files = manifest['files_sha256']
    actual = {p.name:digest(p) for p in folder.iterdir() if p.is_file() and p.name != "manifest.json"}
    require(files == actual, f"output hash mismatch for {folder}")
    require(unit in CELLS and "annotation.json" in files and "primer.mp4" in files,
            "incomplete conditioning record")
    require(set(manifest['outputs']) == {'primer'} and manifest['outputs']['primer']['video_sha256']
            == files['primer.mp4'], "video digest mismatch")
    return manifest


def check_attempts(root, family, unit, expected, resume):
    """Only resume an incomplete request after a technical interruption."""
    for prev in (root/'.attempts').glob(f"{family}_{unit}_*"):
        require(resume, f"existing failed attempt for {family}/{unit} needs inspection")
        failure = prev/'failure.json'
        require(failure.is_file(), f"unfinished attempt, inspect before resuming: {prev}")
        data = load(failure)
        require(data['binding'] == expected, f"attempt belongs to another input or configuration: {prev}")
        require(data.get('technical_interruption') is True and not (prev/'turn_08.json').exists()
                and not (prev/'annotation.json').exists(), f"cannot resample a failed model trace: {prev}")


def interrupted(exc):
    import http.client
    import urllib.error
    if isinstance(exc.__cause__, urllib.error.HTTPError):
        return exc.__cause__.code in (408, 429, 500, 502, 503, 504)
    return isinstance(exc, (TimeoutError, ConnectionError, http.client.IncompleteRead, urllib.error.URLError))


def process(args, config, family, unit):
    prompt, draft, inputs_meta = inputs(args, family, unit)
    expected = {"config_sha256": sha(encode_json(config)), "unit": unit, "inputs": inputs_meta}
    root = args.out
    dest = root / family / unit
    read_only = args.command == 'verify'
    if read_only:
        entry = validate_record(dest, expected, unit)
        verify_video_unit(dest, draft, entry, prompt, config)
        return {"status":"verified", "manifest_sha256":digest(dest / 'manifest.json')}
    with exclusive(root / '.locks' / f'{family}_{unit}'):
        if dest.exists():
            entry = validate_record(dest, expected, unit)
            return {"status":"reused", "manifest_sha256":digest(dest / 'manifest.json')}
        check_attempts(root, family, unit, expected, args.resume)
        stage = Path(tempfile.mkdtemp(prefix=f"{family}_{unit}_", dir=root / '.attempts'))
        try:
            replay_unit = args.replay / family / unit if args.replay else None
            if replay_unit:
                recorded = load(replay_unit / 'manifest.json')
                require(recorded['binding']['inputs'] == inputs_meta, "replay input mismatch")
                validate_record(replay_unit, recorded['binding'], unit)
            client = Chat(args.base_url, config['settings'], replay=replay_unit)
            record = {"binding":expected, "started_utc":timestamp(), "method":config["method"],
                      "driver":config["driver"]}
            pictures, tail_hash = samples(draft)
            drawing, note = run_agent(client, config['settings'],
                (HERE/'primer_system.txt').read_text(encoding="utf8"),
                (HERE/'tool_protocol.txt').read_text(encoding="utf8"), pictures, prompt, stage)
            record["review"] = note
            record["outputs"] = export_conditions(draft, tail_hash, pictures[0], drawing, stage)
            require(inputs(args, family, unit)[2] == inputs_meta, "source changed while running")
            record["finished_utc"] = timestamp()
            record["files_sha256"] = {p.name:digest(p) for p in stage.iterdir() if p.is_file()}
            save_json(stage / 'manifest.json', record)
            dest.parent.mkdir(exist_ok=True)
            require(not dest.exists(), "target already exists")
            stage.rename(dest)
        except Exception as exc:
            if stage.is_dir():
                save_json(stage / "failure.json", {"error":str(exc), "utc":timestamp(), "binding":expected,
                                                    "technical_interruption": interrupted(exc)})
            raise
        return {"status":"created", "manifest_sha256":digest(dest / 'manifest.json'),
                "no_cues":record["review"].get("no_cues")}


def verify_video_unit(folder, src, entry, prompt, config):
    """Verify drawing placement and decoded video frames against the recorded actions."""
    from drawing import composite
    from video_io import frames, replace_first
    import numpy as np
    imgs, tail_sha = samples(src)
    final = load(folder / "annotation.json")
    require(final == entry['review'], 'annotation mismatch')
    require(1 <= final["draw_turn"] < final["turns"] <= 8, "bad draw/finish ordering")
    require({p.name for p in folder.glob('turn_*.json')} ==
            {f'turn_{i:02}.json' for i in range(1,final['turns']+1)}, "unexpected set of turns")
    client = Chat("http://127.0.0.1:1/v1", config['settings'], replay=folder)
    inferred, replayed = run_agent(client, config['settings'],
        (HERE/'primer_system.txt').read_text(encoding="utf8"),
        (HERE/'tool_protocol.txt').read_text(encoding="utf8"), imgs, prompt, folder, verify=True)
    require(encode_json(replayed) == encode_json(final), 'annotation differs from replay')
    for arm in ARMS:
        svg = (folder / (arm + ".svg")).read_text(encoding='utf8')
        require(svg == inferred.svg[arm], f"SVG for {arm} differs from annotation")
        image, mask = composite(imgs[0], svg)
        expected = replace_first(next(frames(src)), image, mask)
        path = folder / (arm + '.mp4')
        require(np.array_equal(next(frames(path)).to_ndarray(), expected), f"unexpected {arm} first frame")
        require(samples(path)[1] == tail_sha == entry['outputs'][arm]['frames_1_to_80_decoded_yuv420p_sha256'],
                f"unexpected {arm} tail")


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify"))
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replay", type=Path, help="replay logged model actions from an existing run, offline")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--cells", choices=CELLS, nargs="+", default=CELLS)
    args = parser.parse_args(argv)
    config = init(args)
    jobs = [(case, unit) for case in dict.fromkeys(args.cases) for unit in dict.fromkeys(args.cells)]
    log = (args.out / ("invocation_" + uuid.uuid4().hex + ".jsonl")).open("x") if args.command == "prepare" else None
    failures = 0
    try:
        for family, unit in jobs:
            try:
                # Isolate the native image-processing state of each draft.
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    status = pool.submit(process, args, config, family, unit).result()
            except Exception as exc:
                status = {"status": "failed", "error": str(exc)}
                failures += 1
            line = json.dumps(dict(case=family, unit=unit, utc=timestamp(), **status), ensure_ascii=False)
            print(line, flush=True)
            if log:
                print(line, file=log, flush=True)
    finally:
        if log:
            log.close()
    print(f"Completed {len(jobs)-failures}/{len(jobs)} requested units, {failures} failed.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(cli())
