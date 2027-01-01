"""Read only public draft videos, targets, and preprocessing metadata."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from drawing import W, H, ARMS, composite, require

FPS, N = 16, 81
STEPS = (0,20,40,60,80)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fp:
        for data in iter(lambda: fp.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def locate(root, family, cell):
    label = family + '_' + cell
    base = Path(root, family, label)
    return base / (label + '.mp4'), base / 'preprocessing.json'


def check_input(root, family, cell, prompt):
    draft, meta = locate(root, family, cell)
    info = json.loads(meta.read_text(encoding='utf8'))
    checks = {"case": family, "cell": family + '_' + cell, "draft_sha256": digest(draft),
              "prompt_sha256": sha(prompt.encode('utf8')), "frames": N, "fps": FPS}
    for key, expected in checks.items():
        require(info.get(key) == expected, f"Incorrect metadata or changed input: {draft} {key}")
    checks["metadata_sha256"] = digest(meta)
    return draft, checks


def frames(video):
    with av.open(str(video), "r") as f:
        stream = f.streams.video[0]
        require((stream.codec_context.width, stream.codec_context.height) == (W, H) and stream.average_rate == FPS,
                f"Expected {W}x{H}, {FPS}fps")
        stream.codec_context.thread_count = 1
        count = 0
        for i, frame in enumerate(f.decode(video=0)):
            require(frame.format.name == 'yuv420p', f"Unsupported {frame.format.name} pixel format")
            require(frame.pts * frame.time_base == Fraction(i, FPS), f"Incorrect timestamp {i}")
            count += 1
            yield frame
        require(count == N, f"Unexpected frame count: {count}")


def samples(video):
    images = {}
    tail = hashlib.sha256()
    for i, frame in enumerate(frames(video)):
        if i in STEPS:
            images[i] = frame.to_image().convert("RGB")
        if i:
            tail.update(frame.to_ndarray().tobytes())
    return images, tail.hexdigest()


def replace_first(frame, image, mask):
    """Preserve every *unmarked* Y and every untouched 2x2 chroma sample."""
    raw = frame.to_ndarray()
    drawn = av.VideoFrame.from_image(image).reformat(format='yuv420p').to_ndarray()
    chroma = mask.reshape(H // 2, 2, W // 2, 2).any(axis=(1, 3)).reshape(H // 4, W)
    planes = np.concatenate((mask, chroma, chroma))
    raw[planes] = drawn[planes]
    return raw


def export_conditions(video, tail_sha, image, result, folder):
    """Verify all decoded YUV planes after writing; fail before publication on mismatch."""
    metadata = {}
    for arm in ARMS:
        svg = result.svg[arm]
        (folder / f"{arm}.svg").write_text(svg, encoding='utf8')
        target, mask = composite(image, svg)
        target.save(folder / f"{arm}.png")
        dest = folder / f"{arm}.mp4"
        with av.open(str(dest), mode='w') as out:
            stream = out.add_stream("libx264", rate=FPS)
            stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = W, H, "yuv420p"
            stream.codec_context.thread_count = 1
            stream.codec_context.options = {"qp": "0", "preset": "veryfast"}
            for i, frame in enumerate(frames(video)):
                if i == 0:
                    before = frame.to_ndarray()
                    expected = replace_first(frame, target, mask)
                    frame = av.VideoFrame.from_ndarray(expected, format='yuv420p')
                frame.pts = i
                frame.time_base = Fraction(1, FPS)
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        decoded_tail = hashlib.sha256()
        for i, frame in enumerate(frames(dest)):
            arr = frame.to_ndarray()
            if i:
                decoded_tail.update(arr.tobytes())
            else:
                require(np.array_equal(arr, expected), "encoded first frame differs from expected YUV")
        require(tail_sha == decoded_tail.hexdigest(), f"{arm}: modification after frame 0")
        metadata[arm] = {
            "video_sha256": digest(dest), "input_frame0_yuv_sha256": sha(before.tobytes()),
            "output_frame0_yuv_sha256": sha(expected.tobytes()), "mask_pixels": int(mask.sum()),
            "changed_luma_pixels": int((expected[:H] != before[:H]).sum()),
            "frames_1_to_80_decoded_yuv420p_sha256": tail_sha,
            "identical_to_baseline": bool(np.array_equal(before, expected)),
            "verified_frames": N, "width": W, "height": H, "fps": FPS, "encoder": "libx264 qp=0",
        }
    return metadata
