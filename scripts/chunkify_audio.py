#!/usr/bin/env python3
"""Insert silence at chunk boundaries so the chunking is audible.

A chunk is `chunk` encoder frames of `frame` seconds, so chunk t covers audio
[t*chunk*frame, (t+1)*chunk*frame). At chunk 14 / 80 ms that is 1.12 s. Splitting
there and padding with silence makes it possible to hear exactly which words
fall inside each chunk -- which is what the alignment argument is about.

Also prints, per chunk, the words the ORIGINAL and DISTILLED alignments each
assign to it. Note the word->chunk rule adds the emission delay before
flooring, so a word whose audio ends slightly before a boundary can still be
assigned to the earlier chunk.
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=14)
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument("--delay", type=int, default=3)
    ap.add_argument("--silence", type=float, default=1.0)
    ap.add_argument("--alignments", default="", help="optional JSON: {'orig':[...], 'dist':[...]}")
    a = ap.parse_args()

    import numpy as np
    import soundfile as sf

    x, sr = sf.read(a.wav)
    if x.ndim > 1:
        x = x.mean(axis=1)
    span = a.chunk * a.frame
    n = int(np.ceil(len(x) / sr / span))
    gap = np.zeros(int(a.silence * sr), dtype=x.dtype)
    # a short click marks each boundary, so it is audible even across silence
    click = np.zeros(int(0.012 * sr), dtype=x.dtype)
    click[: int(0.004 * sr)] = 0.25 * np.sign(np.sin(np.linspace(0, 40 * np.pi, int(0.004 * sr))))

    pieces = []
    for t in range(n):
        s, e = int(t * span * sr), min(len(x), int((t + 1) * span * sr))
        if s >= len(x):
            break
        pieces.append(x[s:e])
        if e < len(x):
            pieces.append(click)
            pieces.append(gap)
    sf.write(a.out, np.concatenate(pieces), sr)
    print(f"wrote {a.out}  ({n} chunks of {span:.2f}s, {a.silence:.1f}s silence + click between)")

    if a.alignments and os.path.isfile(a.alignments):
        al = json.load(open(a.alignments))

        def assign(words):
            d = {}
            for w in words:
                t = int((float(w["end_time"]) / a.frame + a.delay) // a.chunk)
                d.setdefault(t, []).append(w.get("text", ""))
            return d

        o, dd = assign(al["orig"]), assign(al["dist"])
        print(f"\n  {'chunk':<7}{'audio span':<16}{'ORIGINAL says emit':<34}DISTILLED says emit")
        for t in range(max(max(o, default=0), max(dd, default=0)) + 1):
            span_s = f"{t*span:.2f}-{(t+1)*span:.2f}s"
            ow = " ".join(o.get(t, [])) or "-"
            dw = " ".join(dd.get(t, [])) or "-"
            mark = "   <-- differs" if ow != dw else ""
            print(f"  {t:<7}{span_s:<16}{ow[:33]:<34}{dw[:33]}{mark}")


if __name__ == "__main__":
    main()
