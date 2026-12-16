"""区間（Span）と、その整形。本体と音響エンジンで共用する形の定義。"""

from __future__ import annotations

from dataclasses import dataclass

from phones import SILENCE_LABEL


@dataclass
class Span:
    start: float
    end: float
    label: str
    token: str


def clean_spans(spans: list[Span], duration: float) -> list[Span]:
    if not spans:
        return [Span(0.0, duration, SILENCE_LABEL, "")]
    spans = sorted(spans, key=lambda s: s.start)
    out: list[Span] = []
    for span in spans:
        start = max(0.0, span.start)
        end = min(duration, span.end)
        if end - start < 0.005:
            continue
        if out and abs(span.start - out[-1].end) > 0.0001:
            gap_start = out[-1].end
            if start > gap_start + 0.005:
                out.append(Span(gap_start, start, SILENCE_LABEL, ""))
        out.append(Span(start, end, span.label, span.token))
    if out[0].start > 0.005:
        out.insert(0, Span(0.0, out[0].start, SILENCE_LABEL, ""))
    else:
        out[0] = Span(0.0, out[0].end, out[0].label, out[0].token)
    if duration - out[-1].end > 0.005:
        out.append(Span(out[-1].end, duration, SILENCE_LABEL, ""))
    else:
        last = out[-1]
        out[-1] = Span(last.start, duration, last.label, last.token)
    merged: list[Span] = []
    for span in out:
        if (
            merged
            and span.label == SILENCE_LABEL
            and merged[-1].label == SILENCE_LABEL
            and abs(merged[-1].end - span.start) <= 0.001
        ):
            prev = merged[-1]
            merged[-1] = Span(prev.start, span.end, SILENCE_LABEL, prev.token or span.token)
            continue
        merged.append(span)
    return merged
