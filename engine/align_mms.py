from __future__ import annotations

import os
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from phones import MmsUnit

_LOCK = threading.Lock()
_BUNDLE = None
_MODEL = None
_ALIGNER = None
_TOKENIZER = None
# bootstrap が model.pt.xz から展開する model.pt。途中までの
# ファイルはこれより小さい（展開は検証後に rename される）。
_MIN_CHECKPOINT_BYTES = 1_000_000_000
_CHECKPOINT_NAME = "model.pt"


def available() -> bool:
    try:
        import torch  # noqa: F401
        import torchaudio  # noqa: F401
        from torchaudio.pipelines import MMS_FA  # noqa: F401
    except Exception:
        return False
    return True


def model_is_loaded() -> bool:
    return _MODEL is not None


def _checkpoint_ready(path: Path, min_bytes: int) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < min_bytes:
            return False
    except OSError:
        return False
    return zipfile.is_zipfile(path)


def checkpoint_path() -> Path:
    """同梱モデルの場所。TORCH_HOME（エンジンフォルダ）配下を指す。"""
    home = os.environ.get("TORCH_HOME")
    root = Path(home) if home else Path(__file__).resolve().parent
    return root / "hub" / "checkpoints" / _CHECKPOINT_NAME


def bundled_model_ready() -> bool:
    """同梱モデルが揃っているか（欠落・途中までのファイルでないか）。"""
    return _checkpoint_ready(checkpoint_path(), _MIN_CHECKPOINT_BYTES)


def load_model() -> None:
    """同梱モデルを読み込む。無ければダウンロードせず失敗させる。

    モデルは .otcex に model.pt.xz として同梱され、bootstrap が
    初回起動時に hub/checkpoints/model.pt へ展開する前提。
    旧配置の探索や自動ダウンロードは行わない。欠落・破損は
    エンジン側で failed（再導入案内）として扱う。
    """
    global _BUNDLE, _MODEL, _ALIGNER, _TOKENIZER
    with _LOCK:
        if _MODEL is not None:
            return
        # get_model() がキャッシュ外へダウンロードに落ちないよう、
        # TORCH_HOME をエンジンフォルダに固定してから呼ぶ。
        os.environ["TORCH_HOME"] = str(Path(__file__).resolve().parent)
        if not bundled_model_ready():
            raise RuntimeError("bundled MMS model is missing or incomplete")
        from torchaudio.pipelines import MMS_FA as bundle

        _BUNDLE = bundle
        _MODEL = bundle.get_model()
        _MODEL.eval()
        _ALIGNER = bundle.get_aligner()
        _TOKENIZER = bundle.get_tokenizer()


@dataclass(frozen=True)
class AlignedChar:
    char: str
    time: float
    end: float
    score: float
    token_index: int
    role: str


def align_chars(y: np.ndarray, sr: int, units: list[MmsUnit]) -> list[AlignedChar]:
    if not units:
        return []
    import torch
    import torchaudio

    load_model()
    assert _BUNDLE is not None and _MODEL is not None
    assert _ALIGNER is not None and _TOKENIZER is not None

    wav = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0)
    if wav.ndim > 2:
        wav = wav.mean(dim=1, keepdim=True)
    if sr != _BUNDLE.sample_rate:
        wav = torchaudio.functional.resample(wav, sr, _BUNDLE.sample_rate)

    letters = [u.char for u in units]
    token_ids = _TOKENIZER(letters)
    with torch.inference_mode():
        emission, _ = _MODEL(wav)
        raw_spans = _ALIGNER(emission[0], token_ids)

    duration = float(len(y) / sr)
    n_frames = int(emission.shape[1])
    if n_frames <= 0:
        raise RuntimeError("MMS emission is empty")
    spf = duration / n_frames

    if len(raw_spans) != len(units):
        raise RuntimeError(f"MMS span count {len(raw_spans)} != {len(units)}")

    out: list[AlignedChar] = []
    for unit, group in zip(units, raw_spans, strict=True):
        if not group:
            raise RuntimeError(f"MMS returned no span for {unit.char!r}")
        start_t = float(group[0].start) * spf
        end_t = float(group[-1].end) * spf
        if end_t <= start_t:
            end_t = start_t + spf
        out.append(
            AlignedChar(
                char=unit.char,
                time=start_t,
                end=end_t,
                score=float(group[0].score),
                token_index=unit.token_index,
                role=unit.role,
            )
        )
    return out
