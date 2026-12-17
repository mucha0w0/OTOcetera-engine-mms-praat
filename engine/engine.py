"""MMS+Praat エンジン（otocetera.mms.praat、apiVersion 1）。

MMS の強制アライメントと Praat（Parselmouth）で音素の区間を推定する
自己完結エンジン。本体内蔵だった precision 経路を、エンジンフォルダ
単体で動く形にしたもの。推定部品（precision / align_mms /
praat_refine / cv_edge と、共通部品 segment / features / breath /
parser / phones / spans / wavload）は本体 `otocetera/` からの複製で、
本体パッケージには依存しない。breath は Parselmouth 同梱のため
Praat 経路を生かす（音響エンジンの複製は RMS 固定）。

起動は manifest の command（``{python} bootstrap.py``）経由で、
bootstrap.py が同梱ランタイム（python.zip）を展開してこのファイルを
同梱 Python で起動する。モデルはエンジンフォルダ内の
``hub/checkpoints/model.pt`` を読む（TORCH_HOME はエンジンフォルダ）。
モデルやランタイムが欠けている場合はダウンロードに落とさず、
hello の応答として failed（再導入案内）を返す。

入口の形は公式テンプレート（examples/engine-template/engine.py）の
``_serve`` を土台にし、モデル読み込みを ready 前に行う点と、
ファイル単位の問題を reject・初期化失敗を failed に分ける点が違う。
"""

from __future__ import annotations

import contextlib
import faulthandler
import json
import os
import queue
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
# 同梱 Python の ._pth の "." はランタイムフォルダを指し、エンジン
# フォルダは sys.path に入らない。エンジン内モジュール（フラット配置）
# を読めるよう、自分のフォルダを先頭へ足す（bootstrap.py も
# PYTHONPATH で同じ場所を指すが、こちらが正）。
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
# モデルは同梱の hub/checkpoints/model.pt だけを読む。
os.environ["TORCH_HOME"] = str(ENGINE_DIR)
os.environ.setdefault("TQDM_DISABLE", "1")
# bootstrap 経由でない直接起動でも、numpy import 前に OpenBLAS を
# 1スレッドへ固定する（本体経由で import 中に止まる事例への対策。
# bootstrap.py の _child_env が正で、こちらは保険）。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("GOTO_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_MAIN_FREE", "1")
# numpy 同梱 OpenBLAS の libgfortran 初期化が、開いたままの stdin
# パイプで止まる事例への保険（正は _stdin_devnull での切り替え）。
os.environ.setdefault("GFORTRAN_UNBUFFERED_PRECONNECTED", "1")

API_VERSION = 1

_MODEL_MISSING_MESSAGE = "モデルが見つかりません。エンジンを再導入してください。"
_RUNTIME_MISSING_MESSAGE = "エンジンのランタイムを読み込めませんでした。エンジンを再導入してください。"


class Reject(Exception):
    """このファイルは解析できない、という合図（reject）。

    引数の文言は利用者に表示される。プロセスは生きたまま次の
    ファイルへ進む。
    """


class Failed(Exception):
    """エンジン自体が使えない、という合図（failed）。

    モデル・ランタイムの欠落や初期化失敗。引数の文言は利用者に
    表示され、残りのファイルの解析は止まる。
    """


_STARTED = time.monotonic()


def _stage(label: str) -> None:
    """初期化の段階を stderr へ残す（bootstrap が engine.log へ転記する）。

    本体経由でだけ起動が止まる場合に、import・モデル確認・読み込みの
    どこで止まったか分かるようにするための診断。
    """
    elapsed = time.monotonic() - _STARTED
    print(f"[otocetera.mms.praat] +{elapsed:.1f}s {label}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def _stderr_heartbeat(label: str, interval: float = 10.0) -> Iterator[None]:
    """処理中、stderr へ定期的に1行出す。

    本体の ready 待ち（180秒）と解析中の無活動計測は stderr の行出力で
    延びる。モデル読み込みのように進捗行を出せない区間でも、改行付き・
    flush 済みの行を定期的に出して打ち切られないようにする。
    """
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(interval):
            print(f"[otocetera.mms.praat] {label}", file=sys.stderr, flush=True)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()


@contextlib.contextmanager
def _stdin_devnull(enabled: bool) -> Iterator[None]:
    """初期化のあいだだけ fd 0 を devnull へ切り替える。

    numpy 同梱 OpenBLAS（MinGW gfortran ビルド）の libgfortran
    初期化は stdin を調べるため、hello を読んだあとデータが来ない
    開いたままのパイプが stdin だと、import 中に止まることがある
    （OpenBLAS の既知事例。単体実行は stdin が EOF なので止まらない）。
    Fortran の標準入力はこのエンジンでは使わないので、import と
    モデル読み込みのあいだ fd 0 を devnull にして、終わったら
    プロトコル用のパイプへ戻す。読み手スレッドはこのあいだ
    次の行を読まないよう止めてある（_serve の resume）。
    """
    if not enabled:
        yield
        return
    try:
        saved = os.dup(0)
    except OSError:
        yield
        return
    devnull = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(devnull, 0)
        _stage("初期化中は標準入力を切り離します")
        yield
    finally:
        os.dup2(saved, 0)
        os.close(devnull)
        os.close(saved)


def _initialize() -> None:
    """モデルを読み込む。hello の応答（ready）前に 1 回だけ呼ぶ。

    失敗は Failed にして、ready を返さずに failed を返す。
    """
    # import（torch 等）からモデル読み込みまで無音区間を作らない。
    # 本体の ready 待ち 180 秒は stderr 出力で延びる。bootstrap.py 側でも
    # ready までハートビートを出すが、こちら単体でも成立させる。
    _stage(
        f"初期化開始: python={sys.executable} cwd={os.getcwd()} "
        f"TORCH_HOME={os.environ.get('TORCH_HOME', '(未設定)')} "
        f"PYTHONPATH={os.environ.get('PYTHONPATH', '(未設定)')}"
    )
    # 初期化が長引いたら、止まっている場所のスタックを定期的に残す。
    # 通常は数秒で終わるので、ダンプが出ること自体が異常の合図になる。
    faulthandler.dump_traceback_later(45.0, repeat=True, file=sys.stderr)
    try:
        with _stderr_heartbeat("エンジンを起動しています"):
            try:
                _stage("align_mms を読み込みます")
                import align_mms

                _stage("precision を読み込みます")
                import precision
            except Exception:
                traceback.print_exc(file=sys.stderr)
                raise Failed(_RUNTIME_MISSING_MESSAGE) from None
            # Parselmouth も初期化中に読み込む。解析中の遅延 import
            # だと stdin パイプが開いた状態での DLL 読み込みになるため。
            _stage("parselmouth を読み込みます")
            try:
                import praat_refine

                praat_refine.available()
            except Exception:
                traceback.print_exc(file=sys.stderr)
            _stage("モデルを確認します")
            if not align_mms.bundled_model_ready():
                raise Failed(_MODEL_MISSING_MESSAGE)
            try:
                _stage("モデルを読み込みます")
                ready = precision.warmup()
            except Exception:
                traceback.print_exc(file=sys.stderr)
                raise Failed(_MODEL_MISSING_MESSAGE) from None
            _stage("初期化が終わりました")
    finally:
        faulthandler.cancel_dump_traceback_later()
    if not ready:
        raise Failed(_RUNTIME_MISSING_MESSAGE)


def _parse_tokens(raw: list[dict]):
    from parser import Token

    tokens = []
    for row in raw:
        if not isinstance(row, dict):
            raise Reject("解析できませんでした。")
        kind = row.get("kind")
        text = row.get("text")
        if not isinstance(kind, str) or not isinstance(text, str):
            raise Reject("解析できませんでした。")
        consonant = row.get("consonant")
        vowel = row.get("vowel")
        tokens.append(
            Token(
                kind=kind,
                text=text,
                consonant=consonant if isinstance(consonant, str) else None,
                vowel=vowel if isinstance(vowel, str) else None,
            )
        )
    return tokens


def segment(path: str, duration: float, tokens: list[dict]) -> list[dict]:
    """WAV と tokens から spans を返す。

    旧 precision 経路（engines/mms.praat の align_payload）と同じ手順:
    特徴計算 → segment_precision → 先頭の息分け。息分けに失敗しても
    区間自体は返す（旧経路と同じ扱い）。進捗は特徴計算と
    segment_precision の on_step（0.30〜0.84）から送る。
    """
    try:
        import align_mms
        from breath import apply_leading_breath
        from features import compute_features
        from precision import segment_precision
        from wavload import load_wav
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise Failed(_RUNTIME_MISSING_MESSAGE) from None
    if not align_mms.model_is_loaded():
        raise Failed(_MODEL_MISSING_MESSAGE)

    parsed = _parse_tokens(tokens)
    if not parsed:
        raise Reject("解析できませんでした。")
    try:
        y, sr = load_wav(path)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise Reject("音声を読み込めませんでした。") from None
    if sr <= 0 or len(y) == 0:
        raise Reject("長さがありません。")
    length = len(y) / sr

    def on_frames(done: int, total: int) -> None:
        if total > 0:
            progress(0.04 + 0.24 * done / total, "特徴を計算しています")

    progress(0.04, "特徴を計算しています")
    try:
        track = compute_features(y, sr, on_progress=on_frames)
        spans, _used = segment_precision(parsed, y, sr, track, length, on_step=progress)
    except Reject:
        raise
    except Exception:
        # モデルは ready 前に読み込み済みなので、ここでの失敗は
        # このファイルの問題として扱う（旧経路は全例外 reject だった）。
        traceback.print_exc(file=sys.stderr)
        raise Reject("解析できませんでした。") from None
    try:
        progress(0.94, "息を分けています")
        spans = apply_leading_breath(spans, y, sr, track)
    except Exception:
        traceback.print_exc(file=sys.stderr)
    return [{"start": span.start, "end": span.end, "label": span.label, "token": span.token} for span in spans]


# ---------------------------------------------------------------------------
# ここから下はプロトコルの受け口です（公式テンプレートの _serve が土台）。
# ---------------------------------------------------------------------------

_current_id: int | None = None
_out = sys.stdout


def progress(fraction: float, label: str = "") -> None:
    """解析中の進捗を本体へ送る（任意）。fraction は 0.0〜1.0。"""
    payload: dict = {
        "type": "progress",
        "fraction": max(0.0, min(1.0, float(fraction))),
    }
    if _current_id is not None:
        payload["id"] = _current_id
    if label:
        payload["label"] = label
    _send(payload)


def _send(payload: dict) -> None:
    _out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _out.flush()


def _span_row(span: object) -> dict:
    if isinstance(span, dict):
        return {
            "start": float(span["start"]),
            "end": float(span["end"]),
            "label": str(span["label"]),
            "token": str(span.get("token", "")),
        }
    return {
        "start": float(span.start),  # type: ignore[attr-defined]
        "end": float(span.end),  # type: ignore[attr-defined]
        "label": str(span.label),  # type: ignore[attr-defined]
        "token": str(getattr(span, "token", "")),
    }


_analyzing = threading.Event()


def _eof_watcher(eof: threading.Event, exit_fn: Callable[[int], None]) -> None:
    """解析中に stdin が EOF になったら自プロセスを終わらせる。

    キャンセル時、本体が kill するのは直接の子（bootstrap.py）だけで、
    このプロセス（孫）には届かない。bootstrap が死ぬと stdin の
    パイプが閉じて EOF になるので、それを合図に自分で終わる。
    解析中でないときの EOF は通常の終了として _serve が処理する。
    """
    eof.wait()
    if _analyzing.is_set():
        print("[otocetera.mms.praat] stdin が閉じたため終了します", file=sys.stderr, flush=True)
        exit_fn(1)


def _serve(stdin=None, stdout=None, watch_eof: bool = False) -> int:
    global _current_id, _out
    stdin = sys.stdin if stdin is None else stdin
    _out = sys.stdout if stdout is None else stdout
    lines: queue.Queue[str | None] = queue.Queue()
    eof = threading.Event()
    # hello の次の行は、初期化（fd 0 の切り替え）が終わるまで読まない。
    resume = threading.Event()

    def read_stdin() -> None:
        try:
            first = True
            for raw in stdin:
                lines.put(raw)
                if first:
                    first = False
                    resume.wait()
        except (OSError, ValueError):
            pass
        finally:
            eof.set()
            lines.put(None)

    threading.Thread(target=read_stdin, daemon=True).start()
    if watch_eof:
        threading.Thread(target=_eof_watcher, args=(eof, os._exit), daemon=True).start()
    while True:
        raw_line = lines.get()
        if raw_line is None:
            return 0
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            _send({"type": "error", "kind": "failed", "message": "解析できませんでした。"})
            return 1
        if not isinstance(message, dict):
            resume.set()
            continue
        kind = message.get("type")
        if kind == "hello":
            if message.get("apiVersion") != API_VERSION:
                resume.set()
                _send(
                    {
                        "type": "error",
                        "kind": "failed",
                        "message": "このエンジンの apiVersion には対応していません。",
                    }
                )
                return 1
            try:
                with _stdin_devnull(stdin is sys.stdin):
                    _initialize()
            except Failed as error:
                resume.set()
                _send(
                    {
                        "type": "error",
                        "kind": "failed",
                        "message": str(error).strip() or _RUNTIME_MISSING_MESSAGE,
                    }
                )
                return 1
            resume.set()
            _send({"type": "ready", "apiVersion": API_VERSION})
        elif kind == "analyze":
            resume.set()
            _current_id = message.get("id")
            _analyzing.set()
            try:
                spans = segment(
                    str(message["path"]),
                    float(message["duration"]),
                    list(message["tokens"]),
                )
                rows = [_span_row(span) for span in spans]
            except Reject as error:
                _analyzing.clear()
                _send(
                    {
                        "type": "error",
                        "id": _current_id,
                        "kind": "reject",
                        "message": str(error).strip() or "解析できませんでした。",
                    }
                )
            except Failed as error:
                _analyzing.clear()
                _send(
                    {
                        "type": "error",
                        "id": _current_id,
                        "kind": "failed",
                        "message": str(error).strip() or "解析できませんでした。",
                    }
                )
                _current_id = None
                return 1
            except Exception:
                _analyzing.clear()
                traceback.print_exc(file=sys.stderr)
                _send(
                    {
                        "type": "error",
                        "id": _current_id,
                        "kind": "failed",
                        "message": "解析できませんでした。",
                    }
                )
                _current_id = None
                return 1
            else:
                _analyzing.clear()
                _send({"type": "result", "id": _current_id, "spans": rows})
            _current_id = None
        elif kind == "shutdown":
            resume.set()
            return 0
        else:
            resume.set()
        # 未知の type は将来の拡張として無視する。
    return 0


def _main() -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    return _serve(watch_eof=True)


if __name__ == "__main__":
    sys.exit(_main())
