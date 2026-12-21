"""MMS+Praat エンジン（otocetera.mms.praat）の等価性テスト。

旧経路（本体 `otocetera.precision.segment_precision` + 息分け）と、
新エンジン（bootstrap 経由の子プロセス、apiVersion 1 プロトコル）が、
同じ実 WAV・同じ tokens で完全に同じ spans を返すことを担保する。
移行の原則は「挙動を変えない」なので、許容誤差はゼロ（同一コード・
同一モデル・同一ランタイムなら決定的なはず）。

注意: このリポジトリ（OTOcetera-engine-mms-praat）には本体の
precision が無いため、旧経路との比較はこのリポジトリ単体では
できない。比較相手の本体チェックアウト（precision が残っている
状態。フェーズ3ステップ5で本体から削除される前、移行元の
ブランチ feat/engine-phase3 / PR #11 時点のもの）を
OTOCETERA_MAIN_REPO で指した場合にだけ実行し、それ以外は skip する。
本体から precision が消えた後は、このテストは「移行時点の等価性を
担保した記録」として残り、通常は skip され続ける（将来、保存済み
spans との比較に置き換える場合はここを書き換える）。

意図した変更は等価性の対象外:
- 進捗（旧: なし、新: progress 行）
- エラー分類（旧: 全例外 reject、新: 初期化失敗 failed）

実行には torch / torchaudio / Parselmouth 入りの環境、同梱モデル、
実 WAV が要る。無い環境では skip する（リポジトリに実 WAV は入れない）。
実機での実行例（cmd）:

    set OTOCETERA_MAIN_REPO=C:\\path\\to\\Otoasobi1
    set OTOCETERA_MMS_EQUIV_WAVS=C:\\path\\to\\voice
    .venv\\Scripts\\python.exe -m unittest tests.test_mms_praat_equivalence

（.venv は torch 入りの環境。本体の .venv を使う場合はその
python.exe をフルパスで指定する。）

環境変数:
- OTOCETERA_MAIN_REPO: 旧経路を持つ本体チェックアウトの場所。
  未指定で `otocetera.precision` も import できない場合は skip する
  （このリポジトリ単体では旧経路比較ができないため）。
- OTOCETERA_MMS_EQUIV_WAVS: WAV ファイル、または WAV のあるフォルダ。
  複数は os.pathsep（Windows では ;）区切り。tokens はファイル名の
  stem から読む（単独音・連続音・CVVC・ん・っ・休符を含む代表ファイル
  を選ぶこと）。
- OTOCETERA_MMS_EQUIV_TOKENS: 任意。{ファイル名または stem: [tokens]}
  の JSON ファイル。指定があれば stem 解析より優先する。
- OTOCETERA_MMS_ENGINE_DIR: 任意。エンジンフォルダの場所
  （既定はこのリポジトリの engine/）。導入済みエンジンを指す場合に使う。
- OTOCETERA_MMS_EQUIV_TIMEOUT: 任意。子プロセス全体の制限秒（既定 1800）。

前提: 旧経路・新エンジンとも Parselmouth あり（breath の Praat 経路を
両側で揃える）。モデルは新エンジン同梱の model.pt.xz を展開した
hub/checkpoints/model.pt を両経路で共有する（TORCH_HOME を
エンジンフォルダへ向ける）。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 旧経路（otocetera.precision）は本体リポジトリにしか無い。
# OTOCETERA_MAIN_REPO が指す本体チェックアウトを import 先へ足す。
MAIN_REPO = os.environ.get("OTOCETERA_MAIN_REPO", "")
if MAIN_REPO and MAIN_REPO not in sys.path:
    sys.path.insert(0, MAIN_REPO)

ENGINE_DIR = Path(os.environ.get("OTOCETERA_MMS_ENGINE_DIR") or ROOT / "engine")


def _wav_paths() -> list[Path]:
    raw = os.environ.get("OTOCETERA_MMS_EQUIV_WAVS", "")
    paths: list[Path] = []
    for item in raw.split(os.pathsep):
        if not item.strip():
            continue
        path = Path(item.strip())
        if path.is_dir():
            paths.extend(sorted(path.glob("*.wav")))
        elif path.is_file():
            paths.append(path)
    return paths


def _has_old_path() -> bool:
    try:
        return importlib.util.find_spec("otocetera.precision") is not None
    except (ImportError, ValueError):
        return False


def _skip_reason() -> str | None:
    if not _has_old_path():
        return (
            "旧経路（本体 otocetera.precision）が無い。"
            "このリポジトリ単体では旧経路比較ができないため、"
            "precision が残っている本体チェックアウトを "
            "OTOCETERA_MAIN_REPO で指すこと"
        )
    if not _wav_paths():
        return "OTOCETERA_MMS_EQUIV_WAVS に実 WAV が指定されていない"
    for module in ("numpy", "soundfile", "torch", "torchaudio", "parselmouth"):
        try:
            __import__(module)
        except Exception:
            return f"{module} が無い環境"
    checkpoints = ENGINE_DIR / "hub" / "checkpoints"
    if not (checkpoints / "model.pt").is_file() and not (checkpoints / "model.pt.xz").is_file():
        return f"同梱モデルが無い: {checkpoints}（scripts/build_mms_praat_engine.ps1 で用意する）"
    if not (ENGINE_DIR / "runtime" / "python.exe").is_file() and not (ENGINE_DIR / "python.zip").is_file():
        return f"同梱ランタイムが無い: {ENGINE_DIR}（scripts/build_mms_praat_engine.ps1 で用意する）"
    return None


def _token_rows(tokens) -> list[dict]:
    return [
        {"kind": token.kind, "text": token.text, "consonant": token.consonant, "vowel": token.vowel} for token in tokens
    ]


def _tokens_for(path: Path):
    from otocetera.parser import Token, parse_stem

    raw = os.environ.get("OTOCETERA_MMS_EQUIV_TOKENS", "")
    if raw:
        table = json.loads(Path(raw).read_text(encoding="utf-8"))
        rows = table.get(path.name) or table.get(path.stem)
        if rows is not None:
            return [
                Token(
                    kind=str(row["kind"]),
                    text=str(row["text"]),
                    consonant=row.get("consonant"),
                    vowel=row.get("vowel"),
                )
                for row in rows
            ]
    return parse_stem(path.stem)


def _old_spans(path: Path, tokens) -> list[tuple[float, float, str, str]]:
    """旧経路: 本体 precision + 息分け（旧 align_payload と同じ手順）。"""
    from otocetera.breath import apply_leading_breath
    from otocetera.features import compute_features
    from otocetera.precision import segment_precision
    from otocetera.wavload import load_wav

    y, sr = load_wav(str(path))
    duration = len(y) / sr
    track = compute_features(y, sr)
    spans, _used = segment_precision(tokens, y, sr, track, duration)
    try:
        spans = apply_leading_breath(spans, y, sr, track)
    except Exception:
        pass  # 旧経路と同じく、息分け失敗は区間をそのまま使う
    return [(span.start, span.end, span.label, span.token) for span in spans]


class _EngineProcess:
    """bootstrap 経由で新エンジンを起動し、プロトコルで話す。"""

    def __init__(self) -> None:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        self.proc = subprocess.Popen(
            [sys.executable, str(ENGINE_DIR / "bootstrap.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ENGINE_DIR),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.stderr_lines: list[str] = []
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        timeout = float(os.environ.get("OTOCETERA_MMS_EQUIV_TIMEOUT", "1800"))
        self._timer = threading.Timer(timeout, self.proc.kill)
        self._timer.daemon = True
        self._timer.start()

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_lines.append(line.rstrip())

    def _send(self, payload: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def _read_until(self, types: set[str]) -> dict:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                tail = "\n".join(self.stderr_lines[-20:])
                raise AssertionError(f"エンジンが応答せず終了した。stderr 末尾:\n{tail}")
            message = json.loads(line)
            if message.get("type") in types:
                return message
            # progress 行は読み飛ばす（等価性の対象外）。

    def hello(self) -> None:
        self._send({"type": "hello", "apiVersion": 1})
        message = self._read_until({"ready", "error"})
        if message.get("type") != "ready":
            raise AssertionError(f"hello に失敗した: {message}")

    def analyze(self, index: int, path: Path, duration: float, tokens) -> list[tuple[float, float, str, str]]:
        self._send(
            {
                "type": "analyze",
                "id": index,
                "path": str(path.resolve()),
                "duration": duration,
                "tokens": _token_rows(tokens),
            }
        )
        message = self._read_until({"result", "error"})
        if message.get("type") != "result":
            raise AssertionError(f"{path.name}: 新エンジンがエラーを返した: {message}")
        return [
            (float(row["start"]), float(row["end"]), str(row["label"]), str(row["token"])) for row in message["spans"]
        ]

    def close(self) -> None:
        self._timer.cancel()
        try:
            self._send({"type": "shutdown"})
        except (OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)

    def __enter__(self) -> _EngineProcess:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@unittest.skipIf(_skip_reason() is not None, _skip_reason() or "")
class MmsPraatEquivalenceTest(unittest.TestCase):
    def test_matches_old_precision_path(self) -> None:
        # 旧経路は展開済み model.pt を読むため、先に bootstrap の
        # 展開を通す（展開済みなら再利用される）。
        spec = importlib.util.spec_from_file_location(
            "bootstrap", ENGINE_DIR / "bootstrap.py"
        )
        assert spec is not None and spec.loader is not None
        bootstrap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bootstrap)
        bootstrap.prepare_model(ENGINE_DIR)
        # 旧経路も同梱モデルを読むよう、import 前に TORCH_HOME を向ける。
        os.environ["TORCH_HOME"] = str(ENGINE_DIR)
        from otocetera.precision import warmup
        from otocetera.wavload import load_wav

        self.assertTrue(warmup(), "旧経路で MMS モデルを読み込めなかった")
        paths = _wav_paths()
        self.assertTrue(paths)
        with _EngineProcess() as engine:
            engine.hello()
            for index, path in enumerate(paths, start=1):
                with self.subTest(wav=path.name):
                    tokens = _tokens_for(path)
                    y, sr = load_wav(str(path))
                    duration = len(y) / sr
                    expected = _old_spans(path, tokens)
                    actual = engine.analyze(index, path, duration, tokens)
                    self.assertEqual(
                        actual,
                        expected,
                        f"{path.name}: spans が一致しない\n新: {actual}\n旧: {expected}",
                    )


if __name__ == "__main__":
    unittest.main()
