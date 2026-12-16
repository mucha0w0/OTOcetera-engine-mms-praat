# AGENTS.md

AIエージェント向けの作業ルールです。人間向けの概要・導入方法は
[`README.md`](README.md)、エンジン内部の構成は
[`engine/README.md`](engine/README.md)、ライセンス表示は
[`LICENSE`](LICENSE) / [`NOTICE`](NOTICE) にあります。
本体との契約は OTOcetera 本体の `ENGINE_API.md`（apiVersion 1）が正です。

## まず読むもの

- エンジンに触る作業では `engine/README.md` を読む。起動方式
  （bootstrap 中継）、エラー分類（reject / failed）、複製部品の
  一覧と両側反映ルールが書いてある。
- 梱包・リリースに触る作業では `scripts/build_mms_praat_engine.ps1`
  の冒頭コメントと `.github/workflows/release.yml` を読む。

## コードの置き場所

| パス | 役割 |
| --- | --- |
| `engine/` | `.otcex` の中身一式。梱包時に最上位 `otocetera.mms.praat/` として畳まれる。`manifest.json`（id `otocetera.mms.praat`、apiVersion 1、`command: ["{python}", "bootstrap.py"]`）、`bootstrap.py`（標準ライブラリのみ）、`engine.py`（JSON 行プロトコル入口）、推定部品モジュール |
| `scripts/build_mms_praat_engine.ps1` | 埋め込み Python・依存・モデル取得、`python.zip` 化、ライセンス同梱チェック、上限チェック、`.otcex` 梱包。依存の版固定はここ |
| `tests/` | 入口・ブートストラップのテスト（torch 不要）と、旧 precision 経路との等価性テスト（本体チェックアウトと実 WAV が要る。無い環境では skip） |
| `.github/workflows/release.yml` | `v*` タグで windows ランナーにてビルドし、`.otcex` を Release へ添付。manifest version とタグの一致チェック付き |

## 作業ルール

- ユーザー向けの文言は日本語。
- コミットは頼まれたときだけ。マージ・タグ・リリースはユーザーの
  確認を得てから行う。
- `python.zip`、モデル（`hub/`）、展開済み `runtime/`、`dist/`、
  `*.otcex` はリポジトリに入れない（`.gitignore` 済み）。モデル
  重みはビルド時取得のみ。
- 画面は GUI を操作して確認しない。確認してほしい操作と、見て
  ほしい点をユーザーに伝える（GUI 確認はユーザーが行う）。
- ユーザーの PC のターミナルは cmd 環境。実機確認コマンドは
  cmd 形式で書く（PowerShell 構文は使わない。ビルドスクリプト
  自体は `powershell -File ...` で呼ぶ）。
- workflow ファイル（`.github/workflows/*`）は Muse の GitHub App
  では push できない（403）。変更した場合は、ユーザーの PC 経由
  または Web UI でコミットしてもらう形にする。

## 複製部品の両側反映

`engine/` の推定部品（`precision.py` / `align_mms.py` /
`praat_refine.py` / `cv_edge.py` と共通部品 `segment.py` /
`features.py` / `breath.py` / `parser.py` / `phones.py` /
`spans.py` / `wavload.py`）は、本体 `otocetera/` からの複製です
（import をエンジン内モジュール名へ付け替え）。

- 共通部品のアルゴリズムを変えるときは、本体側（`otocetera/` と
  音響エンジン `engines/otocetera.acoustic/` の複製）にも同じ
  変更を反映し、等価性テストで一致を確認する。片側だけ変えて
  乖離させない。意図的に分かれる点（breath の Praat 経路、
  align_mms の同梱モデル前提）は `engine/README.md` に明記してある。
- 挙動・同梱物が変わったら `engine/manifest.json` の `version`
  を上げる（本体のキャッシュ判定に使う）。リリースタグは
  `v<version>` と一致させる。
- 依存の版を変えたら、`scripts/build_mms_praat_engine.ps1` の
  固定値と `engine/README.md` / `NOTICE` の版表記を揃える。

## 宿題・未確認事項

- モデル `model.pt` の SHA256 固定がまだ無い。実機で取得した
  モデルの SHA256 を確認し、ビルドスクリプトの `$ModelSha256`
  既定値へ固定する（スクリプト内にも TODO 明記あり）。固定する
  まではサイズ下限チェックのみで、取得元の差し替えを検出できない。
- `LICENSE` は現状、ライセンス名・URL・適用範囲の明記のみ。
  初回公開リリース前に GPL-3.0 全文へ差し替える（ファイル内に
  注記あり）。
- numpy / soundfile / praat-parselmouth の固定版は旧梱包の下限
  範囲で保守的に決めたもので、実機確認で調整する。

## 確認

torch・モデル・実 WAV が無い環境でも通る範囲:

```cmd
python -m unittest discover -s tests -v
python -m py_compile engine\bootstrap.py engine\engine.py
```

（等価性テストは本体チェックアウト等が無い環境では skip される。
skip 理由が想定どおりか確認する。）

実機確認（ユーザー、cmd 形式）:

```cmd
cd C:\Projects\01_Creative\12_Program\OTOcetera-engine-mms-praat
powershell -File scripts\build_mms_praat_engine.ps1 -PrepareEngineDir
set OTOCETERA_MAIN_REPO=C:\Projects\01_Creative\12_Program\Otoasobi1
set OTOCETERA_MMS_EQUIV_WAVS=C:\path\to\voice
python -m unittest tests.test_mms_praat_equivalence
powershell -File scripts\build_mms_praat_engine.ps1
```

- 作った `dist\otocetera.mms.praat.otcex` を本体へドロップ導入し、
  エンジン一覧に出ること、選択してフォルダ解析が通ること、初回
  （展開あり）と2回目（展開済み）の起動時間、進捗表示、
  キャンセル、削除・再導入を確認してもらう。
- リリース確認はタグ push 後、Actions の完走と Release の
  `.otcex` をダウンロード→ドロップ導入→解析まで通ること。
