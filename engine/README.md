# MMS+Praat エンジン（otocetera.mms.praat）

MMS の強制アライメントと Praat（Parselmouth）で音素の区間を推定する
解析エンジン（apiVersion 1）。この `engine/` フォルダが `.otcex`
パッケージの中身そのもので、梱包時に最上位フォルダ
`otocetera.mms.praat/` として畳まれる。導入方法とライセンスは
リポジトリ直下の [`../README.md`](../README.md) と
[`../NOTICE`](../NOTICE) を参照。

もとは OTOcetera 本体内蔵の precision 経路と旧エンジン
`engines/mms.praat/` だったものを、本体 import なしで動く
自己完結パッケージにしたもの（移行元は本体 PR #11 /
ブランチ `feat/engine-phase3`）。

## 構成

- `manifest.json`: `command: ["{python}", "bootstrap.py"]`。
  展開済みランタイムの `runtime/python.exe` は導入時検証
  （zip 内に実在するファイルしか command 先頭に書けない）を通らない
  ため、本体の標準ランタイムで起動するブートストラップを挟む。
- `bootstrap.py`: 標準ライブラリのみ。同梱 `python.zip` を初回だけ
  `runtime/` へ展開（zip-slip 対策、一時フォルダ + rename で原子的、
  展開済みは再利用）し、同梱モデル `hub/checkpoints/model.pt.xz`
  （raw xz、無損失圧縮）も初回だけ `model.pt` へ展開する
  （一時ファイルへ展開し、サイズと SHA256 が固定値と一致してから
  rename。展開済みは再利用し、毎回の SHA 計算はしない）。
  その後、同梱 Python で `engine.py` を起動して stdin / stdout を
  行単位で中継する。進捗とログは stderr へ。
  本体の stdin が閉じたら子の stdin も閉じ、終わらなければ止める。
- `engine.py`: JSON 行プロトコルの入口。モデル読み込みは ready 前に
  行い、失敗は failed（再導入案内）。ファイル単位の問題は reject。
  `TORCH_HOME` はエンジンフォルダ内を指し、モデルは bootstrap が
  展開した `hub/checkpoints/model.pt` だけを読む。欠落時に
  ダウンロードへは落ちない。
- 推定部品: `precision.py` / `align_mms.py` / `praat_refine.py` /
  `cv_edge.py` と共通部品 `segment.py` / `features.py` / `breath.py` /
  `parser.py` / `phones.py` / `spans.py` / `wavload.py` は本体
  `otocetera/` の複製（import をエンジン内モジュール名へ付け替え）。
  共通部品のアルゴリズムを変えるときは本体側（`otocetera/` と
  音響エンジンの複製）と両方に反映し、等価性テスト
  （`../tests/test_mms_praat_equivalence.py`。旧経路比較には本体
  チェックアウトが要る）で一致を確認すること。挙動が変わったら
  manifest の `version` を上げる。
  - `breath.py` は Parselmouth 同梱のため Praat 経路を生かす
    （音響エンジンの複製は RMS 固定で、ここが分かれる）。
  - `align_mms.py` は同梱モデル前提にし、旧配置
    （`~/.cache/torch` 等）の探索と自動ダウンロード経路を削ってある。

## ランタイムとモデル（リポジトリに入れない）

`python.zip`（torch / torchaudio / Parselmouth 入り埋め込み Python）と
`hub/checkpoints/model.pt.xz`（MMS モデルを無損失圧縮したもの）は
リポジトリに入れない（`.gitignore` 済み）。`runtime/` と
`hub/checkpoints/model.pt` は初回起動時の展開先。

用意と `.otcex` 梱包は `../scripts/build_mms_praat_engine.ps1` が行う
（埋め込み Python 取得 → 依存インストール → import テスト →
推論に不要な部品の間引き → import テスト再実行 → ZIP_LZMA で
`python.zip` 化、モデル取得 → SHA256 照合 → raw xz で
`model.pt.xz` 化、ライセンス同梱チェック、展開後
2GiB・エントリ数 2000 件の上限チェック、最上位
`otocetera.mms.praat/` 1 フォルダの `.otcex` 化。`LICENSE` /
`NOTICE` / 生成する `THIRD_PARTY_NOTICES.txt` も同梱する）。

依存の版はスクリプト冒頭で固定している。Python と torch / torchaudio
は旧梱包（削除済み `requirements-release.txt`）の実績値そのもの。
numpy / soundfile / praat-parselmouth は旧梱包では下限のみだったため、
その範囲で保守的に固定した（実機確認で調整する）:

- Python 3.12.10（旧梱包・本体の標準ランタイムと同じ）
- torch / torchaudio 2.8.0+cpu（旧梱包の固定値。torchaudio 2.9 で
  MMS_FA バンドルが削除されたため 2.8 系に留める。CPU 版）
- praat-parselmouth 0.4.6（旧梱包の下限そのもの）
- numpy 2.2.6（旧梱包の下限 `>=2.0` の範囲で、torch 2.8 と互換な版）
- soundfile 0.13.1（旧梱包の下限 `>=0.12` の範囲）

モデルは torchaudio `MMS_FA` の配布元
（`dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt`）
からビルド時に取得する。取得した `model.pt` は、ビルド
スクリプトに固定した SHA256 と照合し、一致しない場合は
ビルドを失敗させる。照合後に raw xz（preset 6）で
`model.pt.xz` へ圧縮して梱包し、bootstrap が初回起動時に
展開してサイズと SHA256 を再検証する。展開後の `model.pt` は
配布元のファイルとビット一致する。

## ライセンス

エンジン自体のコードは GPL-3.0-or-later（[`../LICENSE`](../LICENSE)）。
MMS モデル重みは CC-BY-NC 4.0（表示必須・非営利）。同梱ランタイム
（torch / torchaudio、Parselmouth / Praat、numpy、soundfile、Python）の
表示は [`../NOTICE`](../NOTICE) と、`python.zip` 内に保持される
各パッケージのライセンスファイルによる。梱包スクリプトが
`.otcex` 内に `LICENSE` / `NOTICE` / `THIRD_PARTY_NOTICES.txt` を
同梱し、同梱ランタイム側のライセンス表示が `python.zip` 内に
残っていることを検証する。
