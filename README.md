# OTOcetera-engine-mms-praat

OTOcetera の解析エンジン「MMS+Praat式エンジン」
（id: `otocetera.mms.praat`、apiVersion 1）のリポジトリです。
MMS の強制アライメントと Praat（Parselmouth）で、音素の区間を
推定します。

本体 OTOcetera とは子プロセス + JSON 行プロトコル
（ENGINE_API apiVersion 1）で分離されており、本体のコードを
import しません。他のエンジンと同等に選んで使えます
（「デフォルト」や「高精度」といった位置づけはありません）。

## 導入方法

1. [Releases](https://github.com/mucha0w0/OTOcetera-engine-mms-praat/releases)
   から `otocetera.mms.praat.otcex` をダウンロードします
   （モデルとランタイムを含むため、ファイルは約 1.2GB あります）。
2. OTOcetera の画面へ `.otcex` ファイルをドロップして導入します。
   手動で入れる場合は、`.otcex`（zip）を展開して出てくる
   `otocetera.mms.praat` フォルダを、本体のデータフォルダ内の
   `engines` フォルダ（開発起動では
   `%LocalAppData%\OTOcetera\engines\`）へ置いてください。
   ドロップ導入と手動展開は等価です。
3. エンジン一覧から「MMS+Praat式エンジン」を選んで解析します。
   初回起動時に同梱ランタイムをエンジンフォルダ内の `runtime/`
   へ、同梱モデル（`model.pt.xz`、無損失圧縮）を `model.pt` へ
   展開するため、初回だけ少し時間がかかります。展開後のモデルは
   配布元のファイルとビット一致します（SHA256 で検証）。

対応する本体は、エンジン API（apiVersion 1）に対応した
OTOcetera です。旧エンジン（id `mms.praat`、旧形式の
`.otcex`）とは互換性がなく、旧形式は本体側で理由付きで
拒否されます。旧エンジンを使っていた場合は、この新しい
`.otcex` を導入し直してください。

更新するときは、新しい `.otcex` をドロップして置き換えます
（展開済みランタイムとモデルは置き換えで消え、次回起動時に
再展開されます）。

## 構成

```text
engine/     .otcex の中身になる一式（manifest.json、bootstrap.py、
            engine.py、推定部品のモジュール）
scripts/    ランタイム・モデル取得と .otcex 梱包
            （build_mms_praat_engine.ps1）
tests/      入口・ブートストラップのテストと、旧 precision 経路との
            等価性テスト（旧経路比較には本体チェックアウトが必要）
.github/workflows/
            v* タグで .otcex をビルドして Release へ添付する
```

`python.zip`（torch / torchaudio / Parselmouth 入り埋め込み
Python）と MMS モデル（`hub/checkpoints/model.pt.xz`）は
リポジトリに入れず、ビルド時に取得・圧縮して `.otcex` へ
同梱します。

## ビルドとリリース

Windows 上で（cmd から）:

```cmd
powershell -File scripts\build_mms_praat_engine.ps1
```

で `dist\otocetera.mms.praat.otcex` ができます。開発用に
`engine\` フォルダへランタイムとモデルだけ置く場合は
`-PrepareEngineDir` を付けます。

リリースは、`engine/manifest.json` の `version` と一致する
`v<version>` タグ（例: `v1.1.0`）を push すると、GitHub Actions
（windows ランナー）がビルドして `.otcex` を Release へ
添付します。version とタグが一致しないとワークフローは失敗します。

## ライセンス

- エンジン自体のコード: GPL-3.0-or-later（[`LICENSE`](LICENSE)）。
  Parselmouth / Praat（GPL）の同梱に合わせています。
- MMS モデル重み（`.otcex` に同梱、リポジトリには含みません）:
  CC-BY-NC 4.0。表示必須・**非営利利用のみ**です。
  この `.otcex` を再配布・利用する場合は、この条件に注意して
  ください。
- 同梱ランタイム（torch / torchaudio、Parselmouth / Praat、
  numpy、soundfile、Python 本体）の表示は [`NOTICE`](NOTICE) と、
  `python.zip` 内の各ライセンスファイルによります。`.otcex` には
  `LICENSE` / `NOTICE` / `THIRD_PARTY_NOTICES.txt` を同梱します。

## 移行元について

このエンジンは、OTOcetera 本体内蔵だった precision 経路と
旧エンジン `engines/mms.praat/` を自己完結化して移したものです。
移行元は本体リポジトリの PR #11 / ブランチ `feat/engine-phase3`
です。git 履歴は保持せず、このリポジトリは移行時点のファイル
一式を初期コミットとして始めます（移行前の履歴は本体
リポジトリ側にあります）。
