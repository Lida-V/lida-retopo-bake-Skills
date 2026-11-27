# Lida Retopo & Bake

AI生成3Dキャラクターモデル（Tripo 等）を対象に、**非破壊読み込み・パーツ自動分類・目/口トポロジー統合済みアニメ顔クワッド生成・5本指100%クワッド手＆`PATELLA_LOOP` 膝/脇2リング縫合/L字ブーツ構造化ハイブリッドリトポ・保護グループ付き Shrinkwrap・部位別クリーン UV アトラス化・眼球/指分離 EMIT 一括ベイク・構造/関節監査＆15枚プレビュー撮影**を一貫して行う Blender アドオン兼ヘッドレス CLI ツールです。

運用ナレッジや視覚検収・リグ/ウェイト引き継ぎ基準をまとめた [skills/lida-retopo-bake](skills/lida-retopo-bake/SKILL.md) も同梱しています。

---

## 主な特徴（V7・6工程パイプライン）

1. **元モデル読み込み・診断 (`inspect`)**
   - `.zip`（一時ディレクトリ展開＋テクスチャ自動 pack・即削除で原本完全非破壊）、`.fbx`、`.blend`、`.glb`/`.gltf`、`.obj` に対応。
   - パーツを `face` / `hair` / `body_skin` / `clothes` / `shoes_socks` / `accessories` / `debris` に自動分類し、顔前面BBox内の分離パーツ（目穴の分離パッチ等）や手・ブーツ前面装飾リボンを自動分離／統合します。
2. **顔リトポ＋目・口トポロジー生成 (`face-retopo` / `mouth-build`)**
   - 100%クワッド（三角面0・Nゴン0・孤立辺0）のパラメトリックアニメ顔を自動構築。前面テクスチャの色サンプリングによる左右目・口線の実測検出に対応。
   - **口トポロジー**：口角縮退ゼロの3重連続楕円ループ、顎固定U字開口（`mouth_open_aa` / `mouth_open_ou` / `mouth_smile_test`、V字亀裂なし）、**2段裏袋**（`Face_Skin` 折り返し帯＋`Mouth_Interior` 口腔壁）＋**立体ドーム舌**（`Mouth_Tongue`）。
   - **目・眼球トポロジー**：左右それぞれの **3重同心アーモンド楕円ループ**、まぶた厚み内壁（`VG_EYE_INNER_WALL`）、**独立クワッド眼球ドーム**（`Eye_Surface`）を構築し、重調和補間による瞬き／ウインクキー（`eye_blink` / `eye_wink_l` / `eye_wink_r`）を生成します。
3. **非顔パーツリトポ＋関節・脇縫合・全身クワッド化＋Shrinkwrap (`retopo` / `shrinkwrap`)**
   - デフォルト `STRUCTURED_HYBRID` × 関節方式 `DIAMOND_FAN`（`HORIZONTAL_BAND` 切替可）：
     - **脚・膝 `PATELLA_LOOP`（V7）**：16分割・厳密水平リング（傾き `0.0°`）、左右膝高の自動対称化、膝前面 **28クワッド同心楕円パテラループ**（6価ポール0）＋膝裏 `15mm` 疎グリッド＆中央折り目リング＋ふくらはぎ/太もも連続グラデーション遷移を構築。
     - **胴体・袖の脇2リング同心ブリッジ縫合（V6）＆全身構造化**：100%クワッド胴体（腰 `DIAMOND_6_2`・ヒップ帯・裾厚み）と左右袖＋袖口カフスを **2リング同心脇ブリッジ** でシームレスに連続縫合。肘・肩の `DIAMOND_6_2` 関節および襟・ポケット等の多様体 `VOXEL_QUADRIFLOW` 化で高クワッド率を達成します。
     - **L字ブーツ構造化 (`build_structured_boot_mesh`)**：足首筒＋ファー襟＋足首曲げ帯＋足甲〜つま先＋クワッド靴底からなる100%クワッドL字ブーツを生成（本体・靴底の2枚UV）。
     - **5本指パラメトリック手テンプレート (`hand_template`)**：手首4輪→掌グリッド→水かきブリッジ＆斜め母指球→5本指すべて MP/PIP/DIP ダイヤ関節＋クワッド指先ドームで構成された単一多様体100%クワッド手を構築し、「手の甲・手のひら・手首キャップ」のクリーンUVと簡易握り検証キー（`hand_fist_test`）を付与。
   - `sw_protect` / `sw_mouth_rim` / `sw_free` 制御と `FRONT_Y` / `NORMAL_HYBRID` モード付き Shrinkwrap 後、`.blend` 保存時は `Source_HighPoly` を自動非表示化してリトポ済みモデルを即確認できます。
4. **部位別クリーン UV 展開＆パッキング (`uv`)**
   - デフォルト `BY_PART_ATLAS`（`Atlas_Face`, `Atlas_Body`, `Atlas_Clothes`, `Atlas_Hair`, `Atlas_Shoes_Acc` の5アトラス構成）に加え、`TWO_ATLAS` / `SINGLE_ATLAS` に対応。
   - 構造化チューブ・5本指手（甲/掌2アイランド）・L字ブーツ（本体/靴底2アイランド）・顔テンプレートのクリーンUV（`VG_UV_PREUNWRAPPED`）を破壊せず保持し、自由曲面シェルは連結シェル単位の連続シーム＋`ANGLE_BASED` で展開（`smart_project` による砂粒粉砕を廃止）。
5. **眼球/指分離 EMIT 一括ベイク (`bake`)**
   - Cycles CPU により `pair_map` ベースのグループ別選択ベイクを実行し、前髪から顔への色移りを防止。
   - BaseColor は一時複製マテリアルの `EMIT` ベイクによりライティング影の焼き込みを回避。`Atlas_Face` の **眼球（`Eye_Surface`）前面タイトベイク＋裏面保護** に加え、5本指間の隣指クロスブリードを防ぐ手・指タイト距離ベイク、口腔壁・舌の保護色焼き込み、numpy 余白ダイレーションを行います。
6. **構造/手足/関節監査 JSON＋15枚プレビューレンダリング (`audit` / `preview`)**
   - メッシュ幾何・UV品質（`island_count` / `tiny_fragment_ratio`）・Shrinkwrap誤差・口/目/瞬きトポロジーに加え、`joint_topology.audit_joint_topology`（主要関節のループ本数・クワッド率・90度曲げ体積保持比、脚/靴下リング傾き `ring_tilt_deg_mean/max`、左右手5本指関節ループ・握り体積比、左右ブーツクワッド率）を JSON 出力。
   - Blender EEVEE (`Standard`) で比較・ワイヤーフレーム・口開口・目周り瞬き（`05b_eye_blink_wire.png`）・関節ワイヤー（`05c_joints_wireframe.png`）・手5本指ワイヤー＆質感（`05d_hands_wireframe.png`）・足回り水平/実膝/ブーツワイヤー（`05e_feet_wireframe.png`）・UVチェッカー・部位別UVレイアウト（`07〜11`）の最大15枚を出力します。

---

## 動作環境

- Blender 4.2 以上（Blender 5.3.0 にて動作確認）
- Python 3.11+ / NumPy（ZIPビルドスクリプトおよび純Pythonユニットテスト用）

---

## リポジトリ構成

```text
.
├── addon/lida_retopo_bake/     # Blenderアドオン本体（UIパネル / CLI / coreパイプライン）
├── skills/lida-retopo-bake/    # AI・制作者向けの判断基準・検収手順・差し戻しSkills
├── scripts/
│   ├── build_addon_zip.py      # 配布用ZIPビルド＆構文・構造検証スクリプト
│   └── test_rig_bend.py        # リトポ済みメッシュの曲げ変形検証用テストリグスクリプト
├── tests/                      # 純Pythonユニットテスト / CLI安全ガードテスト / E2Eテスト
├── LICENSE                     # GPL-3.0-or-later
└── NOTICE.md                   # 出典・ライセンス表記
```

---

## アドオンのビルドと導入手順

### 方法A：GitHub Releases から導入（推奨）

1. 本リポジトリの [Releases](https://github.com/Lida-V/lida-retopo-bake-Skills/releases) から `lida_retopo_bake-1.0.0.zip` をダウンロードします（必要に応じて `.sha256` で整合性確認）。
2. Blender へのインストール手順（下記）へ進みます。

### 方法B：ソースから ZIP をビルドして導入

```bash
python scripts/build_addon_zip.py
```

`dist/lida_retopo_bake-1.0.0.zip`（16ファイル構成）が生成され、ZIP構造と Python 構文が自動検証されます。

### Blender へのインストール

1. Blender を起動し、**編集 > プリファレンス > アドオン** を開きます。
2. 右上のメニュー（または「ディスクからインストール」）から `lida_retopo_bake-1.0.0.zip` を選択します。
3. **Mesh: Lida Retopo & Bake** にチェックを入れて有効化します。
4. 3D ビューポートのサイドバー（`N` キー）→ **Lida Retopo** タブに 6 工程の操作パネルが表示されます。
   - ステップ2には **開口テストプレビュー（`mouth_open_aa` 等）** と **目周り・瞬きプレビュースライダー（`eye_blink` 等）** があり、3Dビュー上で即座に変形確認できます。
   - ステップ3には **`STRUCTURED_HYBRID` 非顔リトポモード**（`PATELLA_LOOP` 膝・脇2リング縫合・L字ブーツ・5本指手テンプレート）と **関節・手足トポロジー監査ボタン** があります。
   - ステップ4には **`BY_PART_ATLAS` 部位別5アトラス** と **UVチェッカー切替** があります。
   - 実行結果の最新 JSON レポートは Blender テキストエディタ内の `lida_retopo_bake_report` テキストブロックへ自動記録されます。
   - 全オペレータは `UNDO` に対応しており、元メッシュ（`Source_HighPoly` コレクション）は非破壊で保持されます。

---

## CLI 実行例（バックグラウンド実行）

Blender のバックグラウンド実行で各工程または一気通貫パイプラインを実行できます。  
（※ Windows 等で `blender` に PATH が通っていない場合は、`blender` の部分を環境に合わせた実行ファイルのフルパスへ置き換えてください）

### フルパイプライン一括実行 (`pipeline`)

```bash
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- pipeline --input model.zip --output-dir output_demo --report output_demo/pipeline_report.json --resolution 2048 --atlas-mode BY_PART_ATLAS --non-face-mode STRUCTURED_HYBRID --joint-style DIAMOND_FAN --force
```

### 個別サブコマンド例

```bash
# 1. 元モデルの読み込みとパーツ診断（原本非破壊）
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- inspect --input model.zip --report out/inspect.json

# 2. 顔リトポ＋目周り/眼球＋2段裏袋口トポロジー＋開口/瞬きテストキー生成
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- face-retopo --input out/scene.blend --output-blend out/face.blend --report out/face.json

# 3. 口トポロジー単体構築＆テストキー生成
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- mouth-build --input out/face.blend --output-blend out/mouth.blend --report out/mouth.json

# 4. 非顔パーツリトポロジー（デフォルト: STRUCTURED_HYBRID）
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- retopo --input out/mouth.blend --output-blend out/retopo.blend --non-face-mode STRUCTURED_HYBRID --report out/retopo.json

# 5. 保護グループ付き Shrinkwrap
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- shrinkwrap --input out/retopo.blend --output-blend out/sw.blend --max-distance 0.025 --report out/sw.json

# 6. クリーンUV展開＆パッキング（デフォルト: BY_PART_ATLAS）
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- uv --input out/sw.blend --output-blend out/uv.blend --atlas-mode BY_PART_ATLAS --report out/uv.json

# 7. グループ別一括ベイク（デフォルト: BY_PART_ATLAS）
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- bake --input out/uv.blend --output-blend out/baked.blend --output-dir out/textures --atlas-mode BY_PART_ATLAS --resolution 2048 --report out/bake.json

# 8. 構造・関節・手足トポロジー監査 JSON 出力
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- audit --input out/baked.blend --report out/audit.json

# 9. 最大15枚プレビュー画像レンダリング
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python addon/lida_retopo_bake/cli.py -- preview --input out/baked.blend --output-dir out/preview --resolution 768 --report out/preview.json
```

### CLI 安全ガード・終了コード

- **入力ファイル上書き拒否**：`--output-blend` や `--report` に `--input` と同一パスを指定した場合は拒否します。
- **既存ファイル/ディレクトリ保護**：既存の出力ファイル・出力ディレクトリへの書き込みは `--force` 無しで拒否します。
- **終了コード**：
  - `0`：正常終了
  - `1`：入力エラー・ファイルI/Oエラー・実行エラー
  - `2`：監査警告（`warning` / `error` 所見あり）またはコマンドライン引数不正
- エラー発生時も、`--report` が有効であればエラー詳細を JSON 出力し、標準エラー出力にも出力します。

---

## テストの実行

```bash
# 純Python単体テスト（Blender不要）
python -m unittest tests.test_math_utils -v

# Blender連携テストを含む全テスト（BLENDER_EXE / LIDA_SAMPLE_ZIP は任意で指定）
BLENDER_EXE=/path/to/blender LIDA_SAMPLE_ZIP=/path/to/model.zip \
  python -m unittest discover -s tests -p "test_*.py" -v
```

- `BLENDER_EXE` 未指定時は PATH 上の `blender` を探索します（見つからない場合は Blender 依存テストが自動スキップされます）。
- `LIDA_SAMPLE_ZIP` 未指定時はリポジトリ直下の `tripo_convert_*.zip` を探索します（原本モデルはリポジトリに含まれないため、存在しない環境ではフルE2Eパイプラインテストが自動スキップされます）。

---

## 同梱 Skills との役割分担

本リポジトリには運用ナレッジ・判断基準をまとめた [skills/lida-retopo-bake/SKILL.md](skills/lida-retopo-bake/SKILL.md) を同梱しています。

- **アドオン／CLI 側（自動化）**：ZIP/FBX非破壊読込、BBox・空間パーツ分類、完全クワッド顔（目3重ループ・独立眼球ドーム・2段裏袋＋立体舌）生成、水平脚・`PATELLA_LOOP` 膝（左右高さ対称・前面同心楕円・膝裏疎グリッド＆中央折り目）・胴体＋袖の脇2リング縫合・L字ブーツ・5本指クワッド手テンプレート＋自由曲面リトポ、保護グループ付きShrinkwrap、部位別5アトラスUV展開・パッキング、眼球/指分離EMITベイク＋余白ダイレーション、構造/関節/手足監査JSON・15枚検収画像出力。
- **Skills 側（判断・視覚検収・後工程仕上げ）**：
  - 上流例外判断：自動分類の例外判定（目穴分離パーツ統合・髪飾りの境界判定）、適正リトポ密度や `cage_extrusion` 等の調整、描かれた目・口線の位置・幅・厚み解釈、UVシームの目立たない配置判断。
  - 視覚検収：**実画像 `01〜11`（`05b`, `05c`, `05d`, `05e` 含む）を用いた視覚レビュー合否判定**と原因工程への差し戻し。
  - 後工程の本番仕上げ（アドオン自動化範囲外）：**本番リグ・スキンウェイト設計**（V7.2 検証知見に基づく **膝前面のみ 0.5 補助ボーン＋膝裏は補助ボーンを外した 2 ボーン直結 V 字折り目**、肩/脇、握り拳手首中央収束ロール、指間ウェイト）、爪の追加、複雑装飾リボンの仕上げ、本番ブレンドシェイプ、MToon/ゲームエンジン発色確認・VRM/FBX 書出検証。

---

## ライセンスと出典

- ライセンス：**GPL-3.0-or-later**（全文は [LICENSE](LICENSE) を参照）
- 著作権表示：`Copyright (C) 2026 Lida`

### 出典表記

- 出典: 3DCharaMakeSkills-Lida
- 作者: Lida
- URL: https://github.com/Lida-V/3DCharaMakeSkills-Lida
- 変更内容: Lida 氏の「3DCharaMakeSkills-Lida」に記載された AI 生成3Dモデルの診断、目・口トポロジー・重調和補間開口/瞬きキー設計、手・関節トポロジー、保護グループ付き Shrinkwrap、グループ別 EMIT ベイク、監査/スナップショット分離、および視覚レビュー手順を参考に、Blender アドオン・CLI ツール・新規 Skills として独自実装・再構成しました（参照モデル r35 本体は含まれません）。

詳細は [NOTICE.md](NOTICE.md) をご確認ください。
