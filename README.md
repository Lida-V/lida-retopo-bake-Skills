# Lida Retopo & Bake

**Tripo 等の AI 生成 3D キャラクターを、原本非破壊のまま「動かせる・綺麗に塗れる・破綻しにくい」100% クワッドモデル＋クリーン UV ＋ベイク済みテクスチャへ変換する Blender アドオン／CLI ＆ 同梱 AI Skills です。**

![ベイク済みモデル（実材質）とリトポ後トポロジー（クワッドワイヤー）](docs/images/01_hero_action_pose.jpg)

- **対象環境**：Blender 4.2 以上（Blender 5.3.0 / Windows にて動作確認済み）
- **配布ライセンス**：GPL-3.0-or-later（[LICENSE](LICENSE) / [NOTICE.md](NOTICE.md)）
- **配布 ZIP**：[Releases (v1.0.0)](https://github.com/Lida-V/lida-retopo-bake-Skills/releases)

> **目次**：[このツールでできること](#このツールでできることbefore--after--ギャラリー) ｜ [全体の流れ（アドオン vs Skills）](#全体の流れと役割分担アドオン-vs-skills) ｜ [導入手順](#導入手順) ｜ [使い方①：Blender UI](#使い方blender-ui画面操作で-6-ステップ) ｜ [使い方②：CLI 一括実行](#使い方cliコマンドラインで一括実行) ｜ [使い方③：同梱 AI Skills](#使い方同梱-ai-skills-の活用) ｜ [よくある質問（FAQ）](#よくある質問トラブル対処ミニ-faq)

> [!IMPORTANT]
> **ご利用前の注意点（対応範囲・現在の完成度）**
> - **身体・顔の形状補正には対応していません**：本ツールは元モデルの形状を保ったままリトポロジーとベイクを行うツールです。頭身・体型プロポーションの補正、ポーズ矯正、顔立ちや輪郭の造形ブラッシュアップについては **[3DCharaMakeSkills-Lida](https://github.com/Lida-V/3DCharaMakeSkills-Lida)** を参考にしてください。
> - **顔リトポロジー・目/口自動検出は現在発展途上です**：192×192 正投影ラスタ解析（シルエット抽出・眉分離・左右対称評価・つり目/たれ目輪郭抽出）＋シルエット追従フィットへ強化済みですが、アニメキャラクターごとの極端な絵柄差や繊細な造形によっては微調整が必要な場合があります。ずれが出た場合は Step 2 の **「顔ガイド生成/更新」**（3D ビュー上のピン移動/拡大縮小/回転）やオフセット調整、および `3DCharaMakeSkills-Lida` の手順と併用してください。
> - **髪の毛のリトポロジー（100% クワッド再構築）には対応していません**：薄い前髪や毛先の潰れ・癒着を防ぐため、`hair` は元形状を保持する簡易処理（`CLEAN_QUAD`）と `Atlas_Hair` への連続シーム UV・部位分離ベイク（額への色移り防止）のみを行います。AI 生成の髪の毛束分割・塗り直し・ワイヤー曲げ・貫通修正・毛束ごとの UV 作成については **[Kanzashi](https://github.com/Lida-V/Kanzashi)** をご利用ください（なお Kanzashi も元メッシュを保持する設計のため、髪自体のクワッド化は両ツールとも対象外です）。

---

## このツールでできること（Before / After ＆ ギャラリー）

AI 生成された 3D キャラクターは見た目が整っていても、そのままでは **「すべて三角面」「口が開かない」「目が平面の絵」「数千片の砂粒 UV」「肘・膝・指に関節ループがなく曲げると潰れる」** といった問題が起きがちです。

**Lida Retopo & Bake** は、元のファイルを一切変更せずに以下の変換を自動で行います。

![Before / After 全身比較](docs/images/02_before_after_full.jpg)

| 部位・工程 | Before（AI 生成モデルのよくある課題） | After（本ツール処理後） |
| --- | --- | --- |
| **顔・目・口** | 口穴なし、平面テクスチャ目、パーツ分離穴 | **100% クワッド顔**・3重目ループ＋独立眼球・2段裏袋＋舌＋顎固定 U 字開口＆瞬きキー |
| **胴体・脇・腕** | 袖と胴体が分離し腕下げ時に隙間や食い込み | **胴体↔左右袖を脇 2 リング同心ブリッジで連続縫合**＋肩/肘 `DIAMOND_6_2` 関節 |
| **脚・膝・ブーツ** | 関節ループなし・斜めエッジ・三角ブーツ | 16 分割厳密水平リング・左右膝高対称 **`PATELLA_LOOP` 膝**・**100% クワッド L 字ブーツ** |
| **手・5 本指** | 指同士の癒着・関節ループ皆無・低クワッド率 | **MP/PIP/DIP 関節＋指先ドーム付き 5 本指 100% クワッド手**（甲・掌 2 枚 UV） |
| **髪（`hair`）** | ひとかたまりの三角面、前髪の暗色が額へ色移り | シルエット保持の簡易クリーン＋`Atlas_Hair` 連続シーム UV＆色移り防止ベイクのみ（毛束分け・曲げ・毛束 UV は **[Kanzashi](https://github.com/Lida-V/Kanzashi)** を併用） |
| **UV・ベイク** | 数千片の砂粒 UV・影焼き込み・色移り・白線 | **部位別 5 アトラス連続シーム UV**＋眼球/指分離 **`EMIT` ベイク**＋余白ダイレーション |

<details open>
<summary><b>各部位の仕上がり詳細ギャラリー（クリックで開閉）</b></summary>

### 1. アニメ顔・U 字開口・独立眼球＋瞬き
192×192 前面ラスタ解析により耳影・眉・前髪影から目を分離検出し、つり目／たれ目・上下まぶたアーチに沿う 3 重ループ、口角縮退ゼロの 2 段裏袋＋立体ドーム舌・独立クワッド眼球ドームを構築します。シルエット追従外周＋2D 緩和により額隅の飛び出しを抑え、眉を固定した自然な瞬きが可能です。  
※ 極端な絵柄や特殊な顔バランスの場合は、Step 2 の **「顔ガイド生成/更新」**（3D ガイドピン）やオフセット調整での微調整を併用してください。

![顔ワイヤー・U字開口・瞬きプレビュー](docs/images/03_face_mouth_eye.jpg)

### 2. 胴体・脇 2 リング縫合・`PATELLA_LOOP` 膝・L 字ブーツ
脚・靴下は厳密水平リング（傾き `0.0°`）でねじれを防ぎ、左右の平均膝高さに対称配置した **`PATELLA_LOOP` 膝**（前面 28 クワッド同心楕円パテラループ＋膝裏 `15mm` 疎グリッド＆中央折り目）を生成します。胴体と左右袖は脇 2 リング同心ブリッジで一体化し、ブーツ本体は足首〜踵〜つま先〜靴底まで 100% クワッド L 字構造へ再構築します。

![胴体・脇縫合・PATELLA_LOOP膝・L字ブーツ](docs/images/04_body_joints_wire.jpg)

### 3. 5 本指パラメトリック手（MP / PIP / DIP 関節）
AI 生成で崩れやすい手パーツを検出し、親指母指球と 4 指水かきを含む単一多様体 100% クワッド手へ置き換えます。隣指への吸い付きや色移り（クロスブリード）を抑えたタイトレイベイクを行います。

![5本指100%クワッド手と握り曲げ検証](docs/images/05_hands_5finger.jpg)

### 4. リグ曲げ変形検証（テストリグ）
同梱の曲げ検証スクリプト（[scripts/test_rig_bend.py](scripts/test_rig_bend.py)）により、腕下げ・肘曲げ・膝 90°/125° 屈曲時の体積保持とシルエット確認を行えます（膝前面は 0.5 補助ボーンで丸みを保ち、膝裏は補助ボーンを外した 2 ボーン直結でシャープな V 字折り目を作る運用知見を同梱 Skills へ収録しています）。

![腕下げ・肘曲げ・膝90度125度曲げ検証](docs/images/06_rig_bend_verification.jpg)

### 5. 部位別 5 アトラス UV とチェッカー検証
`smart_project` による砂粒 UV 粉砕を廃止し、顔・手（甲/掌 2 枚）・L 字ブーツ（本体/靴底 2 枚）・水平チューブの事前展開 UV を保護しつつ、髪や服も連結シェル単位で連続シーム展開します。

![全身UVチェッカーとAtlas_Face / Atlas_Bodyレイアウト](docs/images/07_uv_checker_and_atlas.jpg)

</details>

> ※ 上記画像はパイプラインによる参考出力例です。検証に使用したサンプル 3D モデル本体は本リポジトリに含まれません。

---

## 全体の流れと役割分担（アドオン vs Skills）

**「定量・幾何・再現可能な自動処理はアドオン／CLI、モデル個体差の解釈・視覚検収・本番リグ／ウェイト仕上げは Skills」** に明確に分担しています。

![全体ワークフローと役割分担図](docs/images/fig_workflow.svg)

| 工程 | アドオン／CLI が自動で行うこと | Skills（人・AI）が判断・調整すること |
| --- | --- | --- |
| **1. 読込・分類** | ZIP/FBX/GLB/BLEND/OBJ の非破壊読込、7 カテゴリ自動分類、目穴統合、手/ブーツリボン分離 | 誤分類や誤 `debris` の救済、`override_map` 指定 |
| **2. 顔・目・口** | 192×192 正投影ラスタ解析＋シルエット追従フィット、100% クワッド顔＋眼球＋2段裏袋＋舌＋テストキー生成 | 描かれた目・口線との微調整（**3D 顔ガイド Empty**／オフセット調整）、V 字亀裂・瞬き貫通の視覚確認 |
| **3. 体・関節・投影** | `PATELLA_LOOP` 膝・脇 2 リング縫合・5 本指手・L 字ブーツ・`DIAMOND_6_2`・保護 Shrinkwrap | 複雑装飾リボンや髪/小物のモード選定、スパイク・保護範囲微調整 |
| **4. クリーン UV** | 事前展開 UV 保護、連結シェル連続シーム展開、`BY_PART_ATLAS` 5 枚パッキング | シームの正面回避、砂粒 UV 粉砕の有無、余白 `margin` 調整 |
| **5. ベイク** | `pair_map` 別 Cycles `EMIT` BaseColor / Normal / AO ベイク、眼球/指分離・余白拡張 | 色移り・隣指ブリード・白線の目視確認、レイ距離微調整 |
| **6. 監査・撮影** | 構造/UV/口/目/関節/手足監査 JSON ＋ 最大 15 枚プレビュー撮影 | **全 15 枚の実画像目視検収**、不合格時の原因工程への差し戻し |
| **7. 後工程（本番）** | **対象外**（※ `test_rig_bend.py` は検証用テストリグのみ） | **身体・顔の形状補正**（[3DCharaMakeSkills-Lida](https://github.com/Lida-V/3DCharaMakeSkills-Lida) を参照）、**髪の毛束分け・曲げ・貫通修正・毛束 UV**（[Kanzashi](https://github.com/Lida-V/Kanzashi) を参照）、**本番リグ＆ウェイト（膝前面補助ボーン＋膝裏 V 字、肩/脇、手首収束ロール）・爪・本番表情・MToon/VRM 書出** |

---

## 導入手順

### 方法 A：GitHub Releases から導入（おすすめ）

1. [Releases ページ](https://github.com/Lida-V/lida-retopo-bake-Skills/releases) から **`lida_retopo_bake-1.0.0.zip`** をダウンロードします（必要に応じて `.sha256` で整合性を確認できます）。
2. 下の「Blender へインストール」の手順へ進みます。

### 方法 B：ソースコードから ZIP をビルドして導入

```bash
git clone https://github.com/Lida-V/lida-retopo-bake-Skills.git
cd lida-retopo-bake-Skills
python scripts/build_addon_zip.py
```

`dist/lida_retopo_bake-1.0.0.zip`（16 ファイル構成）が生成され、ZIP 構造と Python 構文が自動検証されます。

### Blender へインストール

1. Blender（4.2 以上、5.3.0 動作確認済み）を起動し、**編集 > プリファレンス > アドオン** を開きます。
2. 右上のメニュー（または「ディスクからインストール」）から `lida_retopo_bake-1.0.0.zip` を選択します。
3. **Mesh: Lida Retopo & Bake** にチェックを入れて有効化します。
4. 3D ビューポートの右サイドバー（`N` キー）に **Lida Retopo** タブが表示されます。

---

## 使い方①：Blender UI（画面操作で 6 ステップ）

サイドバーの **Lida Retopo** タブを開き、上から順番にボタンを押すだけで完了します。全操作は `Ctrl+Z`（`UNDO`）に対応しており、元メッシュは `Source_HighPoly` コレクションに保護されます。

![Blender UI パネル 6ステップ構造図](docs/images/fig_ui_panel.svg)

| ステップ | 操作・おすすめ設定 | 確認ポイント（その場でチェックできる機能） |
| --- | --- | --- |
| **1. 元モデル読込・診断** | `元モデルファイル` に `.zip`/`.fbx`/`.glb` 等を指定して **「1. 元モデル読込・診断」** をクリック（※ 既に開いているシーン対象も可） | `lida_retopo_bake_report`（テキストエディタ）で 7 カテゴリ分類を確認。漏れたパーツは `手動分類上書き(JSON)`（例 `{"part_12": "hair"}`）で修正可 |
| **2. 顔リトポ＋口生成** | 既定設定のまま **「2. 顔リトポ＋口生成」** をクリック（※位置ズレ時のみ先に **「顔ガイド生成/更新」** で 3D ビュー上のピンを移動・拡大縮小・回転してから再実行） | 下部の **「開口テストプレビュー」**（`mouth_open_aa` / `ou` / `smile`）と **「瞬きプレビュー」**（`eye_blink` / `wink`）スライダーを動かし、開口・瞬きと目口位置をその場で確認 |
| **3. 非顔リトポ＋Shrinkwrap** | `非顔リトポ方式 = Structured Hybrid (推奨)`、`関節トポロジー方式 = ダイヤ/ファン展開 (推奨)` で **「3. 非顔リトポ＋Shrinkwrap」** をクリック | 完了時に `Source_HighPoly` が自動非表示になり、リトポ結果が見やすくなります。**「関節・手足トポロジー監査」** ボタンで脚水平傾き・手・ブーツ指標を確認可 |
| **4. クリーンUV展開・パッキング** | `アトラス構成 = 部位別5アトラス (推奨)` で **「4. クリーンUV展開・パッキング」** をクリック | 横の **「チェッカー」** ボタンを ON/OFF すると、全身の UV 歪みや反転がないかを 3D ビュー上で即座に目視チェックできます |
| **5. 一括ベイク実行** | `ベイク解像度 = 2048 x 2048`、`BaseColor (EMIT)` / `Normal` / `AO` を ON、`ベイク出力先` を指定して **「5. 一括ベイク実行」** をクリック | 余白ダイレーション `16 px`（標準）で境界白線を防止。出力先フォルダに 5 アトラス分の PNG テクスチャが生成されます |
| **6. 監査JSON＋プレビュー出力** | `監査JSON保存先` と `プレビュー出力先` を指定して **「6. 監査JSON＋15枚プレビュー出力」** をクリック | 最大 15 枚の検収画像（`01〜11`, `05b〜05e`）が出力されます。詳細 JSON は Blender テキストエディタ内 `lida_retopo_bake_report` からも閲覧可能 |

---

## 使い方②：CLI（コマンドラインで一括実行）

大量のモデルを一気に処理したい場合や自動化パイプラインに組み込む場合は、Blender のバックグラウンドモードから全工程を一括実行できます。  
（※ Windows 等で `blender` に PATH が通っていない場合は、`blender` を環境に合わせた実行ファイルパスへ置き換えてください）

### 一気通貫フルパイプライン（コピペ用）

```bash
blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
  --python addon/lida_retopo_bake/cli.py -- pipeline \
  --input model.zip \
  --output-dir output_demo \
  --report output_demo/pipeline_report.json \
  --resolution 2048 \
  --atlas-mode BY_PART_ATLAS \
  --non-face-mode STRUCTURED_HYBRID \
  --joint-style DIAMOND_FAN \
  --force
```

実行後、`output_demo/` に以下が一式生成されます：

```text
output_demo/
├── retopo_baked.blend          # Source_HighPoly を非表示にしたリトポ・ベイク済みシーン
├── pipeline_report.json        # 全工程の構造・UV・関節・手足監査レポート
├── textures/                   # Atlas_{Face,Body,Clothes,Hair,Shoes_Acc}_{BaseColor,Normal,AO}.png
└── preview/                    # 01〜11, 05b, 05c, 05d, 05e の最大 15 枚検収画像
```

<details>
<summary><b>個別 9 サブコマンド例・安全ガード・終了コードを見る</b></summary>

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
- **既存ファイル／ディレクトリ保護**：既存の出力先への書き込みは `--force` 無しで拒否します。
- **終了コード**：`0`（正常終了）／ `1`（入力・I/O・実行エラー）／ `2`（監査 `warning`/`error` または引数不正）。

</details>

---

## 使い方③：同梱 AI Skills の活用

本リポジトリには、Claude Code / Codex / Antigravity / Cursor などの AI コーディングエージェントや制作者向けの運用ガイド [skills/lida-retopo-bake/SKILL.md](skills/lida-retopo-bake/SKILL.md) が同梱されています。

### 使い方の例
1. お使いのツールの Skills フォルダへ [skills/lida-retopo-bake/](skills/lida-retopo-bake) を配置（またはリポジトリを開いた状態で参照）。
2. AI へ次のように指示するだけで、実行・15 枚画像検収・原因別の差し戻し判断・リグ指針の確認まで一貫して行えます：
   > 「`skills/lida-retopo-bake/SKILL.md` に従って、`model.zip` をリトポ・ベイクし、出力された 15 枚のプレビュー画像を視覚検収して修正要否を判定してください。」

### リグ曲げテスト（`scripts/test_rig_bend.py`）の実行例
リトポ済み `.blend` に対してテストアーマチュアを組み、90°/125° 屈曲や握り拳の変形をレンダリング検証できます：

```bash
blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
  --python scripts/test_rig_bend.py -- \
  --input output_demo/retopo_baked.blend \
  --output-dir output_demo/rig_test
```

### 同梱リファレンス一覧

| 確認したい内容 | 参照ドキュメント |
| --- | --- |
| アドオンと Skills の役割分担、差し戻しプロトコル | [role-separation.md](skills/lida-retopo-bake/references/role-separation.md) |
| AI 生成特有の破綻（右目穴・ゴミ片・単面）と分類方針 | [part-grouping-retopo.md](skills/lida-retopo-bake/references/part-grouping-retopo.md) |
| 縮退ゼロ口・2 段裏袋・顎固定 U 字開口の基準 | [mouth-topology-guide.md](skills/lida-retopo-bake/references/mouth-topology-guide.md) |
| 目周り・独立眼球・`PATELLA_LOOP` 膝・脇縫合・5 本指手・膝/手リグ指針 | [eye-and-joint-topology.md](skills/lida-retopo-bake/references/eye-and-joint-topology.md) |
| スパイク飛び・前髪吸い付き等 Shrinkwrap 対処 | [shrinkwrap-troubleshooting.md](skills/lida-retopo-bake/references/shrinkwrap-troubleshooting.md) |
| 5 アトラス UV・砂粒 UV 禁止・EMIT/眼球独立/手タイトベイク・白線対策 | [uv-bake-quality.md](skills/lida-retopo-bake/references/uv-bake-quality.md) |
| 全 15 枚プレビュー画像の合否基準と差し戻し先表 | [visual-review-checklist.md](skills/lida-retopo-bake/references/visual-review-checklist.md) |

---

## よくある質問・トラブル対処（ミニ FAQ）

<details>
<summary><b>Q. リトポ完了後に元のメッシュと重なって二重に表示されます</b></summary>

Step 3 完了後や CLI `pipeline` 完了時には `Source_HighPoly` コレクションを自動で非表示にします。個別コマンドや手動編集で重なっている場合は、アウトライナーで `Source_HighPoly` の目玉アイコン（ビューポート表示）とカメラアイコン（レンダー）を OFF にして `Retopo_Candidate` のみ表示してください。
</details>

<details>
<summary><b>Q. 前髪の暗い色が額や頬にベイク移りしてしまいました</b></summary>

通常は `pair_map` により部位グループ別ベイクを行って防いでいますが、元モデルで前髪の一部が `face` に誤分類されていると色移りします。Step 1 の診断レポートを確認し、`part_overrides_json` で該当パーツを `"hair"` へ移してから再実行してください（詳細：[part-grouping-retopo.md](skills/lida-retopo-bake/references/part-grouping-retopo.md)）。
</details>

<details>
<summary><b>Q. 描かれた目や口の位置とトポロジーが少しズレています</b></summary>

前髪影などを誤検出した場合にズレることがあります。Step 2 の `口オフセット(XYZ)` と `口幅倍率` を調整して **「2. 顔リトポ＋口生成」** を再実行し、`開口テストプレビュー` スライダーで確認してください（詳細：[mouth-topology-guide.md](skills/lida-retopo-bake/references/mouth-topology-guide.md)）。
</details>

<details>
<summary><b>Q. 髪の毛はリトポロジーされますか？</b></summary>

薄い前髪や毛先の潰れ・癒着を防ぐため、既定（`STRUCTURED_HYBRID`）では新規の構造化 100% クワッド再構築は行わず、元形状を保つ簡易処理（`CLEAN_QUAD`）と `Atlas_Hair` への連続シーム UV 展開・部位分離ベイク（額への色移り防止）のみを行います。  
AI 生成の髪の毛束分割・塗り直し・ワイヤー曲げ・貫通修正・毛束ごとの UV 作成には **[Kanzashi](https://github.com/Lida-V/Kanzashi)** を併用してください（なお Kanzashi も元メッシュを保持する設計のため、髪自体のクワッド化は両ツールとも対象外です）。
</details>

<details>
<summary><b>Q. テクスチャの UV 継ぎ目に細い白線や黒線が出ます</b></summary>

Step 5 の `余白ダイレーション(px)` を `16` → `24〜32` に増やし、必要に応じて Step 4 の `UVマージン` を少し広げて再ベイクしてください（詳細：[uv-bake-quality.md](skills/lida-retopo-bake/references/uv-bake-quality.md)）。
</details>

---

## リポジトリ構成・テスト実行

```text
.
├── addon/lida_retopo_bake/     # Blenderアドオン本体（UIパネル / CLI / coreパイプライン）
├── docs/images/                # README 用の紹介画像・ワークフロー/UI図解
├── skills/lida-retopo-bake/    # AI・制作者向けの判断基準・検収手順・差し戻しSkills
├── scripts/
│   ├── build_addon_zip.py      # 配布用ZIPビルド＆構文・構造検証スクリプト
│   └── test_rig_bend.py        # リトポ済みメッシュの曲げ変形検証用テストリグスクリプト
├── tests/                      # 純Pythonユニットテスト / CLI安全ガードテスト / E2Eテスト
├── LICENSE                     # GPL-3.0-or-later
└── NOTICE.md                   # 出典・ライセンス表記
```

```bash
# 純Python単体テスト（Blender不要）
python -m unittest discover -s tests -p "test_math_utils.py" -v

# Blender連携テストを含む全テスト（BLENDER_EXE / LIDA_SAMPLE_ZIP は任意で指定）
BLENDER_EXE=/path/to/blender LIDA_SAMPLE_ZIP=/path/to/model.zip \
  python -m unittest discover -s tests -p "test_*.py" -v
```

- `BLENDER_EXE` 未指定時は PATH 上の `blender` を探索します（見つからない場合は Blender 依存テストが自動スキップされます）。
- `LIDA_SAMPLE_ZIP` 未指定時はリポジトリ直下の `tripo_convert_*.zip` を探索します（原本モデルはリポジトリに含まれないため、存在しない環境ではフル E2E パイプラインテストが自動スキップされます）。

---

## ライセンスと出典

- ライセンス：**GPL-3.0-or-later**（全文は [LICENSE](LICENSE) を参照）
- 著作権表示：`Copyright (C) 2026 Lida`

### 出典表記

- 出典: 3DCharaMakeSkills-Lida
- 作者: Lida
- URL: https://github.com/Lida-V/3DCharaMakeSkills-Lida
- 変更内容: Lida 氏の「3DCharaMakeSkills-Lida」に記載された AI 生成 3D モデルの診断、目・口トポロジー・重調和補間開口/瞬きキー設計、手・関節トポロジー、保護グループ付き Shrinkwrap、グループ別 EMIT ベイク、監査/スナップショット分離、および視覚レビュー手順を参考に、Blender アドオン・CLI ツール・新規 Skills として独自実装・再構成しました（参照モデル r35 本体は含まれません）。

詳細は [NOTICE.md](NOTICE.md) をご確認ください。
