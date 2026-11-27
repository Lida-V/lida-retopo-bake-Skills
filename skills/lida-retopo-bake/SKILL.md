---
name: lida-retopo-bake
description: Tripo等のAI生成3Dキャラクターを非破壊で読み込み、パーツ分類・顔/口/目/手/足/ブーツのクワッドトポロジー再構築・関節構造化・保護Shrinkwrap・部位別クリーンUV展開・グループ別Cyclesベイク・構造監査と15枚プレビュー目視検収を行う実務スキル。
---

# Lida Retopo & Bake (V7)

TripoなどのAI生成3Dキャラクターモデル（100%三角面・多数メッシュ分離・細切れUV・口穴なし・平面目・関節ループなし・胴体や衣服/指/靴の低クワッド率等）を、原本非破壊のままクリーンなクワッドメッシュ＋部位別5アトラスUV＋高品質ベイクテクスチャ＋開口可能な口・瞬き可能な目・5本指ダイヤ関節付きの手・`PATELLA_LOOP` 膝＆L字ブーツの足回り・脇2リング同心ブリッジ縫合済み胴体/袖/襟へ変換するための制作・検収スキルです。

本スキルは Blender アドオン／CLI（[addon/lida_retopo_bake](../../addon/lida_retopo_bake)）と組み合わせて使用します。機械処理はツールに任せ、例外判定・パラメータ選定・本番リグ/ウェイト/爪や複雑リボンの仕上がり判断・**実画像（計15枚：`01〜11`, `05b`, `05c`, `05d`, `05e`）の目視検収**を本スキルが担います。

> **対応範囲と現在の制限**
> - **身体・顔の形状補正には非対応**：プロポーション・体型・ポーズ・顔輪郭の造形補正は本ツールでは行いません。形状補正は **[3DCharaMakeSkills-Lida](https://github.com/Lida-V/3DCharaMakeSkills-Lida)** を参照してください。
> - **顔リトポ・目/口自動検出の補足**：192×192 正投影ラスタ解析（眉分離・対称スコア・輪郭抽出）＋シルエット追従フィット＋Step 2 の **3D 顔ガイド Empty** 連携へ強化済みですが、極端な絵柄や特殊な顔バランスでは 3D 顔ガイド・オフセット調整・手動補正と併用してください。
> - **髪の毛（`hair`）の構造化クワッドリトポには非対応**：薄い前髪や毛先の潰れ・癒着を防ぐため、`hair` は元形状を保持する `CLEAN_QUAD` と `Atlas_Hair` 連続シーム UV・部位分離ベイクのみを行います。髪の毛束分割・塗り直し・ワイヤー曲げ・貫通修正・毛束ごとの UV 作成については **[Kanzashi](https://github.com/Lida-V/Kanzashi)** を案内・併用してください（なお Kanzashi も元メッシュを保持する設計のため、髪自体のクワッド化は両ツールとも対象外です）。

## 役割分担サマリー（ツール vs Skills）

| 領域 | ツール／アドオンが担うこと | Skills（人・AI）が判断すること |
| --- | --- | --- |
| 入力・分類 | ZIP/FBX等の非破壊読込、一時展開＆画像pack、BBox/空間位置による7カテゴリ自動分類（手・ブーツ前面リボンの分離含む） | 右目分離パーツの顔統合、髪飾り/襟/小物の境界、`debris`誤判定の `override_map` 修正 |
| 顔・口・目トポロジー | 192×192正投影ラスタ解析（眉分離・つり目/たれ目輪郭抽出）＋シルエット追従フィット＋3D顔ガイドEmpty連携、100%クワッド顔・口（縮退ゼロ＆2段裏袋＆舌）・目（3重ループ＆まぶた内壁＆独立眼球）、口U字開口キー＆眉固定瞬きキー生成 | 描かれた口線/瞳位置との一致確認・極端な絵柄への3D顔ガイド/オフセット微調整、U字開口のV字亀裂有無・瞬き非貫通の視覚検品 |
| 非顔・関節・脇縫合・構造化 | `STRUCTURED_HYBRID` × `DIAMOND_FAN`（脚・膝 `PATELLA_LOOP`：16分割水平リング・左右膝高自動対称・前面28クワッド同心楕円＆膝裏15mm疎グリッド＋中央折り目、胴体↔袖の脇2リング同心ブリッジ縫合、肘/肩/腰/5本指 `DIAMOND_6_2`、多様体 `VOXEL_QUADRIFLOW` 襟/装飾、L字ブーツ100%クワッド化、`Source_HighPoly` 保存時自動非表示） | 部位ごとの適正モード・関節方式選定、**本番リグ・スキンウェイト設計（膝前面0.5補助ボーン＋膝裏2ボーン直結V字折り目、肩/脇、爪追加・指間ウェイト微調整・握り拳手首中央収束ロール）**、**複雑装飾リボン等の仕上がり判定**、スパイク/吸い付き調整（なお **身体の形状補正は対象外のため [3DCharaMakeSkills-Lida](https://github.com/Lida-V/3DCharaMakeSkills-Lida) を参照**） |
| 部位別UV・ベイク | `uv_preunwrapped`（顔・チューブ・手2枚・L字ブーツ2枚）保護＋連結シェル連続シーム展開、`BY_PART_ATLAS` 5アトラス、眼球独立 `EMIT` ベイク、手/指のタイトレイ距離ベイク、余白ダイレーション | `tiny_fragment_ratio`（砂粒UV禁止）確認、シームの背面(`+Y`)配置判断、前髪色移り・隣指クロスブリード・白線・口腔/眼球の焼き込み確認 |
| 監査・検収 | 構造監査JSON（口U字・目瞬き・関節90度体積比・脚/靴下リング傾き・左右手/ブーツ指標・UV粉砕指標含む）、スナップショット比較、最大15枚プレビュー自動撮影 | **`audit`合格と見た目合格の分離**、全15枚検収画像の目視合否判定、不具合原因の特定と工程差し戻し |

詳細は [役割分担と差し戻しプロトコル](references/role-separation.md) を参照してください。

## 6工程ワークフロー

作業前に対象モデルの用途・解像度・アトラス方針を決め、原本（`.zip` / `.fbx` 等）を保護した状態で順に進めます。

1. **原本読込・診断・パーツ分類（`inspect`）**
   - 原本を一時展開して読み込み、メッシュ数・面構成・穴・分離パーツ・ゴミ片を診断します。
   - 右目領域など顔前面で分離したパーツが `face` へ統合されるか、ブーツ本体と前面装飾リボン・手パーツ・`debris` が適切に分かれているかを確認します。
   - 判断基準：[パーツ分類・AIモデル特有の破綻・リトポ指針](references/part-grouping-retopo.md)
2. **顔リトポ・口＆目トポロジー構築（`face-retopo` / `mouth-build`）**
   - 幾何推定＋前面テクスチャ色サンプリングによる目中心・口線位置を実モデルの絵と突き合わせます。
   - 口角縮退ゼロの3重口ループ＋2段裏袋＋ドーム舌、および3重アーモンド目ループ＋まぶた内壁＋独立眼球ドームを構築し、`mouth_open_aa` / `mouth_open_ou` / `mouth_smile_test` と `eye_blink` / `eye_wink_l` / `eye_wink_r` を生成します。
   - 判断基準：[口トポロジーガイド](references/mouth-topology-guide.md)、[目周り・眼球・関節・手足トポロジーガイド](references/eye-and-joint-topology.md)
3. **非顔パーツリトポ・手/足回り構造化・保護Shrinkwrap（`retopo` / `shrinkwrap`）**
   - 既定 `STRUCTURED_HYBRID` で以下を構築します：
     - **脚・膝（`PATELLA_LOOP`）＆靴下・首**：厳密水平リング＋ねじれ防止放射配置＋`detect_knee_fraction` と左右膝高対称化による前面28クワッド同心楕円パテラループ＆膝裏15mm疎グリッド＋中央折り目リング。
     - **胴体・袖（脇2リング縫合）・肘・肩**：100%クワッド胴体と左右袖を2リング同心脇ブリッジで連続縫合し、肘・肩へ `DIAMOND_6_2` を配置。
     - **左右ブーツ本体**：足首筒〜踵曲げ〜足甲〜つま先ドーム〜靴底の 100% クワッド L 字ブーツ（前面装飾リボンは別シェル保持）。
     - **左右手**：`hand_template` により手首・掌・水かき・5本指（MP/PIP/DIP 各3輪以上＋クワッド指先ドーム）を 100% クワッド単一多様体で自動構築し、骨軸断面放射投影で隣指癒着を防止。
     - **その他**：襟・ポケット等は多様体 `VOXEL_QUADRIFLOW`、髪（`hair`）・リボン・薄板装飾はシルエット保護のため `CLEAN_QUAD`（＋`Atlas_Hair` クリーン UV／分離ベイク）のみ適用します。髪の毛束分割・ワイヤー曲げ・貫通修正・毛束 UV は **[Kanzashi](https://github.com/Lida-V/Kanzashi)** を案内してください（Kanzashi も元メッシュ保持のためクワッド化自体は対象外）。
   - 顔前面は `mode="FRONT_Y"`、全体は `sw_protect` / `sw_mouth_rim` / `sw_free` で投影し、スパイク飛び・前髪吸い付き・二重面を検査します。
   - 判断基準：[目周り・眼球・関節・手足トポロジーガイド](references/eye-and-joint-topology.md)、[Shrinkwrapトラブルシューティング](references/shrinkwrap-troubleshooting.md)
4. **部位別クリーンUV展開・パッキング（`uv`）**
   - 顔テンプレートUV、構造化チューブ、手（甲・掌2枚）、L字ブーツ（本体・靴底2枚）の `uv_preunwrapped` UV を保護し、他の自由曲面シェルは `smart_project` で粉砕せず連結シェル単位の連続シームで大きく展開します。
   - 既定の `BY_PART_ATLAS`（`Atlas_Face`, `Atlas_Body`, `Atlas_Clothes`, `Atlas_Hair`, `Atlas_Shoes_Acc` の5アトラス；`TWO_ATLAS` / `SINGLE_ATLAS` 互換）へパッキングし、反転0・範囲外0・砂粒UV粉砕ゼロを確認します。
   - 判断基準：[UV設計・ベイク品質・白線対策](references/uv-bake-quality.md)
5. **グループ別Cyclesベイク・手/眼球高精度ベイク・余白拡張（`bake`）**
   - `pair_map` に従いグループ別に選択ベイクし、前髪から顔への色移りを防ぎます。
   - BaseColor は `TEX_IMAGE -> Emission(1.0) -> Output` の `EMIT` ベイクを行い、`Atlas_Face` では口腔/舌UV保護＋**眼球（`Eye_Surface`）独立ベイク**、手・指領域では**タイトレイ距離（`cage_extrusion <= 0.005`, `max_ray_distance <= 0.018`）**で隣指クロスブリードを防ぎ、最後に `margin_px` 分の画素ダイレーションを実行します。
   - 判断基準：[UV設計・ベイク品質・白線対策](references/uv-bake-quality.md)
6. **構造監査・15枚プレビュー撮影・視覚検収（`audit` / `preview`）**
   - `audit` JSON で幾何・口U字・目瞬き・関節90度体積保持比・脚/靴下リング傾き・左右手/ブーツ指標・UV粉砕指標の機械検査を通します。
   - 続いて `preview` で生成した全15枚（`01〜11`, `05b`, `05c`, `05d_hands_wireframe.png`, `05e_feet_wireframe.png`）を**必ず実画像で目視検収**し、不合格時は該当工程へ差し戻します。本番リグ（膝前補助ボーン＋膝裏2ボーンV字ウェイト等）・爪・指間ウェイト・手首中央収束ロール・複雑リボンの仕上げは Skills 側へ引き継ぎます。
   - 判断基準：[プレビュー視覚検収チェックリスト](references/visual-review-checklist.md)

## CLIコマンド呼び出し例

Blender バックグラウンド実行（`--factory-startup --disable-autoexec --python-exit-code 1`）から `addon/lida_retopo_bake/cli.py` を呼び出します。

```powershell
# 1. 原本モデルの診断・パーツ分類確認（非破壊）
blender --background --factory-startup --disable-autoexec --python-exit-code 1 `
  --python addon/lida_retopo_bake/cli.py -- inspect `
  --input "model.zip" `
  --report "output_demo/inspect_report.json"

# 2. V7 一気通貫パイプライン実行（5アトラス・手/足/脇縫合/PATELLA_LOOP膝構造化・目/口キー・監査・15枚プレビュー撮影）
blender --background --factory-startup --disable-autoexec --python-exit-code 1 `
  --python addon/lida_retopo_bake/cli.py -- pipeline `
  --input "model.zip" `
  --output-dir "output_demo" `
  --report "output_demo/pipeline_report.json" `
  --atlas-mode BY_PART_ATLAS `
  --non-face-mode STRUCTURED_HYBRID `
  --joint-style DIAMOND_FAN `
  --resolution 2048

# 3. 保存済み .blend に対する構造監査のみ再実行
blender --background --factory-startup --disable-autoexec --python-exit-code 1 `
  --python addon/lida_retopo_bake/cli.py -- audit `
  --input "output_demo/retopo_baked.blend" `
  --report "output_demo/audit_report.json"

# 4. 保存済み .blend に対する15枚検収プレビュー再撮影
blender --background --factory-startup --disable-autoexec --python-exit-code 1 `
  --python addon/lida_retopo_bake/cli.py -- preview `
  --input "output_demo/retopo_baked.blend" `
  --output-dir "output_demo/previews" `
  --report "output_demo/preview_report.json"
```

- 終了コード：`0`（成功）、`1`（入力不備・実行エラー）、`2`（監査警告または引数不正）。
- 既存ファイル／既存ディレクトリへの出力は `--force` 指定なしでは拒否されます。入力と同一パスへの出力は常に拒否されます。

## 参照章テーブル

| 目的・確認したい場面 | 参照先 |
| --- | --- |
| ツール自動化範囲とSkills判断範囲の境界、差し戻し手順 | [役割分担と差し戻しプロトコル](references/role-separation.md) |
| Tripo等の穴・右目分離・ゴミ片・単面裏抜きの判別とリトポ選択 | [パーツ分類とリトポモード指針](references/part-grouping-retopo.md) |
| 口角縮退ゼロ・顎固定U字開口・2段裏袋・ドーム舌・開口検品 | [口トポロジー新設・開口検品ガイド](references/mouth-topology-guide.md) |
| 目周り3重ループ・眼球、PATELLA_LOOP膝・脇2リング縫合・L字ブーツ、5本指手、膝/手リグ指針 | [目周り・眼球・関節・手足・胴体トポロジーガイド](references/eye-and-joint-topology.md) |
| `sw_protect`/`sw_mouth_rim`/`sw_free`、スパイク・前髪吸い付き修正 | [Shrinkwrapトラブルシューティング](references/shrinkwrap-troubleshooting.md) |
| `BY_PART_ATLAS` 5アトラス、砂粒UV禁止、EMIT/眼球独立/手タイトベイク、白線対策 | [UV設計・ベイク品質・白線対策](references/uv-bake-quality.md) |
| `01〜11`（`05b`/`05c`/`05d`/`05e`含む）15枚検収画像の目視基準と差し戻し条件 | [プレビュー視覚検収チェックリスト](references/visual-review-checklist.md) |
| 参考元（3DCharaMakeSkills-Lida）の出典・ライセンス区分 | [出典情報 (NOTICE.md)](NOTICE.md) |

## 非破壊原則と終了条件

### 非破壊原則
- **原本ファイルは絶対に書き換えない**：入力の `.zip` / `.fbx` / `.blend` への上書き、入力と同一パスへの出力、作業前スナップショットなしの破壊的変更を禁止します。
- **ZIP展開の後処理**：画像テクスチャはメモリ（`bpy.data.images`）へ pack して一時展開フォルダをクリーンアップし、元アーカイブを変更しません。
- **検証前後の同一性**：重要モデルのE2E検証時は、処理前後で原本ZIPの SHA256 ハッシュが一致していることを確認します。

### 終了条件（すべて満たして完了）
1. 原本ファイルが未改変（SHA256不変）であること。
2. `audit` JSON で `status == "ok"`、非有限座標0、`wire_edges` 0、非多様体0、UV範囲外0、UV反転0、非顔 `tiny_fragment_ratio <= 0.25`、顎変位 `< 1e-6`、`lower_lip_v_kink == False`、目・瞬き非貫通、主要関節 `cross_section_loops >= 3`・`quad_ratio >= 0.90`・`bend_90_volume_ratio >= 0.70`、脚/靴下リング傾き `mean < 2.0°`・`max < 6.0°`、左右手 `quad_ratio == 1.0`・5本指各関節ループ `>= 3`、左右ブーツクワッド率 `>= 0.85` を確認し、`unverified` の内容を確認済みであること。
3. **生成された全15枚のプレビュー画像（`01〜11`, `05b`, `05c`, `05d`, `05e`）をすべて実際に開いて目視検収し、造形・開口・瞬き・手・足回り・UV・ベイク色味に破綻がないこと。**
4. 出力 `.blend`、ベイク済みPNG、監査JSON、検収画像、および残件（本番リグ・膝前補助ボーン＋膝裏V字ウェイト・爪・指間ウェイト・手首中央収束ロール・複雑装飾リボン等）を対応づけて記録したこと。
