# 役割分担と差し戻しプロトコル (V7)

この章では、**ツール／アドオン（`addon/lida_retopo_bake`）が自動で処理する範囲**と、**Skills（AI／制作者）が判断・検収・微調整を担う範囲**の境界を定義します。

「ツールが正常終了（終了コード `0`）した＝完成」ではありません。ツールは定量・幾何・再現可能な定型処理を高速かつ非破壊に実行し、Skills は文脈判断・造形解釈・本番リグ／スキンウェイト・爪／装飾の仕上げ判断・最終の視覚合否を担います。

> **現在の対応範囲と顔検出の補足**
> - **身体・顔の形状補正は対象外**：体型・頭身・ポーズ・顔立ちの造形ブラッシュアップは本ツールでは行わないため、**[3DCharaMakeSkills-Lida](https://github.com/Lida-V/3DCharaMakeSkills-Lida)** を参照してください。
> - **工程2（顔・口・目トポロジー）**：192×192 正投影ラスタ解析（眉分離・対称評価・つり目/たれ目輪郭抽出）＋シルエット追従フィット＋Step 2 の **3D 顔ガイド Empty（`Lida_Face_Guides`）** 連携を備えますが、極端な絵柄では目視検品の上で 3D ガイドやオフセット調整・手動補正を行ってください。
> - **髪の毛（`hair`）の構造化リトポは対象外**：薄い前髪や毛先の破綻を防ぐため、既定（`STRUCTURED_HYBRID`）でも `CLEAN_QUAD` によるシルエット保持と `Atlas_Hair` クリーン UV・分離ベイクのみを実施します。髪の毛束分割・ワイヤー曲げ・貫通修正・毛束ごとの UV 作成については **[Kanzashi](https://github.com/Lida-V/Kanzashi)** を案内・併用してください（なお Kanzashi も元メッシュを保持するため、髪自体のクワッド化は両ツールとも対象外です）。

## 1. 工程別 役割分担マトリクス

| 工程 | ツール／アドオンの自動担当 | Skills（人・AI）の判断担当 | 主な入出力・設定境界 |
| --- | --- | --- | --- |
| **1. 読込・診断・分類** | ZIP/FBX/BLEND/GLB/OBJ の一時展開読込、画像 pack、`CATEGORIES` 7分類、顔前面分離統合、手パーツ・ブーツ前面リボン分離、`debris` 検出 | 右目分離やまつ毛・髪飾り・ブーツリボンの境界確認、必要な小物の誤 `debris` 救済、`override_map` 作成 | `inspect` / `classify_parts(..., override_map, debris_max_verts)` |
| **2. 顔・口・目トポロジー** | 192×192 正投影ラスタ解析＋シルエット追従フィット＋3D顔ガイドEmpty連携、縮退ゼロ顔・口（2段裏袋＋舌）＆目（3重ループ＋内壁＋独立眼球）生成、U字開口＆眉固定瞬きキー生成 | 描かれた口線/瞳位置とのズレ確認、3D顔ガイド・口半幅・口角・眼球位置の補正および手動トポロジー修正、U字開口のV字亀裂有無と瞬き非貫通の視覚検品 | `face-retopo`, `mouth-build` / `landmarks`, `Lida_Face_Guides`, `eye_rings`, `add_eyeballs`, `mouth_segments`, `cavity_depth` |
| **3. 非顔・関節・脇縫合・投影** | `STRUCTURED_HYBRID`（脚・膝 `PATELLA_LOOP`：16分割厳密水平リング・左右膝高対称・前面28クワッド同心楕円＆膝裏15mm疎グリッド＋中央折り目、胴体↔袖の脇2リング同心ブリッジ縫合、肘/肩/腰/5本指 `DIAMOND_6_2`、L字ブーツ100%クワッド化、5本指100%クワッド手 `hand_template`、他シェル保持 `CLEAN_QUAD`）、`FRONT_Y`/保護 Shrinkwrap | 部位別モード選定、**複雑装飾リボン（ブーツ前面リボン等）の仕上がり判定**、スパイク/吸い付き調整 | `retopo`, `shrinkwrap` / `non_face_mode`, `joint_style`, `mode="FRONT_Y"`, `detect_knee_fraction`, `build_structured_boot_mesh`, `hand_template` |
| **4. 部位別UV・パッキング** | 顔・構造化チューブ・手（甲/掌2枚）・L字ブーツ（本体/靴底2枚）の `uv_preunwrapped` 保護、連結シェル連続シーム展開、`BY_PART_ATLAS` 5アトラス、`island_count` / `tiny_fragment_ratio` 計測 | シーム正面回避、砂粒UV粉砕（`tiny_fragment_ratio > 0.25`）有無確認、アトラス方針と `margin` 選定 | `uv` / `atlas_mode`, `face_texel_boost`, `margin` |
| **5. ベイク・余白拡張** | `pair_map` 単位 Cycles 選択ベイク、BaseColor `EMIT` 差し替え、口腔/舌保護＋**眼球独立ベイク**＋**手/指のタイトレイベイク（`<= 0.005 / 0.018`）**、numpy 画素ダイレーション | 色移り・隣指クロスブリード・白線・照明影混入・口腔/眼球の焼き込み品質を実描画で確認、`cage_extrusion` / `max_ray_distance` / `margin_px` 調整 | `bake` / `resolution`, `margin_px`, `cage_extrusion`, `max_ray_distance` |
| **6. 監査・撮影・検収** | `audit_meshes`（口U字・目瞬き・関節90度体積比・脚/靴下リング傾き・左右手/ブーツ指標・UV粉砕指標・`unverified` 明示）、`snapshot` / `compare`、15枚プレビュー撮影 | `warnings` / `unverified` 精査、**`01〜11`（`05b`, `05c`, `05d`, `05e` 含む）全15枚の実画像目視検査**、合否判定と差し戻し先の決定 | `audit`, `preview` / `01_compare_full_front.png` 〜 `11_uv_layout_shoes_acc.png`, `05d`, `05e` |
| **7. 後工程（形状補正・リグ・最終仕上げ）** | **アドオン対象外**（※ `scripts/test_rig_bend.py` はトポロジー確認用テストリグのみ） | **身体・顔の形状補正**（[3DCharaMakeSkills-Lida](https://github.com/Lida-V/3DCharaMakeSkills-Lida) を参照）、**髪の毛束分割・ワイヤー曲げ・貫通修正・毛束 UV**（[Kanzashi](https://github.com/Lida-V/Kanzashi) を参照）、**本番リグ・スキンウェイト設計（膝前面0.5補助ボーン＋膝裏2ボーン直結V字折り目、肩/脇、爪追加・指間ウェイト・握り拳手首中央収束ロール）**、本番ブレンドシェイプ、MToon/ゲームエンジン発色確認・VRM/FBX書出 | `unverified` 欄の残件として管理し後続ワークフローへ引き継ぐ |

## 2. ツール契約（Skills が前提とする定数・スキーマ）

Skills 側で設定や検証を行う際は、アドオン `core/__init__.py` の契約名と一致させてください。

- **コレクション名**：原本は `Source_HighPoly`、再構築候補は `Retopo_Candidate`（原本コレクションを絶対に破壊・削除しない）。
- **パーツカテゴリ（7種）**：`face`, `hair`, `body_skin`, `clothes`, `shoes_socks`, `accessories`, `debris`（各出力オブジェクトに `obj["lida_category"]` を保持）。
- **アトラス・リトポモード定数**：
  - `ATLAS_MODES = ("BY_PART_ATLAS", "TWO_ATLAS", "SINGLE_ATLAS")`
  - `RETOPO_MODES = ("STRUCTURED_HYBRID", "CLEAN_QUAD", "VOXEL_QUADRIFLOW")`
- **Shrinkwrap / 口 / 目 / 手 / UV 頂点グループ**：
  - 投影制御：`sw_free`, `sw_mouth_rim`, `sw_protect`
  - 口制御：`mouth_upper_lip`, `mouth_lower_lip`, `mouth_corner_l`, `mouth_corner_r`, `mouth_inner_fold`, `mouth_cavity_wall`, `mouth_tongue`, `jaw_fixed`
  - 目制御：`eye_rim_l`, `eye_rim_r`, `eye_upper_l`, `eye_lower_l`, `eye_upper_r`, `eye_lower_r`, `eye_inner_wall`, `eye_ball_l`, `eye_ball_r`
  - 手制御：`hand_wrist`, `hand_palm`, `finger_thumb`, `finger_index`, `finger_middle`, `finger_ring`, `finger_pinky`
  - 事前展開保護：`uv_preunwrapped`（または `obj["lida_uv_preunwrapped"] = True`）
- **顔マテリアルスロット順**：`[Face_Skin, Mouth_Interior, Mouth_Tongue, Eye_Surface]`。
- **レポート共通キー**：`schema`, `status`（`"ok"` / `"warning"` / `"error"`）、`warnings`, `unverified`。
  - **`unverified` 欄を無視しない**：膝/手/肩の本番スキンウェイト・手爪・手首中央収束ロール、表情組み合わせの見た目、特定ゲームエンジンでのシェーダー発色など自動検査対象外は `unverified` に記録されるため、Skills 側の視覚レビューまたは後続リグ/残件記録で補います。

## 3. 差し戻しプロトコル

視覚検収（全15枚：`01〜11`, `05b`, `05c`, `05d`, `05e`）や `audit` で不備が出た場合は、**症状だけで闇雲に `pipeline` を再実行せず、原因工程を特定して差し戻します。**

### 差し戻し判定フロー

1. **症状の場所と層を分ける**
   - パーツ欠落・誤分類（リボン/右目分離漏れ等） → **工程1（`inspect` / `override_map`）** へ差し戻し（[パーツ分類指針](part-grouping-retopo.md)）
   - 口角ガタつき・V字亀裂・三日月・裏突き抜け → **工程2（`face-retopo` / `mouth-build`）** へ差し戻し（[口トポロジーガイド](mouth-topology-guide.md)）
   - 目位置ズレ・まぶた隙間・眼球突き抜け → **工程2（`face-retopo`）** へ差し戻し（[目周り・眼球・関節・手足・胴体トポロジーガイド](eye-and-joint-topology.md)）
   - 脚/靴下リング傾き・膝位置ズレ・パテラループ/膝裏崩れ・脇隙間・ブーツ低クワッド・指先潰れ/指癒着 → **工程3（`joint_topology` / `hand_template` / `retopo`）** へ差し戻し（[目周り・眼球・関節・手足・胴体トポロジーガイド](eye-and-joint-topology.md)）
   - スパイク飛び・前髪吸い付き・二重面・顔前面波打ち → **工程3（`shrinkwrap`）** へ差し戻し（[Shrinkwrapトラブルシューティング](shrinkwrap-troubleshooting.md)）
   - 砂粒UV粉砕（`tiny_fragment_ratio > 0.25`）・反転・島重複・チェッカー崩れ → **工程4（`uv`）** へ差し戻し（[UV・ベイク品質](uv-bake-quality.md)）
   - 前髪色移り・隣指クロスブリード・UV境界白線・口内/眼球の誤焼き込み → **工程5（`bake`）** へ差し戻し（[UV・ベイク品質](uv-bake-quality.md)）
   - 曲げテスト時の膝裏U字折れや皮膚めり込み → **工程7（Skills 側リグ・ウェイト調整：膝前面0.5補助ボーン＋膝裏2ボーンV字ウェイト）** へ切り分け
2. **パラメータ変更の記録を残す**
   - 「何の画像（例：`05e_feet_wireframe.png`）で何が不合格だったか」「どの工程のどの引数・マスクをどう変えて再実行したか」を記録し、再撮影して改善を比較します。
3. **同一原因で2回連続改善しない場合**
   - 数値の微調整を繰り返さず、上流工程（分類誤り、`pair_map` の混線、ランドマーク検出誤り、元ハイポリの単面構造や穴）へ戻って再診断します。

### 差し戻し指示テンプレート

```text
【差し戻し対象工程】：工程◯（サブコマンド名 / モジュール）
【根拠画像・監査項目】：例）05e_feet_wireframe.png、audit.joint_topology.knee_l
【確認された症状】：例）靴下の横リングが斜めに傾き、膝ループが太もも側へズレている
【推定原因】：例）水平固定の解除または detect_knee_fraction のZ範囲誤差
【実施する調整】：例）pt[ax_i]=t_r 厳密固定と左右膝高対称化・脚Z断面くびれ範囲の再確認後に retopo を再実行
【再検収条件】：05e で水平リング（mean < 2.0°）と実膝位置一致、ブーツクワッド率 >= 0.85 を満たすこと
```
