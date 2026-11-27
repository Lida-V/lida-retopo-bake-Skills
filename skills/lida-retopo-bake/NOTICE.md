# 出典情報 (NOTICE)

本スキル `lida-retopo-bake` のワークフロー設計、メッシュ修復・口トポロジー構築・UV/ベイク品質管理・視覚検収の判断基準は、以下の資料を参考および一部活用して作成しています。

- **名称**：3DCharaMakeSkills-Lida
- **著作者**：Lida
- **配布元**：https://github.com/Lida-V/3DCharaMakeSkills-Lida

## 利用・改変箇所

1. **顎を動かさない局所口型と口縁トポロジー設計**
   - 参考元：`references/mouth-shapes.md`、`references/recent-production-lessons.md`（13章）
   - 活用内容：描かれた口線の読み取り、折れ目ベベル列・第2列唇端を含む全口縁制御、$(1-s^2)^p$ 楕円開口曲線とガウス畳み込み幅ワープ、コタンジェント重み重調和補間（薄板スプライン）による $C^1$ 連続減衰、2段裏袋（折り返し帯＋暗色口腔壁）および閉多様体ドーム舌の設計方針。
2. **メッシュ破綻の分類と健全境界からの修復原則**
   - 参考元：`references/mesh-repair-completion.md`
   - 活用内容：単面裏抜き（K1）・小穴（K2）・分離境界（K3）・体積欠損（K4）の切り分け、一括溶接や全穴閉塞を避ける局所修復方針、小片ごとの頂点結合原則。
3. **UV境界・白線・色移り防止の知見**
   - 参考元：`references/recent-production-lessons.md`（4〜7章・10章）
   - 活用内容：局所UV修正による他部位汚れの防止、UV境界余白（ダイレーション）不足による白線対策、同名画像やパック済み旧画素の混同防止、自動返却結果の原本比較原則。
4. **機械検査と視覚検収の分離**
   - 参考元：`references/mechanical-visual-review.md`
   - 活用内容：CLIの終了コード `0` や `audit` JSON 合格だけで造形・変形・見た目を完了扱いにしないルール、実材質表示と色なし Solid 表示の双方での多視点検品基準。
5. **出典保持ルール**
   - 参考元：`references/usage-and-attribution.md`、`NOTICE.md`
   - 活用内容：派生公開物における出典明記と参照モデル非同梱の原則。

## ライセンスと素材境界

- 本スキルには「3DCharaMakeSkills-Lida」同梱の完成参照モデル（`ChinaWafuku-Reference-r35.vrm` 等）本体および第三者制作の3Dモデル・画像・参考モーションデータは含まれていません。
- 対応する Blender アドオン本体（`addon/lida_retopo_bake/` 配下の Python コード）は、各ファイル冒頭およびリポジトリ直下の `LICENSE` / `NOTICE.md` に記載された `GPL-3.0-or-later` に従います。本ドキュメントの出典記載は、GPLコードへ独自制限を上乗せするものではありません。
- 本スキルおよびツールを用いて制作した3Dモデル・画像・動画の成果物自体へのクレジット表記は不要ですが、使用した入力アセットや生成サービス（Tripo 等）の利用規約は別途遵守してください。
