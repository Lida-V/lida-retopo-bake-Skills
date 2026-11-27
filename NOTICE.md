# 出典およびライセンス表記（NOTICE）

本ソフトウェア **Lida Retopo & Bake** は、GNU General Public License v3.0 or later（`GPL-3.0-or-later`）の下で提供されます。ライセンス本文は同梱の [LICENSE](LICENSE) を参照してください。

## 参照元・設計および実装の出典

- 出典: 3DCharaMakeSkills-Lida
- 作者: Lida
- URL: https://github.com/Lida-V/3DCharaMakeSkills-Lida
- 変更内容:
  - AI生成3Dアバター（Tripo等）におけるパーツ分離・欠損・三角メッシュ・細切れUVの診断手順、口の2段裏袋＋立体舌トポロジーおよび重調和補間ベースの開口シェイプキー設計、保護グループ付き Shrinkwrap 手順、`EMIT` ベースの BaseColor ベイクおよび口腔UV保護・グループ別ベイクによる色移り防止設計、ならびに機械監査（`audit` / `snapshot` / `compare`）と視覚レビュー分離のワークフロー・CLI安全ガード設計を参考に、新規の Blender アドオン／CLI パイプラインおよび同梱 Skills（`skills/lida-retopo-bake`）として再設計・実装しました。
  - `addon/lida_retopo_bake/` 配下の全 Python コードおよび `scripts/build_addon_zip.py` は `GPL-3.0-or-later` で提供されます。

## 参照モデルに関する注記

- 参考元リポジトリに同梱されている完成参照モデル（`ChinaWafuku-Reference-r35` / r35 モデル本体およびその抽出素材）は、本プロジェクトおよび配布物には**含まれていません**。
- 本ツールは任意のユーザー入力モデル（ZIP / FBX / BLEND / GLB / OBJ 等）に対して非破壊で動作し、生成される3Dモデル・テクスチャ・画像成果物に対するクレジット表記は不要です。
