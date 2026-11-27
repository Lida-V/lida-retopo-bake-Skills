# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""3D Viewport Sidebar UI panel and UNDO-enabled operators for Lida Retopo & Bake."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup

from . import core


REPORT_TEXT_BLOCK_NAME = "lida_retopo_bake_report"
STATE_PROP_KEY = "lida_retopo_bake_state"


def _write_report_text_block(report: dict[str, Any]) -> None:
    """Write the latest JSON report into Blender's ``lida_retopo_bake_report`` text block."""
    text_block = bpy.data.texts.get(REPORT_TEXT_BLOCK_NAME)
    if text_block is None:
        text_block = bpy.data.texts.new(REPORT_TEXT_BLOCK_NAME)
    text_block.clear()
    text_block.write(json.dumps(report, ensure_ascii=False, indent=2, default=str))


def _load_scene_state(scene) -> dict[str, Any]:
    raw = scene.get(STATE_PROP_KEY, "")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def _save_scene_state(scene, state: dict[str, Any]) -> None:
    scene[STATE_PROP_KEY] = json.dumps(state, ensure_ascii=False, default=str)


def _get_collection_meshes(collection_name: str) -> list:
    coll = bpy.data.collections.get(collection_name)
    if coll is None:
        return []
    return [obj for obj in coll.objects if obj.type == "MESH"]


def _get_or_create_collection(name: str):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def _ensure_source_meshes(scene) -> list:
    sources = _get_collection_meshes(core.SOURCE_COLLECTION)
    if sources:
        return sources
    retopo_set = {obj.name for obj in _get_collection_meshes(core.RETOPO_COLLECTION)}
    return [
        obj
        for obj in scene.objects
        if obj.type == "MESH" and obj.name not in retopo_set
    ]


def _ensure_retopo_meshes(scene) -> list:
    retopo = _get_collection_meshes(core.RETOPO_COLLECTION)
    if retopo:
        return retopo
    return [
        obj
        for obj in scene.objects
        if obj.type == "MESH" and obj.name.startswith("Retopo_")
    ]


def _parse_override_map(raw_json: str) -> dict[str, str] | None:
    raw = (raw_json or "").strip()
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Part override JSON must be a mapping of object_name -> category")
    return {str(k): str(v) for k, v in parsed.items()}


def _apply_mouth_landmark_adjustments(landmarks: dict[str, Any], props) -> dict[str, Any]:
    """Apply user manual offset and width scaling onto estimated face landmarks."""
    adjusted = json.loads(json.dumps(landmarks, default=list))
    offset = (
        float(props.mouth_offset[0]),
        float(props.mouth_offset[1]),
        float(props.mouth_offset[2]),
    )
    scale = float(props.mouth_width_scale)

    for key in ("mouth_center", "mouth_pos", "upper_lip_center", "lower_lip_center"):
        val = adjusted.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 3:
            adjusted[key] = [val[0] + offset[0], val[1] + offset[1], val[2] + offset[2]]

    for key in ("mouth_corner_l", "mouth_corner_r"):
        val = adjusted.get(key)
        center = adjusted.get("mouth_center")
        if isinstance(val, (list, tuple)) and len(val) == 3:
            cx = center[0] if isinstance(center, (list, tuple)) and len(center) == 3 else 0.0
            dx = (val[0] - cx) * scale
            adjusted[key] = [cx + dx + offset[0], val[1] + offset[1], val[2] + offset[2]]

    for key in ("mouth_half_width", "mouth_width"):
        if isinstance(adjusted.get(key), (int, float)):
            adjusted[key] = float(adjusted[key]) * scale

    if isinstance(adjusted.get("mouth_depth"), (int, float)):
        adjusted["mouth_depth"] = float(props.mouth_cavity_depth)
    return adjusted


def _find_face_retopo_object(scene):
    for obj in _ensure_retopo_meshes(scene):
        if obj.name == "Retopo_Face" or obj.name.lower().endswith("_face") or "face" in obj.name.lower():
            return obj
    return None


def _build_retopo_group_map(scene, state: dict[str, Any]) -> dict[str, Any]:
    retopo_objs = _ensure_retopo_meshes(scene)
    group_map: dict[str, Any] = {}
    stored_groups = state.get("retopo_groups", {})
    by_name = {obj.name: obj for obj in retopo_objs}
    for cat, obj_name in stored_groups.items():
        if obj_name in by_name:
            group_map[cat] = by_name[obj_name]
    if group_map:
        return group_map

    for obj in retopo_objs:
        cat_prop = obj.get("lida_category")
        if isinstance(cat_prop, str) and cat_prop:
            group_map[cat_prop] = obj
            continue
        lname = obj.name.lower()
        matched = None
        for cat in core.CATEGORIES:
            if lname == f"retopo_{cat}" or lname.endswith(f"_{cat}") or cat in lname:
                matched = cat
                break
        if matched is None:
            matched = "face" if "face" in lname else obj.name
        group_map[matched] = obj
    return group_map


def _build_pair_map(scene, state: dict[str, Any]) -> dict[str, list[str]]:
    pair_map = state.get("pair_map")
    if isinstance(pair_map, dict) and pair_map:
        return {str(k): list(v) for k, v in pair_map.items()}
    part_plan = state.get("part_plan") or {}
    groups = part_plan.get("groups", {}) if isinstance(part_plan, dict) else {}
    retopo_map = _build_retopo_group_map(scene, state)
    result: dict[str, list[str]] = {}
    for cat, low_obj in retopo_map.items():
        src_names = groups.get(cat, [])
        if src_names:
            result[low_obj.name] = list(src_names)
    return result


def _on_mouth_preview_update(self, context) -> None:
    """Live slider callback for previewing mouth shape keys on the face retopo mesh."""
    scene = context.scene
    face_obj = _find_face_retopo_object(scene)
    if face_obj is None or face_obj.data.shape_keys is None:
        return
    key_blocks = face_obj.data.shape_keys.key_blocks
    preview_keys = ("mouth_open_aa", "mouth_open_ou", "mouth_smile_test")
    selected = self.mouth_preview_key
    value = float(self.mouth_preview_value)
    for name in preview_keys:
        if name in key_blocks:
            key_blocks[name].value = value if name == selected else 0.0


def _on_eye_preview_update(self, context) -> None:
    """Live slider callback for previewing eye blink/wink shape keys on the face retopo mesh."""
    scene = context.scene
    face_obj = _find_face_retopo_object(scene)
    if face_obj is None or face_obj.data.shape_keys is None:
        return
    key_blocks = face_obj.data.shape_keys.key_blocks
    preview_keys = ("eye_blink", "eye_wink_l", "eye_wink_r")
    selected = self.eye_preview_key
    value = float(self.eye_preview_value)
    for name in preview_keys:
        if name in key_blocks:
            key_blocks[name].value = value if name == selected else 0.0


def _call_with_supported_kwargs(fn, *args, **kwargs):
    """Call ``fn`` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _ensure_joint_topology_in_audit(audit_report: dict[str, Any], retopo_objs: list, source_objs: list) -> dict[str, Any]:
    if "joint_topology" in audit_report and isinstance(audit_report["joint_topology"], dict):
        return audit_report
    try:
        from .core import joint_topology

        jt_report = joint_topology.audit_joint_topology(
            retopo_objs, source_objects=source_objs or None
        )
        audit_report["joint_topology"] = jt_report
        if jt_report.get("status") in ("warning", "error") and audit_report.get("status") == "ok":
            audit_report["status"] = jt_report["status"]
        for w in jt_report.get("warnings", []):
            if w not in audit_report.get("warnings", []):
                audit_report.setdefault("warnings", []).append(w)
    except ImportError:
        pass
    return audit_report


class LidaRetopoBakeSettings(PropertyGroup):
    """Scene properties driving the 6-step Lida Retopo & Bake workflow."""

    # Step 1: Import & Inspect
    input_filepath: StringProperty(
        name="元モデルファイル",
        description="非破壊で読み込むZIP/FBX/BLEND/GLB/OBJファイル",
        subtype="FILE_PATH",
        default="",
    )
    debris_max_verts: IntProperty(
        name="ゴミ片上限頂点数",
        description="この頂点数以下の微小メッシュをdebrisに分類",
        default=12,
        min=0,
        max=256,
    )
    part_overrides_json: StringProperty(
        name="手動分類上書き(JSON)",
        description='例: {"tripo_part_12": "hair"}',
        default="",
    )

    # Step 2: Face Retopo & Mouth Topology
    face_mouth_segments: IntProperty(
        name="口セグメント数",
        description="口ループ半周あたりの分割数",
        default=10,
        min=4,
        max=32,
    )
    face_mouth_rings: IntProperty(
        name="口周囲リング数",
        description="口周囲の同心クワッドリング数",
        default=3,
        min=1,
        max=8,
    )
    face_eye_rings: IntProperty(
        name="目周囲リング数",
        description="左右目周囲の同心アーモンドループ数",
        default=3,
        min=1,
        max=6,
    )
    face_add_eyeballs: BoolProperty(
        name="独立眼球ドーム生成",
        description="目奥へ独立クワッド眼球ドーム(Eye_Surface)を生成する",
        default=True,
    )
    mouth_offset: FloatVectorProperty(
        name="口オフセット(XYZ)",
        description="推定された口中心への手動オフセット",
        size=3,
        subtype="TRANSLATION",
        default=(0.0, 0.0, 0.0),
        step=0.1,
        precision=4,
    )
    mouth_width_scale: FloatProperty(
        name="口幅倍率",
        description="推定口幅に対する倍率",
        default=1.0,
        min=0.4,
        max=2.5,
    )
    mouth_fold_depth: FloatProperty(
        name="折返し帯奥行",
        description="第1段折り返し帯(Face_Skin)の奥行",
        default=0.004,
        min=0.0005,
        max=0.03,
        precision=4,
    )
    mouth_cavity_depth: FloatProperty(
        name="口腔壁奥行",
        description="第2段口腔壁(Mouth_Interior)の奥行",
        default=0.020,
        min=0.003,
        max=0.08,
        precision=4,
    )
    mouth_add_tongue: BoolProperty(
        name="立体ドーム舌を生成",
        description="口内に立体ドーム舌(Mouth_Tongue)を生成する",
        default=True,
    )
    mouth_preview_key: EnumProperty(
        name="開口プレビューキー",
        description="スライダーでプレビューする開口テストキー",
        items=[
            ("NONE", "なし (Basis)", "すべての口テストキーを0に戻す"),
            ("mouth_open_aa", "あ (mouth_open_aa)", "あ開口キーをプレビュー"),
            ("mouth_open_ou", "お/う (mouth_open_ou)", "すぼめ開口キーをプレビュー"),
            ("mouth_smile_test", "笑顔 (mouth_smile_test)", "笑顔テストキーをプレビュー"),
        ],
        default="NONE",
        update=_on_mouth_preview_update,
    )
    mouth_preview_value: FloatProperty(
        name="開口量",
        description="選択中の口テストシェイプキーのプレビュー値",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_mouth_preview_update,
    )
    eye_preview_key: EnumProperty(
        name="瞬きプレビューキー",
        description="スライダーでプレビューする瞬き・ウインクキー",
        items=[
            ("NONE", "なし (開眼)", "すべての瞬きテストキーを0に戻す"),
            ("eye_blink", "両目瞬き (eye_blink)", "両目まぶた閉じをプレビュー"),
            ("eye_wink_l", "左ウインク (eye_wink_l)", "左目閉じをプレビュー"),
            ("eye_wink_r", "右ウインク (eye_wink_r)", "右目閉じをプレビュー"),
        ],
        default="NONE",
        update=_on_eye_preview_update,
    )
    eye_preview_value: FloatProperty(
        name="瞬き量",
        description="選択中の瞬き・ウインクシェイプキーのプレビュー値",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_eye_preview_update,
    )

    # Step 3: Non-face Retopo & Shrinkwrap
    non_face_mode: EnumProperty(
        name="非顔リトポ方式",
        description="顔以外のパーツグループに使用するリトポ方式",
        items=[
            (
                "STRUCTURED_HYBRID",
                "Structured Hybrid (推奨)",
                "水平脚・実膝ダイヤ・L字ブーツ・胴体/袖/手首カフス・5本指手＋Quadriflow",
            ),
            ("CLEAN_QUAD", "Clean Quad", "既存エッジ整理＋Quadriflow/Remeshによるクワッド化"),
            ("VOXEL_QUADRIFLOW", "Voxel + Quadriflow", "Voxelリメッシュ後にQuadriflowを実行"),
        ],
        default="STRUCTURED_HYBRID",
    )
    joint_style: EnumProperty(
        name="関節トポロジー方式",
        description="膝・肘・肩・腰・指関節に生成するループ構造",
        items=[
            (
                "DIAMOND_FAN",
                "ダイヤ/ファン展開 (推奨)",
                "伸長側へ展開・圧縮側へ収束する3-to-1ダイヤ関節＋疎密支持帯",
            ),
            (
                "HORIZONTAL_BAND",
                "水平高コントラスト帯",
                "極を作らない水平閉ループの疎密支持帯",
            ),
        ],
        default="DIAMOND_FAN",
    )
    shrinkwrap_max_distance: FloatProperty(
        name="Shrinkwrap最大距離",
        description="ターゲット投影を許可する最大距離(m)",
        default=0.025,
        min=0.001,
        max=0.25,
        precision=4,
    )
    shrinkwrap_smooth_iterations: IntProperty(
        name="スムース反復",
        description="Shrinkwrap後の局所スムース反復回数",
        default=2,
        min=0,
        max=10,
    )
    shrinkwrap_spike_threshold: FloatProperty(
        name="スパイク抑制閾値",
        description="異常突出を抑える距離閾値(m)",
        default=0.012,
        min=0.001,
        max=0.1,
        precision=4,
    )
    shrinkwrap_protect_group: StringProperty(
        name="保護頂点グループ",
        description="Shrinkwrap投影から保護する頂点グループ名",
        default=core.VG_SW_PROTECT,
    )

    # Step 4: Clean UV Unwrap & Pack
    atlas_mode: EnumProperty(
        name="アトラス構成",
        description="UVパッキングのアトラス分割方式",
        items=[
            (
                "BY_PART_ATLAS",
                "部位別5アトラス (推奨)",
                "顔・肌・衣装・髪・靴小物の5枚へ分離パッキング",
            ),
            ("TWO_ATLAS", "2アトラス (顔+体服)", "顔専用Atlas_Faceと非顔Atlas_BodyClothesに分離"),
            ("SINGLE_ATLAS", "1アトラス統合", "顔と全身を1枚のUVアトラスへ統合"),
        ],
        default="BY_PART_ATLAS",
    )
    face_texel_boost: FloatProperty(
        name="顔テクセル倍率",
        description="SINGLE_ATLAS時などに顔へ割り当てるテクセル密度倍率",
        default=2.0,
        min=0.5,
        max=6.0,
    )
    uv_margin: FloatProperty(
        name="UVマージン",
        description="UVアイランド間の余白比率",
        default=0.015,
        min=0.001,
        max=0.1,
        precision=4,
    )
    uv_checker_enabled: BoolProperty(
        name="UVチェッカー表示",
        description="リトポメッシュ上のUVチェッカー表示状態",
        default=False,
    )

    # Step 5: Group Bake
    bake_resolution: EnumProperty(
        name="ベイク解像度",
        description="出力テクスチャの解像度",
        items=[
            ("1024", "1024 x 1024", "軽量・高速確認向け"),
            ("2048", "2048 x 2048", "標準品質（推奨）"),
            ("4096", "4096 x 4096", "高精細出力向け"),
        ],
        default="2048",
    )
    bake_base_color: BoolProperty(
        name="BaseColor (EMIT)",
        description="ハイポリからEMIT方式でBaseColorをベイク",
        default=True,
    )
    bake_normal: BoolProperty(
        name="Normal",
        description="接空間Normalマップをベイク",
        default=True,
    )
    bake_ao: BoolProperty(
        name="Ambient Occlusion",
        description="AOマップをベイク",
        default=True,
    )
    bake_margin_px: IntProperty(
        name="余白ダイレーション(px)",
        description="継ぎ目白線対策の余白拡張ピクセル数",
        default=16,
        min=0,
        max=64,
    )
    bake_cage_extrusion: FloatProperty(
        name="ケージ押出し",
        description="CyclesベイクのCage Extrusion値(m)",
        default=0.015,
        min=0.0,
        max=0.2,
        precision=4,
    )
    bake_max_ray_distance: FloatProperty(
        name="最大レイ距離",
        description="CyclesベイクのMax Ray Distance(m)",
        default=0.04,
        min=0.001,
        max=0.5,
        precision=4,
    )
    bake_output_dir: StringProperty(
        name="ベイク出力先",
        description="ベイク済みPNG画像の保存先ディレクトリ",
        subtype="DIR_PATH",
        default="//output_bake",
    )

    # Step 6: Audit & Preview Render
    audit_report_path: StringProperty(
        name="監査JSON保存先",
        description="構造監査レポートJSONの保存パス（任意）",
        subtype="FILE_PATH",
        default="//output_audit/audit_report.json",
    )
    preview_output_dir: StringProperty(
        name="プレビュー出力先",
        description="最大15枚の検収画像(01〜11, 05b〜05e)の保存先ディレクトリ",
        subtype="DIR_PATH",
        default="//output_preview",
    )
    preview_resolution: IntProperty(
        name="プレビュー解像度",
        description="検収レンダリング画像の辺解像度(px)",
        default=768,
        min=256,
        max=2048,
    )


class LIDA_OT_import_inspect(Operator):
    """元モデルを非破壊で読み込み、パーツ分類と診断を実行"""

    bl_idname = "lida_retopo.import_inspect"
    bl_label = "1. 元モデル読込・診断"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import face_template, io_inspect

        props = context.scene.lida_retopo_bake
        raw_path = bpy.path.abspath(props.input_filepath).strip()
        override_map = None
        try:
            override_map = _parse_override_map(props.part_overrides_json)
        except Exception as exc:
            self.report({"ERROR"}, f"手動分類JSONが不正です: {exc}")
            return {"CANCELLED"}

        try:
            if raw_path:
                filepath = str(Path(raw_path).expanduser().resolve())
                source_objs, import_report = io_inspect.import_source_model(
                    filepath, collection_name=core.SOURCE_COLLECTION
                )
            else:
                source_objs = _ensure_source_meshes(context.scene)
                import_report = {"status": "ok", "source": "active_scene"}
                if not source_objs:
                    self.report({"ERROR"}, "元モデルファイルまたはシーン内メッシュを指定してください")
                    return {"CANCELLED"}

            part_plan = io_inspect.classify_parts(
                source_objs,
                override_map=override_map,
                debris_max_verts=props.debris_max_verts,
            )
            inspect_report = io_inspect.inspect_scene(source_objs, override_map=override_map)
            face_names = set(part_plan.get("groups", {}).get("face", []))
            face_objs = [obj for obj in source_objs if obj.name in face_names]
            landmarks = face_template.estimate_face_landmarks(face_objs) if face_objs else {}

            state = _load_scene_state(context.scene)
            state.update(
                {
                    "input_filepath": raw_path,
                    "part_plan": part_plan,
                    "landmarks": landmarks,
                }
            )
            _save_scene_state(context.scene, state)

            combined = {
                "step": "import_inspect",
                "import": import_report,
                "classify": part_plan,
                "inspect": inspect_report,
                "landmarks": landmarks,
            }
            _write_report_text_block(combined)
            self.report({"INFO"}, f"読込・診断完了: {len(source_objs)} メッシュ")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"読込・診断に失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_create_face_guides(Operator):
    """目・口・鼻・顎の3DガイドEmptyを生成/更新して位置を手動微調整できるようにする"""

    bl_idname = "lida_retopo.create_face_guides"
    bl_label = "顔ガイド生成/更新"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import face_template, io_inspect

        props = context.scene.lida_retopo_bake
        state = _load_scene_state(context.scene)
        source_objs = _ensure_source_meshes(context.scene)
        if not source_objs:
            self.report({"ERROR"}, "先にステップ1で元モデルを読み込んでください")
            return {"CANCELLED"}
        try:
            part_plan = state.get("part_plan") or io_inspect.classify_parts(
                source_objs, debris_max_verts=props.debris_max_verts
            )
            face_names = set(part_plan.get("groups", {}).get("face", []))
            face_sources = [obj for obj in source_objs if obj.name in face_names] or source_objs
            landmarks = state.get("landmarks") or face_template.estimate_face_landmarks(face_sources)
            res = face_template.create_or_update_face_guides(landmarks)
            state["landmarks"] = landmarks
            _save_scene_state(context.scene, state)
            self.report({"INFO"}, f"3D顔ガイドを配置しました ({len(res['guides'])}点)")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"顔ガイド生成に失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_clear_face_guides(Operator):
    """シーン上の3D顔ガイドEmptyを削除"""

    bl_idname = "lida_retopo.clear_face_guides"
    bl_label = "顔ガイド削除"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import face_template

        res = face_template.clear_face_guides()
        self.report({"INFO"}, f"3D顔ガイドを削除しました ({res['removed']}件)")
        return {"FINISHED"}


class LIDA_OT_face_retopo_mouth(Operator):
    """顔クワッドテンプレート＋2段裏袋口トポロジー＋開口テストキーを生成"""

    bl_idname = "lida_retopo.face_retopo_mouth"
    bl_label = "2. 顔リトポ＋口生成"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import face_template, io_inspect, mouth_topology

        props = context.scene.lida_retopo_bake
        state = _load_scene_state(context.scene)
        source_objs = _ensure_source_meshes(context.scene)
        if not source_objs:
            self.report({"ERROR"}, "先にステップ1で元モデルを読み込んでください")
            return {"CANCELLED"}

        try:
            part_plan = state.get("part_plan")
            if not part_plan:
                part_plan = io_inspect.classify_parts(
                    source_objs, debris_max_verts=props.debris_max_verts
                )
            face_names = set(part_plan.get("groups", {}).get("face", []))
            face_sources = [obj for obj in source_objs if obj.name in face_names] or source_objs

            landmarks = state.get("landmarks") or face_template.estimate_face_landmarks(face_sources)
            landmarks = face_template.apply_face_guides_to_landmarks(landmarks)
            landmarks = _apply_mouth_landmark_adjustments(landmarks, props)

            retopo_coll = _get_or_create_collection(core.RETOPO_COLLECTION)
            face_obj, build_report = _call_with_supported_kwargs(
                face_template.build_parametric_anime_face,
                landmarks,
                name="Retopo_Face",
                collection=retopo_coll,
                mouth_segments=props.face_mouth_segments,
                mouth_rings=props.face_mouth_rings,
                eye_rings=props.face_eye_rings,
                add_eyeballs=props.face_add_eyeballs,
            )
            fit_report = face_template.fit_face_template_to_target(
                face_obj,
                face_sources,
                landmarks,
                shrinkwrap_iterations=2,
            )
            mouth_report = mouth_topology.build_mouth_cavity_on_edges(
                face_obj,
                fold_depth=props.mouth_fold_depth,
                cavity_depth=props.mouth_cavity_depth,
                add_tongue=props.mouth_add_tongue,
            )
            sk_report = mouth_topology.create_mouth_test_shapekeys(face_obj, landmarks)
            eye_sk_report = (
                mouth_topology.create_eye_test_shapekeys(face_obj, landmarks)
                if hasattr(mouth_topology, "create_eye_test_shapekeys")
                else None
            )
            val_report = mouth_topology.validate_mouth_topology(face_obj)

            retopo_groups = state.get("retopo_groups", {})
            retopo_groups["face"] = face_obj.name
            pair_map = state.get("pair_map", {})
            pair_map[face_obj.name] = [obj.name for obj in face_sources]
            state.update(
                {
                    "part_plan": part_plan,
                    "landmarks": landmarks,
                    "retopo_groups": retopo_groups,
                    "pair_map": pair_map,
                }
            )
            _save_scene_state(context.scene, state)

            report = {
                "step": "face_retopo_mouth",
                "face_object": face_obj.name,
                "build": build_report,
                "fit": fit_report,
                "mouth_cavity": mouth_report,
                "shapekeys": sk_report,
                "eye_shapekeys": eye_sk_report,
                "validate_mouth": val_report,
            }
            _write_report_text_block(report)
            self.report({"INFO"}, f"顔・目・口トポロジー生成完了: {face_obj.name}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"顔・口生成に失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_retopo_shrinkwrap(Operator):
    """非顔パーツをリトポし、保護グループ付きShrinkwrapを実行"""

    bl_idname = "lida_retopo.retopo_shrinkwrap"
    bl_label = "3. 非顔リトポ＋Shrinkwrap"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import io_inspect, retopo, shrinkwrap

        props = context.scene.lida_retopo_bake
        state = _load_scene_state(context.scene)
        source_objs = _ensure_source_meshes(context.scene)
        if not source_objs:
            self.report({"ERROR"}, "元モデルが見つかりません")
            return {"CANCELLED"}

        try:
            from .core import face_template

            part_plan = state.get("part_plan") or io_inspect.classify_parts(
                source_objs, debris_max_verts=props.debris_max_verts
            )
            landmarks = state.get("landmarks")
            if landmarks:
                landmarks = face_template.apply_face_guides_to_landmarks(landmarks)
            retopo_map, char_report = _call_with_supported_kwargs(
                retopo.retopo_character,
                source_objs,
                part_plan=part_plan,
                landmarks=landmarks,
                non_face_mode=props.non_face_mode,
                collection_name=core.RETOPO_COLLECTION,
                joint_style=props.joint_style,
            )

            pair_map = char_report.get("pair_map", {})
            by_src_name = {obj.name: obj for obj in source_objs}
            sw_reports = {}
            err_reports = {}
            for cat, low_obj in retopo_map.items():
                target_names = pair_map.get(low_obj.name) or part_plan.get("groups", {}).get(cat, [])
                targets = [by_src_name[n] for n in target_names if n in by_src_name]
                if not targets:
                    continue
                sw_mode = "FRONT_Y" if cat == "face" else "NORMAL_HYBRID"
                sw_reports[low_obj.name] = _call_with_supported_kwargs(
                    shrinkwrap.apply_controlled_shrinkwrap,
                    low_obj,
                    targets,
                    protect_group=props.shrinkwrap_protect_group or core.VG_SW_PROTECT,
                    rim_group=core.VG_SW_MOUTH_RIM,
                    max_distance=props.shrinkwrap_max_distance,
                    smooth_iterations=props.shrinkwrap_smooth_iterations,
                    spike_threshold=props.shrinkwrap_spike_threshold,
                    mode=sw_mode,
                )
                err_reports[low_obj.name] = shrinkwrap.measure_surface_error(
                    low_obj,
                    targets,
                    ignore_group=props.shrinkwrap_protect_group or core.VG_SW_PROTECT,
                )

            if "face" in retopo_map and landmarks:
                from .core import mouth_topology

                mouth_topology.create_mouth_test_shapekeys(retopo_map["face"], landmarks)
                if hasattr(mouth_topology, "create_eye_test_shapekeys"):
                    mouth_topology.create_eye_test_shapekeys(retopo_map["face"], landmarks)

            state.update(
                {
                    "part_plan": part_plan,
                    "retopo_groups": {cat: obj.name for cat, obj in retopo_map.items()},
                    "pair_map": pair_map,
                }
            )
            _save_scene_state(context.scene, state)

            # Hide Source_HighPoly in viewport so the retopo candidate is clearly visible
            src_col = bpy.data.collections.get(core.SOURCE_COLLECTION)
            if src_col is not None:
                src_col.hide_viewport = True
                src_col.hide_render = True
            for so in source_objs:
                if so is not None:
                    so.hide_viewport = True
                    so.hide_render = True

            report = {
                "step": "retopo_shrinkwrap",
                "retopo": char_report,
                "shrinkwrap": sw_reports,
                "surface_error": err_reports,
            }
            _write_report_text_block(report)
            self.report({"INFO"}, f"非顔リトポ＋Shrinkwrap完了 ({len(retopo_map)} グループ)")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"リトポ/Shrinkwrapに失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_uv_unwrap_pack(Operator):
    """クリーンUVシーム配置・展開・アトラスパッキングを実行"""

    bl_idname = "lida_retopo.uv_unwrap_pack"
    bl_label = "4. クリーンUV展開・パッキング"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import uv_layout

        props = context.scene.lida_retopo_bake
        state = _load_scene_state(context.scene)
        group_map = _build_retopo_group_map(context.scene, state)
        if not group_map:
            self.report({"ERROR"}, "リトポ済みメッシュが見つかりません")
            return {"CANCELLED"}

        try:
            seam_reports = {}
            for cat, obj in group_map.items():
                seam_reports[obj.name] = uv_layout.mark_clean_seams(obj, category=cat)
            pack_report = uv_layout.unwrap_and_pack_atlas(
                group_map,
                atlas_mode=props.atlas_mode,
                face_texel_boost=props.face_texel_boost,
                margin=props.uv_margin,
                texture_size=int(props.bake_resolution),
            )
            uv_audit = uv_layout.audit_uv_quality(list(group_map.values()))
            report = {
                "step": "uv_unwrap_pack",
                "seams": seam_reports,
                "pack": pack_report,
                "uv_audit": uv_audit,
            }
            _write_report_text_block(report)
            self.report({"INFO"}, f"UV展開・パッキング完了 ({props.atlas_mode})")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"UV展開・パッキングに失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_toggle_uv_checker(Operator):
    """UVチェッカーマテリアル表示を切替"""

    bl_idname = "lida_retopo.toggle_uv_checker"
    bl_label = "UVチェッカー切替"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import uv_layout

        props = context.scene.lida_retopo_bake
        retopo_objs = _ensure_retopo_meshes(context.scene)
        if not retopo_objs:
            self.report({"ERROR"}, "リトポ済みメッシュが見つかりません")
            return {"CANCELLED"}
        try:
            next_state = not bool(props.uv_checker_enabled)
            res = uv_layout.toggle_uv_checker(retopo_objs, enable=next_state)
            props.uv_checker_enabled = next_state
            _write_report_text_block({"step": "toggle_uv_checker", "result": res})
            self.report({"INFO"}, f"UVチェッカー: {'ON' if next_state else 'OFF'}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"UVチェッカー切替に失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_bake_maps(Operator):
    """グループ別にCycles一括ベイク（EMIT BaseColor/Normal/AO）を実行"""

    bl_idname = "lida_retopo.bake_maps"
    bl_label = "5. 一括ベイク実行"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import bake

        props = context.scene.lida_retopo_bake
        state = _load_scene_state(context.scene)
        source_objs = _ensure_source_meshes(context.scene)
        retopo_objs = _ensure_retopo_meshes(context.scene)
        if not source_objs or not retopo_objs:
            self.report({"ERROR"}, "元モデルまたはリトポ済みメッシュが見つかりません")
            return {"CANCELLED"}

        selected_maps = []
        if props.bake_base_color:
            selected_maps.append("BASE_COLOR")
        if props.bake_normal:
            selected_maps.append("NORMAL")
        if props.bake_ao:
            selected_maps.append("AO")
        if not selected_maps:
            self.report({"ERROR"}, "ベイクするマップ種別を1つ以上選択してください")
            return {"CANCELLED"}

        raw_out = bpy.path.abspath(props.bake_output_dir).strip()
        if not raw_out:
            self.report({"ERROR"}, "ベイク出力先ディレクトリを指定してください")
            return {"CANCELLED"}
        out_dir = Path(raw_out).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        pair_map = _build_pair_map(context.scene, state)
        try:
            bake_report = bake.bake_group_maps(
                source_objs,
                retopo_objs,
                pair_map=pair_map,
                output_dir=str(out_dir),
                atlas_mode=props.atlas_mode,
                maps=tuple(selected_maps),
                resolution=int(props.bake_resolution),
                margin_px=props.bake_margin_px,
                cage_extrusion=props.bake_cage_extrusion,
                max_ray_distance=props.bake_max_ray_distance,
            )
            _write_report_text_block({"step": "bake_maps", "bake": bake_report})
            self.report({"INFO"}, f"一括ベイク完了: {out_dir}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"一括ベイクに失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_audit_joint_topology(Operator):
    """主要関節・脚/靴下水平リング・5本指手・L字ブーツのトポロジーを監査"""

    bl_idname = "lida_retopo.audit_joint_topology"
    bl_label = "関節・手足トポロジー監査"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import joint_topology

        retopo_objs = _ensure_retopo_meshes(context.scene)
        source_objs = _ensure_source_meshes(context.scene)
        if not retopo_objs:
            self.report({"ERROR"}, "リトポ済みメッシュが見つかりません")
            return {"CANCELLED"}
        try:
            jt_report = joint_topology.audit_joint_topology(
                retopo_objs, source_objects=source_objs or None
            )
            _write_report_text_block({"step": "audit_joint_topology", "joint_topology": jt_report})
            status = jt_report.get("status", "ok")
            self.report({"INFO"}, f"関節トポロジー監査完了 (status={status})")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"関節トポロジー監査に失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_audit_and_preview(Operator):
    """構造・関節/手足監査JSONと最大15枚プレビューレンダリングを出力"""

    bl_idname = "lida_retopo.audit_and_preview"
    bl_label = "6. 監査JSON＋15枚プレビュー出力"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from .core import audit, render_preview

        props = context.scene.lida_retopo_bake
        state = _load_scene_state(context.scene)
        source_objs = _ensure_source_meshes(context.scene)
        retopo_objs = _ensure_retopo_meshes(context.scene)
        if not retopo_objs:
            self.report({"ERROR"}, "リトポ済みメッシュが見つかりません")
            return {"CANCELLED"}

        try:
            pair_map = _build_pair_map(context.scene, state)
            by_src = {obj.name: obj for obj in source_objs}
            high_poly_map = {
                low_name: [by_src[n] for n in src_names if n in by_src]
                for low_name, src_names in pair_map.items()
            }
            audit_report = audit.audit_meshes(retopo_objs, high_poly_map=high_poly_map)
            audit_report = _ensure_joint_topology_in_audit(audit_report, retopo_objs, source_objs)

            raw_audit_path = bpy.path.abspath(props.audit_report_path).strip()
            if raw_audit_path:
                audit_path = Path(raw_audit_path).expanduser().resolve()
                audit_path.parent.mkdir(parents=True, exist_ok=True)
                audit_path.write_text(
                    json.dumps(audit_report, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )

            preview_report = None
            raw_prev_dir = bpy.path.abspath(props.preview_output_dir).strip()
            if raw_prev_dir:
                prev_dir = Path(raw_prev_dir).expanduser().resolve()
                prev_dir.mkdir(parents=True, exist_ok=True)
                preview_report = render_preview.render_verification_suite(
                    source_objs,
                    retopo_objs,
                    str(prev_dir),
                    landmarks=state.get("landmarks"),
                    resolution=props.preview_resolution,
                )

            combined = {
                "step": "audit_and_preview",
                "audit": audit_report,
                "preview": preview_report,
            }
            _write_report_text_block(combined)
            status = audit_report.get("status", "ok")
            self.report({"INFO"}, f"監査・プレビュー出力完了 (status={status})")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"監査・プレビュー出力に失敗: {exc}")
            return {"CANCELLED"}


class LIDA_OT_reset_mouth_preview(Operator):
    """開口プレビュースライダーを0に戻す"""

    bl_idname = "lida_retopo.reset_mouth_preview"
    bl_label = "口プレビューをリセット"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.lida_retopo_bake
        props.mouth_preview_key = "NONE"
        props.mouth_preview_value = 0.0
        _on_mouth_preview_update(props, context)
        return {"FINISHED"}


class LIDA_OT_reset_eye_preview(Operator):
    """瞬きプレビュースライダーを0に戻す"""

    bl_idname = "lida_retopo.reset_eye_preview"
    bl_label = "瞬きプレビューをリセット"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.lida_retopo_bake
        props.eye_preview_key = "NONE"
        props.eye_preview_value = 0.0
        _on_eye_preview_update(props, context)
        return {"FINISHED"}


class VIEW3D_PT_lida_retopo_bake(Panel):
    """6-step workflow sidebar panel in 3D Viewport."""

    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Lida Retopo"
    bl_label = "Lida Retopo & Bake"

    def draw(self, context):
        layout = self.layout
        props = context.scene.lida_retopo_bake

        # Step 1
        box1 = layout.box()
        box1.label(text="1. 元モデル読込・診断", icon="IMPORT")
        box1.prop(props, "input_filepath")
        box1.prop(props, "debris_max_verts")
        box1.prop(props, "part_overrides_json")
        box1.operator(LIDA_OT_import_inspect.bl_idname, icon="VIEWZOOM")

        # Step 2
        box2 = layout.box()
        box2.label(text="2. 顔リトポ＋目・口トポロジー", icon="MESH_MONKEY")
        row = box2.row(align=True)
        row.prop(props, "face_mouth_segments")
        row.prop(props, "face_mouth_rings")
        row = box2.row(align=True)
        row.prop(props, "face_eye_rings")
        row.prop(props, "face_add_eyeballs")
        box2.prop(props, "mouth_offset")
        row = box2.row(align=True)
        row.prop(props, "mouth_width_scale")
        row.prop(props, "mouth_add_tongue")
        row = box2.row(align=True)
        row.prop(props, "mouth_fold_depth")
        row.prop(props, "mouth_cavity_depth")
        row_g = box2.row(align=True)
        row_g.operator(LIDA_OT_create_face_guides.bl_idname, icon="EMPTY_AXIS")
        row_g.operator(LIDA_OT_clear_face_guides.bl_idname, icon="TRASH")
        box2.operator(LIDA_OT_face_retopo_mouth.bl_idname, icon="OUTLINER_OB_MESH")

        sub2 = box2.box()
        sub2.label(text="開口テストプレビュー")
        sub2.prop(props, "mouth_preview_key", text="キー")
        row = sub2.row(align=True)
        row.prop(props, "mouth_preview_value", slider=True)
        row.operator(LIDA_OT_reset_mouth_preview.bl_idname, text="", icon="LOOP_BACK")

        sub2_eye = box2.box()
        sub2_eye.label(text="目周り・眼球・瞬きプレビュー")
        sub2_eye.prop(props, "eye_preview_key", text="キー")
        row = sub2_eye.row(align=True)
        row.prop(props, "eye_preview_value", slider=True)
        row.operator(LIDA_OT_reset_eye_preview.bl_idname, text="", icon="LOOP_BACK")

        # Step 3
        box3 = layout.box()
        box3.label(text="3. 非顔リトポ＋Shrinkwrap", icon="MOD_SHRINKWRAP")
        box3.prop(props, "non_face_mode")
        box3.prop(props, "joint_style")
        box3.prop(props, "shrinkwrap_max_distance")
        row = box3.row(align=True)
        row.prop(props, "shrinkwrap_smooth_iterations")
        row.prop(props, "shrinkwrap_spike_threshold")
        box3.prop(props, "shrinkwrap_protect_group")
        box3.operator(LIDA_OT_retopo_shrinkwrap.bl_idname, icon="MOD_REMESH")
        box3.operator(LIDA_OT_audit_joint_topology.bl_idname, icon="BONE_DATA")

        # Step 4
        box4 = layout.box()
        box4.label(text="4. クリーンUV展開・パッキング", icon="UV")
        box4.prop(props, "atlas_mode")
        row = box4.row(align=True)
        row.prop(props, "face_texel_boost")
        row.prop(props, "uv_margin")
        row = box4.row(align=True)
        row.operator(LIDA_OT_uv_unwrap_pack.bl_idname, icon="GROUP_UVS")
        row.operator(
            LIDA_OT_toggle_uv_checker.bl_idname,
            text="チェッカー",
            icon="TEXTURE",
            depress=props.uv_checker_enabled,
        )

        # Step 5
        box5 = layout.box()
        box5.label(text="5. 一括ベイク (Cycles)", icon="RENDER_STILL")
        box5.prop(props, "bake_resolution")
        row = box5.row(align=True)
        row.prop(props, "bake_base_color", toggle=True)
        row.prop(props, "bake_normal", toggle=True)
        row.prop(props, "bake_ao", toggle=True)
        row = box5.row(align=True)
        row.prop(props, "bake_margin_px")
        row.prop(props, "bake_cage_extrusion")
        box5.prop(props, "bake_max_ray_distance")
        box5.prop(props, "bake_output_dir")
        box5.operator(LIDA_OT_bake_maps.bl_idname, icon="IMAGE_DATA")

        # Step 6
        box6 = layout.box()
        box6.label(text="6. 監査JSON＋プレビュー出力", icon="CHECKMARK")
        box6.prop(props, "audit_report_path")
        box6.prop(props, "preview_output_dir")
        box6.prop(props, "preview_resolution")
        box6.operator(LIDA_OT_audit_and_preview.bl_idname, icon="OUTPUT")
        box6.label(text=f"レポート: Text > {REPORT_TEXT_BLOCK_NAME}", icon="TEXT")


_CLASSES = (
    LidaRetopoBakeSettings,
    LIDA_OT_import_inspect,
    LIDA_OT_create_face_guides,
    LIDA_OT_clear_face_guides,
    LIDA_OT_face_retopo_mouth,
    LIDA_OT_retopo_shrinkwrap,
    LIDA_OT_audit_joint_topology,
    LIDA_OT_uv_unwrap_pack,
    LIDA_OT_toggle_uv_checker,
    LIDA_OT_bake_maps,
    LIDA_OT_audit_and_preview,
    LIDA_OT_reset_mouth_preview,
    LIDA_OT_reset_eye_preview,
    VIEW3D_PT_lida_retopo_bake,
)


def register() -> None:
    """Register property group, operators, and 3D Viewport sidebar panel."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.lida_retopo_bake = PointerProperty(type=LidaRetopoBakeSettings)


def unregister() -> None:
    """Unregister 3D Viewport sidebar panel, operators, and property group."""
    if hasattr(bpy.types.Scene, "lida_retopo_bake"):
        del bpy.types.Scene.lida_retopo_bake
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
