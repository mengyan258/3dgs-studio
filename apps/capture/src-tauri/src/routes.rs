//! CAP-P3-10: Scene-based capture routes, zone connections, pause/resume,
//! next-viewpoint selection and leave-area reshoot checklist.
//!
//! Works without AR, depth, IMU, or network. Strictly distinguishes:
//! * `walked` (user passed through) vs
//! * `captured_pending_verify` (photos committed locally, pending Studio check) vs
//! * `verified_by_studio` (confirmed by desktop geometric reconstruction).
//! Never reports fake surface coverage % from waypoint or photo counts alone.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::store::{CaptureStore, FrameState};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SceneKind {
    Object,
    Indoor,
    Corridor, // Retain serialized projects with existing route progress.
    Free,
    LargeScene,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RouteItemStatus {
    Pending,
    Walked,
    CapturedPendingVerify,
    VerifiedByStudio,
    Weak,
    OutOfScope,
    Unreachable,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RouteStep {
    pub step_id: String,
    pub label: String,
    pub action_hint: String,
    pub priority: u8, // 1 = highest (bridge/connection), 2 = primary, 3 = detail
    pub is_connection: bool,
    pub connected_zones: Vec<String>,
    pub status: RouteItemStatus,
    pub reference_frame_ids: Vec<String>,
    pub skip_reason: Option<String>,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CaptureRoutePlan {
    pub plan_id: String,
    pub project_id: String,
    pub scene_kind: SceneKind,
    pub title: String,
    pub expected_view_note: Option<String>,
    pub paused: bool,
    pub steps: Vec<RouteStep>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NextViewpointSuggestion {
    pub step_id: Option<String>,
    pub label: String,
    pub action_hint: String,
    pub reason: String,
    pub is_connection_priority: bool,
    pub reference_frame_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LeaveAreaChecklistItem {
    pub id: String,
    pub category: String, // "weak_connection" | "unvisited_step" | "blurry_frame" | "open_endpoint"
    pub title: String,
    pub detail: String,
    pub step_id: Option<String>,
    pub frame_id: Option<String>,
    pub blocking: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LeaveAreaChecklist {
    pub project_id: String,
    pub scene_kind: SceneKind,
    pub walked_count: usize,
    pub captured_pending_verify_count: usize,
    pub verified_by_studio_count: usize,
    pub out_of_scope_count: usize,
    pub unreachable_count: usize,
    pub total_in_scope_steps: usize,
    pub items: Vec<LeaveAreaChecklistItem>,
    pub coverage_disclaimer: String,
}

fn meta_key(project_id: &str) -> String {
    format!("route_plan:{project_id}")
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

fn step(
    id: &str,
    label: &str,
    hint: &str,
    priority: u8,
    is_connection: bool,
    zones: &[&str],
) -> RouteStep {
    RouteStep {
        step_id: id.to_string(),
        label: label.to_string(),
        action_hint: hint.to_string(),
        priority,
        is_connection,
        connected_zones: zones.iter().map(|s| s.to_string()).collect(),
        status: RouteItemStatus::Pending,
        reference_frame_ids: Vec::new(),
        skip_reason: None,
        notes: None,
    }
}

/// Builds a starter scene route following `Android智能采集与3DGS精度提升实施方案.md#routes`.
/// No hardcoded angles, photo counts, or overlap percentages are enforced.
pub fn build_default_plan(
    project_id: &str, scene_kind: SceneKind, expected_view_note: Option<String>,
) -> CaptureRoutePlan {
    let mut plan = build_route_template(project_id, scene_kind, expected_view_note);
    if matches!(scene_kind, SceneKind::Indoor | SceneKind::LargeScene) {
        plan.title = "空间自由探索".into();
        plan.steps.clear();
    }
    plan
}

pub fn build_route_template(
    project_id: &str,
    scene_kind: SceneKind,
    expected_view_note: Option<String>,
) -> CaptureRoutePlan {
    let (title, steps) = match scene_kind {
        SceneKind::Object => (
            "围绕物体看",
            vec![
                step(
                    "obj_mid_ring",
                    "中高度环线绕拍",
                    "从纹理清晰的一面开始，保持主体与少量稳定背景，围绕主体平移并回到起点补交叉视角",
                    2,
                    false,
                    &["object_main"],
                ),
                step(
                    "obj_high_link",
                    "俯视过渡与顶面环线",
                    "保留上一圈可见边角与纹理，先拍斜向过渡帧再升高拍顶面",
                    1,
                    true,
                    &["object_main", "object_top"],
                ),
                step(
                    "obj_low_link",
                    "低机位过渡与底沿",
                    "降低相机前保留中圈特征，补拍底沿与支撑面交界；不可见底面可标记范围外",
                    1,
                    true,
                    &["object_main", "object_bottom"],
                ),
                step(
                    "obj_detail",
                    "凹槽与局部细节",
                    "先从整体带入局部再逐步靠近，从两侧斜拍凹槽、把手或底座",
                    3,
                    false,
                    &["object_detail"],
                ),
            ],
        ),
        SceneKind::Indoor => (
            "在空间里走",
            vec![
                step(
                    "in_entry_ref",
                    "入口参照帧",
                    "在入口同时拍到近处门框和远处固定家具，作为本空间基准",
                    2,
                    false,
                    &["room_a"],
                ),
                step(
                    "in_perimeter",
                    "边缘平移与交叉视角",
                    "沿房间边缘平移斜看对墙与墙角，避免站在中心只转手机",
                    2,
                    false,
                    &["room_a"],
                ),
                step(
                    "in_doorway_link",
                    "穿门连续过渡（重要连接）",
                    "先在 A 房拍门框与固定物，靠近门同时拍到 A/B 两侧，进入 B 房回看门框",
                    1,
                    true,
                    &["room_a", "room_b"],
                ),
                step(
                    "in_room_b",
                    "相邻房间漫游",
                    "沿预期漫游路线穿过 B 房，补拍墙顶墙脚及家具背后并保留墙角特征",
                    2,
                    false,
                    &["room_b"],
                ),
                step(
                    "in_stairs_link",
                    "楼梯与跨层平台（按需）",
                    "在安全停步处保留扶手、平台与上下梯段的共同结构；无楼梯可标范围外",
                    1,
                    true,
                    &["floor_1", "floor_2"],
                ),
            ],
        ),
        SceneKind::Free => ("自由拍摄", Vec::new()),
        SceneKind::Corridor => (
            "沿路线跨区域看",
            vec![
                step(
                    "cor_outbound",
                    "去程前斜向与横向错位",
                    "沿去程拍前斜向和侧向视角，允许处横向错开制造视差，避免全程只朝前",
                    2,
                    false,
                    &["corridor_start", "corridor_mid"],
                ),
                step(
                    "cor_corner_link",
                    "转角路标连续衔接",
                    "在转角前、转角处、转角后持续保留同一组独特路标或结构",
                    1,
                    true,
                    &["corridor_mid", "corridor_turn"],
                ),
                step(
                    "cor_return",
                    "返程错位回看",
                    "返程从不同横向位置回看相同静态结构，减少重复门窗误连",
                    2,
                    false,
                    &["corridor_mid", "corridor_start"],
                ),
                step(
                    "cor_endpoint",
                    "开放端点局部折返",
                    "路线无法闭合时做局部折返与横向连接；不安全区域可跳过并说明原因",
                    3,
                    false,
                    &["corridor_end"],
                ),
            ],
        ),
        SceneKind::LargeScene => (
            "大场景 / 建筑与园区",
            vec![
                step(
                    "ls_main_loop",
                    "主连通骨架路线",
                    "先走一条能看见各区域共同结构的主路线，再补局部表面",
                    1,
                    true,
                    &["zone_entry", "zone_main", "zone_court"],
                ),
                step(
                    "ls_facade",
                    "立面平移与左右斜看",
                    "沿立面平移并交替从左右斜看，远处保轮廓与地面，近处补门廊细部",
                    2,
                    false,
                    &["zone_main"],
                ),
                step(
                    "ls_corner_link",
                    "跨转角双面衔接",
                    "用同时看见相邻两面的多位置照片连接转角，避免只靠单张衔接",
                    1,
                    true,
                    &["zone_main", "zone_court"],
                ),
                step(
                    "ls_cross_zone",
                    "交界地标与回环复核",
                    "在每个分区交界从两侧多位置拍摄固定地标，跨天补拍先重拍已知过渡段",
                    1,
                    true,
                    &["zone_court", "zone_entry"],
                ),
            ],
        ),
    };

    CaptureRoutePlan {
        plan_id: format!("plan_{}", &Uuid::new_v4().simple().to_string()[..12]),
        project_id: project_id.to_string(),
        scene_kind,
        title: title.to_string(),
        expected_view_note,
        paused: false,
        steps,
        updated_at: now_rfc3339(),
    }
}

/// Persists a route plan inside `capture.db`'s `meta` table (non-breaking).
pub fn save_plan(store: &CaptureStore, plan: &CaptureRoutePlan) -> Result<(), String> {
    let json = serde_json::to_string(plan).map_err(|e| format!("序列化路线计划失败: {e}"))?;
    store.set_meta(&meta_key(&plan.project_id), &json)
}

pub fn load_plan(store: &CaptureStore, project_id: &str) -> Result<Option<CaptureRoutePlan>, String> {
    let Some(raw) = store.get_meta(&meta_key(project_id))? else {
        return Ok(None);
    };
    let plan: CaptureRoutePlan =
        serde_json::from_str(&raw).map_err(|e| format!("解析路线计划失败: {e}"))?;
    Ok(Some(plan))
}

pub fn add_free_step(plan: &mut CaptureRoutePlan, label: &str) -> Result<(), String> {
    let label = label.trim();
    if plan.scene_kind != SceneKind::Free || label.is_empty() || label.chars().count() > 32
        || label.chars().any(char::is_control)
    {
        return Err("请为自由拍摄输入 1 到 32 个字的路段名".into());
    }
    let id = format!("free_{}", Uuid::new_v4().simple());
    plan.steps.push(step(&id, label, label, 2, false, &[]));
    plan.updated_at = now_rfc3339();
    Ok(())
}

pub fn update_step(
    plan: &mut CaptureRoutePlan,
    step_id: &str,
    status: RouteItemStatus,
    reference_frame_id: Option<String>,
    skip_reason: Option<String>,
    notes: Option<String>,
) -> Result<(), String> {
    let target = plan
        .steps
        .iter_mut()
        .find(|s| s.step_id == step_id)
        .ok_or_else(|| format!("路线步骤不存在: {step_id}"))?;
    target.status = status;
    if let Some(fid) = reference_frame_id {
        if !fid.is_empty() && !target.reference_frame_ids.contains(&fid) {
            target.reference_frame_ids.push(fid);
        }
    }
    if skip_reason.is_some() {
        target.skip_reason = skip_reason;
    } else if status != RouteItemStatus::OutOfScope && status != RouteItemStatus::Unreachable {
        target.skip_reason = None;
    }
    if notes.is_some() {
        target.notes = notes;
    }
    plan.updated_at = now_rfc3339();
    Ok(())
}

/// Selects the next recommended viewpoint/step, excluding out-of-scope and
/// unreachable items, prioritizing weak/pending connections first.
pub fn select_next_viewpoint(plan: &CaptureRoutePlan) -> NextViewpointSuggestion {
    if plan.steps.is_empty() && matches!(plan.scene_kind, SceneKind::Indoor | SceneKind::LargeScene) {
        return NextViewpointSuggestion {
            step_id: None, label: "自由探索空间".into(),
            action_hint: "选一处近景和远景同时入镜，缓慢侧移，绕到遮挡物另一侧补拍".into(),
            reason: "无需按预设路线拍摄".into(),
            is_connection_priority: false, reference_frame_ids: vec![],
        };
    }
    if plan.scene_kind == SceneKind::Free && plan.steps.is_empty() {
        return NextViewpointSuggestion {
            step_id: None, label: "自由拍摄".into(),
            action_hint: "按自己的路线移动，保留相邻画面的共同细节".into(),
            reason: "无需确认预设路段".into(),
            is_connection_priority: false, reference_frame_ids: vec![],
        };
    }
    if plan.paused {
        return NextViewpointSuggestion {
            step_id: None,
            label: "路线已暂停".to_string(),
            action_hint: "恢复路线后再继续按计划提示机位".to_string(),
            reason: "当前处于暂停状态".to_string(),
            is_connection_priority: false,
            reference_frame_ids: Vec::new(),
        };
    }

    let mut candidates: Vec<(usize, &RouteStep)> = plan
        .steps
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            matches!(
                s.status,
                RouteItemStatus::Weak | RouteItemStatus::Pending | RouteItemStatus::Walked
            )
        })
        .collect();

    if candidates.is_empty() {
        return NextViewpointSuggestion {
            step_id: None,
            label: "计划路段已处理".to_string(),
            action_hint: "离开前请核对「离场补拍清单」，导入 Studio 后确认最终几何连接".to_string(),
            reason: "所有范围内路段均为已拍摄待确认、已验证或已跳过".to_string(),
            is_connection_priority: false,
            reference_frame_ids: Vec::new(),
        };
    }

    // Repair weak links first. A new scan needs its starting view before any
    // transition (e.g. a level ring before moving above the object).
    candidates.sort_by_key(|(idx, s)| {
        let rank = match (s.status, s.is_connection) {
            (RouteItemStatus::Weak, true) => 0,
            (RouteItemStatus::Weak, false) => 1,
            _ if *idx == 0 => 2,
            (_, true) => 3,
            _ => 4,
        };
        (rank, s.priority, *idx)
    });

    let (_, best) = candidates[0];
    let reason = match (best.status, best.is_connection) {
        (RouteItemStatus::Weak, true) => "优先修复薄弱区域连接，防止重建断开",
        (RouteItemStatus::Weak, false) => "当前路段被标记为薄弱，建议补充交叉视角",
        (RouteItemStatus::Walked, _) => "已走过但尚无确认可用照片，请补拍",
        (_, true) => "优先建立跨区域/跨高度共同观测",
        _ => "按路线顺序推进下一个重点视角",
    };

    NextViewpointSuggestion {
        step_id: Some(best.step_id.clone()),
        label: best.label.clone(),
        action_hint: best.action_hint.clone(),
        reason: reason.to_string(),
        is_connection_priority: best.is_connection,
        reference_frame_ids: best.reference_frame_ids.clone(),
    }
}

/// Builds the leave-area reshoot checklist combining route status and blurry
/// frames from the project's sessions.
pub fn build_leave_area_checklist(
    store: &CaptureStore,
    plan: &CaptureRoutePlan,
) -> Result<LeaveAreaChecklist, String> {
    let mut items: Vec<LeaveAreaChecklistItem> = Vec::new();
    let mut walked_count = 0usize;
    let mut captured_pending_count = 0usize;
    let mut verified_count = 0usize;
    let mut out_of_scope_count = 0usize;
    let mut unreachable_count = 0usize;
    let mut total_in_scope = 0usize;

    for s in &plan.steps {
        match s.status {
            RouteItemStatus::OutOfScope => {
                out_of_scope_count += 1;
                continue;
            }
            RouteItemStatus::Unreachable => {
                unreachable_count += 1;
                continue;
            }
            RouteItemStatus::Walked => {
                walked_count += 1;
                total_in_scope += 1;
                items.push(LeaveAreaChecklistItem {
                    id: format!("walked:{}", s.step_id),
                    category: if s.is_connection {
                        "weak_connection".to_string()
                    } else {
                        "unvisited_step".to_string()
                    },
                    title: format!("{}（仅走过，待确认可用照片）", s.label),
                    detail: s.action_hint.clone(),
                    step_id: Some(s.step_id.clone()),
                    frame_id: s.reference_frame_ids.last().cloned(),
                    blocking: s.is_connection,
                });
            }
            RouteItemStatus::Weak => {
                total_in_scope += 1;
                items.push(LeaveAreaChecklistItem {
                    id: format!("weak:{}", s.step_id),
                    category: "weak_connection".to_string(),
                    title: format!("{}（连接薄弱，建议补拍）", s.label),
                    detail: s.notes.clone().unwrap_or_else(|| s.action_hint.clone()),
                    step_id: Some(s.step_id.clone()),
                    frame_id: s.reference_frame_ids.last().cloned(),
                    blocking: s.is_connection,
                });
            }
            RouteItemStatus::Pending => {
                total_in_scope += 1;
                items.push(LeaveAreaChecklistItem {
                    id: format!("pending:{}", s.step_id),
                    category: if s.is_connection {
                        "weak_connection".to_string()
                    } else {
                        "unvisited_step".to_string()
                    },
                    title: format!("{}（未拍摄）", s.label),
                    detail: s.action_hint.clone(),
                    step_id: Some(s.step_id.clone()),
                    frame_id: None,
                    blocking: s.is_connection,
                });
            }
            RouteItemStatus::CapturedPendingVerify => {
                captured_pending_count += 1;
                total_in_scope += 1;
            }
            RouteItemStatus::VerifiedByStudio => {
                verified_count += 1;
                total_in_scope += 1;
            }
        }
    }

    // A transition should have a chain of at least three usable frames. Frame ids
    // are local to a session. Do not join chains across pauses with a new reference.
    let connections: Vec<_> = plan.steps.iter().filter(|s|
        s.is_connection && s.status == RouteItemStatus::CapturedPendingVerify
    ).collect();
    let mut linked = std::collections::HashSet::new();
    // Collect blurry frames across project sessions (advisory only; never deletes)
    for sess in store.list_sessions(&plan.project_id)? {
        let frames = store.list_frames(&sess.session_id)?;
        if !connections.is_empty() && sess.kind != "reselection" {
            let geometry = store.frame_geometry(&sess.session_id)?;
            let mut previous: Option<(&str, &str, usize)> = None;
            for f in frames.iter().filter(|f|
                f.selected && f.state == FrameState::Committed && !f.blur_hint && !f.duplicate_hint
            ) {
                let Some(meta) = geometry.get(&f.frame_id).and_then(|g| g.metadata.as_ref()) else { continue };
                let Some(id) = meta.route.as_ref().and_then(|r| r.step_id.as_deref()) else { continue };
                let count = match (previous, &meta.quality) {
                    (Some((last, step, n)), Some(q)) if step == id
                        && q.reference_frame_id.as_deref() == Some(last)
                        && q.matched_features >= 6
                        && q.shared_feature_ratio.is_some_and(|r| r >= 0.25) => n + 1,
                    _ => 1,
                };
                if count >= 3 { linked.insert(id.to_owned()); }
                previous = Some((&f.frame_id, id, count));
            }
        }
        for f in frames {
            if f.state == FrameState::Committed && f.selected && f.blur_hint {
                items.push(LeaveAreaChecklistItem {
                    id: format!("blur:{}:{}", sess.session_id, f.frame_id),
                    category: "blurry_frame".to_string(),
                    title: format!("帧 {} 清晰度偏低（建议复核或替换）", f.frame_id),
                    detail: f
                        .quality_note
                        .unwrap_or_else(|| "质检提示可能模糊，可人工保留或补拍替代".to_string()),
                    step_id: None,
                    frame_id: Some(f.frame_id),
                    blocking: false,
                });
            }
        }
    }

    for s in connections {
        if !linked.contains(&s.step_id) {
            items.push(LeaveAreaChecklistItem {
                id: format!("connection:{}", s.step_id),
                category: "weak_connection".into(),
                title: format!("{}（缺少连续匹配）", s.label),
                detail: format!("未找到三张连续匹配的清晰照片。{}", s.action_hint),
                step_id: Some(s.step_id.clone()),
                frame_id: s.reference_frame_ids.last().cloned(),
                blocking: true,
            });
        }
    }

    Ok(LeaveAreaChecklist {
        project_id: plan.project_id.clone(),
        scene_kind: plan.scene_kind,
        walked_count,
        captured_pending_verify_count: captured_pending_count,
        verified_by_studio_count: verified_count,
        out_of_scope_count,
        unreachable_count,
        total_in_scope_steps: total_in_scope,
        items,
        coverage_disclaimer: "仅统计人工/视觉路段状态，不代表真实三维表面覆盖率；须经 Studio 重建确认连通性与视角完整性".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_prioritizes_connections_and_distinguishes_walked_from_verified() {
        let dir = std::env::temp_dir().join(format!("3dgs_routes_{}", Uuid::new_v4()));
        let store = CaptureStore::open(&dir).unwrap();
        let proj = store.create_project("两间房测试").unwrap();

        let mut plan = build_route_template(&proj.project_id, SceneKind::Indoor, Some("厨房到客厅".into()));
        assert_eq!(select_next_viewpoint(&plan).step_id.as_deref(), Some("in_entry_ref"));
        plan.steps[0].status = RouteItemStatus::VerifiedByStudio;
        let next0 = select_next_viewpoint(&plan);
        assert!(next0.is_connection_priority);
        assert_eq!(next0.step_id.as_deref(), Some("in_doorway_link"));

        // Mark doorway walked (no photo yet) and mark stairs out of scope with reason
        update_step(
            &mut plan,
            "in_doorway_link",
            RouteItemStatus::Walked,
            None,
            None,
            None,
        )
        .unwrap();
        update_step(
            &mut plan,
            "in_stairs_link",
            RouteItemStatus::OutOfScope,
            None,
            Some("单层无楼梯".into()),
            None,
        )
        .unwrap();
        save_plan(&store, &plan).unwrap();

        let reloaded = load_plan(&store, &proj.project_id).unwrap().unwrap();
        let checklist = build_leave_area_checklist(&store, &reloaded).unwrap();
        assert_eq!(checklist.walked_count, 1);
        assert_eq!(checklist.captured_pending_verify_count, 0);
        assert_eq!(checklist.verified_by_studio_count, 1);
        assert_eq!(checklist.out_of_scope_count, 1);
        assert!(checklist
            .items
            .iter()
            .any(|i| i.step_id.as_deref() == Some("in_doorway_link") && i.blocking));
        assert!(!checklist
            .items
            .iter()
            .any(|i| i.step_id.as_deref() == Some("in_stairs_link")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn free_has_no_required_segments() {
        let mut plan = build_default_plan("free", SceneKind::Free, None);
        assert!(plan.steps.is_empty());
        assert!(select_next_viewpoint(&plan).step_id.is_none());
        assert!(add_free_step(&mut plan, " ").is_err());
        add_free_step(&mut plan, "树下").unwrap();
        add_free_step(&mut plan, "回到桥头").unwrap();
        assert_eq!(select_next_viewpoint(&plan).label, "树下");
        plan.steps[0].status = RouteItemStatus::CapturedPendingVerify;
        assert_eq!(select_next_viewpoint(&plan).label, "回到桥头");
    }

    #[test]
    fn space_starts_without_required_segments() {
        for kind in [SceneKind::Indoor, SceneKind::LargeScene] {
            let plan = build_default_plan("p", kind, None);
            assert!(plan.steps.is_empty());
            assert!(select_next_viewpoint(&plan).step_id.is_none());
        }
    }

    #[test]
    fn start_with_reference_unless_repairing_a_weak_link() {
        for scene in [SceneKind::Object, SceneKind::Indoor, SceneKind::LargeScene, SceneKind::Corridor] {
            let mut plan = build_route_template("p1", scene, None);
            assert_eq!(select_next_viewpoint(&plan).step_id.as_ref(), Some(&plan.steps[0].step_id));
            plan.steps[2].status = RouteItemStatus::Weak;
            assert_eq!(select_next_viewpoint(&plan).step_id.as_ref(), Some(&plan.steps[2].step_id));
        }
    }

    #[test]
    fn paused_plan_stops_advancing_viewpoints() {
        let mut plan = build_default_plan("p1", SceneKind::Object, None);
        plan.paused = true;
        let next = select_next_viewpoint(&plan);
        assert!(next.step_id.is_none());
        assert_eq!(next.label, "路线已暂停");
    }
}
