//! `UserIntents`（玩家意图）的序列化与反序列化，支持主房与可选的多房映射（兼容邻房侦查 `creep`）。

use engine::doc::{Obj, Val};
use engine::intents::UserIntents;
use engine::world::{RoomIdx, RoomsMeta};
use util::json::Json;

fn filter_room_objects(val: &Json, strip_non_physical: bool) -> (Vec<(Box<str>, Obj)>, u32) {
    let mut objects: Vec<(Box<str>, Obj)> = Vec::new();
    let mut count = 0u32;
    if let Some(entries) = val.as_object() {
        for (obj_id, obj_val) in entries {
            let Some(intent_entries) = obj_val.as_object() else { continue };
            let mut filtered: Vec<(String, Json)> = Vec::with_capacity(intent_entries.len());
            for (intent_name, payload) in intent_entries {
                if strip_non_physical && obj_id == "room" && matches!(intent_name.as_str(), "createFlag" | "removeFlag") {
                    continue;
                }
                filtered.push((intent_name.clone(), payload.clone()));
                count += 1;
            }
            if !filtered.is_empty() {
                if let Val::Obj(o) = Val::from_trusted_json(&Json::Obj(filtered)) {
                    objects.push((obj_id.as_str().into(), o));
                }
            }
        }
    }
    (objects, count)
}

/// 序列化玩家意图，返回 `(主房意图, 全部涉及房间映射, global 意图键列表)`。
pub fn serialize_all_intents(ui: &UserIntents, primary_room_idx: RoomIdx, meta: &RoomsMeta) -> (Json, Json, Vec<String>) {
    let mut primary_entries: Vec<(String, Json)> = Vec::new();
    let mut all_rooms: Vec<(String, Json)> = Vec::new();

    for (r, objects) in &ui.rooms {
        // 必须原样保留引擎意图到达顺序：同 tick 冲突动作（例如同格 harvest 先于 pickup）依赖该顺序结算。
        let mut entries: Vec<(String, Json)> = Vec::with_capacity(objects.len());
        for (id, obj) in objects {
            entries.push((id.to_string(), Val::Obj(obj.clone()).to_json()));
        }
        if *r == primary_room_idx {
            primary_entries = entries.clone();
        }
        if let Some(rm) = meta.rooms.get(*r as usize) {
            if !entries.is_empty() {
                all_rooms.push((rm.name.to_string(), Json::Obj(entries)));
            }
        }
    }

    let global_keys: Vec<String> = ui
        .global
        .as_ref()
        .map(|g| g.iter().map(|(k, _)| k.as_str().to_string()).collect())
        .unwrap_or_default();

    (Json::Obj(primary_entries), Json::Obj(all_rooms), global_keys)
}

/// 反序列化多房映射 `{roomName: {objId: {...}}}` 或单房意图 `{objId: {...}}`。
pub fn deserialize_intents(
    primary_json: &Json,
    all_rooms_json: Option<&Json>,
    primary_room_idx: RoomIdx,
    meta: &RoomsMeta,
    strip_non_physical: bool,
) -> UserIntents {
    let mut rooms: Vec<(RoomIdx, Vec<(Box<str>, Obj)>)> = Vec::new();
    let mut count = 0u32;

    if let Some(map_entries) = all_rooms_json.and_then(Json::as_object) {
        for (room_name, rval) in map_entries {
            let Some(ridx) = meta.by_name(room_name) else { continue };
            let (objects, c) = filter_room_objects(rval, strip_non_physical);
            if !objects.is_empty() {
                rooms.push((ridx, objects));
                count += c;
            }
        }
    } else {
        let (objects, c) = filter_room_objects(primary_json, strip_non_physical);
        if !objects.is_empty() {
            rooms.push((primary_room_idx, objects));
            count += c;
        }
    }

    UserIntents {
        rooms,
        global: None,
        notify: Vec::new(),
        count,
    }
}
