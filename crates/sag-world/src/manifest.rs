use crate::cell::WorldPos;
use crate::components::{
    ArchetypeInstance, DashState, GlobalTransform, Health, LocalTransform, PhysicsBody,
    PlayerControlled, SemanticMeta, Velocity,
};
use crate::entity::{EntityId, SocketHash};
use crate::error::{WorldError, WorldResult};
use crate::gameplay::{GameModeRules, Pawn, PlayerController, PlayerStart};
use crate::sparse::Relation;
use crate::world::World;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Deterministic serialized representation of one entity inside a RON level manifest.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct EntityRecord {
    pub id: EntityId,
    #[serde(default)]
    pub parent: Option<EntityId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_socket: Option<SocketHash>,
    #[serde(default)]
    pub local_transform: Option<LocalTransform>,
    #[serde(default)]
    pub global_transform: Option<GlobalTransform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_pos: Option<WorldPos>,
    #[serde(default)]
    pub velocity: Option<Velocity>,
    #[serde(default)]
    pub health: Option<Health>,
    #[serde(default)]
    pub dash_state: Option<DashState>,
    #[serde(default)]
    pub player_controlled: Option<PlayerControlled>,
    #[serde(default)]
    pub physics_body: Option<PhysicsBody>,
    #[serde(default)]
    pub semantic_meta: Option<SemanticMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flags_u16: Option<u16>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub relations: Vec<Relation>,
}

/// Canonical deterministic on-disk level manifest (`world/levels/<id>.ron`).
///
/// Entities are strictly sorted by [`EntityId`], tags lexicographically, and relations by `(kind, target)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelManifest {
    pub format_version: u32,
    pub tick: u64,
    pub entities: Vec<EntityRecord>,
}

impl Default for LevelManifest {
    fn default() -> Self {
        Self {
            format_version: 2,
            tick: 0,
            entities: Vec::new(),
        }
    }
}

/// Extended v2.0 RON wire schema supporting `GameModeRules`, `ArchetypeInstance`, `PlayerStart`,
/// `PlayerController`, and `Pawn` while preserving 100% compatibility with v1 `LevelManifest` structs!
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename = "EntityRecord")]
struct EntityRecordRonV2 {
    pub id: EntityId,
    #[serde(default)]
    pub parent: Option<EntityId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_socket: Option<SocketHash>,
    #[serde(default)]
    pub local_transform: Option<LocalTransform>,
    #[serde(default)]
    pub global_transform: Option<GlobalTransform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_pos: Option<WorldPos>,
    #[serde(default)]
    pub velocity: Option<Velocity>,
    #[serde(default)]
    pub health: Option<Health>,
    #[serde(default)]
    pub dash_state: Option<DashState>,
    #[serde(default)]
    pub player_controlled: Option<PlayerControlled>,
    #[serde(default)]
    pub physics_body: Option<PhysicsBody>,
    #[serde(default)]
    pub semantic_meta: Option<SemanticMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archetype_instance: Option<ArchetypeInstance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_start: Option<PlayerStart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_controller: Option<PlayerController>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pawn: Option<Pawn>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flags_u16: Option<u16>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub relations: Vec<Relation>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename = "LevelManifest")]
struct LevelManifestRonV2 {
    pub format_version: u32,
    pub tick: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_mode: Option<GameModeRules>,
    pub entities: Vec<EntityRecordRonV2>,
}

impl From<&EntityRecord> for EntityRecordRonV2 {
    fn from(r: &EntityRecord) -> Self {
        Self {
            id: r.id,
            parent: r.parent,
            parent_socket: r.parent_socket,
            local_transform: r.local_transform,
            global_transform: r.global_transform,
            world_pos: r.world_pos,
            velocity: r.velocity,
            health: r.health,
            dash_state: r.dash_state,
            player_controlled: r.player_controlled,
            physics_body: r.physics_body,
            semantic_meta: r.semantic_meta.clone(),
            archetype_instance: None,
            player_start: None,
            player_controller: None,
            pawn: None,
            flags_u16: r.flags_u16,
            tags: r.tags.clone(),
            relations: r.relations.clone(),
        }
    }
}

/// Extract a deterministic [`LevelManifest`] from `world` (sorted by `EntityId`).
pub fn export_manifest(world: &World) -> LevelManifest {
    let v2 = export_manifest_v2(world);
    LevelManifest {
        format_version: v2.format_version,
        tick: v2.tick,
        entities: v2
            .entities
            .into_iter()
            .map(|r| EntityRecord {
                id: r.id,
                parent: r.parent,
                parent_socket: r.parent_socket,
                local_transform: r.local_transform,
                global_transform: r.global_transform,
                world_pos: r.world_pos,
                velocity: r.velocity,
                health: r.health,
                dash_state: r.dash_state,
                player_controlled: r.player_controlled,
                physics_body: r.physics_body,
                semantic_meta: r.semantic_meta,
                flags_u16: r.flags_u16,
                tags: r.tags,
                relations: r.relations,
            })
            .collect(),
    }
}

fn export_manifest_v2(world: &World) -> LevelManifestRonV2 {
    let mut ids = world.entities();
    ids.sort();

    let mut entities = Vec::with_capacity(ids.len());
    for id in ids {
        let tags = world
            .sparse()
            .tags_of(id)
            .into_iter()
            .map(str::to_string)
            .collect();
        let relations = world
            .sparse()
            .relations_of(id)
            .into_iter()
            .cloned()
            .collect();

        let saved_flags = world
            .entity_meta(id)
            .and_then(|m| (m.flags_u16 != 0).then_some(m.flags_u16));

        entities.push(EntityRecordRonV2 {
            id,
            parent: world.parent_of(id),
            parent_socket: world.hierarchy().socket_of(id),
            local_transform: world.get_local_transform(id).copied(),
            global_transform: world.get_global_transform(id).copied(),
            world_pos: world.get_world_pos(id).copied(),
            velocity: world.get_velocity(id).copied(),
            health: world.get_health(id).copied(),
            dash_state: world.get_dash_state(id).copied(),
            player_controlled: world.get_player_controlled(id).copied(),
            physics_body: world.get_physics_body(id).copied(),
            semantic_meta: world.get_semantic_meta(id).cloned(),
            archetype_instance: world.get_archetype_instance(id).copied(),
            player_start: world.get_player_start(id).copied(),
            player_controller: world.get_player_controller(id).copied(),
            pawn: world.get_pawn(id).copied(),
            flags_u16: saved_flags,
            tags,
            relations,
        });
    }

    LevelManifestRonV2 {
        format_version: 2,
        tick: world.tick(),
        game_mode: world.game_mode_rules().cloned(),
        entities,
    }
}

/// Reconstruct an exact [`World`] from a [`LevelManifest`], preserving entity IDs, flags,
/// components, hierarchy links, tags, relations, and tick.
///
/// Automatically upgrades legacy `format_version <= 1` and `generation == 0` manifests (such as
/// `arena_01.ron`) to immutable v2.0 `NonZero` generation handles (`>= 1`) while remapping
/// `parent` and `relations` references deterministically (`TDD-004` §3.1 / `OQ-004-07`).
pub fn import_manifest(manifest: &LevelManifest) -> WorldResult<World> {
    let v2 = LevelManifestRonV2 {
        format_version: manifest.format_version,
        tick: manifest.tick,
        game_mode: None,
        entities: manifest.entities.iter().map(EntityRecordRonV2::from).collect(),
    };
    import_manifest_v2(&v2)
}

fn import_manifest_v2(manifest: &LevelManifestRonV2) -> WorldResult<World> {
    let mut world = World::new();
    world.set_tick(manifest.tick);
    if let Some(ref gm) = manifest.game_mode {
        world.set_game_mode_rules(Some(gm.clone()));
    }

    let is_legacy_v1 = manifest.format_version <= 1;
    let mut id_remap: BTreeMap<EntityId, EntityId> = BTreeMap::new();
    let mut upgraded_records: Vec<(EntityId, u16, &EntityRecordRonV2)> =
        Vec::with_capacity(manifest.entities.len());

    for rec in &manifest.entities {
        if rec.id.is_invalid() {
            return Err(WorldError::InvalidOperation(
                "cannot import EntityId::INVALID from manifest".into(),
            ));
        }
        let raw = rec.id.raw();
        let index = rec.id.index();
        let gen = rec.id.generation().max(1);
        let (part, merged_flags) = if is_legacy_v1 {
            let legacy_part = ((raw >> 56) & 0x0F) as u8;
            let legacy_flags = ((raw >> 60) & 0x0F) as u16;
            (legacy_part, rec.flags_u16.unwrap_or(0) | legacy_flags)
        } else {
            (rec.id.partition(), rec.flags_u16.unwrap_or(0))
        };
        let upgraded_id = EntityId::new_canonical(index, gen, part);
        id_remap.insert(rec.id, upgraded_id);
        if is_legacy_v1 {
            id_remap.insert(EntityId(raw & !(0x0Fu64 << 60)), upgraded_id);
        }
        upgraded_records.push((upgraded_id, merged_flags, rec));
    }

    upgraded_records.sort_by_key(|&(id, _, _)| id);

    let remap_ref = |old_ref: EntityId| -> EntityId {
        if let Some(&mapped) = id_remap.get(&old_ref) {
            return mapped;
        }
        if is_legacy_v1 {
            let stripped = EntityId(old_ref.raw() & !(0x0Fu64 << 60));
            if let Some(&mapped) = id_remap.get(&stripped) {
                return mapped;
            }
        }
        if old_ref.is_invalid() {
            EntityId::INVALID
        } else {
            let part = if is_legacy_v1 {
                ((old_ref.raw() >> 56) & 0x0F) as u8
            } else {
                old_ref.partition()
            };
            EntityId::new_canonical(old_ref.index(), old_ref.generation().max(1), part)
        }
    };

    for &(eid, merged_flags, rec) in &upgraded_records {
        world.spawn_with_id(eid)?;
        if merged_flags != 0 {
            world.set_flags_u16(eid, merged_flags)?;
        }

        if let Some(lt) = rec.local_transform {
            world.set_local_transform(eid, lt)?;
        }
        if let Some(gt) = rec.global_transform {
            world.set_global_transform(eid, gt)?;
        }
        if let Some(wp) = rec.world_pos {
            world.set_world_pos(eid, wp)?;
        }
        if let Some(v) = rec.velocity {
            world.set_velocity(eid, v)?;
        }
        if let Some(h) = rec.health {
            world.set_health(eid, h)?;
        }
        if let Some(d) = rec.dash_state {
            world.set_dash_state(eid, d)?;
        }
        if let Some(pc) = rec.player_controlled {
            world.set_player_controlled(eid, pc)?;
        }
        if let Some(pb) = rec.physics_body {
            world.set_physics_body(eid, pb)?;
        }
        if let Some(ref sm) = rec.semantic_meta {
            world.set_semantic_meta(eid, sm.clone())?;
        }
        if let Some(ai) = rec.archetype_instance {
            world.set_archetype_instance(eid, ai)?;
        }
        if let Some(ps) = rec.player_start {
            world.set_player_start(eid, ps)?;
        }
        if let Some(mut pc) = rec.player_controller {
            if !pc.possessed_pawn.is_invalid() {
                pc.possessed_pawn = remap_ref(pc.possessed_pawn);
            }
            world.set_player_controller(eid, pc)?;
        }
        if let Some(mut pwn) = rec.pawn {
            if !pwn.controller.is_invalid() {
                pwn.controller = remap_ref(pwn.controller);
            }
            world.set_pawn(eid, pwn)?;
        }
        for tag in &rec.tags {
            world.add_tag(eid, tag.clone())?;
        }
    }

    // Batched hierarchy reconstruction (`O(K log K)` instead of `O(K²)`!)
    world.begin_hierarchy_batch();
    let mut attach_res: WorldResult<()> = Ok(());
    for &(eid, _, rec) in &upgraded_records {
        if let Some(parent) = rec.parent {
            let new_parent = remap_ref(parent);
            let sock = rec.parent_socket.unwrap_or(SocketHash::NONE);
            if let Err(e) = world.set_parent_with_socket(eid, new_parent, sock) {
                attach_res = Err(e);
                break;
            }
        }
        for rel in &rec.relations {
            let new_target = remap_ref(rel.target);
            if let Err(e) = world.add_relation(eid, rel.kind.clone(), new_target) {
                attach_res = Err(e);
                break;
            }
        }
    }
    world.end_hierarchy_batch();
    attach_res?;

    Ok(world)
}

/// Serialize `world` to a deterministic pretty-formatted RON string (including v2.0 `GameModeRules`,
/// `ArchetypeInstance`, `PlayerStart`, `PlayerController`, and `Pawn` components).
pub fn serialize_level_ron(world: &World) -> WorldResult<String> {
    let manifest = export_manifest_v2(world);
    let pretty = ron::ser::PrettyConfig::new()
        .struct_names(true)
        .indentor("  ".to_string())
        .new_line("\n".to_string());
    let text = ron::ser::to_string_pretty(&manifest, pretty)?;
    Ok(text)
}

/// Deserialize a [`World`] from a RON level manifest string (accepts both v1 and v2.0 schemas).
pub fn deserialize_level_ron(ron_str: &str) -> WorldResult<World> {
    let manifest: LevelManifestRonV2 = ron::from_str(ron_str)?;
    import_manifest_v2(&manifest)
}

/// Save `world` to disk atomically (write temp + rename) as a deterministic RON level manifest.
pub fn save_level_ron(world: &World, path: impl AsRef<Path>) -> WorldResult<()> {
    let path_ref = path.as_ref();
    if let Some(parent) = path_ref.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let ron_text = serialize_level_ron(world)?;
    let file_name = path_ref
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("level.ron");
    let tmp_path = path_ref.with_file_name(format!(".{file_name}.sag_tmp"));
    std::fs::write(&tmp_path, ron_text)?;
    if std::fs::rename(&tmp_path, path_ref).is_err() {
        let _ = std::fs::remove_file(path_ref);
        std::fs::rename(&tmp_path, path_ref)?;
    }
    Ok(())
}

/// Load a [`World`] from a deterministic RON level manifest file on disk.
pub fn load_level_ron(path: impl AsRef<Path>) -> WorldResult<World> {
    let content = std::fs::read_to_string(path.as_ref())?;
    deserialize_level_ron(&content)
}
