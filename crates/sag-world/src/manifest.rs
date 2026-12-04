use crate::components::{
    DashState, GlobalTransform, Health, LocalTransform, PhysicsBody, PlayerControlled,
    SemanticMeta, Velocity,
};
use crate::entity::EntityId;
use crate::error::WorldResult;
use crate::sparse::Relation;
use crate::world::World;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Deterministic serialized representation of one entity inside a RON level manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityRecord {
    pub id: EntityId,
    #[serde(default)]
    pub parent: Option<EntityId>,
    #[serde(default)]
    pub local_transform: Option<LocalTransform>,
    #[serde(default)]
    pub global_transform: Option<GlobalTransform>,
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
            format_version: 1,
            tick: 0,
            entities: Vec::new(),
        }
    }
}

/// Extract a deterministic [`LevelManifest`] from `world` (sorted by `EntityId`).
pub fn export_manifest(world: &World) -> LevelManifest {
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

        entities.push(EntityRecord {
            id,
            parent: world.parent_of(id),
            local_transform: world.get_local_transform(id).copied(),
            global_transform: world.get_global_transform(id).copied(),
            velocity: world.get_velocity(id).copied(),
            health: world.get_health(id).copied(),
            dash_state: world.get_dash_state(id).copied(),
            player_controlled: world.get_player_controlled(id).copied(),
            physics_body: world.get_physics_body(id).copied(),
            semantic_meta: world.get_semantic_meta(id).cloned(),
            tags,
            relations,
        });
    }

    LevelManifest {
        format_version: 1,
        tick: world.tick(),
        entities,
    }
}

/// Reconstruct an exact [`World`] from a [`LevelManifest`], preserving entity IDs, flags,
/// components, hierarchy links, tags, relations, and tick.
pub fn import_manifest(manifest: &LevelManifest) -> WorldResult<World> {
    let mut world = World::new();
    world.set_tick(manifest.tick);

    // First pass: spawn all entities with exact EntityIds and attach components & tags.
    let mut sorted_records = manifest.entities.clone();
    sorted_records.sort_by_key(|r| r.id);

    for rec in &sorted_records {
        world.spawn_with_id(rec.id)?;

        if let Some(lt) = rec.local_transform {
            world.set_local_transform(rec.id, lt)?;
        }
        if let Some(gt) = rec.global_transform {
            world.set_global_transform(rec.id, gt)?;
        }
        if let Some(v) = rec.velocity {
            world.set_velocity(rec.id, v)?;
        }
        if let Some(h) = rec.health {
            world.set_health(rec.id, h)?;
        }
        if let Some(d) = rec.dash_state {
            world.set_dash_state(rec.id, d)?;
        }
        if let Some(pc) = rec.player_controlled {
            world.set_player_controlled(rec.id, pc)?;
        }
        if let Some(pb) = rec.physics_body {
            world.set_physics_body(rec.id, pb)?;
        }
        if let Some(ref sm) = rec.semantic_meta {
            world.set_semantic_meta(rec.id, sm.clone())?;
        }
        for tag in &rec.tags {
            world.add_tag(rec.id, tag.clone())?;
        }
    }

    // Second pass: restore parent-child hierarchy and directed relations now that all entities exist.
    for rec in &sorted_records {
        if let Some(parent) = rec.parent {
            world.set_parent(rec.id, parent)?;
        }
        for rel in &rec.relations {
            world.add_relation(rec.id, rel.kind.clone(), rel.target)?;
        }
    }

    Ok(world)
}

/// Serialize `world` to a deterministic pretty-formatted RON string.
pub fn serialize_level_ron(world: &World) -> WorldResult<String> {
    let manifest = export_manifest(world);
    let pretty = ron::ser::PrettyConfig::new()
        .struct_names(true)
        .indentor("  ".to_string())
        .new_line("\n".to_string());
    let text = ron::ser::to_string_pretty(&manifest, pretty)?;
    Ok(text)
}

/// Deserialize a [`World`] from a RON level manifest string.
pub fn deserialize_level_ron(ron_str: &str) -> WorldResult<World> {
    let manifest: LevelManifest = ron::from_str(ron_str)?;
    import_manifest(&manifest)
}

/// Save `world` to disk as a deterministic RON level manifest.
pub fn save_level_ron(world: &World, path: impl AsRef<Path>) -> WorldResult<()> {
    let path_ref = path.as_ref();
    if let Some(parent) = path_ref.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let ron_text = serialize_level_ron(world)?;
    std::fs::write(path_ref, ron_text)?;
    Ok(())
}

/// Load a [`World`] from a deterministic RON level manifest file on disk.
pub fn load_level_ron(path: impl AsRef<Path>) -> WorldResult<World> {
    let content = std::fs::read_to_string(path.as_ref())?;
    deserialize_level_ron(&content)
}
