use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use sag_config::{ConfigStore, ConfigValue};

/// Known Tier-1 action variant names used for typo diagnostics.
pub const KNOWN_ACTION_NAMES: &[&str] = &[
    "SenseRadius",
    "SetBlackboardFloat",
    "IfHas",
    "IfLineOfSight",
    "IfLostTarget",
    "CooldownGate",
    "RotateToward",
    "MoveToward",
    "SpawnProjectile",
    "SpawnArchetype",
    "ApplyDamage",
    "PlayAudio",
    "PlayOwnedAudio",
    "SpawnVfx",
    "SpawnOwnedVfx",
    "EmitEvent",
    "Transition",
];

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct StringOrVecVisitor;

    impl<'de> Visitor<'de> for StringOrVecVisitor {
        type Value = Vec<String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an archetype slug string or sequence of component/archetype strings")
        }

        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(vec![v.to_string()])
        }

        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(vec![v])
        }

        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(item) = seq.next_element::<String>()? {
                out.push(item);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(StringOrVecVisitor)
}

/// Top-level Tier-1 declarative logic blueprint document (`schema_version` 1 or 2).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct BlueprintDoc {
    pub id: String,
    pub schema_version: u32,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub target_archetype: Vec<String>,
    pub state_machine: StateMachineDef,
}

/// Finite state machine definition inside a [`BlueprintDoc`].
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct StateMachineDef {
    pub initial: String,
    pub states: BTreeMap<String, StateDef>,
}

/// Lifecycle action lists for a single FSM state.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct StateDef {
    #[serde(default)]
    pub on_enter: Vec<BpAction>,
    #[serde(default)]
    pub on_tick: Vec<BpAction>,
    #[serde(default)]
    pub on_exit: Vec<BpAction>,
}

/// Scalar or `@cfg.` config-backed value inside a blueprint action.
#[derive(Clone, Debug, PartialEq)]
pub enum BpValue {
    Float(f32),
    Int(i64),
    Bool(bool),
    Str(String),
    ConfigRef(String),
}

impl BpValue {
    /// Resolves this value as an `f32`, looking up `@cfg.` references in `configs`.
    pub fn resolve_f32(&self, configs: &ConfigStore) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f32),
            Self::ConfigRef(reference) => match resolve_config_value(reference, configs)? {
                ConfigValue::Float(v) => Some(*v as f32),
                ConfigValue::Int(v) => Some(*v as f32),
                _ => None,
            },
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    /// Resolves this value as an `i64`, looking up `@cfg.` references in `configs`.
    pub fn resolve_i64(&self, configs: &ConfigStore) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(v) => Some(*v as i64),
            Self::ConfigRef(reference) => match resolve_config_value(reference, configs)? {
                ConfigValue::Int(v) => Some(*v),
                ConfigValue::Float(v) => Some(*v as i64),
                _ => None,
            },
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    /// Resolves this value as a `bool`, looking up `@cfg.` references in `configs`.
    pub fn resolve_bool(&self, configs: &ConfigStore) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            Self::ConfigRef(reference) => match resolve_config_value(reference, configs)? {
                ConfigValue::Bool(v) => Some(*v),
                _ => None,
            },
            _ => None,
        }
    }

    /// Resolves this value as a string slice, looking up `@cfg.` references in `configs`.
    pub fn resolve_str<'a>(&'a self, configs: &'a ConfigStore) -> Option<&'a str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::ConfigRef(reference) => match resolve_config_value(reference, configs)? {
                ConfigValue::String(s) => Some(s.as_str()),
                _ => None,
            },
            _ => None,
        }
    }
}

impl Serialize for BpValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Float(v) => serializer.serialize_f32(*v),
            Self::Int(v) => serializer.serialize_i64(*v),
            Self::Bool(v) => serializer.serialize_bool(*v),
            Self::Str(s) => serializer.serialize_str(s),
            Self::ConfigRef(s) => serializer.serialize_str(s),
        }
    }
}

impl<'de> Deserialize<'de> for BpValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BpValueVisitor;

        impl<'de> Visitor<'de> for BpValueVisitor {
            type Value = BpValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a float, int, bool, string, or \"@cfg.<field>\" reference")
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(BpValue::Bool(v))
            }

            fn visit_i8<E: de::Error>(self, v: i8) -> Result<Self::Value, E> {
                Ok(BpValue::Int(i64::from(v)))
            }

            fn visit_i16<E: de::Error>(self, v: i16) -> Result<Self::Value, E> {
                Ok(BpValue::Int(i64::from(v)))
            }

            fn visit_i32<E: de::Error>(self, v: i32) -> Result<Self::Value, E> {
                Ok(BpValue::Int(i64::from(v)))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(BpValue::Int(v))
            }

            fn visit_u8<E: de::Error>(self, v: u8) -> Result<Self::Value, E> {
                Ok(BpValue::Int(i64::from(v)))
            }

            fn visit_u16<E: de::Error>(self, v: u16) -> Result<Self::Value, E> {
                Ok(BpValue::Int(i64::from(v)))
            }

            fn visit_u32<E: de::Error>(self, v: u32) -> Result<Self::Value, E> {
                Ok(BpValue::Int(i64::from(v)))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                match i64::try_from(v) {
                    Ok(signed) => Ok(BpValue::Int(signed)),
                    Err(_) => Ok(BpValue::Float(v as f32)),
                }
            }

            fn visit_f32<E: de::Error>(self, v: f32) -> Result<Self::Value, E> {
                Ok(BpValue::Float(v))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(BpValue::Float(v as f32))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(classify_string_value(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(classify_string_value(v))
            }

            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let Some(key) = map.next_key::<String>()? else {
                    return Err(de::Error::custom("expected tagged BpValue map with 1 entry"));
                };
                let val = match key.as_str() {
                    "Float" => BpValue::Float(map.next_value::<f32>()?),
                    "Int" => BpValue::Int(map.next_value::<i64>()?),
                    "Bool" => BpValue::Bool(map.next_value::<bool>()?),
                    "Str" => BpValue::Str(map.next_value::<String>()?),
                    "ConfigRef" => BpValue::ConfigRef(map.next_value::<String>()?),
                    other => {
                        return Err(de::Error::unknown_variant(
                            other,
                            &["Float", "Int", "Bool", "Str", "ConfigRef"],
                        ))
                    }
                };
                Ok(val)
            }
        }

        deserializer.deserialize_any(BpValueVisitor)
    }
}

fn classify_string_value(s: String) -> BpValue {
    if s.starts_with("@cfg.") {
        BpValue::ConfigRef(s)
    } else {
        BpValue::Str(s)
    }
}

/// Resolves `@cfg.<field>` or `@cfg.<config>.<field>` against `configs` deterministically.
pub fn resolve_config_value<'a>(
    reference: &str,
    configs: &'a ConfigStore,
) -> Option<&'a ConfigValue> {
    let rest = reference.strip_prefix("@cfg.")?;
    if rest.is_empty() {
        return None;
    }

    if let Some((cfg_name, field_name)) = rest.split_once('.') {
        if cfg_name.is_empty() || field_name.is_empty() || field_name.contains('.') {
            return None;
        }
        return configs
            .get_doc(cfg_name)?
            .fields
            .get(field_name)
            .map(|def| &def.value);
    }

    // Bare `@cfg.<field>`: search all loaded config documents in deterministic BTreeMap order.
    for (_doc_name, doc) in configs.all_docs() {
        if let Some(def) = doc.fields.get(rest) {
            return Some(&def.value);
        }
    }
    None
}

/// Declarative Tier-1 blueprint action node.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum BpAction {
    SenseRadius {
        tag: String,
        radius: BpValue,
        out: String,
    },
    SetBlackboardFloat {
        key: String,
        value: BpValue,
    },
    IfHas {
        var: String,
        then: Vec<BpAction>,
    },
    IfLineOfSight {
        target: String,
        then: Vec<BpAction>,
    },
    IfLostTarget {
        target: String,
        timeout: BpValue,
        then: Vec<BpAction>,
    },
    CooldownGate {
        key: String,
        seconds: BpValue,
        actions: Vec<BpAction>,
    },
    RotateToward {
        target: String,
        speed_deg: BpValue,
    },
    MoveToward {
        target: String,
        speed: BpValue,
    },
    SpawnProjectile {
        slot: String,
        speed: BpValue,
    },
    SpawnArchetype {
        #[serde(alias = "archetype")]
        slug: String,
        #[serde(default)]
        socket: Option<String>,
        #[serde(default, alias = "speed")]
        impulse_speed: Option<BpValue>,
    },
    ApplyDamage {
        target: String,
        amount: BpValue,
    },
    PlayAudio {
        slot: String,
    },
    PlayOwnedAudio {
        slot: String,
    },
    #[serde(alias = "SpawnOwnedVfx")]
    SpawnVfx {
        slot: String,
        #[serde(default)]
        socket: Option<String>,
    },
    EmitEvent {
        name: String,
        payload: String,
    },
    Transition(String),
}

/// Structured validation diagnostic returned by [`validate_blueprint_ron`].
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct BlueprintDiagnostic {
    pub severity: String,
    pub code: String,
    pub message: String,
    pub suggested_fix: Option<String>,
}

/// Computes the Unicode character Levenshtein edit distance between `a` and `b`.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();

    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[n]
}

fn closest_match<'a, I>(needle: &str, candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut best: Option<(&'a str, usize)> = None;
    for candidate in candidates {
        let dist = levenshtein(needle, candidate);
        match best {
            None => best = Some((candidate, dist)),
            Some((_, best_dist)) if dist < best_dist => best = Some((candidate, dist)),
            _ => {}
        }
    }

    best.and_then(|(cand, dist)| {
        let threshold = (needle.chars().count().max(cand.chars().count()) / 2).max(3);
        if dist <= threshold {
            Some(cand)
        } else {
            None
        }
    })
}

/// Validates a Tier-1 RON blueprint document in `< 1 ms`, returning either the parsed
/// [`BlueprintDoc`] plus any non-fatal warnings, or fatal error diagnostics with fix hints.
pub fn validate_blueprint_ron(
    raw: &str,
) -> Result<(BlueprintDoc, Vec<BlueprintDiagnostic>), Vec<BlueprintDiagnostic>> {
    let ron_opts =
        ron::Options::default().with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
    let doc = match ron_opts.from_str::<BlueprintDoc>(raw) {
        Ok(doc) => doc,
        Err(first_err) => {
            let normalized = normalize_ron_aliases(raw);
            match ron_opts.from_str::<BlueprintDoc>(&normalized) {
                Ok(doc) => doc,
                Err(norm_err) => {
                    let first_msg = first_err.to_string();
                    let norm_msg = norm_err.to_string();
                    let err_msg = if first_msg.contains("Expected struct `BlueprintDoc`") {
                        norm_msg
                    } else {
                        first_msg
                    };
                    let suggested_fix = suggest_parse_fix(&err_msg)
                        .or_else(|| suggest_parse_fix(&first_err.to_string()));
                    return Err(vec![BlueprintDiagnostic {
                        severity: "Error".to_string(),
                        code: "SAG_BP_E001_PARSE".to_string(),
                        message: format!("Failed to parse blueprint RON: {err_msg}"),
                        suggested_fix,
                    }]);
                }
            }
        }
    };

    let mut diagnostics = Vec::new();

    if doc.id.trim().is_empty() {
        diagnostics.push(BlueprintDiagnostic {
            severity: "Error".to_string(),
            code: "SAG_BP_E002_EMPTY_ID".to_string(),
            message: "Blueprint 'id' must not be empty.".to_string(),
            suggested_fix: Some("Set id to a non-empty identifier such as \"bp/turret_guard\".".to_string()),
        });
    }

    if doc.schema_version == 0 {
        diagnostics.push(BlueprintDiagnostic {
            severity: "Error".to_string(),
            code: "SAG_BP_E003_SCHEMA_VERSION".to_string(),
            message: "Blueprint 'schema_version' must be >= 1.".to_string(),
            suggested_fix: Some("Set schema_version: 1".to_string()),
        });
    }

    let state_names: Vec<&str> = doc.state_machine.states.keys().map(String::as_str).collect();

    if !doc
        .state_machine
        .states
        .contains_key(&doc.state_machine.initial)
    {
        let suggestion = closest_match(&doc.state_machine.initial, state_names.iter().copied())
            .map(|m| format!("Did you mean state '{m}'?"))
            .or_else(|| {
                state_names
                    .first()
                    .map(|first| format!("Set initial to an existing state such as '{first}'."))
            });
        diagnostics.push(BlueprintDiagnostic {
            severity: "Error".to_string(),
            code: "SAG_BP_E004_MISSING_INITIAL".to_string(),
            message: format!(
                "Initial state '{}' does not exist in state_machine.states.",
                doc.state_machine.initial
            ),
            suggested_fix: suggestion,
        });
    }

    // Validate all states and actions deterministically in BTreeMap order.
    for (state_name, state_def) in &doc.state_machine.states {
        validate_action_list(
            state_name,
            "on_enter",
            &state_def.on_enter,
            &doc.state_machine.states,
            &state_names,
            &mut diagnostics,
        );
        validate_action_list(
            state_name,
            "on_tick",
            &state_def.on_tick,
            &doc.state_machine.states,
            &state_names,
            &mut diagnostics,
        );
        validate_action_list(
            state_name,
            "on_exit",
            &state_def.on_exit,
            &doc.state_machine.states,
            &state_names,
            &mut diagnostics,
        );
    }

    // Reachability check (non-fatal warnings).
    if doc
        .state_machine
        .states
        .contains_key(&doc.state_machine.initial)
    {
        let reachable = collect_reachable_states(&doc.state_machine);
        for state_name in doc.state_machine.states.keys() {
            if !reachable.contains(state_name) {
                diagnostics.push(BlueprintDiagnostic {
                    severity: "Warning".to_string(),
                    code: "SAG_BP_W001_UNREACHABLE_STATE".to_string(),
                    message: format!(
                        "State '{state_name}' is unreachable from initial state '{}'.",
                        doc.state_machine.initial
                    ),
                    suggested_fix: Some(format!(
                        "Add a Transition(\"{state_name}\") from a reachable state or remove '{state_name}'."
                    )),
                });
            }
        }
    }

    let has_errors = diagnostics.iter().any(|d| d.severity == "Error");
    if has_errors {
        Err(diagnostics)
    } else {
        Ok((doc, diagnostics))
    }
}

fn validate_action_list(
    state_name: &str,
    phase: &str,
    actions: &[BpAction],
    states: &BTreeMap<String, StateDef>,
    state_names: &[&str],
    diagnostics: &mut Vec<BlueprintDiagnostic>,
) {
    for action in actions {
        match action {
            BpAction::SenseRadius { radius, .. } => {
                validate_bp_value(state_name, phase, "radius", radius, diagnostics);
            }
            BpAction::SetBlackboardFloat { value, .. } => {
                validate_bp_value(state_name, phase, "value", value, diagnostics);
            }
            BpAction::IfHas { then, .. } | BpAction::IfLineOfSight { then, .. } => {
                validate_action_list(state_name, phase, then, states, state_names, diagnostics);
            }
            BpAction::IfLostTarget { timeout, then, .. } => {
                validate_bp_value(state_name, phase, "timeout", timeout, diagnostics);
                validate_action_list(state_name, phase, then, states, state_names, diagnostics);
            }
            BpAction::CooldownGate {
                seconds, actions, ..
            } => {
                validate_bp_value(state_name, phase, "seconds", seconds, diagnostics);
                validate_action_list(state_name, phase, actions, states, state_names, diagnostics);
            }
            BpAction::RotateToward { speed_deg, .. } => {
                validate_bp_value(state_name, phase, "speed_deg", speed_deg, diagnostics);
            }
            BpAction::MoveToward { speed, .. } => {
                validate_bp_value(state_name, phase, "speed", speed, diagnostics);
            }
            BpAction::SpawnProjectile { speed, .. } => {
                validate_bp_value(state_name, phase, "speed", speed, diagnostics);
            }
            BpAction::SpawnArchetype { impulse_speed, .. } => {
                if let Some(spd) = impulse_speed {
                    validate_bp_value(state_name, phase, "impulse_speed", spd, diagnostics);
                }
            }
            BpAction::ApplyDamage { amount, .. } => {
                validate_bp_value(state_name, phase, "amount", amount, diagnostics);
            }
            BpAction::PlayAudio { .. }
            | BpAction::PlayOwnedAudio { .. }
            | BpAction::SpawnVfx { .. }
            | BpAction::EmitEvent { .. } => {}
            BpAction::Transition(target) => {
                if !states.contains_key(target) {
                    let fix = closest_match(target, state_names.iter().copied())
                        .map(|m| format!("Did you mean '{m}'?"))
                        .or_else(|| {
                            state_names.first().map(|first| {
                                format!("Change Transition(\"{target}\") to an existing state such as \"{first}\".")
                            })
                        });
                    diagnostics.push(BlueprintDiagnostic {
                        severity: "Error".to_string(),
                        code: "SAG_BP_E005_INVALID_TRANSITION".to_string(),
                        message: format!(
                            "State '{state_name}.{phase}' transitions to unknown state '{target}'."
                        ),
                        suggested_fix: fix,
                    });
                }
            }
        }
    }
}

fn validate_bp_value(
    state_name: &str,
    phase: &str,
    field_name: &str,
    value: &BpValue,
    diagnostics: &mut Vec<BlueprintDiagnostic>,
) {
    match value {
        BpValue::ConfigRef(reference) => {
            if !is_valid_cfg_ref(reference) {
                diagnostics.push(BlueprintDiagnostic {
                    severity: "Error".to_string(),
                    code: "SAG_BP_E006_INVALID_CFG_REF".to_string(),
                    message: format!(
                        "Invalid @cfg reference '{reference}' in '{state_name}.{phase}.{field_name}'."
                    ),
                    suggested_fix: Some(
                        "Use \"@cfg.<field>\" or \"@cfg.<config>.<field>\" with ASCII alphanumeric, '_', or '-' characters."
                            .to_string(),
                    ),
                });
            }
        }
        BpValue::Str(s) if s.starts_with('@') => {
            diagnostics.push(BlueprintDiagnostic {
                severity: "Error".to_string(),
                code: "SAG_BP_E006_INVALID_CFG_REF".to_string(),
                message: format!(
                    "Malformed config reference '{s}' in '{state_name}.{phase}.{field_name}'."
                ),
                suggested_fix: Some(
                    "Config references must start with \"@cfg.\", e.g. \"@cfg.detect_range\"."
                        .to_string(),
                ),
            });
        }
        _ => {}
    }
}

/// Returns `true` if `reference` follows `@cfg.<field>` or `@cfg.<config>.<field>`.
pub fn is_valid_cfg_ref(reference: &str) -> bool {
    let Some(rest) = reference.strip_prefix("@cfg.") else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }

    let is_ident_part = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    };

    if let Some((config, field)) = rest.split_once('.') {
        !field.contains('.') && is_ident_part(config) && is_ident_part(field)
    } else {
        is_ident_part(rest)
    }
}

fn collect_reachable_states(fsm: &StateMachineDef) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(fsm.initial.clone());
    queue.push_back(fsm.initial.clone());

    while let Some(state_name) = queue.pop_front() {
        let Some(state_def) = fsm.states.get(&state_name) else {
            continue;
        };
        let mut transitions = Vec::new();
        collect_transitions(&state_def.on_enter, &mut transitions);
        collect_transitions(&state_def.on_tick, &mut transitions);
        collect_transitions(&state_def.on_exit, &mut transitions);

        for target in transitions {
            if fsm.states.contains_key(&target) && visited.insert(target.clone()) {
                queue.push_back(target);
            }
        }
    }

    visited
}

fn collect_transitions(actions: &[BpAction], out: &mut Vec<String>) {
    for action in actions {
        match action {
            BpAction::IfHas { then, .. }
            | BpAction::IfLineOfSight { then, .. }
            | BpAction::IfLostTarget { then, .. } => collect_transitions(then, out),
            BpAction::CooldownGate { actions, .. } => collect_transitions(actions, out),
            BpAction::Transition(target) => out.push(target.clone()),
            _ => {}
        }
    }
}

fn suggest_parse_fix(err_msg: &str) -> Option<String> {
    // Extract backtick-quoted identifier if present (ron/serde enum errors often wrap variant in `...`).
    if let Some(start) = err_msg.find('`') {
        let rest = &err_msg[start + 1..];
        if let Some(end) = rest.find('`') {
            let token = &rest[..end];
            if let Some(closest) = closest_match(token, KNOWN_ACTION_NAMES.iter().copied()) {
                return Some(format!(
                    "Unknown action '{token}' — did you mean '{closest}'?"
                ));
            }
        }
    }
    None
}

/// Normalizes TDD-002 shorthand RON identifiers (`Blueprint(...)`, `StateMachine(...)`,
/// `State(...)`, and explicit `Float(...)`/`Int(...)`/`Bool(...)`/`Str(...)`/`ConfigRef(...)`
/// wrappers) outside string literals and comments.
fn normalize_ron_aliases(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 32);
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        // Line comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                out.push(bytes[i] as char);
                i += 1;
            }
            continue;
        }

        // Block comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            out.push_str("/*");
            i += 2;
            while i < len {
                if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    out.push_str("*/");
                    i += 2;
                    break;
                }
                let ch = raw[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }

        // String literal
        if bytes[i] == b'"' {
            out.push('"');
            i += 1;
            while i < len {
                let ch = raw[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                if ch == '\\' && i < len {
                    let esc = raw[i..].chars().next().unwrap();
                    out.push(esc);
                    i += esc.len_utf8();
                } else if ch == '"' {
                    break;
                }
            }
            continue;
        }

        // Identifier boundary check
        let prev_is_ident = out
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');

        if !prev_is_ident && bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &raw[start..i];
            let mut ws_end = i;
            while ws_end < len && bytes[ws_end].is_ascii_whitespace() {
                ws_end += 1;
            }
            let followed_by_paren = ws_end < len && bytes[ws_end] == b'(';

            if followed_by_paren {
                match ident {
                    "Blueprint" => {
                        out.push_str("BlueprintDoc");
                        continue;
                    }
                    "StateMachine" => {
                        out.push_str("StateMachineDef");
                        continue;
                    }
                    "State" => {
                        out.push_str("StateDef");
                        continue;
                    }
                    "Float" | "Int" | "Bool" | "Str" | "ConfigRef" => {
                        // Unwrap explicit BpValue wrapper `(inner)` -> `inner` when balanced.
                        if let Some((inner, after_close)) = extract_paren_inner(raw, ws_end) {
                            out.push_str(inner);
                            i = after_close;
                            continue;
                        }
                    }
                    "IfHas" | "IfLineOfSight" | "IfLostTarget" => {
                        if let Some((inner, after_close)) = extract_paren_inner(raw, ws_end) {
                            if let Some(rewritten) = rewrite_conditional_shorthand(ident, inner) {
                                out.push_str(&rewritten);
                                i = after_close;
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
            }
            out.push_str(ident);
            continue;
        }

        let ch = raw[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn extract_paren_inner(raw: &str, open_paren_idx: usize) -> Option<(&str, usize)> {
    let bytes = raw.as_bytes();
    if bytes.get(open_paren_idx).copied() != Some(b'(') {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_paren_idx;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&raw[open_paren_idx + 1..i], i + 1));
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    None
}

fn split_top_level_comma_args(inner: &str) -> Vec<&str> {
    let bytes = inner.as_bytes();
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            }
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b',' if depth == 0 => {
                parts.push(&inner[seg_start..i]);
                i += 1;
                seg_start = i;
            }
            _ => {
                i += 1;
            }
        }
    }
    let tail = inner[seg_start..].trim();
    if !tail.is_empty() {
        parts.push(&inner[seg_start..]);
    }
    parts
}

fn strip_named_prefix<'a>(arg: &'a str, key: &str) -> Option<&'a str> {
    let trimmed = arg.trim();
    let rest = trimmed.strip_prefix(key)?.trim_start();
    rest.strip_prefix(':').map(str::trim)
}

fn format_then_field(raw_arg: &str) -> String {
    let rhs = strip_named_prefix(raw_arg, "then").unwrap_or_else(|| raw_arg.trim());
    let norm = normalize_ron_aliases(rhs);
    let trimmed = norm.trim();
    if trimmed.starts_with('[') {
        format!("then: {trimmed}")
    } else {
        format!("then: [{trimmed}]")
    }
}

fn rewrite_conditional_shorthand(ident: &str, inner: &str) -> Option<String> {
    let args = split_top_level_comma_args(inner);
    match (ident, args.as_slice()) {
        ("IfHas", [a0, a1]) => {
            let v_rhs = strip_named_prefix(a0, "var").unwrap_or_else(|| a0.trim());
            let v_norm = normalize_ron_aliases(v_rhs);
            let then_field = format_then_field(a1);
            Some(format!("IfHas(var: {}, {then_field})", v_norm.trim()))
        }
        ("IfLineOfSight", [a0, a1]) => {
            let t_rhs = strip_named_prefix(a0, "target").unwrap_or_else(|| a0.trim());
            let t_norm = normalize_ron_aliases(t_rhs);
            let then_field = format_then_field(a1);
            Some(format!(
                "IfLineOfSight(target: {}, {then_field})",
                t_norm.trim()
            ))
        }
        ("IfLostTarget", [a0, a1, a2]) => {
            let t_rhs = strip_named_prefix(a0, "target").unwrap_or_else(|| a0.trim());
            let tm_rhs = strip_named_prefix(a1, "timeout").unwrap_or_else(|| a1.trim());
            let t_norm = normalize_ron_aliases(t_rhs);
            let tm_norm = normalize_ron_aliases(tm_rhs);
            let then_field = format_then_field(a2);
            Some(format!(
                "IfLostTarget(target: {}, timeout: {}, {then_field})",
                t_norm.trim(),
                tm_norm.trim()
            ))
        }
        _ => None,
    }
}

/// Returns a concise JSON Schema plus 1 minimal RON example for `sag schema blueprint`.
pub fn blueprint_schema_json() -> serde_json::Value {
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "BlueprintDoc",
        "description": "Tier-1 declarative finite-state-machine logic blueprint (RON/JSON).",
        "type": "object",
        "required": ["id", "schema_version", "state_machine"],
        "properties": {
            "id": { "type": "string", "example": "bp/turret_guard" },
            "schema_version": { "type": "integer", "minimum": 1 },
            "target_archetype": { "type": "array", "items": { "type": "string" } },
            "state_machine": {
                "type": "object",
                "required": ["initial", "states"],
                "properties": {
                    "initial": { "type": "string" },
                    "states": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "on_enter": { "$ref": "#/$defs/ActionList" },
                                "on_tick": { "$ref": "#/$defs/ActionList" },
                                "on_exit": { "$ref": "#/$defs/ActionList" }
                            }
                        }
                    }
                }
            }
        },
        "$defs": {
            "BpValue": {
                "description": "Literal scalar (float, int, bool, string) or \"@cfg.<field>\" / \"@cfg.<config>.<field>\" reference."
            },
            "ActionList": {
                "type": "array",
                "items": {
                    "enum": [
                        "SenseRadius { tag, radius, out }",
                        "IfHas { var, then }",
                        "IfLineOfSight { target, then }",
                        "IfLostTarget { target, timeout, then }",
                        "CooldownGate { key, seconds, actions }",
                        "RotateToward { target, speed_deg }",
                        "MoveToward { target, speed }",
                        "SpawnProjectile { slot, speed }",
                        "ApplyDamage { target, amount }",
                        "PlayAudio { slot }",
                        "EmitEvent { name, payload }",
                        "Transition(state_name)"
                    ]
                }
            }
        },
        "example": "BlueprintDoc(id: \"bp/turret_guard\", schema_version: 1, target_archetype: [\"Transform\", \"Health\"], state_machine: StateMachineDef(initial: \"Idle\", states: {\"Idle\": StateDef(on_tick: [SenseRadius(tag: \"Player\", radius: \"@cfg.detect_range\", out: \"target\"), IfHas(var: \"target\", then: [Transition(\"Tracking\")])]), \"Tracking\": StateDef(on_tick: [RotateToward(target: \"target\", speed_deg: \"@cfg.turn_speed\"), IfLostTarget(target: \"target\", timeout: 2.0, then: [Transition(\"Idle\")])])}))"
    })
}
