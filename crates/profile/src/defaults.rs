//! Default value of every tuning setting: `crates/profile/defaults.toml`, compiled into aqd.
//!
//! A profile lists only the settings it changes; everything else runs at these values. The Rust engine code reads
//! them through [`crate::var`] / [`crate::value`], and the MLX sidecar receives them as `AQD_*` variables at launch
//! ([`crate::child_env`]), so neither engine holds defaults of its own.

use std::sync::OnceLock;

use crate::schema::{self, Engine};

const TEXT: &str = include_str!("../defaults.toml");

/// Marks a default the engine works out at run time; aqd passes nothing for it.
pub const COMPUTED: &str = "computed";

/// A setting's default for one engine and model.
#[derive(Debug, Clone, PartialEq)]
pub enum DefaultValue {
    Value(&'static toml::Value),
    /// Worked out by the engine at run time (see the comment in defaults.toml).
    Computed,
}

fn table() -> &'static toml::Table {
    static TABLE: OnceLock<toml::Table> = OnceLock::new();
    TABLE.get_or_init(|| toml::from_str(TEXT).expect("defaults.toml parses (checked by tests)"))
}

/// The default of `key` on `engine` for a model of `family` (MLX: config.json's `model_type`; GGUF: the file's
/// `general.architecture`): the family's value, else the engine's, else `default`. `None` only for an unknown key
/// (tests check every setting has one).
pub fn lookup(key: &str, engine: Engine, family: Option<&str>) -> Option<DefaultValue> {
    let entry = table().get(key)?.as_table()?;
    let by_model = family.and_then(|f| entry.get(family_table(engine))?.as_table()?.get(f));
    let by_engine = match engine {
        Engine::Gguf => entry.get("gguf"),
        Engine::Mlx => entry.get("mlx"),
        Engine::Both => None,
    };
    let v = by_model.or(by_engine).or_else(|| entry.get("default"))?;
    Some(if v.as_str() == Some(COMPUTED) {
        DefaultValue::Computed
    } else {
        DefaultValue::Value(v)
    })
}

/// Where an entry keeps its per-family values: `[key.model_type]` for MLX, `[key.architecture]` for GGUF.
fn family_table(engine: Engine) -> &'static str {
    match engine {
        Engine::Mlx => "model_type",
        Engine::Gguf | Engine::Both => "architecture",
    }
}

/// The default rendered as the engine variable takes it; `None` when computed (or unknown).
pub fn rendered(key: &str, engine: Engine, family: Option<&str>) -> Option<String> {
    match lookup(key, engine, family)? {
        DefaultValue::Value(v) => crate::render(schema::by_key(key)?, v).ok(),
        DefaultValue::Computed => None,
    }
}

/// Every problem with the table: settings without a default for an engine they run on, defaults outside the
/// setting's allowed values, and entries for unknown settings or with unknown fields. Empty = valid.
pub fn problems() -> Vec<String> {
    let mut out = Vec::new();
    let table = match toml::from_str::<toml::Table>(TEXT) {
        Ok(t) => t,
        Err(e) => return vec![format!("defaults.toml does not parse: {e}")],
    };
    for (key, entry) in &table {
        let Some(setting) = schema::by_key(key) else {
            out.push(format!("{key}: not a setting in schema.rs"));
            continue;
        };
        let Some(entry) = entry.as_table() else {
            out.push(format!("{key}: not a table"));
            continue;
        };
        let mut values: Vec<(String, &toml::Value)> = Vec::new();
        for (field, v) in entry {
            match field.as_str() {
                "default" | "gguf" | "mlx" => values.push((field.clone(), v)),
                "model_type" | "architecture" => match v.as_table() {
                    Some(t) => values.extend(t.iter().map(|(f, v)| (format!("{field}.{f}"), v))),
                    None => out.push(format!("{key}.{field}: not a table")),
                },
                other => out.push(format!("{key}: unknown field {other:?}")),
            }
        }
        for (field, v) in values {
            if v.as_str() == Some(COMPUTED) {
                continue;
            }
            if let Err(e) = crate::render(setting, v) {
                out.push(format!("{key}.{field} = {v}: {e:#}"));
            }
        }
    }
    for setting in schema::SETTINGS {
        let engines: &[Engine] = match setting.engine {
            Engine::Both => &[Engine::Gguf, Engine::Mlx],
            Engine::Gguf => &[Engine::Gguf],
            Engine::Mlx => &[Engine::Mlx],
        };
        for &engine in engines {
            if lookup(setting.key, engine, None).is_none() {
                out.push(format!("{}: no default for {engine:?}", setting.key));
            }
        }
    }
    out
}
