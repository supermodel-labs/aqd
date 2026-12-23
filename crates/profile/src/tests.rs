use super::*;

const WEIGHTS: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn here() -> MachineFingerprint {
    MachineFingerprint {
        os: "macos".into(),
        os_version: "26.5.2".into(),
        cpu: "Apple M5 Pro".into(),
        memory_bytes: 68_719_476_736,
        chassis: "Mac17,9".into(),
        gpus: vec![aqd_hardware::GpuInfo {
            model: "Apple M5 Pro".into(),
            memory_bytes: 68_719_476_736,
            cores: Some(20),
            architecture: "apple-m5".into(),
            driver: String::new(),
        }],
    }
}

fn profile(engine: &str, settings: &str) -> String {
    format!(
        r#"schema = 2
package = "qwen/qwen3.8-27b"
engine = "{engine}"
weights_sha256 = "{WEIGHTS}"
aqd_build = "{AQD_BUILD}"
source = "local-tune"

[machine]
os = "macos"
os_version = "26.5.2"
cpu = "Apple M5 Pro"
memory_bytes = 68719476736
chassis = "Mac17,9"

[[machine.gpus]]
model = "Apple M5 Pro"
memory_bytes = 68719476736
cores = 20
architecture = "apple-m5"

[settings]
{settings}
"#
    )
}

fn load_text(text: &str, engine: &str) -> (Status, BTreeMap<&'static str, String>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.toml");
    std::fs::write(&path, text).unwrap();
    load(&path, "qwen/qwen3.8-27b", engine, Some(WEIGHTS), &here())
}

#[test]
fn missing_file_means_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let (status, values) = load(
        &dir.path().join("none.toml"),
        "qwen/qwen3.8-27b",
        "mlx",
        None,
        &here(),
    );
    assert_eq!(status, Status::Missing);
    assert!(values.is_empty());
}

#[test]
fn renders_each_kind_as_the_engine_reads_it() {
    let (status, v) = load_text(
        &profile(
            "mlx",
            "mtp_max_depth = 4\nmtp_draft_cost = 0.03\nprefix_cache_gb = 12\nmtp_costs = [1, 1.05, 1.17]\n\
             gdn_rows = false\nmtp_adapt = \"all\"\nsplit_mtp_depth = 2\nsplit_batch = false",
        ),
        "mlx",
    );
    assert_eq!(status, Status::Applied(vec![]));
    assert_eq!(v["mtp_max_depth"], "4");
    assert_eq!(v["mtp_draft_cost"], "0.03");
    assert_eq!(v["prefix_cache_gb"], "12");
    assert_eq!(v["mtp_costs"], "1,1.05,1.17");
    assert_eq!(v["gdn_rows"], "0");
    assert_eq!(v["mtp_adapt"], "all");
    assert_eq!(v["split_mtp_depth"], "2");
    assert_eq!(v["split_batch"], "0");
}

#[test]
fn a_bad_setting_is_dropped_and_the_rest_applies() {
    for bad in [
        "mtp_max_depth = 9",        // out of range
        "mtp_max_depth = \"four\"", // wrong type
        "no_such_setting = 1",      // unknown
        "llama_batch_rows = 8",     // GGUF setting in an MLX profile
        "split_wire = \"f16\"",     // output-changing without allow_output_change
        "mtp_costs = []",           // too short
        "mtp_adapt = true",         // a choice, not a bool
    ] {
        let (status, values) = load_text(&profile("mlx", &format!("{bad}\nprefix_min_tokens = 512")), "mlx");
        let key = bad.split(' ').next().unwrap();
        let Status::Applied(changed) = &status else { panic!("{bad}: {status:?}") };
        assert!(changed.iter().any(|c| c.starts_with(&format!("setting {key} ")) && c.ends_with("(ignored)")), "{bad}: {changed:?}");
        assert_eq!(values.len(), 1, "{bad}: {values:?}");
        assert_eq!(values["prefix_min_tokens"], "512", "{bad}");
    }
}

#[test]
fn strip_invalid_keeps_the_valid_settings() {
    let mut p = ProfileFile::parse(&profile("mlx", "mtp_max_depth = 99\nprefix_min_tokens = 512")).unwrap();
    let notes = p.strip_invalid();
    assert_eq!(notes.len(), 1);
    assert!(notes[0].starts_with("mtp_max_depth = 99: "), "{notes:?}");
    assert_eq!(p.settings.len(), 1);
    assert!(p.resolve().is_ok());
}

#[test]
fn output_changing_setting_needs_explicit_allow() {
    let text = profile("mlx", "split_wire = \"f16\"").replace(
        "source = \"local-tune\"",
        "source = \"local-tune\"\nallow_output_change = true",
    );
    let (status, v) = load_text(&text, "mlx");
    assert_eq!(status, Status::Applied(vec![]));
    assert_eq!(v["split_wire"], "f16");
}

#[test]
fn other_hardware_is_ignored() {
    for (from, to) in [
        ("cores = 20", "cores = 16"),                     // binned variant of the same chip
        ("chassis = \"Mac17,9\"", "chassis = \"Mac17,8\""), // other chassis
        ("os = \"macos\"", "os = \"linux\""),             // other OS
    ] {
        let text = profile("gguf", "llama_batch_rows = 8").replace(from, to);
        let (status, values) = load_text(&text, "gguf");
        assert!(matches!(status, Status::Ignored(ref why) if why.contains("other hardware")), "{to}: {status:?}");
        assert!(values.is_empty());
    }
}

#[test]
fn other_versions_apply_and_are_listed() {
    let text = profile("gguf", "mtp_n_max = 3")
        .replace("os_version = \"26.5.2\"", "os_version = \"26.4\"")
        .replace(&format!("aqd_build = \"{AQD_BUILD}\""), "aqd_build = \"0.1.0\"");
    let (status, v) = load_text(&text, "gguf");
    let Status::Applied(changed) = status else { panic!("{status:?}") };
    assert_eq!(changed.len(), 2, "{changed:?}");
    assert!(changed[0].starts_with("aqd 0.1.0") && changed[1].starts_with("OS 26.4"), "{changed:?}");
    assert_eq!(v["mtp_n_max"], "3");
}

#[test]
fn other_package_is_ignored() {
    let (status, _) = load_text(&profile("mlx", "mtp_depth = 2"), "gguf");
    assert!(matches!(status, Status::Ignored(_)));
}

#[test]
fn write_then_read_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("profiles")
        .join(file_name("qwen/qwen3.8-27b", "gguf"));
    let mut settings = toml::Table::new();
    settings.insert("llama_batch_rows".into(), toml::Value::Integer(8));
    settings.insert("split_batch_gather_ms".into(), toml::Value::Float(3.0));
    let mut verified = toml::Table::new();
    verified.insert("c1_decode_tok_s".into(), toml::Value::Float(21.8));
    let p = ProfileFile {
        schema: SCHEMA_VERSION,
        package: "qwen/qwen3.8-27b".into(),
        engine: "gguf".into(),
        weights_sha256: WEIGHTS.into(),
        aqd_build: AQD_BUILD.into(),
        source: "local-tune".into(),
        allow_output_change: false,
        machine: here(),
        settings,
        verified,
        last_verify: toml::Table::new(),
        ceiling: toml::Table::new(),
    };
    p.write(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with("# Written by aqd."));
    assert_eq!(ProfileFile::parse(&text).unwrap(), p);
    let (status, v) = load(&path, "qwen/qwen3.8-27b", "gguf", Some(WEIGHTS), &here());
    assert_eq!(status, Status::Applied(vec![]));
    assert_eq!(v["split_batch_gather_ms"], "3");
}

#[test]
fn file_names_match_catalog_manifests() {
    assert_eq!(
        file_name("qwen/qwen3.8-27b", "mlx"),
        "qwen-qwen3.8-27b-mlx.toml"
    );
    assert_eq!(
        file_name("zai-org/glm-4.7-flash", "gguf"),
        "zai-org-glm-4.7-flash.toml"
    );
}

#[test]
fn child_env_in_release_strips_variables_and_sets_only_the_profile() {
    let mut values = BTreeMap::new();
    values.insert("mtp_max_depth", "4".to_string());
    let env = child_env_for(&values, Some("qwen3_5_moe"), false, |_| true);
    assert!(env.remove.contains(&"AQD_MTP_MAX_DEPTH"));
    assert!(env.remove.contains(&"AQD_EARLY_FIRST"));
    assert!(env.remove.contains(&"AQD_SPLIT_STUB"));
    assert!(!env.remove.contains(&"AQD_MLX_ENGINE"));
    let set: BTreeMap<_, _> = env.set.into_iter().collect();
    // The profile's value, and the defaults for this model for everything else.
    assert_eq!(set["AQD_MTP_MAX_DEPTH"], "4");
    assert_eq!(set["AQD_MTP_DEPTH"], "2");
    assert_eq!(set["AQD_PREFILL_STEP"], "4096");
    assert_eq!(set["AQD_MTP_DRAFT_VOCAB"], "65536");
    assert_eq!(set["AQD_ADD_NORM"], "1");
    assert_eq!(set["AQD_SPLIT_BATCH"], "1");
    // GGUF-only settings and computed defaults are not passed.
    assert!(!set.contains_key("AQD_LLAMA_BATCH_ROWS"));
    assert!(!set.contains_key("AQD_SPLIT_BATCH_SLOTS"));
    assert!(!set.contains_key("AQD_SPLIT_PREFILL_CHUNK"));
}

#[test]
fn child_env_in_dev_keeps_variables_the_developer_set() {
    let mut values = BTreeMap::new();
    values.insert("mtp_max_depth", "4".to_string());
    values.insert("prefix_cache_gb", "8".to_string());
    let env = child_env_for(&values, None, true, |e| e == "AQD_MTP_MAX_DEPTH");
    assert!(env.remove.is_empty());
    let set: BTreeMap<_, _> = env.set.into_iter().collect();
    assert!(!set.contains_key("AQD_MTP_MAX_DEPTH"));
    assert_eq!(set["AQD_PREFIX_CACHE_GB"], "8");
    assert_eq!(set["AQD_MTP_DEPTH"], "1");
}

#[test]
fn dev_only_names_are_not_profile_settings() {
    for name in DEV_ONLY {
        assert!(schema::by_env(name).is_none(), "{name}");
    }
}

#[cfg(not(feature = "dev-overrides"))]
#[test]
fn release_ignores_environment() {
    std::env::set_var("AQD_SPLIT_TRACE", "1");
    assert!(dev_var("AQD_SPLIT_TRACE").is_err());
    std::env::set_var("AQD_SPLIT_ROLLBACK", "9");
    assert_eq!(var("AQD_SPLIT_ROLLBACK").unwrap(), "3"); // no profile active in tests: the default
}

#[test]
fn other_weights_apply_and_are_listed_and_missing_digest_is_not_compared() {
    let other = "b".repeat(64);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.toml");
    std::fs::write(&path, profile("gguf", "mtp_n_max = 2")).unwrap();
    let (status, v) = load(&path, "qwen/qwen3.8-27b", "gguf", Some(&other), &here());
    let Status::Applied(changed) = status else { panic!("{status:?}") };
    assert!(changed.len() == 1 && changed[0].starts_with("weights aaaaaaaaaaaa"), "{changed:?}");
    assert_eq!(v["mtp_n_max"], "2");
    let (status, _) = load(&path, "qwen/qwen3.8-27b", "gguf", None, &here());
    assert_eq!(status, Status::Applied(vec![]));
}

#[test]
fn schema_1_profiles_are_ignored() {
    let (status, _) = load_text(&profile("gguf", "").replace("schema = 2", "schema = 1"), "gguf");
    assert!(matches!(status, Status::Ignored(ref why) if why.contains("schema 1")), "{status:?}");
}

#[test]
fn every_setting_has_a_valid_default() {
    let problems = defaults::problems();
    assert!(problems.is_empty(), "defaults.toml:\n  {}", problems.join("\n  "));
}

#[test]
fn defaults_follow_model_then_engine_then_default() {
    use defaults::rendered;
    assert_eq!(rendered("mtp_depth", Engine::Mlx, None).as_deref(), Some("1"));
    assert_eq!(rendered("mtp_depth", Engine::Mlx, Some("qwen3_5")).as_deref(), Some("1"));
    assert_eq!(rendered("mtp_depth", Engine::Mlx, Some("qwen3_5_moe")).as_deref(), Some("2"));
    assert_eq!(rendered("split_prefill_chunk", Engine::Gguf, None).as_deref(), Some("512"));
    assert_eq!(rendered("split_prefill_chunk", Engine::Mlx, None), None); // computed
    assert_eq!(rendered("mtp_costs", Engine::Mlx, None).as_deref(), Some("1,1.08,1.16,1.24,1.38,1.56,1.73,1.92"));
    assert_eq!(rendered("prefix_cache_gb", Engine::Mlx, None).as_deref(), Some("12"));
    assert_eq!(rendered("inkling_q8", Engine::Mlx, None).as_deref(), Some("0"));
}

#[test]
fn gguf_defaults_follow_the_architecture() {
    use crate::defaults::rendered;
    assert_eq!(rendered("llama_kv_rows", Engine::Gguf, Some("deepseek2")).as_deref(), Some("0"));
    assert_eq!(rendered("llama_kv_rows", Engine::Gguf, Some("llama")).as_deref(), Some("1"));
    assert_eq!(rendered("llama_kv_rows", Engine::Gguf, None).as_deref(), Some("1"));
    // MLX families never match a GGUF architecture table (and vice versa).
    assert_eq!(rendered("mtp_depth", Engine::Mlx, Some("qwen3_5_moe")).as_deref(), Some("2"));
}
