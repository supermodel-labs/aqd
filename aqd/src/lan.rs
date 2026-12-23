//! `aqd lan`: run a LAN gateway for workers on this network. It plans single-node and layer-split jobs,
//! admits them against worker memory and serves the OpenAI-compatible API; other machines join it with the key it
//! prints (`aqd join --target lan --lan <key>`).
//!
//! Relays are off (LAN only), enroll tokens and requests use the `local` pool, and callers share one API key: aqd
//! generates it on first run (or with `--rotate-key`) and prints it that once. Only its SHA-256 is kept, in the state
//! directory; the key itself is never stored. Workers don't need it; they join with
//! the enroll token in the LAN key. Models are planned from the manifests workers announce (split points included), and every enrolled worker
//! is trusted, as when serving locally. Nothing is recorded beyond the process log.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use base64::Engine;
use rand::RngCore;
use aqd_coordinator::{CoordinatorConfig, LanHooks};

pub struct LanArgs {
    pub listen: String,
    pub state_dir: Option<PathBuf>,
    pub n_ctx: u32,
    pub force_split: bool,
    /// Rotate the API key: print a new one and forget the old.
    pub rotate_key: bool,
}

pub async fn run(args: LanArgs) -> Result<()> {
    let state_dir = args
        .state_dir
        .unwrap_or_else(|| aqd_crypto::worker_data_dir().join("ctrl"));
    std::fs::create_dir_all(&state_dir)?;
    let (api_key_sha256, new_key) = load_or_create_api_key_hash(&state_dir, args.rotate_key)?;

    let handle = aqd_coordinator::run(
        CoordinatorConfig {
            listen: args.listen.clone(),
            gateway_identity_path: Some(state_dir.join("ctrl.identity.json")),
            n_ctx: args.n_ctx,
            force_split: args.force_split,
            iroh_bind: aqd_coordinator::lan_iroh_bind(&args.listen),
            ..CoordinatorConfig::default()
        },
        Arc::new(LanHooks::new(Some(api_key_sha256))),
        |_| axum::Router::new(),
    )
    .await?;

    let url = reachable_url(&args.listen);
    let lan_key = crate::join_plan::LanKey { url: url.clone(), token: handle.enroll_token.clone() }.encode();
    // Integrators read these lines from stdout.
    println!("network_id={}", handle.network_id);
    println!("enroll_token={}", handle.enroll_token);
    println!("enrollment_epoch={}", handle.enrollment_epoch);
    println!("control_addr={}", handle.control_addr);
    println!("lan_key={lan_key}");
    if let Some(key) = &new_key {
        println!("api_key={key}");
    }
    println!("OpenAI base URL: {url}/v1");
    match &new_key {
        Some(key) => println!(
            "API key: {key} (send as Authorization: Bearer <key>). Save it now: aqd keeps only its hash and won't show it again."
        ),
        None => println!(
            "API key: the one shown when it was created (aqd keeps only its hash). Lost it? Restart with `aqd lan --rotate-key`."
        ),
    }
    println!("Join from other machines on this network: aqd join --target lan --lan {lan_key} --model <model>");

    tokio::signal::ctrl_c().await?;
    handle.shutdown().await;
    tracing::info!("LAN gateway stopped");
    Ok(())
}

/// SHA-256 of the API key (hex). The key itself is never stored.
const API_KEY_HASH_FILE: &str = "lan_api_key.sha256";
/// Prefix of the API key `aqd lan` generates (the LAN join key is `aqd_lan_`).
pub const API_KEY_PREFIX: &str = "aqd_lan_api_";

/// The hash of the key callers send (`Authorization: Bearer`), and the key itself when it was just made: on first
/// run, with `--rotate-key`, or when the saved hash is unreadable. Only the hash is written (0600).
fn load_or_create_api_key_hash(state_dir: &Path, replace: bool) -> Result<([u8; 32], Option<String>)> {
    let path = state_dir.join(API_KEY_HASH_FILE);
    if !replace {
        let saved = std::fs::read_to_string(&path).ok().and_then(|text| hex::decode(text.trim()).ok());
        if let Some(Ok(hash)) = saved.map(<[u8; 32]>::try_from) {
            return Ok((hash, None));
        }
    }
    let mut bytes = [0u8; 24];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    let key = format!("{API_KEY_PREFIX}{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes));
    let hash = aqd_coordinator::api_key_sha256(&key);
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    use std::io::Write;
    opts.open(&path)
        .and_then(|mut f| f.write_all(hex::encode(hash).as_bytes()))
        .with_context(|| format!("save the API key hash to {}", path.display()))?;
    Ok((hash, Some(key)))
}

/// The URL other machines on this network use to reach a gateway listening on `listen`: its own host, or this
/// machine's LAN address when it listens on every interface (`0.0.0.0`, `::`).
fn reachable_url(listen: &str) -> String {
    let (host, port) = match listen.rsplit_once(':') {
        Some((h, p)) => (h.trim_start_matches('[').trim_end_matches(']'), p),
        None => (listen, "8080"),
    };
    let unspecified = host.is_empty() || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_unspecified());
    let host = if unspecified {
        lan_ipv4().map(|ip| ip.to_string()).unwrap_or_else(|| "127.0.0.1".to_string())
    } else if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    format!("http://{host}:{port}")
}

/// The IPv4 address this machine would use to reach the network. A connected UDP socket sends nothing; it only asks
/// the OS which local address its route would use.
fn lan_ipv4() -> Option<std::net::Ipv4Addr> {
    ["192.168.0.1:9", "10.0.0.1:9", "172.16.0.1:9", "1.1.1.1:9"].iter().find_map(|probe| {
        let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
        socket.connect(probe).ok()?;
        match socket.local_addr().ok()?.ip() {
            std::net::IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
            _ => None,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_api_key_hash_is_kept() {
        let dir = std::env::temp_dir().join(format!("aqd-lan-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (hash, key) = load_or_create_api_key_hash(&dir, false).unwrap();
        let key = key.expect("first run prints the key");
        assert!(key.starts_with("aqd_lan_api_") && key.len() > 30, "{key}");
        assert_eq!(hash, aqd_coordinator::api_key_sha256(&key));
        let saved = std::fs::read_to_string(dir.join(API_KEY_HASH_FILE)).unwrap();
        assert!(!saved.contains(&key) && saved.trim() == hex::encode(hash));
        // Later runs reuse the hash and have no key to show.
        assert_eq!(load_or_create_api_key_hash(&dir, false).unwrap(), (hash, None));
        // --rotate-key replaces it.
        let (new_hash, new_key) = load_or_create_api_key_hash(&dir, true).unwrap();
        assert!(new_key.is_some() && new_hash != hash);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.join(API_KEY_HASH_FILE)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reachable_url_keeps_a_named_host_and_replaces_every_interface() {
        assert_eq!(reachable_url("192.168.1.20:8080"), "http://192.168.1.20:8080");
        assert_eq!(reachable_url("127.0.0.1:9000"), "http://127.0.0.1:9000");
        let any = reachable_url("0.0.0.0:8080");
        assert!(any.starts_with("http://") && any.ends_with(":8080") && !any.contains("0.0.0.0"), "{any}");
    }
}
