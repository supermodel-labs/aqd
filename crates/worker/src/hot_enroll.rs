//! Localhost apply-token for hot enroll / unenroll.
//!
//! Pools live in the minted enroll token. The worker calls the existing
//! `POST /v1/enroll` and pins `--gateway-url` after the first apply.

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct EnrollApplyRequest {
    pub enroll_token: String,
    pub gateway_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EnrollApplyResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LocalListenApplyRequest {
    pub listen: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalListenApplyResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub listen: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub fn normalize_gateway_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

/// Pin the gateway for the life of this process. First non-empty URL wins.
pub fn pin_gateway_url(current: &mut Option<String>, incoming: Option<&str>) -> Result<String> {
    let incoming = incoming
        .map(normalize_gateway_url)
        .filter(|s| !s.is_empty());
    match (current.as_deref(), incoming.as_deref()) {
        (Some(pinned), Some(next)) if pinned != next => {
            bail!("gateway_url does not match the pinned join gateway");
        }
        (Some(pinned), _) => Ok(pinned.to_string()),
        (None, Some(next)) => {
            *current = Some(next.to_string());
            Ok(next.to_string())
        }
        (None, None) => bail!("gateway_url required for first enroll"),
    }
}

pub fn normalize_listen_addr(addr: &str) -> Result<String> {
    let parsed: std::net::SocketAddr = addr
        .trim()
        .parse()
        .map_err(|e| anyhow!("invalid local-listen {addr:?}: {e}"))?;
    if !parsed.ip().is_loopback() {
        bail!("local-listen must be a loopback address");
    }
    Ok(parsed.to_string())
}

/// Pin `--local-listen` for the life of this process. First non-empty addr wins.
pub fn pin_listen_addr(current: &mut Option<String>, incoming: Option<&str>) -> Result<String> {
    let incoming = incoming
        .map(normalize_listen_addr)
        .transpose()?
        .filter(|s| !s.is_empty());
    match (current.as_deref(), incoming.as_deref()) {
        (Some(pinned), Some(next)) if pinned != next => {
            bail!("listen does not match the pinned local-listen address");
        }
        (Some(pinned), _) => Ok(pinned.to_string()),
        (None, Some(next)) => {
            *current = Some(next.to_string());
            Ok(next.to_string())
        }
        (None, None) => bail!("listen required for first local-listen"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_gateway_pins() {
        let mut current = None;
        let pinned = pin_gateway_url(&mut current, Some("https://gateway.example.com/")).unwrap();
        assert_eq!(pinned, "https://gateway.example.com");
        assert_eq!(current.as_deref(), Some("https://gateway.example.com"));
    }

    #[test]
    fn same_gateway_is_ok() {
        let mut current = Some("https://gateway.example.com".into());
        let pinned = pin_gateway_url(&mut current, Some("https://gateway.example.com/")).unwrap();
        assert_eq!(pinned, "https://gateway.example.com");
    }

    #[test]
    fn different_gateway_is_rejected() {
        let mut current = Some("https://gateway.example.com".into());
        assert!(pin_gateway_url(&mut current, Some("https://evil.example")).is_err());
    }

    #[test]
    fn missing_gateway_on_first_enroll_fails() {
        let mut current = None;
        assert!(pin_gateway_url(&mut current, None).is_err());
    }

    #[test]
    fn clear_pin_allows_different_gateway() {
        let mut current = Some("http://192.168.1.10:8787".into());
        assert!(pin_gateway_url(&mut current, Some("https://gateway.example.com")).is_err());
        current = None;
        let pinned = pin_gateway_url(&mut current, Some("https://gateway.example.com/")).unwrap();
        assert_eq!(pinned, "https://gateway.example.com");
        assert_eq!(current.as_deref(), Some("https://gateway.example.com"));
    }

    #[test]
    fn first_listen_pins() {
        let mut current = None;
        let pinned = pin_listen_addr(&mut current, Some("127.0.0.1:3716")).unwrap();
        assert_eq!(pinned, "127.0.0.1:3716");
    }

    #[test]
    fn different_listen_is_rejected() {
        let mut current = Some("127.0.0.1:3716".into());
        assert!(pin_listen_addr(&mut current, Some("127.0.0.1:3717")).is_err());
    }

    #[test]
    fn non_loopback_listen_is_rejected() {
        let mut current = None;
        assert!(pin_listen_addr(&mut current, Some("0.0.0.0:3716")).is_err());
    }
}
