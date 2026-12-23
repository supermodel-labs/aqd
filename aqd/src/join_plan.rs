//! What `aqd join` serves: `--target local|public|team|lan|env` (repeatable; default `local`), and how it reaches
//! each. `public` and `team` share one gateway and are minted through the web app with the login; `env` is a
//! partner environment's gateway, minted the same way; `lan` is a LAN gateway, joined with the key
//! `aqd lan` prints (`--lan`). `--enroll` (with `--gateway-url`) hands over a token instead, for any network target.

use anyhow::{bail, Context, Result};
use base64::Engine;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::platform::EnrollTarget;

/// Default address for `--target local` (in-process OpenAI-compatible `/v1`).
pub const DEFAULT_LOCAL_LISTEN: &str = "127.0.0.1:3716";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Target {
    /// Serve to this machine only
    Local,
    /// Serve to the public network of the current login. Override with --web-url
    Public,
    /// Serve to the team passed into --team
    Team,
    /// Serve to a LAN gateway with the key passed into --lan
    Lan,
    /// Serve to the environment passed into --env
    Env,
}

/// How a worker reaches its network, if it has one.
#[derive(Debug, Clone, PartialEq)]
pub enum Network {
    /// `local` only: no gateway.
    None,
    /// Ask the web app (with the login) for an enroll token.
    Web(EnrollTarget),
    /// A token handed over (`--enroll`, or the one in a LAN key).
    Given { gateway_url: String, enroll_token: String },
}

#[derive(Debug, Clone, PartialEq)]
pub struct JoinPlan {
    /// In-process `/v1` address when `local` is a target.
    pub local_listen: Option<String>,
    pub network: Network,
}

/// The flags `aqd join` takes for its targets.
#[derive(Debug, Default)]
pub struct JoinFlags {
    pub targets: Vec<Target>,
    pub team: Option<String>,
    pub env: Option<String>,
    pub lan: Option<String>,
    pub enroll: Option<String>,
    pub gateway_url: Option<String>,
    pub local_listen: Option<String>,
}

fn given(v: &Option<String>) -> Option<&str> {
    v.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

pub fn plan(flags: JoinFlags) -> Result<JoinPlan> {
    let mut targets: Vec<Target> = Vec::new();
    for t in &flags.targets {
        if !targets.contains(t) {
            targets.push(*t);
        }
    }
    if targets.is_empty() {
        targets.push(Target::Local);
    }
    let has = |t: Target| targets.contains(&t);
    let others = |t: Target| targets.iter().any(|x| *x != t && *x != Target::Local);
    if (has(Target::Lan) && others(Target::Lan)) || (has(Target::Env) && others(Target::Env)) {
        bail!("Cannot combine targets `lan` or `env` with any other targets except `local`.");
    }

    for (flag, value, target, name) in [
        ("--team", &flags.team, Target::Team, "team"),
        ("--env", &flags.env, Target::Env, "env"),
        ("--lan", &flags.lan, Target::Lan, "lan"),
        ("--local-listen", &flags.local_listen, Target::Local, "local"),
    ] {
        if given(value).is_some() && !has(target) {
            bail!("{flag} needs --target {name}");
        }
    }

    let local_listen = has(Target::Local)
        .then(|| given(&flags.local_listen).unwrap_or(DEFAULT_LOCAL_LISTEN).to_string());
    let network_targets: Vec<Target> = targets.iter().copied().filter(|t| *t != Target::Local).collect();

    if let Some(token) = given(&flags.enroll) {
        if network_targets.is_empty() {
            bail!("--enroll needs a network target (public, team, env or lan)");
        }
        let lan_url = given(&flags.lan).map(LanKey::decode).transpose()?.map(|k| k.url);
        let gateway_url = given(&flags.gateway_url)
            .map(str::to_string)
            .or(lan_url)
            .context("--enroll needs --gateway-url")?;
        return Ok(JoinPlan {
            local_listen,
            network: Network::Given { gateway_url, enroll_token: token.to_string() },
        });
    }

    if has(Target::Lan) {
        let key = given(&flags.lan).context("--target lan needs --lan <key> (printed by `aqd lan`)")?;
        let key = LanKey::decode(key)?;
        return Ok(JoinPlan {
            local_listen,
            network: Network::Given {
                gateway_url: given(&flags.gateway_url).map(str::to_string).unwrap_or(key.url),
                enroll_token: key.token,
            },
        });
    }
    if has(Target::Team) && given(&flags.team).is_none() {
        bail!("--target team needs --team <name or endpoint>");
    }
    if has(Target::Env) && given(&flags.env).is_none() {
        bail!("--target env needs --env <slug>");
    }
    if network_targets.is_empty() {
        return Ok(JoinPlan { local_listen, network: Network::None });
    }
    Ok(JoinPlan {
        local_listen,
        network: Network::Web(EnrollTarget {
            public: has(Target::Public),
            team: has(Target::Team).then(|| given(&flags.team).unwrap_or_default().to_string()),
            environment: has(Target::Env).then(|| given(&flags.env).unwrap_or_default().to_string()),
        }),
    })
}

/// What joining a LAN gateway takes, as one string: `aqd_lan_` + base64url of `{"url", "token"}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanKey {
    pub url: String,
    pub token: String,
}

const LAN_KEY_PREFIX: &str = "aqd_lan_";

impl LanKey {
    pub fn encode(&self) -> String {
        let json = serde_json::to_vec(self).expect("LanKey serializes");
        format!("{LAN_KEY_PREFIX}{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(json))
    }

    pub fn decode(raw: &str) -> Result<Self> {
        let raw = raw.trim();
        if raw.starts_with(crate::lan::API_KEY_PREFIX) {
            bail!("--lan takes the LAN key `aqd lan` prints (lan_key=, starting aqd_lan_), not its API key (aqd_lan_api_)");
        }
        let body = raw
            .strip_prefix(LAN_KEY_PREFIX)
            .context("--lan takes the LAN key `aqd lan` prints (lan_key=, starting aqd_lan_)")?;
        let json = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(body)
            .ok()
            .context("--lan: the key is damaged; copy it again from `aqd lan`")?;
        let key: LanKey = serde_json::from_slice(&json)
            .ok()
            .context("--lan: the key is damaged; copy it again from `aqd lan`")?;
        if key.url.trim().is_empty() || key.token.trim().is_empty() {
            bail!("--lan: the key is damaged; copy it again from `aqd lan`");
        }
        Ok(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(targets: &[Target]) -> JoinFlags {
        JoinFlags { targets: targets.to_vec(), ..Default::default() }
    }

    fn key() -> String {
        LanKey { url: "http://192.168.1.20:8080".into(), token: "enroll-token-1".into() }.encode()
    }

    #[test]
    fn no_target_means_local_only() {
        let p = plan(flags(&[])).unwrap();
        assert_eq!(p.local_listen.as_deref(), Some(DEFAULT_LOCAL_LISTEN));
        assert_eq!(p.network, Network::None);
    }

    #[test]
    fn public_and_team_go_to_web_together_with_local() {
        let p = plan(JoinFlags {
            team: Some("acme".into()),
            local_listen: Some("127.0.0.1:4000".into()),
            ..flags(&[Target::Public, Target::Team, Target::Local])
        })
        .unwrap();
        assert_eq!(p.local_listen.as_deref(), Some("127.0.0.1:4000"));
        assert_eq!(
            p.network,
            Network::Web(EnrollTarget { public: true, team: Some("acme".into()), environment: None })
        );
    }

    #[test]
    fn lan_and_env_only_combine_with_local() {
        let msg = "Cannot combine targets `lan` or `env` with any other targets except `local`.";
        for t in [
            &[Target::Lan, Target::Public][..],
            &[Target::Env, Target::Team],
            &[Target::Lan, Target::Env],
        ] {
            assert_eq!(plan(flags(t)).unwrap_err().to_string(), msg, "{t:?}");
        }
        let p = plan(JoinFlags { lan: Some(key()), ..flags(&[Target::Lan, Target::Local]) }).unwrap();
        assert_eq!(
            p.network,
            Network::Given { gateway_url: "http://192.168.1.20:8080".into(), enroll_token: "enroll-token-1".into() }
        );
        assert!(p.local_listen.is_some());
    }

    #[test]
    fn named_targets_need_their_names_and_names_need_their_targets() {
        assert!(plan(flags(&[Target::Team])).unwrap_err().to_string().contains("--team"));
        assert!(plan(flags(&[Target::Env])).unwrap_err().to_string().contains("--env"));
        assert!(plan(flags(&[Target::Lan])).unwrap_err().to_string().contains("--lan"));
        let err = plan(JoinFlags { team: Some("acme".into()), ..flags(&[Target::Public]) }).unwrap_err();
        assert_eq!(err.to_string(), "--team needs --target team");
        let err = plan(JoinFlags { local_listen: Some("127.0.0.1:1".into()), ..flags(&[Target::Public]) });
        assert_eq!(err.unwrap_err().to_string(), "--local-listen needs --target local");
    }

    #[test]
    fn enroll_works_for_any_network_target_without_names() {
        let p = plan(JoinFlags {
            enroll: Some("tok".into()),
            gateway_url: Some("https://gateway.example.com".into()),
            ..flags(&[Target::Public, Target::Team])
        })
        .unwrap();
        assert_eq!(
            p.network,
            Network::Given { gateway_url: "https://gateway.example.com".into(), enroll_token: "tok".into() }
        );
        assert_eq!(p.local_listen, None);
        assert!(plan(JoinFlags { enroll: Some("tok".into()), ..flags(&[Target::Public]) }).is_err(), "needs a URL");
        assert!(plan(JoinFlags { enroll: Some("tok".into()), ..flags(&[]) }).is_err(), "local only");
    }

    #[test]
    fn lan_keys_round_trip_and_reject_junk() {
        let k = LanKey { url: "http://10.0.0.5:8080".into(), token: "t".into() };
        assert_eq!(LanKey::decode(&k.encode()).unwrap(), k);
        assert!(LanKey::decode("nope").is_err());
        let err = LanKey::decode("aqd_lan_api_abc").unwrap_err().to_string();
        assert!(err.contains("not its API key"), "{err}");
        assert!(LanKey::decode("aqd_lan_!!!").is_err());
        assert!(LanKey::decode(&format!("aqd_lan_{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode("{}"))).is_err());
    }
}
