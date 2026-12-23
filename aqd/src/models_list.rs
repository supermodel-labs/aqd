//! `aqd models list`: what is served right now on every network you can use. Web answers for the public network,
//! your team and the partner environments you own (each as that network's `/v1/models` lists them for you); a LAN
//! gateway (`--source lan`) is asked directly with its API key. `--source` mirrors `aqd join --target`.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{credentials, platform};

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Source {
    /// List models from the public network
    Public,
    /// List models from your team
    Team,
    /// List models from the environments you have access to
    Env,
    /// List models from the LAN gateway address passed into --lan-addr
    Lan,
}

pub struct ListArgs {
    pub source: Vec<Source>,
    pub env: Vec<String>,
    pub lan_addr: Option<String>,
    pub lan_api_key: Option<String>,
    pub json: bool,
    pub token: Option<String>,
    pub web_url: Option<String>,
}

/// One network's answer.
#[derive(Debug, Serialize, Deserialize)]
pub struct NetworkModels {
    /// `public`, `team`, `env` or `lan`.
    pub network: String,
    /// The team's name, the environment's slug or the LAN gateway's address; null for the public network.
    pub name: Option<String>,
    /// The network's `/v1/models` entries; null when it could not be asked.
    pub models: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Deserialize)]
struct Envelope {
    data: Vec<NetworkModels>,
}

pub async fn run(args: ListArgs) -> Result<()> {
    let sources: Vec<Source> =
        if args.source.is_empty() { vec![Source::Public, Source::Team, Source::Env] } else { args.source.clone() };
    let has = |s: Source| sources.contains(&s);
    if !args.env.is_empty() && !has(Source::Env) {
        bail!("--env needs --source env");
    }
    if (args.lan_addr.is_some() || args.lan_api_key.is_some()) && !has(Source::Lan) {
        bail!("{} needs --source lan", if args.lan_addr.is_some() { "--lan-addr" } else { "--lan-api-key" });
    }
    let lan = if has(Source::Lan) {
        Some(args.lan_addr.as_deref().context("--source lan needs --lan-addr <address>")?)
    } else {
        None
    };

    let mut networks = Vec::new();
    let web_sources: Vec<Source> = sources.iter().copied().filter(|s| *s != Source::Lan).collect();
    if !web_sources.is_empty() {
        let path = credentials::default_credentials_path();
        let Some(resolved) = credentials::resolve_token(args.token.as_deref(), args.web_url.as_deref(), &path)? else {
            bail!(credentials::not_logged_in(args.web_url.as_deref()));
        };
        let client = platform::PlatformClient::new(resolved)?;
        // Web asks every network when the query names none.
        let mut query: Vec<(&str, String)> = Vec::new();
        if !args.source.is_empty() {
            if has(Source::Public) {
                query.push(("network", "public".into()));
            }
            if has(Source::Team) {
                query.push(("network", "team".into()));
            }
            if has(Source::Env) {
                if args.env.is_empty() {
                    query.push(("network", "env".into()));
                }
                for slug in &args.env {
                    query.push(("env", slug.trim().to_string()));
                }
            }
        }
        let text =
            client.get_text("/api/v1/networks/models", &query).await.map_err(|e| anyhow::anyhow!("{e}"))?;
        let body: Envelope = serde_json::from_str(&text).context("invalid JSON from the models list")?;
        networks.extend(body.data);
    }
    if let Some(lan) = lan {
        networks.push(lan_models(lan, args.lan_api_key.as_deref()).await);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "data": networks }))?);
        return Ok(());
    }
    print_table(&networks);
    Ok(())
}

/// The LAN gateway's base URL from its address (`192.168.1.20:8080`, `http://…`, with or without `/v1`).
fn lan_base_url(addr: &str) -> String {
    let addr = addr.trim().trim_end_matches('/');
    let addr = addr.strip_suffix("/v1").unwrap_or(addr);
    if addr.contains("://") {
        addr.to_string()
    } else {
        format!("http://{addr}")
    }
}

async fn lan_models(addr: &str, api_key: Option<&str>) -> NetworkModels {
    let base = lan_base_url(addr);
    let answer = |models, error| NetworkModels { network: "lan".into(), name: Some(base.clone()), models, error };
    let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) else {
        return answer(
            None,
            Some("needs the LAN gateway's API key: pass --lan-api-key or set AQD_LAN_API_KEY".into()),
        );
    };
    let result: Result<Vec<Value>> = async {
        let res = reqwest::Client::new()
            .get(format!("{base}/v1/models"))
            .bearer_auth(key)
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
            .with_context(|| format!("reach {base}"))?;
        let status = res.status();
        let body: Value = res.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            let msg = body["error"]["message"].as_str().or(body["error"].as_str()).unwrap_or("request failed");
            bail!("{msg} ({status})");
        }
        Ok(body["data"].as_array().cloned().unwrap_or_default())
    }
    .await;
    match result {
        Ok(models) => answer(Some(models), None),
        Err(e) => answer(None, Some(format!("{e:#}"))),
    }
}

fn network_label(n: &NetworkModels) -> String {
    match &n.name {
        Some(name) => format!("{} {name}", n.network),
        None => n.network.clone(),
    }
}

fn print_table(networks: &[NetworkModels]) {
    let mut rows: Vec<[String; 5]> = Vec::new();
    for n in networks {
        for m in n.models.iter().flatten() {
            let caps = &m["capabilities"];
            let workers = caps["workers_online"].as_u64().unwrap_or(0);
            let full = caps["workers_online_full"].as_u64().unwrap_or(0);
            rows.push([
                network_label(n),
                m["id"].as_str().unwrap_or("?").to_string(),
                format!("{workers} ({full} full)"),
                caps["max_context"].as_u64().map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
                caps["fit"].as_str().unwrap_or("-").to_string(),
            ]);
        }
    }
    if rows.is_empty() {
        println!("No models are being served on your networks right now.");
    } else {
        let header = ["Network", "Model", "Workers", "Context", "Fit"];
        let widths: Vec<usize> =
            (0..5).map(|i| rows.iter().map(|r| r[i].len()).max().unwrap_or(0).max(header[i].len())).collect();
        let line = |cells: &[String; 5]| {
            cells.iter().zip(&widths).map(|(c, w)| format!("{c:<w$}")).collect::<Vec<_>>().join("  ").trim_end().to_string()
        };
        println!();
        println!("\x1b[38;5;245m{}\x1b[0m", line(&header.map(String::from)));
        for row in &rows {
            println!("{}", line(row));
        }
    }
    for n in networks.iter().filter(|n| n.error.is_some()) {
        eprintln!("{}: {}", network_label(n), n.error.as_deref().unwrap_or_default());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lan_addresses_become_base_urls() {
        assert_eq!(lan_base_url("192.168.1.20:8080"), "http://192.168.1.20:8080");
        assert_eq!(lan_base_url("http://192.168.1.20:8080/v1/"), "http://192.168.1.20:8080");
        assert_eq!(lan_base_url("https://hub.example.com"), "https://hub.example.com");
    }
}
