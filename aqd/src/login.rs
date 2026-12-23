use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use axum::extract::Query;
use axum::response::Redirect;
use axum::routing::get;
use axum::Router;
use chrono::{Duration as ChronoDuration, Utc};
use oauth2::basic::BasicClient;
use oauth2::{
    AuthUrl, AuthorizationCode, ClientId, CsrfToken, DeviceAuthorizationUrl, PkceCodeChallenge,
    RedirectUrl, Scope, StandardDeviceAuthorizationResponse, TokenResponse, TokenUrl,
};
use serde::Deserialize;
use tokio::net::TcpListener;
use tokio::sync::{oneshot, Mutex};

use crate::credentials::{
    load_login, update_store, AccountSummary, CredentialSource, Credentials,
    ResolvedToken, TokenOrigin, OAUTH_CLIENT_ID,
};
use crate::platform::PlatformClient;

const OAUTH_SCOPES: &[&str] = &["workers:enroll", "environments:read", "account:read"];

#[derive(Debug, Deserialize)]
struct AuthServerMetadata {
    authorization_endpoint: String,
    token_endpoint: String,
    #[serde(default)]
    device_authorization_endpoint: Option<String>,
}

async fn discover_metadata(http: &reqwest::Client, web_url: &str) -> AuthServerMetadata {
    let base = web_url.trim_end_matches('/');
    let well_known = format!("{base}/.well-known/oauth-authorization-server");
    if let Ok(res) = http.get(&well_known).send().await {
        if res.status().is_success() {
            if let Ok(meta) = res.json::<AuthServerMetadata>().await {
                return meta;
            }
        }
    }
    AuthServerMetadata {
        authorization_endpoint: format!("{base}/oauth/authorize"),
        token_endpoint: format!("{base}/api/v1/oauth/token"),
        device_authorization_endpoint: Some(format!("{base}/api/v1/oauth/device_authorization")),
    }
}

fn machine_hostname() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::process::Command::new("hostname")
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "machine".to_string())
}

#[derive(Debug, Deserialize)]
struct CallbackParams {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    error_description: Option<String>,
}

pub async fn run_login_loopback(web_url: &str, credentials_path: &Path) -> Result<Credentials> {
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(20))
        .build()?;
    let meta = discover_metadata(&http, web_url).await;

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("failed to bind loopback callback listener")?;
    let port = listener.local_addr()?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");

    let client = BasicClient::new(ClientId::new(OAUTH_CLIENT_ID.to_string()))
        .set_auth_uri(AuthUrl::new(meta.authorization_endpoint)?)
        .set_token_uri(TokenUrl::new(meta.token_endpoint)?)
        .set_redirect_uri(RedirectUrl::new(redirect_uri)?);

    let (pkce_challenge, pkce_verifier) = PkceCodeChallenge::new_random_sha256();
    let mut auth_req = client
        .authorize_url(CsrfToken::new_random)
        .set_pkce_challenge(pkce_challenge)
        .add_extra_param("device_name", machine_hostname());
    for scope in OAUTH_SCOPES {
        auth_req = auth_req.add_scope(Scope::new((*scope).to_string()));
    }
    let (auth_url, csrf_state) = auth_req.url();

    let (tx, rx) = oneshot::channel::<CallbackParams>();
    let tx_slot = Arc::new(Mutex::new(Some(tx)));
    let complete_base = format!("{}/oauth/complete", web_url.trim_end_matches('/'));

    let app = Router::new().route(
        "/callback",
        get({
            let tx_slot = tx_slot.clone();
            let complete_base = complete_base.clone();
            move |Query(params): Query<CallbackParams>| async move {
                let is_err = params.error.is_some();
                if let Some(sender) = tx_slot.lock().await.take() {
                    let _ = sender.send(params);
                }
                if is_err {
                    Redirect::temporary(&format!("{complete_base}?status=cancelled"))
                } else {
                    Redirect::temporary(&complete_base)
                }
            }
        }),
    );

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await;
    });

    println!("Opening browser to sign in...");
    println!("If the browser does not open automatically, visit:\n  {auth_url}");
    let _ = webbrowser::open(auth_url.as_str());

    let params = tokio::time::timeout(Duration::from_secs(300), rx)
        .await
        .context("timed out waiting for browser sign-in (5 minutes)")?
        .context("callback server closed before receiving authorization")?;

    let _ = shutdown_tx.send(());
    let _ = server.await;

    if let Some(err) = params.error {
        let desc = params.error_description.unwrap_or_default();
        bail!("authorization failed: {err} {desc}");
    }
    let returned_state = params.state.unwrap_or_default();
    if returned_state != *csrf_state.secret() {
        bail!("OAuth state mismatch; aborting sign-in");
    }
    let code = params
        .code
        .filter(|c| !c.is_empty())
        .context("missing authorization code in callback")?;

    let token_res = client
        .exchange_code(AuthorizationCode::new(code))
        .set_pkce_verifier(pkce_verifier)
        .request_async(&http)
        .await
        .map_err(|e| anyhow::anyhow!("token exchange failed: {e}"))?;

    finish_oauth_login(web_url, credentials_path, token_res).await
}

pub async fn run_login_device(web_url: &str, credentials_path: &Path) -> Result<Credentials> {
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(20))
        .build()?;
    let meta = discover_metadata(&http, web_url).await;
    let device_url = meta
        .device_authorization_endpoint
        .unwrap_or_else(|| format!("{}/api/v1/oauth/device_authorization", web_url.trim_end_matches('/')));

    let client = BasicClient::new(ClientId::new(OAUTH_CLIENT_ID.to_string()))
        .set_auth_uri(AuthUrl::new(meta.authorization_endpoint)?)
        .set_token_uri(TokenUrl::new(meta.token_endpoint)?)
        .set_device_authorization_url(DeviceAuthorizationUrl::new(device_url)?);

    let mut dev_req = client
        .exchange_device_code()
        .add_extra_param("device_name", machine_hostname());
    for scope in OAUTH_SCOPES {
        dev_req = dev_req.add_scope(Scope::new((*scope).to_string()));
    }
    let details: StandardDeviceAuthorizationResponse = dev_req
        .request_async(&http)
        .await
        .map_err(|e| anyhow::anyhow!("device authorization failed: {e}"))?;

    println!("To sign in, open this URL in a browser:");
    if let Some(complete) = details.verification_uri_complete() {
        println!("  {}", complete.secret());
    } else {
        println!("  {}", details.verification_uri().as_str());
    }
    println!("And confirm code: {}", details.user_code().secret());

    let token_res = client
        .exchange_device_access_token(&details)
        .request_async(&http, tokio::time::sleep, None)
        .await
        .map_err(|e| anyhow::anyhow!("device sign-in failed: {e}"))?;

    finish_oauth_login(web_url, credentials_path, token_res).await
}

async fn finish_oauth_login<T: TokenResponse>(
    web_url: &str,
    credentials_path: &Path,
    token_res: T,
) -> Result<Credentials> {
    let access_token = token_res.access_token().secret().to_string();
    let expires_in = token_res
        .expires_in()
        .map(|d| d.as_secs() as i64)
        .unwrap_or(3600);
    let refresh_token = token_res.refresh_token().map(|t| t.secret().to_string());

    let account = fetch_account(web_url, &access_token, credentials_path).await?;
    let creds = Credentials {
        web_url: web_url.trim_end_matches('/').to_string(),
        source: CredentialSource::OAuth,
        access_token,
        access_token_expires_at: Some(Utc::now() + ChronoDuration::seconds(expires_in)),
        refresh_token,
        account,
    };
    revoke_previous_oauth_session(credentials_path, web_url, creds.refresh_token.as_deref()).await;
    let saved = creds.clone();
    update_store(credentials_path, |store| store.put(saved))?;
    Ok(creds)
}

pub async fn run_login_with_token(web_url: &str, credentials_path: &Path) -> Result<Credentials> {
    let mut raw = String::new();
    std::io::stdin()
        .read_to_string(&mut raw)
        .context("failed to read token from stdin")?;
    let token = raw.trim().to_string();
    if token.is_empty() {
        bail!("no token provided on stdin");
    }
    let account = fetch_account(web_url, &token, credentials_path).await?;
    let creds = Credentials {
        web_url: web_url.trim_end_matches('/').to_string(),
        source: CredentialSource::Pat,
        access_token: token,
        access_token_expires_at: None,
        refresh_token: None,
        account,
    };
    revoke_previous_oauth_session(credentials_path, web_url, None).await;
    let saved = creds.clone();
    update_store(credentials_path, |store| store.put(saved))?;
    Ok(creds)
}

/// Best-effort revoke of this host's prior OAuth grant before replacing it, so re-running `aqd login` on the same
/// machine does not leave stale signed-in device entries. Other hosts' logins stay.
async fn revoke_previous_oauth_session(
    credentials_path: &Path,
    web_url: &str,
    new_refresh_token: Option<&str>,
) {
    let Ok(Some(prev)) = load_login(credentials_path, Some(web_url)) else {
        return;
    };
    if prev.source != CredentialSource::OAuth {
        return;
    }
    let Some(prev_rt) = prev
        .refresh_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return;
    };
    if new_refresh_token == Some(prev_rt) {
        return;
    }
    let Ok(http) = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
    else {
        return;
    };
    let url = format!("{}/api/v1/oauth/revoke", prev.web_url.trim_end_matches('/'));
    let _ = http
        .post(&url)
        .form(&[("token", prev_rt), ("client_id", OAUTH_CLIENT_ID)])
        .send()
        .await;
}

async fn fetch_account(
    web_url: &str,
    token: &str,
    credentials_path: &Path,
) -> Result<AccountSummary> {
    let resolved = ResolvedToken {
        web_url: web_url.trim_end_matches('/').to_string(),
        access_token: token.to_string(),
        origin: TokenOrigin::Flag,
        source: CredentialSource::Pat,
        credentials_path: credentials_path.to_path_buf(),
    };
    let platform = PlatformClient::new(resolved)?;
    platform.auth_me().await.map_err(|e| anyhow::anyhow!("{e}"))
}
