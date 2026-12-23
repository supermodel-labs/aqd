use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, Duration, Utc};
use fd_lock::RwLock as FileLock;
use serde::{Deserialize, Serialize};

pub const DEFAULT_WEB_URL: &str = "https://console.aquaduck.ai";
pub const OAUTH_CLIENT_ID: &str = "aqd-cli";
const REFRESH_MARGIN_SECS: i64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CredentialSource {
    OAuth,
    Pat,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountSummary {
    pub id: u64,
    pub email: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Credentials {
    /// `api_url` in files written before one login per host.
    #[serde(alias = "api_url")]
    pub web_url: String,
    pub source: CredentialSource,
    pub access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_token_expires_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    pub account: AccountSummary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenOrigin {
    Flag,
    Env,
    CredentialsFile,
}

#[derive(Debug, Clone)]
pub struct ResolvedToken {
    pub web_url: String,
    pub access_token: String,
    pub origin: TokenOrigin,
    pub source: CredentialSource,
    pub credentials_path: PathBuf,
}

pub fn default_credentials_path() -> PathBuf {
    aqd_crypto::worker_data_dir().join("credentials.json")
}

pub fn lock_path_for(credentials_path: &Path) -> PathBuf {
    let mut name = credentials_path.as_os_str().to_os_string();
    name.push(".lock");
    PathBuf::from(name)
}

pub fn default_web_url(override_url: Option<&str>) -> String {
    if let Some(u) = override_url.map(str::trim).filter(|s| !s.is_empty()) {
        return u.trim_end_matches('/').to_string();
    }
    if let Ok(u) = std::env::var("AQD_WEB_URL") {
        let u = u.trim();
        if !u.is_empty() {
            return u.trim_end_matches('/').to_string();
        }
    }
    DEFAULT_WEB_URL.to_string()
}

/// Every saved login, one per web host, in `credentials.json` (0600).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialStore {
    /// Host of the most recent `aqd login`: the login used when no `--web-url` / `AQD_WEB_URL` names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current: Option<String>,
    /// Keyed by [`host_key`] of the login's web URL.
    #[serde(default)]
    pub logins: std::collections::BTreeMap<String, Credentials>,
}

impl CredentialStore {
    /// The login for `web_url`, or with none given, the current login (or the only one).
    pub fn select(&self, web_url: Option<&str>) -> Option<&Credentials> {
        match web_url.map(str::trim).filter(|s| !s.is_empty()) {
            Some(url) => self.logins.get(&host_key(url)),
            None => self
                .current
                .as_ref()
                .and_then(|k| self.logins.get(k))
                .or_else(|| (self.logins.len() == 1).then(|| self.logins.values().next()).flatten()),
        }
    }

    /// Save `creds` as its host's login and make that host current.
    pub fn put(&mut self, creds: Credentials) {
        let key = host_key(&creds.web_url);
        self.logins.insert(key.clone(), creds);
        self.current = Some(key);
    }

    pub fn remove(&mut self, web_url: &str) -> Option<Credentials> {
        let key = host_key(web_url);
        if self.current.as_deref() == Some(key.as_str()) {
            self.current = None;
        }
        self.logins.remove(&key)
    }
}

/// A web URL reduced to what identifies the host: lowercase scheme, host and port, no path or trailing slash.
pub fn host_key(web_url: &str) -> String {
    let trimmed = web_url.trim().trim_end_matches('/');
    match url::Url::parse(trimmed) {
        Ok(u) if u.has_host() => u.origin().ascii_serialization(),
        _ => trimmed.to_ascii_lowercase(),
    }
}

/// "Not logged in" with the command that fixes it.
pub fn not_logged_in(web_url: Option<&str>) -> String {
    match web_url.map(str::trim).filter(|s| !s.is_empty()) {
        Some(url) => format!(
            "Not logged in to {}. Run `aqd login --web-url {}`",
            host_key(url),
            host_key(url)
        ),
        None => "Not logged in. Run `aqd login`".to_string(),
    }
}

pub fn load_store(path: &Path) -> Result<CredentialStore> {
    match fs::read_to_string(path) {
        Ok(text) => {
            serde_json::from_str(&text).with_context(|| format!("failed to parse {}", path.display()))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(CredentialStore::default()),
        Err(err) => Err(err).with_context(|| format!("failed to read {}", path.display())),
    }
}

pub fn save_store(path: &Path, store: &CredentialStore) -> Result<()> {
    if store.logins.is_empty() {
        return match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err).with_context(|| format!("failed to remove {}", path.display())),
        };
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let json = serde_json::to_vec_pretty(store)?;

    let mut file = {
        let mut opts = OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&tmp_path)
            .with_context(|| format!("failed to create {}", tmp_path.display()))?
    };
    file.write_all(&json)?;
    file.sync_all()?;
    drop(file);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))?;
    }

    fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to replace {}", path.display()))?;
    Ok(())
}

/// Read, change and write the store under the credentials lock, so two aqd processes (a login and a worker's
/// token refresh) never drop each other's logins.
pub fn update_store<T>(path: &Path, change: impl FnOnce(&mut CredentialStore) -> T) -> Result<T> {
    let _guard_file = lock_file(path)?;
    let mut lock = FileLock::new(_guard_file);
    let _guard = lock.write().context("failed to acquire credentials lock")?;
    let mut store = load_store(path)?;
    let out = change(&mut store);
    save_store(path, &store)?;
    Ok(out)
}

fn lock_file(path: &Path) -> Result<fs::File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let lock_path = lock_path_for(path);
    OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("failed to open lock {}", lock_path.display()))
}

/// The saved login for `web_url` (or the current one).
pub fn load_login(path: &Path, web_url: Option<&str>) -> Result<Option<Credentials>> {
    Ok(load_store(path)?.select(web_url).cloned())
}

/// Resolve an access token in precedence order: `--token` flag -> `AQD_TOKEN` env -> the saved login.
///
/// `web_url` is `--web-url` / `AQD_WEB_URL`. With a saved login it picks that host's login; a host with no login
/// gives `None`, so a token saved for one host is never sent to another.
pub fn resolve_token(
    flag_token: Option<&str>,
    web_url: Option<&str>,
    credentials_path: &Path,
) -> Result<Option<ResolvedToken>> {
    if let Some(raw) = flag_token.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(Some(ResolvedToken {
            web_url: default_web_url(web_url),
            access_token: raw.to_string(),
            origin: TokenOrigin::Flag,
            source: CredentialSource::Pat,
            credentials_path: credentials_path.to_path_buf(),
        }));
    }
    if let Ok(env_val) = std::env::var("AQD_TOKEN") {
        let raw = env_val.trim();
        if !raw.is_empty() {
            return Ok(Some(ResolvedToken {
                web_url: default_web_url(web_url),
                access_token: raw.to_string(),
                origin: TokenOrigin::Env,
                source: CredentialSource::Pat,
                credentials_path: credentials_path.to_path_buf(),
            }));
        }
    }
    let Some(creds) = load_login(credentials_path, web_url)? else {
        return Ok(None);
    };
    Ok(Some(ResolvedToken {
        web_url: creds.web_url.trim_end_matches('/').to_string(),
        access_token: creds.access_token,
        origin: TokenOrigin::CredentialsFile,
        source: creds.source,
        credentials_path: credentials_path.to_path_buf(),
    }))
}

#[derive(Debug, Deserialize)]
struct RefreshTokenResponse {
    access_token: String,
    #[serde(default = "default_expires_in")]
    expires_in: i64,
    #[serde(default)]
    refresh_token: Option<String>,
}

fn default_expires_in() -> i64 {
    3600
}

#[derive(Debug, Deserialize)]
struct OAuthErrorResponse {
    error: String,
    #[serde(default)]
    error_description: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum AccessTokenError {
    #[error("Signed out (session expired or revoked), run `aqd login`")]
    SignedOut,
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

fn needs_refresh(creds: &Credentials, force: bool, now: DateTime<Utc>) -> bool {
    if creds.source != CredentialSource::OAuth || creds.refresh_token.is_none() {
        return false;
    }
    if force {
        return true;
    }
    match creds.access_token_expires_at {
        Some(exp) => exp <= now + Duration::seconds(REFRESH_MARGIN_SECS),
        None => false,
    }
}

/// Return a valid access token for a saved OAuth login, refreshing under an exclusive file lock
/// when expiring within 60 seconds (or when `force` is true after a 401).
pub async fn ensure_fresh_access_token(
    client: &reqwest::Client,
    credentials_path: &Path,
    web_url: &str,
    force: bool,
) -> std::result::Result<Credentials, AccessTokenError> {
    let creds = load_login(credentials_path, Some(web_url))
        .map_err(AccessTokenError::Other)?
        .ok_or(AccessTokenError::SignedOut)?;

    if !needs_refresh(&creds, force, Utc::now()) {
        return Ok(creds);
    }

    let lock_file = lock_file(credentials_path).map_err(AccessTokenError::Other)?;
    let mut lock = FileLock::new(lock_file);
    let _guard = lock
        .write()
        .context("failed to acquire credentials lock")
        .map_err(AccessTokenError::Other)?;

    // Re-read inside the lock: another aqd process may have already refreshed.
    let mut store = load_store(credentials_path).map_err(AccessTokenError::Other)?;
    let latest = store.select(Some(web_url)).cloned().ok_or(AccessTokenError::SignedOut)?;

    if !needs_refresh(&latest, false, Utc::now()) && (!force || latest.access_token != creds.access_token)
    {
        return Ok(latest);
    }

    let Some(refresh_token) = latest.refresh_token.as_deref() else {
        return Ok(latest);
    };

    let token_url = format!(
        "{}/api/v1/oauth/token",
        latest.web_url.trim_end_matches('/')
    );
    let res = client
        .post(&token_url)
        .form(&[
            ("grant_type", "refresh_token"),
            ("client_id", OAUTH_CLIENT_ID),
            ("refresh_token", refresh_token),
        ])
        .send()
        .await
        .context("failed to contact token endpoint for refresh")
        .map_err(AccessTokenError::Other)?;

    if !res.status().is_success() {
        let status = res.status();
        let text = res.text().await.unwrap_or_default();
        if let Ok(err_body) = serde_json::from_str::<OAuthErrorResponse>(&text) {
            if err_body.error == "invalid_grant" {
                return Err(AccessTokenError::SignedOut);
            }
            return Err(AccessTokenError::Other(anyhow::anyhow!(
                "token refresh failed ({status}): {} {}",
                err_body.error,
                err_body.error_description.unwrap_or_default()
            )));
        }
        return Err(AccessTokenError::Other(anyhow::anyhow!(
            "token refresh failed ({status}): {text}"
        )));
    }

    let body: RefreshTokenResponse = res
        .json()
        .await
        .context("invalid JSON from token refresh")
        .map_err(AccessTokenError::Other)?;

    let mut updated = latest;
    updated.access_token = body.access_token;
    updated.access_token_expires_at = Some(Utc::now() + Duration::seconds(body.expires_in));
    if let Some(next_rt) = body.refresh_token {
        updated.refresh_token = Some(next_rt);
    }
    // Only this host's login changes; `current` stays as it was.
    store.logins.insert(host_key(web_url), updated.clone());
    save_store(credentials_path, &store).map_err(AccessTokenError::Other)?;
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_creds() -> Credentials {
        Credentials {
            web_url: "https://example.com".into(),
            source: CredentialSource::OAuth,
            access_token: "access-token-1".into(),
            access_token_expires_at: Some(Utc::now() + Duration::hours(1)),
            refresh_token: Some("refresh-token-1".into()),
            account: AccountSummary {
                id: 7,
                email: "alice@example.com".into(),
            },
        }
    }

    fn creds_for(web_url: &str, token: &str) -> Credentials {
        Credentials { web_url: web_url.into(), access_token: token.into(), ..sample_creds() }
    }

    fn temp_path(tag: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("aqd-creds-{tag}-{}", uuid::Uuid::new_v4()));
        let path = dir.join("credentials.json");
        (dir, path)
    }

    #[test]
    fn store_roundtrip_permissions_and_empty_store_removes_file() {
        let (dir, path) = temp_path("roundtrip");
        let creds = sample_creds();
        let saved = creds.clone();
        update_store(&path, |s| s.put(saved)).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        assert_eq!(load_login(&path, None).unwrap(), Some(creds));

        update_store(&path, |s| s.remove("https://example.com/")).unwrap();
        assert!(!path.exists());
        assert!(load_login(&path, None).unwrap().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_login_per_host_and_the_latest_login_is_current() {
        let (dir, path) = temp_path("hosts");
        update_store(&path, |s| s.put(creds_for("https://example.com", "access-token-first"))).unwrap();
        update_store(&path, |s| s.put(creds_for("https://second.example.com", "access-token-second"))).unwrap();

        let store = load_store(&path).unwrap();
        assert_eq!(store.logins.len(), 2);
        assert_eq!(store.select(None).unwrap().access_token, "access-token-second");
        assert_eq!(store.select(Some("https://EXAMPLE.com/")).unwrap().access_token, "access-token-first");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_host_without_a_login_never_gets_another_hosts_token() {
        let (dir, path) = temp_path("mismatch");
        update_store(&path, |s| s.put(creds_for("https://example.com", "access-token-first"))).unwrap();
        if std::env::var("AQD_TOKEN").is_err() {
            assert!(resolve_token(None, Some("http://localhost:3000"), &path).unwrap().is_none());
            let r = resolve_token(None, None, &path).unwrap().unwrap();
            assert_eq!((r.web_url.as_str(), r.access_token.as_str()), ("https://example.com", "access-token-first"));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn logging_out_of_the_current_host_falls_back_to_the_only_other_login() {
        let mut store = CredentialStore::default();
        store.put(creds_for("https://example.com", "a"));
        store.put(creds_for("https://second.example.com", "b"));
        store.remove("https://second.example.com");
        assert_eq!(store.current, None);
        assert_eq!(store.select(None).unwrap().access_token, "a");
        store.put(creds_for("http://localhost:3000", "c"));
        store.remove("http://localhost:3000");
        store.put(creds_for("https://second.example.com", "b"));
        store.remove("https://second.example.com");
        assert_eq!(store.select(None).unwrap().access_token, "a");
    }

    #[test]
    fn host_key_keeps_scheme_host_and_port_only() {
        assert_eq!(host_key("https://Second.Example.com/"), "https://second.example.com");
        assert_eq!(host_key("http://localhost:3000/"), "http://localhost:3000");
        assert_eq!(host_key("https://example.com:443"), "https://example.com");
    }

    #[test]
    fn resolve_token_precedence_flag_over_file() {
        let (dir, path) = temp_path("prec");
        update_store(&path, |s| s.put(sample_creds())).unwrap();

        let from_flag = resolve_token(Some("token-from-flag"), None, &path).unwrap().unwrap();
        assert_eq!(from_flag.origin, TokenOrigin::Flag);
        assert_eq!(from_flag.access_token, "token-from-flag");

        if std::env::var("AQD_TOKEN").is_err() {
            let from_file = resolve_token(None, None, &path).unwrap().unwrap();
            assert_eq!(from_file.origin, TokenOrigin::CredentialsFile);
            assert_eq!(from_file.access_token, "access-token-1");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
