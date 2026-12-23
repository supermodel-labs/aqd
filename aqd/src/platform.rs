use std::future::Future;
use std::pin::Pin;

use anyhow::{Context, Result};
use aqd_worker::{EnrollTokenRefreshError, EnrollTokenSource};
use reqwest::StatusCode;
use serde::{Deserialize, Deserializer};

use crate::credentials::{
    ensure_fresh_access_token, AccessTokenError, AccountSummary, CredentialSource, ResolvedToken,
    TokenOrigin, OAUTH_CLIENT_ID,
};

fn deserialize_u64_from_str_or_num<'de, D>(deserializer: D) -> std::result::Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StrOrNum {
        Num(u64),
        Str(String),
    }
    match StrOrNum::deserialize(deserializer)? {
        StrOrNum::Num(n) => Ok(n),
        StrOrNum::Str(s) => s.trim().parse::<u64>().map_err(serde::de::Error::custom),
    }
}

#[derive(Debug, Clone)]
pub struct PlatformClient {
    http: reqwest::Client,
    resolved: ResolvedToken,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MintedEnrollToken {
    pub enroll_token: String,
    pub gateway_url: String,
}

#[derive(Debug, Deserialize)]
struct EnrollTokenEnvelope {
    data: MintedEnrollToken,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Environment {
    pub slug: String,
    #[serde(default)]
    pub provision_status: Option<String>,
    /// The environment's API host.
    #[serde(default, rename = "publicHostname")]
    pub public_hostname: Option<String>,
}

#[derive(Debug, Deserialize)]
struct EnvironmentsEnvelope {
    data: Vec<Environment>,
}

#[derive(Debug, Deserialize)]
struct AuthMeEnvelope {
    data: AuthMeData,
}

#[derive(Debug, Deserialize)]
struct AuthMeData {
    #[serde(deserialize_with = "deserialize_u64_from_str_or_num")]
    id: u64,
    #[serde(default)]
    email: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiErrorEnvelope {
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    code: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum PlatformError {
    #[error("Signed out (session expired or revoked), run `aqd login`")]
    SignedOut,
    #[error("Token invalid or expired")]
    InvalidPat,
    #[error("Environment not found or not yours")]
    EnvironmentNotFound,
    #[error("Token lacks required scope: {0}")]
    InsufficientScope(String),
    #[error("{0}")]
    Api(String),
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

impl PlatformClient {
    pub fn new(resolved: ResolvedToken) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(20))
            .build()?;
        Ok(Self { http, resolved })
    }

    pub fn web_url(&self) -> &str {
        self.resolved.web_url.trim_end_matches('/')
    }

    fn can_refresh(&self) -> bool {
        self.resolved.origin == TokenOrigin::CredentialsFile
            && self.resolved.source == CredentialSource::OAuth
    }

    async fn bearer(&self, force_refresh: bool) -> std::result::Result<String, PlatformError> {
        if self.can_refresh() {
            let creds = ensure_fresh_access_token(
                &self.http,
                &self.resolved.credentials_path,
                &self.resolved.web_url,
                force_refresh,
            )
            .await
            .map_err(|e| match e {
                AccessTokenError::SignedOut => PlatformError::SignedOut,
                AccessTokenError::Other(err) => PlatformError::Other(err),
            })?;
            Ok(creds.access_token)
        } else {
            Ok(self.resolved.access_token.clone())
        }
    }

    async fn send_authed<F>(
        &self,
        build: F,
    ) -> std::result::Result<reqwest::Response, PlatformError>
    where
        F: Fn(&reqwest::Client, &str) -> reqwest::RequestBuilder,
    {
        let token = self.bearer(false).await?;
        let res = build(&self.http, &token)
            .send()
            .await
            .context("request to Aquaduck platform failed")?;

        if res.status() == StatusCode::UNAUTHORIZED && self.can_refresh() {
            let refreshed = self.bearer(true).await?;
            let retry = build(&self.http, &refreshed)
                .send()
                .await
                .context("retry request to Aquaduck platform failed")?;
            return Ok(retry);
        }
        Ok(res)
    }

    fn map_error_status(&self, status: StatusCode, text: &str) -> PlatformError {
        let parsed = serde_json::from_str::<ApiErrorEnvelope>(text).ok();
        let msg = parsed
            .as_ref()
            .and_then(|p| p.error.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| text.to_string());
        let code = parsed.as_ref().and_then(|p| p.code.as_deref());

        if status == StatusCode::UNAUTHORIZED {
            return if self.can_refresh() {
                PlatformError::SignedOut
            } else {
                PlatformError::InvalidPat
            };
        }
        if status == StatusCode::FORBIDDEN && code == Some("insufficient_scope") {
            return PlatformError::InsufficientScope(msg);
        }
        PlatformError::Api(format!("platform error ({status}): {msg}"))
    }

    pub async fn auth_me(&self) -> std::result::Result<AccountSummary, PlatformError> {
        let url = format!("{}/api/v1/auth/me", self.web_url());
        let res = self
            .send_authed(|http, token| http.get(&url).bearer_auth(token))
            .await?;
        let status = res.status();
        let text = res.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(self.map_error_status(status, &text));
        }
        let body: AuthMeEnvelope =
            serde_json::from_str(&text).context("invalid JSON response from auth")?;
        Ok(AccountSummary {
            id: body.data.id,
            email: body.data.email.unwrap_or_default(),
        })
    }

    pub async fn mint_enroll_token(
        &self,
        target: &EnrollTarget,
    ) -> std::result::Result<MintedEnrollToken, PlatformError> {
        let url = format!("{}/api/v1/worker/enroll-token", self.web_url());
        let environment = target.environment.as_deref();
        let payload = target.payload();

        let res = self
            .send_authed(|http, token| http.post(&url).bearer_auth(token).json(&payload))
            .await?;
        let status = res.status();
        let text = res.text().await.unwrap_or_default();
        if !status.is_success() {
            if status == StatusCode::NOT_FOUND && environment.is_some() {
                return Err(PlatformError::EnvironmentNotFound);
            }
            return Err(self.map_error_status(status, &text));
        }
        let env_body: EnrollTokenEnvelope =
            serde_json::from_str(&text).context("invalid JSON response from enroll")?;
        Ok(env_body.data)
    }

    pub async fn list_environments(&self) -> std::result::Result<Vec<Environment>, PlatformError> {
        let url = format!("{}/api/v1/portal/environments", self.web_url());
        let res = self
            .send_authed(|http, token| http.get(&url).bearer_auth(token))
            .await?;
        let status = res.status();
        let text = res.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(self.map_error_status(status, &text));
        }
        let body: EnvironmentsEnvelope =
            serde_json::from_str(&text).context("invalid JSON response from environments")?;
        Ok(body.data)
    }

    /// GET a path on the web host with the login token; returns the body of a 2xx answer.
    pub async fn get_text(&self, path: &str, query: &[(&str, String)]) -> std::result::Result<String, PlatformError> {
        let url = format!("{}{path}", self.web_url());
        let res = self
            .send_authed(|http, token| http.get(&url).query(query).bearer_auth(token))
            .await?;
        let status = res.status();
        let text = res.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(self.map_error_status(status, &text));
        }
        Ok(text)
    }

    /// POST JSON to a path on the web host with the login token; returns the status and
    /// body. 401 and missing-scope answers become errors; other statuses are the caller's to read.
    pub async fn post_json<T: serde::Serialize + ?Sized>(
        &self,
        path: &str,
        body: &T,
    ) -> std::result::Result<(StatusCode, String), PlatformError> {
        let url = format!("{}{path}", self.web_url());
        let res = self
            .send_authed(|http, token| http.post(&url).bearer_auth(token).json(body))
            .await?;
        let status = res.status();
        let text = res.text().await.unwrap_or_default();
        if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
            return Err(self.map_error_status(status, &text));
        }
        Ok((status, text))
    }

    pub async fn revoke_token(&self, token: &str) -> Result<()> {
        let url = format!("{}/api/v1/oauth/revoke", self.web_url());
        let _ = self
            .http
            .post(&url)
            .form(&[("token", token), ("client_id", OAUTH_CLIENT_ID)])
            .send()
            .await;
        Ok(())
    }
}

/// The network targets a worker asks the web app to mint for: `public` and/or a team (by name or endpoint), or a
/// partner environment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EnrollTarget {
    pub public: bool,
    pub team: Option<String>,
    pub environment: Option<String>,
}

impl EnrollTarget {
    /// The enroll-token request body: `{ "targets": [...], "team"?, "environment"? }`.
    fn payload(&self) -> serde_json::Value {
        let mut targets = Vec::new();
        if self.public {
            targets.push("public");
        }
        if self.team.is_some() {
            targets.push("team");
        }
        if self.environment.is_some() {
            targets.push("env");
        }
        let mut body = serde_json::json!({ "targets": targets });
        if let Some(team) = &self.team {
            body["team"] = team.trim().into();
        }
        if let Some(env) = &self.environment {
            body["environment"] = env.trim().into();
        }
        body
    }
}

pub struct PlatformEnrollTokenSource {
    client: PlatformClient,
    target: EnrollTarget,
}

impl PlatformEnrollTokenSource {
    pub fn new(client: PlatformClient, target: EnrollTarget) -> Self {
        Self { client, target }
    }
}

impl EnrollTokenSource for PlatformEnrollTokenSource {
    fn fresh(
        &self,
    ) -> Pin<Box<dyn Future<Output = std::result::Result<String, EnrollTokenRefreshError>> + Send + '_>>
    {
        Box::pin(async move {
            match self
                .client
                .mint_enroll_token(&self.target)
                .await
            {
                Ok(minted) => Ok(minted.enroll_token),
                Err(PlatformError::SignedOut) => Err(EnrollTokenRefreshError::Fatal(
                    "Signed out (session expired or revoked), run `aqd login`".into(),
                )),
                Err(PlatformError::InvalidPat) => Err(EnrollTokenRefreshError::Fatal(
                    "Token invalid or expired".into(),
                )),
                Err(PlatformError::EnvironmentNotFound) => Err(EnrollTokenRefreshError::Fatal(
                    "Environment not found or not yours".into(),
                )),
                Err(PlatformError::InsufficientScope(msg)) => {
                    Err(EnrollTokenRefreshError::Fatal(format!(
                        "Token lacks required scope: {msg}"
                    )))
                }
                Err(err) => Err(EnrollTokenRefreshError::Transient(anyhow::anyhow!("{err}"))),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environments_carry_the_host_web_reports() {
        let body = r#"{"data":[
            {"id":1,"slug":"acme","provision_status":"provisioned","publicHostname":"acme.example.com"},
            {"id":2,"slug":"beta","provision_status":"pending","publicHostname":null}
        ]}"#;
        let envs: EnvironmentsEnvelope = serde_json::from_str(body).unwrap();
        assert_eq!(envs.data[0].public_hostname.as_deref(), Some("acme.example.com"));
        assert_eq!(envs.data[1].public_hostname, None);
    }

    #[test]
    fn enroll_target_payloads() {
        let public = EnrollTarget { public: true, ..Default::default() };
        assert_eq!(public.payload(), serde_json::json!({ "targets": ["public"] }));

        let both = EnrollTarget { public: true, team: Some(" acme ".into()), environment: None };
        assert_eq!(both.payload(), serde_json::json!({ "targets": ["public", "team"], "team": "acme" }));

        let env = EnrollTarget { environment: Some("acme".into()), ..Default::default() };
        assert_eq!(env.payload(), serde_json::json!({ "targets": ["env"], "environment": "acme" }));
    }
}
