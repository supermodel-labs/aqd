//! Cryptographic signing, enrollment, and node-bound identity for aqd.

pub mod paths;

pub use paths::{worker_data_dir, worker_identity_path, worker_models_dir, WORKER_DIR_NAME};

use std::path::Path;
use std::time::Duration;

use aqd_proto::{JobEnvelope, PlanKind, StageAssignment, WireEdge, WorkerHeartbeat, WorkerTask};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use chrono::{DateTime, Utc};
use ed25519_dalek::{Signer, SigningKey, Verifier, VerifyingKey};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum CryptoError {
    #[error("invalid signature")]
    InvalidSignature,
    #[error("envelope expired")]
    Expired,
    #[error("enrollment token revoked or rotated")]
    Revoked,
    #[error("wrong network")]
    WrongNetwork,
    #[error("wrong worker")]
    WrongWorker,
    #[error("decode error: {0}")]
    Decode(String),
}

#[derive(Clone)]
pub struct GatewayKeys {
    pub key_id: String,
    signing_key: SigningKey,
}

impl GatewayKeys {
    pub fn generate() -> Self {
        let signing_key = SigningKey::generate(&mut OsRng);
        Self::from_signing_key(signing_key)
    }

    pub fn from_signing_key(signing_key: SigningKey) -> Self {
        let key_id = hex::encode(signing_key.verifying_key().as_bytes());
        Self {
            key_id,
            signing_key,
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), CryptoError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| CryptoError::Decode(e.to_string()))?;
            }
        }
        let stored = StoredGatewaySigningKey {
            secret_key: B64.encode(self.signing_key.to_bytes()),
        };
        let text = serde_json::to_string_pretty(&stored)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        write_private(path, &text)
    }

    pub fn load(path: &Path) -> Result<Self, CryptoError> {
        let text = std::fs::read_to_string(path).map_err(|e| CryptoError::Decode(e.to_string()))?;
        let stored: StoredGatewaySigningKey =
            serde_json::from_str(&text).map_err(|e| CryptoError::Decode(e.to_string()))?;
        let bytes = B64
            .decode(stored.secret_key)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let arr: [u8; 32] = bytes
            .try_into()
            .map_err(|_| CryptoError::Decode("gateway secret key must be 32 bytes".into()))?;
        Ok(Self::from_signing_key(SigningKey::from_bytes(&arr)))
    }

    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Sign arbitrary bytes (e.g. accounting attribution payloads).
    pub fn sign_bytes(&self, message: &[u8]) -> String {
        let sig = self.signing_key.sign(message);
        B64.encode(sig.to_bytes())
    }

    pub fn sign_envelope(&self, mut envelope: JobEnvelope) -> JobEnvelope {
        envelope.gateway_key_id = self.key_id.clone();
        envelope.signature = String::new();
        let payload = canonical_envelope_bytes(&envelope);
        let sig = self.signing_key.sign(&payload);
        envelope.signature = B64.encode(sig.to_bytes());
        envelope
    }

    pub fn sign_worker_task(&self, mut task: WorkerTask) -> WorkerTask {
        task.signature = String::new();
        let payload = canonical_worker_task_bytes(&task);
        let sig = self.signing_key.sign(&payload);
        task.signature = B64.encode(sig.to_bytes());
        task
    }

    pub fn verify_worker_task(
        &self,
        task: &WorkerTask,
        network_id: Uuid,
    ) -> Result<(), CryptoError> {
        verify_envelope_with_key(&task.envelope, network_id, &self.verifying_key())?;
        let mut unsigned = task.clone();
        unsigned.signature = String::new();
        let payload = canonical_worker_task_bytes(&unsigned);
        let sig_bytes = B64
            .decode(&task.signature)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        self.verifying_key()
            .verify(&payload, &sig)
            .map_err(|_| CryptoError::InvalidSignature)
    }

    pub fn verify_envelope(
        &self,
        envelope: &JobEnvelope,
        network_id: Uuid,
    ) -> Result<(), CryptoError> {
        if envelope.network_id != network_id {
            return Err(CryptoError::WrongNetwork);
        }
        if envelope.expires_at < Utc::now() {
            return Err(CryptoError::Expired);
        }
        let mut unsigned = envelope.clone();
        unsigned.signature = String::new();
        let payload = canonical_envelope_bytes(&unsigned);
        let sig_bytes = B64
            .decode(&envelope.signature)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        self.verifying_key()
            .verify(&payload, &sig)
            .map_err(|_| CryptoError::InvalidSignature)
    }

    pub fn mint_wire_auth(&self, payload: &WireAuthPayload) -> String {
        let bytes = serde_json::to_vec(payload).expect("serialize wire auth");
        let sig = self.signing_key.sign(&bytes);
        format!("{}.{}", B64.encode(bytes), B64.encode(sig.to_bytes()))
    }

    pub fn verify_wire_auth(&self, token: &str) -> Result<WireAuthPayload, CryptoError> {
        let (payload_b64, sig_b64) = token
            .split_once('.')
            .ok_or_else(|| CryptoError::Decode("malformed wire auth".into()))?;
        let payload_bytes = B64
            .decode(payload_b64)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let sig_bytes = B64
            .decode(sig_b64)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        self.verifying_key()
            .verify(&payload_bytes, &sig)
            .map_err(|_| CryptoError::InvalidSignature)?;
        let payload: WireAuthPayload = serde_json::from_slice(&payload_bytes)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        if payload.expires_at < Utc::now() {
            return Err(CryptoError::Expired);
        }
        Ok(payload)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireAuthPayload {
    pub job_id: Uuid,
    pub from_stage: u32,
    pub to_stage: u32,
    pub sender_worker_id: Uuid,
    pub receiver_worker_id: Uuid,
    pub expires_at: DateTime<Utc>,
}

impl WireAuthPayload {
    pub fn new(
        job_id: Uuid,
        from_stage: u32,
        to_stage: u32,
        sender_worker_id: Uuid,
        receiver_worker_id: Uuid,
        ttl: Duration,
    ) -> Self {
        Self {
            job_id,
            from_stage,
            to_stage,
            sender_worker_id,
            receiver_worker_id,
            expires_at: Utc::now()
                + chrono::Duration::from_std(ttl).unwrap_or(chrono::Duration::minutes(5)),
        }
    }
}

pub fn build_wire_edge(
    keys: &GatewayKeys,
    job_id: Uuid,
    from_stage: u32,
    to_stage: u32,
    sender_worker_id: Uuid,
    receiver_worker_id: Uuid,
    sender_iroh_id: &str,
    receiver_iroh_id: &str,
    ttl: Duration,
) -> WireEdge {
    let auth = keys.mint_wire_auth(&WireAuthPayload::new(
        job_id,
        from_stage,
        to_stage,
        sender_worker_id,
        receiver_worker_id,
        ttl,
    ));
    WireEdge {
        from_stage,
        to_stage,
        sender_worker_id,
        receiver_worker_id,
        sender_iroh_id: sender_iroh_id.to_string(),
        receiver_iroh_id: receiver_iroh_id.to_string(),
        wire_auth: auth,
    }
}

#[derive(Clone)]
pub struct WorkerKeys {
    signing_key: SigningKey,
}

impl WorkerKeys {
    pub fn generate() -> Self {
        Self {
            signing_key: SigningKey::generate(&mut OsRng),
        }
    }

    pub fn from_signing_key(signing_key: SigningKey) -> Self {
        Self { signing_key }
    }

    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    pub fn public_key_b64(&self) -> String {
        B64.encode(self.verifying_key().as_bytes())
    }

    pub fn worker_id(&self) -> Uuid {
        worker_id_from_public_key(&self.verifying_key())
    }

    pub fn sign_weight_challenge_response(
        &self,
        mut response: aqd_proto::WeightChallengeResponse,
    ) -> aqd_proto::WeightChallengeResponse {
        response.signature = String::new();
        let payload = canonical_weight_challenge_response_bytes(&response);
        let sig = self.signing_key.sign(&payload);
        response.signature = B64.encode(sig.to_bytes());
        response
    }

    pub fn sign_model_manifest(
        &self,
        mut announce: aqd_proto::ModelManifestAnnounce,
    ) -> aqd_proto::ModelManifestAnnounce {
        announce.signature = String::new();
        let payload = serde_json::to_vec(&announce).unwrap_or_default();
        let sig = self.signing_key.sign(&payload);
        announce.signature = B64.encode(sig.to_bytes());
        announce
    }

    pub fn sign_heartbeat(&self, mut hb: WorkerHeartbeat) -> WorkerHeartbeat {
        hb.signature = String::new();
        let payload = canonical_heartbeat_bytes(&hb);
        let sig = self.signing_key.sign(&payload);
        hb.signature = B64.encode(sig.to_bytes());
        hb
    }

    pub fn save(&self, path: &Path) -> Result<(), CryptoError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| CryptoError::Decode(e.to_string()))?;
            }
        }
        let stored = StoredWorkerIdentity {
            secret_key: B64.encode(self.signing_key.to_bytes()),
        };
        let text = serde_json::to_string_pretty(&stored)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        write_private(path, &text)
    }

    pub fn load(path: &Path) -> Result<Self, CryptoError> {
        let text = std::fs::read_to_string(path).map_err(|e| CryptoError::Decode(e.to_string()))?;
        let stored: StoredWorkerIdentity =
            serde_json::from_str(&text).map_err(|e| CryptoError::Decode(e.to_string()))?;
        let bytes = B64
            .decode(stored.secret_key)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let arr: [u8; 32] = bytes
            .try_into()
            .map_err(|_| CryptoError::Decode("worker secret key must be 32 bytes".into()))?;
        Ok(Self::from_signing_key(SigningKey::from_bytes(&arr)))
    }

    pub fn load_or_generate(path: Option<&Path>) -> Result<Self, CryptoError> {
        if let Some(path) = path {
            if path.is_file() {
                return Self::load(path);
            }
            let keys = Self::generate();
            keys.save(path)?;
            return Ok(keys);
        }
        Ok(Self::generate())
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredWorkerIdentity {
    secret_key: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredGatewaySigningKey {
    secret_key: String,
}

/// Persisted gateway identity: stable network id, signing keys, enrollment epoch for token rotation.
#[derive(Clone)]
pub struct GatewayIdentity {
    pub network_id: Uuid,
    pub enrollment_epoch: u64,
    keys: GatewayKeys,
}

impl std::fmt::Debug for GatewayIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatewayIdentity")
            .field("network_id", &self.network_id)
            .field("enrollment_epoch", &self.enrollment_epoch)
            .field("key_id", &self.keys.key_id)
            .finish()
    }
}

impl GatewayIdentity {
    /// Load from disk or create a new identity file at `path`.
    pub fn load_or_create(
        path: &Path,
        network_id_override: Option<Uuid>,
    ) -> Result<Self, CryptoError> {
        if path.is_file() {
            let text =
                std::fs::read_to_string(path).map_err(|e| CryptoError::Decode(e.to_string()))?;
            let stored: StoredGatewayIdentity =
                serde_json::from_str(&text).map_err(|e| CryptoError::Decode(e.to_string()))?;
            let keys = GatewayKeys::load(&path.with_extension("key"))?;
            return Ok(Self {
                network_id: stored.network_id,
                enrollment_epoch: stored.enrollment_epoch,
                keys,
            });
        }

        let network_id = network_id_override.unwrap_or_else(Uuid::new_v4);
        let keys = GatewayKeys::generate();
        let identity = Self {
            network_id,
            enrollment_epoch: 1,
            keys,
        };
        identity.save(path)?;
        Ok(identity)
    }

    pub fn save(&self, path: &Path) -> Result<(), CryptoError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| CryptoError::Decode(e.to_string()))?;
            }
        }
        self.keys.save(&path.with_extension("key"))?;
        let stored = StoredGatewayIdentity {
            network_id: self.network_id,
            enrollment_epoch: self.enrollment_epoch,
        };
        let text = serde_json::to_string_pretty(&stored)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        write_private(path, &text)
    }

    pub fn keys(&self) -> &GatewayKeys {
        &self.keys
    }

    /// Invalidate all outstanding enrollment tokens; already-enrolled workers keep running.
    pub fn rotate_enrollment(&mut self) -> u64 {
        self.enrollment_epoch = self.enrollment_epoch.saturating_add(1);
        self.enrollment_epoch
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredGatewayIdentity {
    network_id: Uuid,
    enrollment_epoch: u64,
}

pub fn worker_id_from_public_key(key: &VerifyingKey) -> Uuid {
    let hash = Sha256::digest(key.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&hash[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Uuid::from_bytes(bytes)
}

/// Verify a worker's manifest announcement: signed by the key it carries, and that key is the worker's identity.
pub fn verify_worker_model_manifest(
    announce: &aqd_proto::ModelManifestAnnounce,
    network_id: Uuid,
) -> Result<(), CryptoError> {
    if announce.network_id != network_id {
        return Err(CryptoError::WrongNetwork);
    }
    let key = decode_public_key(&announce.worker_public_key)?;
    if worker_id_from_public_key(&key) != announce.worker_id {
        return Err(CryptoError::WrongWorker);
    }
    let mut unsigned = announce.clone();
    unsigned.signature = String::new();
    let payload = serde_json::to_vec(&unsigned).unwrap_or_default();
    let sig_bytes = B64
        .decode(&announce.signature)
        .map_err(|e| CryptoError::Decode(e.to_string()))?;
    let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
        .map_err(|e| CryptoError::Decode(e.to_string()))?;
    key.verify(&payload, &sig)
        .map_err(|_| CryptoError::InvalidSignature)
}

pub fn verify_worker_heartbeat(hb: &WorkerHeartbeat, network_id: Uuid) -> Result<(), CryptoError> {
    if hb.network_id != network_id {
        return Err(CryptoError::WrongNetwork);
    }
    if worker_id_from_public_key(&decode_public_key(&hb.worker_public_key)?) != hb.worker_id {
        return Err(CryptoError::WrongWorker);
    }
    let key = decode_public_key(&hb.worker_public_key)?;
    let mut unsigned = hb.clone();
    unsigned.signature = String::new();
    let payload = canonical_heartbeat_bytes(&unsigned);
    let sig_bytes = B64
        .decode(&hb.signature)
        .map_err(|e| CryptoError::Decode(e.to_string()))?;
    let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
        .map_err(|e| CryptoError::Decode(e.to_string()))?;
    key.verify(&payload, &sig)
        .map_err(|_| CryptoError::InvalidSignature)
}

pub fn decode_public_key(b64: &str) -> Result<VerifyingKey, CryptoError> {
    let bytes = B64
        .decode(b64)
        .map_err(|e| CryptoError::Decode(e.to_string()))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| CryptoError::Decode("public key must be 32 bytes".into()))?;
    VerifyingKey::from_bytes(&arr).map_err(|e| CryptoError::Decode(e.to_string()))
}

pub fn hash_prompt(messages: &[aqd_proto::ChatMessage]) -> String {
    let json = serde_json::to_string(messages).unwrap_or_default();
    hex::encode(Sha256::digest(json.as_bytes()))
}

/// Hash of all messages except the last turn (for prefix KV cache keys).
pub fn hash_messages_prefix(messages: &[aqd_proto::ChatMessage]) -> String {
    if messages.len() <= 1 {
        return String::new();
    }
    hash_prompt(&messages[..messages.len() - 1])
}

pub fn build_envelope(
    keys: &GatewayKeys,
    network_id: Uuid,
    model_id: &str,
    prompt_hash: String,
    max_tokens: u32,
    stages: Vec<StageAssignment>,
    plan_kind: PlanKind,
    ttl: Duration,
) -> JobEnvelope {
    let now = Utc::now();
    let envelope = JobEnvelope {
        protocol_version: aqd_proto::PROTOCOL_VERSION,
        job_id: Uuid::new_v4(),
        network_id,
        model_id: model_id.to_string(),
        plan_kind,
        stages,
        prompt_hash,
        max_tokens,
        created_at: now,
        expires_at: now + chrono::Duration::from_std(ttl).unwrap_or(chrono::Duration::minutes(5)),
        gateway_key_id: keys.key_id.clone(),
        signature: String::new(),
    };
    keys.sign_envelope(envelope)
}

fn canonical_envelope_bytes(envelope: &JobEnvelope) -> Vec<u8> {
    serde_json::to_vec(envelope).unwrap_or_default()
}

fn canonical_worker_task_bytes(task: &WorkerTask) -> Vec<u8> {
    serde_json::to_vec(task).unwrap_or_default()
}

fn canonical_heartbeat_bytes(hb: &WorkerHeartbeat) -> Vec<u8> {
    serde_json::to_vec(hb).unwrap_or_default()
}

/// The bytes a worker signs when answering a weight challenge (`signature` empty); hubs verify against them.
pub fn canonical_weight_challenge_response_bytes(
    response: &aqd_proto::WeightChallengeResponse,
) -> Vec<u8> {
    serde_json::to_vec(response).unwrap_or_default()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrollmentTokenPayload {
    pub network_id: Uuid,
    /// Must match the gateway's current epoch (bump via rotate-enrollment).
    #[serde(default)]
    pub enrollment_epoch: u64,
    /// Whatever the hub that minted the token wants to know about this worker later (a hosted hub: the account,
    /// worker pools). Stored with the worker's registration and handed back to the hub's hooks; the
    /// gateway never reads it. `null` for a token with no claims (a LAN).
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub claims: serde_json::Value,
    pub issued_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    pub nonce: Uuid,
}

#[derive(Clone)]
pub struct EnrollmentIssuer {
    signing_key: SigningKey,
}

impl EnrollmentIssuer {
    pub fn from_gateway(keys: &GatewayKeys) -> Self {
        Self {
            signing_key: keys.signing_key.clone(),
        }
    }

    /// Enroll token with no hub claims.
    pub fn mint(&self, network_id: Uuid, enrollment_epoch: u64, ttl: Duration) -> String {
        self.mint_token(network_id, enrollment_epoch, serde_json::Value::Null, ttl)
    }

    /// Enroll token carrying the hub's own `claims` (see [`EnrollmentTokenPayload::claims`]).
    pub fn mint_token(
        &self,
        network_id: Uuid,
        enrollment_epoch: u64,
        claims: serde_json::Value,
        ttl: Duration,
    ) -> String {
        let now = Utc::now();
        let payload = EnrollmentTokenPayload {
            network_id,
            enrollment_epoch,
            claims,
            issued_at: now,
            expires_at: now
                + chrono::Duration::from_std(ttl).unwrap_or(chrono::Duration::hours(24)),
            nonce: Uuid::new_v4(),
        };
        let bytes = serde_json::to_vec(&payload).expect("serialize enrollment");
        let sig = self.signing_key.sign(&bytes);
        format!("{}.{}", B64.encode(bytes), B64.encode(sig.to_bytes()))
    }

    pub fn verify(
        &self,
        token: &str,
        network_id: Uuid,
        enrollment_epoch: u64,
    ) -> Result<EnrollmentTokenPayload, CryptoError> {
        let (payload_b64, sig_b64) = token
            .split_once('.')
            .ok_or_else(|| CryptoError::Decode("malformed token".into()))?;
        let payload_bytes = B64
            .decode(payload_b64)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let sig_bytes = B64
            .decode(sig_b64)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        self.signing_key
            .verifying_key()
            .verify(&payload_bytes, &sig)
            .map_err(|_| CryptoError::InvalidSignature)?;
        let payload: EnrollmentTokenPayload = serde_json::from_slice(&payload_bytes)
            .map_err(|e| CryptoError::Decode(e.to_string()))?;
        if payload.expires_at < Utc::now() {
            return Err(CryptoError::Expired);
        }
        if payload.network_id != network_id {
            return Err(CryptoError::WrongNetwork);
        }
        if payload.enrollment_epoch != enrollment_epoch {
            return Err(CryptoError::Revoked);
        }
        Ok(payload)
    }
}

pub fn verify_envelope_with_key(
    envelope: &JobEnvelope,
    network_id: Uuid,
    key: &VerifyingKey,
) -> Result<(), CryptoError> {
    if envelope.network_id != network_id {
        return Err(CryptoError::WrongNetwork);
    }
    if envelope.expires_at < Utc::now() {
        return Err(CryptoError::Expired);
    }
    let mut unsigned = envelope.clone();
    unsigned.signature = String::new();
    let payload = canonical_envelope_bytes(&unsigned);
    let sig_bytes = B64
        .decode(&envelope.signature)
        .map_err(|e| CryptoError::Decode(e.to_string()))?;
    let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
        .map_err(|e| CryptoError::Decode(e.to_string()))?;
    key.verify(&payload, &sig)
        .map_err(|_| CryptoError::InvalidSignature)
}

pub fn task_assigned_to_worker(task: &WorkerTask, worker_id: Uuid) -> bool {
    task.envelope
        .stages
        .get(task.stage_index as usize)
        .map(|s| s.worker_id == worker_id)
        .unwrap_or(false)
}


/// Write a file only its owner can read (0600 on Unix): these hold private signing keys.
fn write_private(path: &Path, text: &str) -> Result<(), CryptoError> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        opts.mode(0o600);
        // An existing file keeps its old mode on open; tighten it too.
        if path.exists() {
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
    }
    opts.open(path)
        .and_then(|mut f| f.write_all(text.as_bytes()))
        .map_err(|e| CryptoError::Decode(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn private_keys_are_saved_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("aqd-keys-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let worker = dir.join("worker.identity");
        // An existing world-readable file is tightened too.
        std::fs::write(&worker, "old").unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o644)).unwrap();
        WorkerKeys::generate().save(&worker).unwrap();
        let gateway = dir.join("gateway.key");
        GatewayKeys::generate().save(&gateway).unwrap();
        for path in [&worker, &gateway] {
            let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "{}", path.display());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    use aqd_proto::{ChatMessage, ModelInventoryEntry};
    use chrono::Utc;

    #[test]
    fn model_manifest_announce_verifies_and_rejects_tampering() {
        let keys = WorkerKeys::generate();
        let network_id = Uuid::new_v4();
        let signed = keys.sign_model_manifest(aqd_proto::ModelManifestAnnounce {
            worker_id: keys.worker_id(),
            network_id,
            worker_public_key: keys.public_key_b64(),
            model_id: "m".into(),
            manifest_json: Some("{\"n_layers\":28}".into()),
            missing_reason: None,
            signature: String::new(),
        });
        verify_worker_model_manifest(&signed, network_id).unwrap();
        assert!(verify_worker_model_manifest(&signed, Uuid::new_v4()).is_err());
        let mut tampered = signed.clone();
        tampered.manifest_json = Some("{\"n_layers\":2}".into());
        assert!(verify_worker_model_manifest(&tampered, network_id).is_err());
        // Another worker's key cannot vouch for this worker id.
        let mut swapped = signed.clone();
        swapped.worker_public_key = WorkerKeys::generate().public_key_b64();
        assert!(verify_worker_model_manifest(&swapped, network_id).is_err());
    }

    #[test]
    fn sign_and_verify_roundtrip() {
        let keys = GatewayKeys::generate();
        let network_id = Uuid::new_v4();
        let hash = hash_prompt(&[ChatMessage::user_text("hello")]);
        let envelope = build_envelope(
            &keys,
            network_id,
            "test-model",
            hash,
            64,
            vec![StageAssignment {
                worker_id: Uuid::new_v4(),
                layer_start: 0,
                layer_end: 31,
                expert_start: None,
                expert_end: None,
            }],
            PlanKind::SingleNode,
            Duration::from_secs(300),
        );
        keys.verify_envelope(&envelope, network_id).unwrap();
    }

    #[test]
    fn worker_task_sign_and_verify() {
        let keys = GatewayKeys::generate();
        let network_id = Uuid::new_v4();
        let worker_id = Uuid::new_v4();
        let envelope = build_envelope(
            &keys,
            network_id,
            "test-model",
            "abc".into(),
            64,
            vec![StageAssignment {
                worker_id,
                layer_start: 0,
                layer_end: 11,
                expert_start: None,
                expert_end: None,
            }],
            PlanKind::LayerSplit,
            Duration::from_secs(300),
        );
        let task = keys.sign_worker_task(WorkerTask {
            envelope,
            messages: vec![ChatMessage::user_text("hi")],
            stage_index: 0,
            wire: None,
            stream: false,
            session_id: None,
            cache_key: None,
            reasoning: None,
            reasoning_effort: None,
            enable_thinking: None,
            extract_reasoning: None,
            thinking_budget: None,
            chat_template_kwargs: None,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            signature: String::new(),
        });
        keys.verify_worker_task(&task, network_id).unwrap();
        assert!(task_assigned_to_worker(&task, worker_id));
    }

    #[test]
    fn worker_id_stable_from_pubkey() {
        let keys = WorkerKeys::generate();
        assert_eq!(keys.worker_id(), keys.worker_id());
    }

    #[test]
    fn heartbeat_sign_and_verify() {
        let worker = WorkerKeys::generate();
        let network_id = Uuid::new_v4();
        let hb = worker.sign_heartbeat(WorkerHeartbeat {
            worker_id: worker.worker_id(),
            network_id,
            hostname: "test".into(),
            available_bytes: 1024,
            backend: "cpu".into(),
            model_inventory: vec![ModelInventoryEntry {
                model_id: "m".into(),
                bytes_loaded: 1,
                layer_start: None,
                layer_end: None,
                expert_start: None,
                expert_end: None,
                n_layers: None,
                hidden_dim: None,
                n_kv_heads: None,
                gguf_path: None,
                shard_path: None,
                weight_sha256: None,
            }],
            sent_at: Utc::now(),
            n_ctx_max: 4096,
            listen_addr: None,
            rtt_ms: None,
            pipeline_stage: None,
            worker_public_key: worker.public_key_b64(),
            iroh_endpoint_id: "abc".into(),
            signature: String::new(),
        });
        verify_worker_heartbeat(&hb, network_id).unwrap();
    }

    #[test]
    fn wire_auth_roundtrip() {
        let keys = GatewayKeys::generate();
        let payload = WireAuthPayload::new(
            Uuid::new_v4(),
            0,
            1,
            Uuid::new_v4(),
            Uuid::new_v4(),
            Duration::from_secs(300),
        );
        let token = keys.mint_wire_auth(&payload);
        let back = keys.verify_wire_auth(&token).unwrap();
        assert_eq!(back.job_id, payload.job_id);
    }

    #[test]
    fn enrollment_token_roundtrip() {
        let keys = GatewayKeys::generate();
        let issuer = EnrollmentIssuer::from_gateway(&keys);
        let network_id = Uuid::new_v4();
        let token = issuer.mint(network_id, 1, Duration::from_secs(3600));
        let payload = issuer.verify(&token, network_id, 1).unwrap();
        assert_eq!(payload.network_id, network_id);
        assert_eq!(payload.enrollment_epoch, 1);
        assert!(payload.claims.is_null());
        assert!(issuer.verify(&token, network_id, 2).is_err());

        let claims = serde_json::json!({"worker_pools": ["public"], "account_id": 7});
        let token = issuer.mint_token(network_id, 1, claims.clone(), Duration::from_secs(3600));
        assert_eq!(issuer.verify(&token, network_id, 1).unwrap().claims, claims);
    }
}
