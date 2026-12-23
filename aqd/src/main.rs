mod profile_ceiling;
mod profile_publish;
mod profile_tune;
mod profile_verify;

mod credentials;
mod lan;
mod login;
mod join_plan;
mod model_ref;
mod models_list;
mod platform;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use aqd_gguf_shard::{
    gguf_split_parts_on_disk, hf_split_set_for, parse_gguf_split_name, resolve_logical_gguf_files,
    strip_gguf_split_suffix, GgufFile,
};
use aqd_model_package::{
    canonical_model_id_from_download_source, canonical_model_id_from_hf_repo, family_from_hf_repo,
    first_hf_base_model_repo, generate_weight_samples_with_digest,
    load_manifest_paths, lookup_pairing, midpoint_valid_split_layers, normalize_hf_repo_id,
    published_weight_path, resolve_root_hf_base_model, sha256_file, speculative_draft_sibling_path,
    stage_manifest_for_shard, validate_manifest, KvCacheDtype, ModelPackageManifest, MtpConfig,
    ShardRef, SpeculativeDraftConfig, HF_BASE_MODEL_CRAWL_MAX_DEPTH, MANIFEST_FILENAME,
    SHARD_KIND_LAYER_SLICE, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN,
};
use aqd_runtime_llama::{canonical_model_id_from_gguf, family_from_gguf_or_hf_repo, probe_gguf};
use aqd_worker::{WorkerConfig, WorkerHandle};
use clap::{ArgAction, Parser, Subcommand};
use serde::{Deserialize, Serialize};
use tracing_subscriber::EnvFilter;

/// Emit NDJSON at most every ~16 MiB while streaming a Hub CDN download.
const PROGRESS_EMIT_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Parser)]
#[command(name = "aqd", about = "Aquaduck worker: join a network, download models, tune this machine", version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Sign in to Aquaduck
    Login {
        /// Use device authorization flow for headless/SSH machines
        #[arg(long, conflicts_with = "with_token")]
        device: bool,
        /// Log in with a personal access token
        #[arg(long, conflicts_with = "device")]
        with_token: bool,
        /// Platform web base URL. Defaults to https://console.aquaduck.ai
        #[arg(long, env = "AQD_WEB_URL")]
        web_url: Option<String>,
    },
    /// Sign out and remove saved info
    Logout {
        /// Use the login saved for this web URL. Defaults to the current login
        #[arg(long, env = "AQD_WEB_URL", conflicts_with = "all")]
        web_url: Option<String>,
        /// Sign out of every saved login
        #[arg(long)]
        all: bool,
    },
    /// Show the signed in Aquaduck account
    Whoami {
        /// Supply a personal access token
        #[arg(long)]
        token: Option<String>,
        /// Use the login saved for this web URL. Defaults to the current login
        #[arg(long, env = "AQD_WEB_URL")]
        web_url: Option<String>,
    },
    /// List environments you can serve to
    Envs {
        /// Supply a personal access token
        #[arg(long)]
        token: Option<String>,
        /// Use the login saved for this web URL. Defaults to the current login
        #[arg(long, env = "AQD_WEB_URL")]
        web_url: Option<String>,
    },
    /// Serve a model
    Join {
        /// Define one or more targets to serve to. Accepts local, public, team, lan, or env. See docs
        #[arg(long = "target", value_enum, action = ArgAction::Append, env = "AQD_TARGET", value_delimiter = ',')]
        target: Vec<join_plan::Target>,
        /// The team for --target team
        #[arg(long, env = "AQD_TEAM", value_name = "NAME_OR_URL")]
        team: Option<String>,
        /// The environment for --target env
        #[arg(long, env = "AQD_ENV")]
        env: Option<String>,
        /// The key for --target lan
        #[arg(long, env = "AQD_LAN_KEY", value_name = "KEY", hide_env_values = true)]
        lan: Option<String>,
        /// Serve to a gateway with optional --enroll token
        #[arg(long, env = "AQD_GATEWAY_URL")]
        gateway_url: Option<String>,
        /// The token for --gateway-url
        #[arg(long, env = "AQD_ENROLL_TOKEN", hide_env_values = true)]
        enroll: Option<String>,
        /// Supply a personal access token
        #[arg(long)]
        token: Option<String>,
        /// Use the login saved for this web URL. Defaults to the current login
        #[arg(long, env = "AQD_WEB_URL")]
        web_url: Option<String>,
        /// Supply a path to a worker identity file
        #[arg(long, env = "AQD_IDENTITY", default_value_t = default_identity_path())]
        identity: String,
        #[command(flatten)]
        model: model_ref::ModelArg,
        /// Set the context window size
        #[arg(long)]
        ctx: Option<u32>,
        /// Set the number of GPU layers. Defaults to 999 on macOS, or 0 otherwise. GGUF only
        #[arg(long, default_value_t = default_gpu_layers())]
        gpu_layers: u32,
        /// Set the number of threads. GGUF only
        #[arg(long)]
        threads: Option<i32>,
        /// Serve one stage of a model in split mode. Accepts 0 or 1. Omit to serve full model
        #[arg(long, env = "AQD_SPLIT", value_name = "HALF", value_parser = clap::value_parser!(u32).range(0..=1))]
        split: Option<u32>,
        /// Set the maximum VRAM
        #[arg(long, env = "AQD_MAX_VRAM")]
        max_vram: Option<f64>,
        /// Loopback address for GET /health. Defaults to 127.0.0.1:9477
        #[arg(long, env = "AQD_HEALTH_LISTEN", default_value = "127.0.0.1:9477")]
        health_listen: String,
        /// Disable GET /health
        #[arg(long, default_value_t = false)]
        no_health: bool,
        /// Serve the speculative draft model defined for this target model
        #[arg(long, default_value_t = true, env = "AQD_WITH_DRAFT", action = clap::ArgAction::Set)]
        with_draft: bool,
        /// Supply the KV cache element type to use. Accepts q8_0, q4_0, f16. Defaults to q8_0
        #[arg(long = "cache-type", env = "AQD_CACHE_TYPE", default_value = "q8_0")]
        cache_type: String,
        /// Disable Iroh relays. Hidden: a loopback or private-LAN gateway (`--target lan`) already runs without them,
        /// and `--target local` has no gateway.
        #[arg(long, default_value_t = false, hide = true)]
        offline: bool,
        /// Loopback address for --target local. Defaults to 127.0.0.1:3716
        #[arg(long, env = "AQD_LOCAL_LISTEN")]
        local_listen: Option<String>,
    },
    /// Download, list and check models
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Run diagnostics to improve model serving performance
    Profile {
        #[command(subcommand)]
        cmd: ProfileCmd,
    },
    /// Print this machine's usable memory for models
    Memory {
        /// Print output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Start a LAN gateway so other machines can serve to it
    Lan {
        /// Supply the address for a LAN gateway. Defaults to 0.0.0.0:8080
        #[arg(long, env = "AQD_LAN_LISTEN", default_value = "0.0.0.0:8080")]
        listen: String,
        /// Supply the path for the LAN gateway’s local store
        #[arg(long, env = "AQD_LAN_STATE_DIR")]
        state_dir: Option<String>,
        /// Set the default context size used to plan and route jobs. Defaults to 4096
        #[arg(long, default_value_t = 4096)]
        n_ctx: u32,
        /// Forces every worker serving to the LAN gateway to split a model when a model supports it
        #[arg(long)]
        force_split: bool,
        /// Rotate and print a new API key for the LAN gateway
        #[arg(long)]
        rotate_key: bool,
    },
}

#[derive(Subcommand)]
enum ProfileCmd {
    /// Show this machine's profile values for the model passed into --model
    Show {
        #[command(flatten)]
        model: model_ref::ModelArg,
    },
    /// Verify this machine’s profile against claimed targets for the model passed into --model. 0 means pass, 2
    /// means fail, 3 means no profile or no targets
    Verify {
        #[command(flatten)]
        model: model_ref::ModelArg,
        /// Set the idle seconds before measuring. Defaults to 300
        #[arg(long, default_value_t = 300)]
        cooldown: u64,
        /// Set the tolerance threshold on throughput targets. Accepts a value between 0 and 1. Defaults to 0.1
        #[arg(long, default_value_t = 0.10)]
        tp_tolerance: f64,
        /// Set the tolerance threshold on time-to-first-token targets. Accepts a value between 0 and 1. Defaults to 0.25
        #[arg(long, default_value_t = 0.25)]
        ttft_tolerance: f64,
        /// Measure on battery power. Results are worse
        #[arg(long)]
        allow_battery: bool,
        /// Measure on busy GPUs. Results are worse
        #[arg(long)]
        force: bool,
        /// Save the results as targets when the profile has none
        #[arg(long)]
        record: bool,
        /// Disable publishing profile results
        #[arg(long)]
        disable_publish: bool,
    },
    /// Compute and save this machine’s theoretical performance ceiling for the model passed into --model
    Ceiling {
        #[command(flatten)]
        model: model_ref::ModelArg,
        /// Set the idle seconds before measuring. Defaults to 300
        #[arg(long, default_value_t = 300)]
        cooldown: u64,
        /// Measure on battery power. Results are worse
        #[arg(long)]
        allow_battery: bool,
        /// Measure on busy GPUs. Results are worse
        #[arg(long)]
        force: bool,
    },
    /// Tune this machine’s profile for the model passed into --model
    Tune {
        #[command(flatten)]
        model: model_ref::ModelArg,
        /// Set the idle seconds between measurements. Defaults to 300
        #[arg(long, default_value_t = 300)]
        cooldown: u64,
        /// Measure on battery power. Results are worse
        #[arg(long)]
        allow_battery: bool,
        /// Measure on busy GPUs. Results are worse
        #[arg(long)]
        force: bool,
        /// Restart tuning from the beginning
        #[arg(long)]
        restart: bool,
        /// Disable publishing profile results
        #[arg(long)]
        disable_publish: bool,
        /// Include kernel tuning
        #[arg(long, conflicts_with = "kernels_only")]
        with_kernels: bool,
        /// Only kernel tuning
        #[arg(long)]
        kernels_only: bool,
    },
    /// Save the closest published profile as this machine's profile. 0 means success, 3 means none found
    Pull {
        #[command(flatten)]
        model: model_ref::ModelArg,
        /// Supply a personal access token
        #[arg(long)]
        token: Option<String>,
        /// Use the login saved for this web URL. Defaults to the current login
        #[arg(long, env = "AQD_WEB_URL")]
        web_url: Option<String>,
        /// Force a new matching profile for this machine
        #[arg(long)]
        force: bool,
    },
    /// (Used by tune.) Score an MLX load's log-probs against a reference; prints one JSON line.
    #[command(hide = true)]
    Kl {
        #[arg(long)]
        model: String,
        #[arg(long)]
        reference: String,
        #[arg(long)]
        write_reference: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// Download a model
    Download {
        /// The Hugging Face repo ID or model URL
        source: String,
        /// Match a GGUF model quantization tag. GGUF only
        #[arg(long, conflicts_with = "file_name")]
        tag: Option<String>,
        /// Supply the exact name of model file to download. Defaults to the repo's full model
        #[arg(long, conflicts_with = "tag")]
        file_name: Option<String>,
        /// Supply the model format to download. Defaults to the repo's format: mlx on Apple Silicon when the repo has
        /// MLX weights, gguf otherwise
        #[arg(long, value_enum)]
        format: Option<DownloadFormat>,
        /// Supply the folder path for downloaded models
        #[arg(long, default_value_t = default_models_dir())]
        out_dir: String,
        /// Print download progress as JSON lines
        #[arg(long)]
        progress_events: bool,
        /// Download the speculative draft model. GGUF only
        #[arg(long)]
        with_draft: bool,
        /// Supply the Hugging Face repo for the speculative draft model. GGUF only
        #[arg(long)]
        draft_repo: Option<String>,
        /// Match a GGUF draft model quantization tag. Defaults to the target model --tag. GGUF only
        #[arg(long)]
        draft_tag: Option<String>,
        /// Supply the exact name of draft model file to download. GGUF only
        #[arg(long, conflicts_with = "draft_tag")]
        draft_file_name: Option<String>,
        /// Supply the native MTP draft tokens per window. Defaults to 0 (off). GGUF only
        #[arg(long, default_value_t = 0)]
        mtp: u32,
    },
    /// List models served on your networks
    List {
        /// Only list models from these sources. Accepts public, team, env, lan. Defaults to public, team, and env
        #[arg(long, value_enum, value_name = "SOURCE")]
        source: Vec<models_list::Source>,
        /// Only list models from these environments. Use with --source env
        #[arg(long, value_name = "SLUG")]
        env: Vec<String>,
        /// The LAN gateway's address for --source lan
        #[arg(long, value_name = "ADDR")]
        lan_addr: Option<String>,
        /// The LAN gateway's API key for --source lan (it starts with aqd_lan_api_..)
        #[arg(long, env = "AQD_LAN_API_KEY", hide_env_values = true)]
        lan_api_key: Option<String>,
        /// Print output as JSON
        #[arg(long)]
        json: bool,
        /// Supply a personal access token
        #[arg(long)]
        token: Option<String>,
        /// Use the login saved for this web URL. Defaults to the current login
        #[arg(long, env = "AQD_WEB_URL")]
        web_url: Option<String>,
    },
    /// Check model-package.json files
    Validate {
        /// Supply one or more paths to the model packages to validate
        #[arg(required = true)]
        paths: Vec<String>,
    },
    /// List installed models
    Installed {
        /// Supply the parent directory for installed models
        #[arg(long, default_value_t = default_models_dir())]
        models_dir: String,
        /// Print output as JSON
        #[arg(long)]
        json: bool,
    },
}

/// Map a raw `provision_status` from the web app to the label shown by `aqd envs`.
fn display_env_status(raw: Option<&str>) -> &str {
    match raw {
        Some("provisioned") => "healthy",
        Some("failed") => "failing",
        Some(other) => other,
        None => "unknown",
    }
}

fn default_identity_path() -> String {
    aqd_crypto::worker_identity_path().display().to_string()
}

fn default_models_dir() -> String {
    aqd_crypto::worker_models_dir().display().to_string()
}

fn default_gpu_layers() -> u32 {
    #[cfg(target_os = "macos")]
    {
        999
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::from_default_env()
                .add_directive("aqd=info".parse()?),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Login {
            device,
            with_token,
            web_url,
        } => {
            let web_url = credentials::host_key(&credentials::default_web_url(web_url.as_deref()));
            let path = credentials::default_credentials_path();
            let creds = if with_token {
                login::run_login_with_token(&web_url, &path).await?
            } else if device {
                login::run_login_device(&web_url, &path).await?
            } else {
                login::run_login_loopback(&web_url, &path).await?
            };
            println!();
            println!("Logged in to {web_url} as {}", creds.account.email);
        }
        Commands::Logout { web_url, all } => {
            let path = credentials::default_credentials_path();
            let store = credentials::load_store(&path)?;
            let targets: Vec<credentials::Credentials> = if all {
                store.logins.values().cloned().collect()
            } else {
                store.select(web_url.as_deref()).cloned().into_iter().collect()
            };
            if targets.is_empty() {
                match web_url.as_deref().filter(|_| !all) {
                    Some(url) => println!("Not logged in to {}.", credentials::host_key(url)),
                    None => println!("Not logged in."),
                }
            }
            for creds in targets {
                if creds.source == credentials::CredentialSource::OAuth {
                    if let Some(rt) = creds.refresh_token.as_deref() {
                        let resolved = credentials::ResolvedToken {
                            web_url: creds.web_url.clone(),
                            access_token: creds.access_token.clone(),
                            origin: credentials::TokenOrigin::CredentialsFile,
                            source: creds.source,
                            credentials_path: path.clone(),
                        };
                        if let Ok(client) = platform::PlatformClient::new(resolved) {
                            let _ = client.revoke_token(rt).await;
                        }
                    }
                }
                credentials::update_store(&path, |store| store.remove(&creds.web_url))?;
                println!("Logged out of {} ({}).", credentials::host_key(&creds.web_url), creds.account.email);
            }
        }
        Commands::Whoami { token, web_url } => {
            let path = credentials::default_credentials_path();
            let Some(resolved) =
                credentials::resolve_token(token.as_deref(), web_url.as_deref(), &path)?
            else {
                anyhow::bail!(credentials::not_logged_in(web_url.as_deref()));
            };
            let origin_label = match resolved.origin {
                credentials::TokenOrigin::Flag => Some("--token flag"),
                credentials::TokenOrigin::Env => Some("AQD_TOKEN"),
                credentials::TokenOrigin::CredentialsFile => None,
            };
            let host = credentials::host_key(&resolved.web_url);
            let client = platform::PlatformClient::new(resolved)?;
            let acct = match client.auth_me().await {
                Ok(acct) => acct,
                Err(platform::PlatformError::SignedOut | platform::PlatformError::InvalidPat) => {
                    anyhow::bail!("You are signed out. Run `aqd login` to sign in.");
                }
                Err(e) => anyhow::bail!("{e}"),
            };
            match origin_label {
                Some(label) => println!("Signed in to {host} as {} (via {label})", acct.email),
                None => println!("Signed in to {host} as {}", acct.email),
            }
            let store = credentials::load_store(&path)?;
            let others: Vec<String> = store
                .logins
                .iter()
                .filter(|(key, _)| **key != host)
                .map(|(key, c)| format!("{key} ({})", c.account.email))
                .collect();
            if !others.is_empty() {
                println!("Also logged in to: {}", others.join(", "));
            }
        }
        Commands::Envs { token, web_url } => {
            let path = credentials::default_credentials_path();
            let Some(resolved) =
                credentials::resolve_token(token.as_deref(), web_url.as_deref(), &path)?
            else {
                anyhow::bail!(credentials::not_logged_in(web_url.as_deref()));
            };
            let client = platform::PlatformClient::new(resolved)?;
            let envs = client
                .list_environments()
                .await
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if envs.is_empty() {
                println!("No environments found.");
            } else {
                let name_w = envs
                    .iter()
                    .map(|e| e.slug.len())
                    .max()
                    .unwrap_or(0)
                    .max("Name".len());
                let status_w = envs
                    .iter()
                    .map(|e| display_env_status(e.provision_status.as_deref()).len())
                    .max()
                    .unwrap_or(0)
                    .max("Status".len());
                println!();
                println!(
                    "\x1b[38;5;245m{:<name_w$}  {:<status_w$}  Endpoint\x1b[0m",
                    "Name", "Status"
                );
                for env in envs {
                    let status = display_env_status(env.provision_status.as_deref());
                    let endpoint = env
                        .public_hostname
                        .as_deref()
                        .filter(|h| !h.is_empty())
                        .map(|h| format!("https://{h}"))
                        .unwrap_or_else(|| "-".to_string());
                    println!("{:<name_w$}  {:<status_w$}  {endpoint}", env.slug, status);
                }
            }
        }
        Commands::Join {
            target,
            team,
            env,
            lan,
            gateway_url,
            enroll,
            token,
            web_url,
            model,
            ctx,
            gpu_layers,
            threads,
            split,
            max_vram,
            identity,
            health_listen,
            no_health,
            with_draft,
            cache_type,
            offline,
            local_listen,
        } => {
            let plan = join_plan::plan(join_plan::JoinFlags {
                targets: target,
                team,
                env,
                lan,
                enroll,
                gateway_url: gateway_url.clone(),
                local_listen,
            })?;
            let local_listen = plan.local_listen;
            let kv_cache_dtype: KvCacheDtype =
                cache_type.parse().map_err(|e: String| anyhow::anyhow!(e))?;
            let model = model.resolve()?;
            tracing::info!(
                model = model.model_id.as_deref().unwrap_or("-"),
                engine = model.engine.as_str(),
                weights = %model.weights.display(),
                split = ?split,
                "model"
            );
            let (resolved_gateway_url, resolved_enroll_token, enroll_token_source) = match plan.network {
                join_plan::Network::None => (String::new(), String::new(), None),
                join_plan::Network::Given { gateway_url, enroll_token } => (gateway_url, enroll_token, None),
                join_plan::Network::Web(target) => {
                    let creds_path = credentials::default_credentials_path();
                    let Some(resolved) =
                        credentials::resolve_token(token.as_deref(), web_url.as_deref(), &creds_path)?
                    else {
                        anyhow::bail!(
                            "{} To serve without an account, use --target local, or pass --enroll with --gateway-url.",
                            credentials::not_logged_in(web_url.as_deref())
                        );
                    };
                    let client = platform::PlatformClient::new(resolved)?;
                    let minted = client
                        .mint_enroll_token(&target)
                        .await
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    let gw = gateway_url.filter(|s| !s.trim().is_empty()).unwrap_or(minted.gateway_url);
                    let source: std::sync::Arc<dyn aqd_worker::EnrollTokenSource> =
                        std::sync::Arc::new(platform::PlatformEnrollTokenSource::new(client, target));
                    (gw, minted.enroll_token, Some(source))
                }
            };
            let handle = aqd_worker::run(WorkerConfig {
                gateway_url: resolved_gateway_url,
                enroll_token: resolved_enroll_token,
                enroll_token_source,
                model_path: Some(model.weights_string()),
                model_id: model.model_id,
                identity_file: Some(identity),
                n_ctx: ctx,
                n_gpu_layers: gpu_layers,
                n_threads: threads,
                stage_index: split,
                max_vram_gb: max_vram,
                health_listen: if no_health { None } else { Some(health_listen) },
                with_draft,
                kv_cache_dtype,
                iroh_relays: if offline { Some(false) } else { None },
                local_listen,
            })
            .await?;
            print_worker_info(&handle);
            tokio::signal::ctrl_c().await?;
            tracing::info!(
                "shutting down worker (Ctrl+C again within {}s to force quit)",
                aqd_worker::SHUTDOWN_DRAIN_TIMEOUT.as_secs()
            );
            let shutdown = handle.shutdown();
            tokio::pin!(shutdown);
            tokio::select! {
                () = &mut shutdown => {}
                _ = tokio::signal::ctrl_c() => {
                    tracing::warn!("force exit");
                    aqd_worker::exit_now(130);
                }
            }
            // Skip exit-time cleanup: the work is drained, and llama.cpp's static Metal device would be freed with
            // the model still loaded (abort, exit 134).
            aqd_worker::exit_now(0);
        }
        Commands::Models { cmd } => match cmd {
            ModelsCmd::Download {
                source,
                tag,
                file_name,
                format,
                out_dir,
                progress_events,
                with_draft,
                draft_repo,
                draft_tag,
                draft_file_name,
                mtp,
            } => {
                let gguf_only = tag.is_some()
                    || mtp > 0
                    || with_draft
                    || draft_repo.is_some()
                    || draft_tag.is_some()
                    || draft_file_name.is_some()
                    || file_name.as_deref().is_some_and(is_gguf_name)
                    || is_gguf_name(&source);
                let format = match format {
                    Some(format) => format,
                    None if gguf_only => DownloadFormat::Gguf,
                    None => {
                        let (repo, _) = parse_source(&source)?;
                        let names = hf_repo_file_names(&repo).await?;
                        repo_download_format(&repo, &names, model_ref::mlx_runs_here())?
                    }
                };
                if format == DownloadFormat::Mlx {
                    run_download_mlx(
                        &source,
                        Path::new(&out_dir),
                        progress_events,
                        file_name.as_deref(),
                    )
                    .await?;
                } else {
                    run_download(
                        &source,
                        tag.as_deref(),
                        file_name.as_deref(),
                        Path::new(&out_dir),
                        progress_events,
                        with_draft,
                        draft_repo.as_deref(),
                        draft_tag.as_deref(),
                        draft_file_name.as_deref(),
                        mtp,
                    )
                    .await?;
                }
            }
            ModelsCmd::List {
                source,
                env,
                lan_addr,
                lan_api_key,
                json,
                token,
                web_url,
            } => {
                models_list::run(models_list::ListArgs { source, env, lan_addr, lan_api_key, json, token, web_url }).await?;
            }
            ModelsCmd::Validate { paths } => {
                run_manifest_validate(&paths)?;
            }
            ModelsCmd::Installed { models_dir, json } => {
                run_models_installed(Path::new(&models_dir), json)?;
            }
        },
        Commands::Profile { cmd } => match cmd {
            ProfileCmd::Show { model } => {
                run_profile_show(&model)?;
            }
            ProfileCmd::Verify {
                model,
                cooldown,
                tp_tolerance,
                ttft_tolerance,
                allow_battery,
                force,
                record,
                disable_publish,
            } => {
                let code = profile_verify::run(profile_verify::VerifyArgs {
                    model: model.resolve()?.weights_string(),
                    cooldown_s: cooldown,
                    tp_tolerance,
                    ttft_tolerance,
                    allow_battery,
                    force,
                    record,
                    disable_publish,
                })
                .await?;
                if code != 0 {
                    std::process::exit(code);
                }
            }
            ProfileCmd::Ceiling {
                model,
                cooldown,
                allow_battery,
                force,
            } => {
                profile_ceiling::run(profile_ceiling::CeilingArgs {
                    model: model.resolve()?.weights_string(),
                    cooldown_s: cooldown,
                    allow_battery,
                    force,
                })
                .await?;
            }
            ProfileCmd::Tune {
                model,
                cooldown,
                allow_battery,
                force,
                restart,
                disable_publish,
                with_kernels,
                kernels_only,
            } => {
                profile_tune::run(profile_tune::TuneArgs {
                    model: model.resolve()?.weights_string(),
                    cooldown_s: cooldown,
                    allow_battery,
                    force,
                    restart,
                    disable_publish,
                    kernels: if kernels_only {
                        profile_tune::Kernels::Only
                    } else if with_kernels {
                        profile_tune::Kernels::With
                    } else {
                        profile_tune::Kernels::Off
                    },
                })
                .await?;
            }
            ProfileCmd::Pull {
                model,
                token,
                web_url,
                force,
            } => {
                let code = profile_publish::pull(profile_publish::PullArgs {
                    model: model.resolve()?.weights_string(),
                    web_url,
                    token,
                    force,
                })
                .await?;
                if code != 0 {
                    std::process::exit(code);
                }
            }
            ProfileCmd::Kl {
                model,
                reference,
                write_reference,
            } => {
                let v = tokio::task::spawn_blocking(move || profile_tune::kl_score(&model, &reference, write_reference))
                    .await??;
                println!("{v}");
            }
        },
        Commands::Memory { json } => {
            run_memory(json)?;
        }
        Commands::Lan {
            listen,
            state_dir,
            n_ctx,
            force_split,
            rotate_key,
        } => {
            lan::run(lan::LanArgs {
                listen,
                state_dir: state_dir.map(std::path::PathBuf::from),
                n_ctx,
                force_split,
                rotate_key,
            })
            .await?;
        }
    }

    Ok(())
}

fn run_profile_show(arg: &model_ref::ModelArg) -> Result<()> {
    let (id, engine, weights, model_type) = match arg.resolve() {
        Ok(model) => {
            let path = model.weights.as_path();
            let weights = aqd_profile::manifest_weights_sha256(path, None);
            // Model family for defaults: MLX config.json's model_type, GGUF general.architecture.
            let model_type = match model.engine {
                model_ref::Engine::Mlx => aqd_model_package::sibling_manifest_path(path)
                    .and_then(|m| m.parent().and_then(aqd_profile::model_type)),
                model_ref::Engine::Gguf => aqd_runtime_llama::architecture_from_gguf(path).ok(),
            };
            let id = model
                .model_id
                .context("--model has no model-package.json beside it, so it has no model id")?;
            (id, model.engine.as_str().to_string(), weights, model_type)
        }
        // A model id that isn't installed: show the profile this machine has for it, without weight checks or
        // per-model defaults.
        Err(e) => match e.downcast_ref::<model_ref::NotInstalled>() {
            Some(missing) => {
                let engine = model_ref::default_engine(arg.gguf).as_str();
                eprintln!("{} isn't installed; showing this machine's {engine} profile for it", missing.id);
                (missing.id.to_lowercase(), engine.to_string(), None, None)
            }
            None => return Err(e),
        },
    };
    let here = aqd_hardware::machine_fingerprint();
    let path = aqd_profile::profile_path(&id, &engine);
    let (_, values) = aqd_profile::load(&path, &id, &engine, weights.as_deref(), &here);
    // Every setting this engine reads, at the value it runs with: the profile's, else the default (defaults.toml)
    // for this model, else worked out at run time.
    let kind = if engine == "mlx" { aqd_profile::Engine::Mlx } else { aqd_profile::Engine::Gguf };
    for (setting, value, source) in aqd_profile::effective(kind, model_type.as_deref(), &values) {
        let env = setting.env.unwrap_or("-");
        let note = if aqd_profile::DEV_OVERRIDES && env != "-" && std::env::var_os(env).is_some() {
            "  (overridden by environment)"
        } else {
            ""
        };
        match (value, source) {
            (Some(v), aqd_profile::Source::Profile) => println!("{} = {v}  profile{note}", setting.key),
            (Some(v), _) => println!("{} = {v}  default{note}", setting.key),
            (None, _) => println!("{}  runtime{note}", setting.key),
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum DownloadFormat {
    /// Safetensors package for the MLX engine (Apple silicon)
    Mlx,
    /// GGUF for llama.cpp
    Gguf,
}

/// The format a repo is published in, from its file names: MLX when it has MLX weights and this machine runs MLX,
/// otherwise GGUF when it has GGUF files.
fn repo_download_format(repo: &str, names: &[String], mlx_runs_here: bool) -> Result<DownloadFormat> {
    let has = |ext: &str| names.iter().any(|n| n.to_ascii_lowercase().ends_with(ext));
    match (has(".safetensors"), has(".gguf")) {
        (true, _) if mlx_runs_here => Ok(DownloadFormat::Mlx),
        (_, true) => Ok(DownloadFormat::Gguf),
        (true, false) => anyhow::bail!("{repo} only has MLX weights, which run on Apple Silicon"),
        (false, false) => anyhow::bail!("no MLX (*.safetensors) or GGUF (*.gguf) weights in {repo}"),
    }
}

fn is_gguf_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains(".gguf")
}

fn run_manifest_validate(paths: &[String]) -> Result<()> {
    let catalog = load_manifest_paths(paths)?;
    for manifest in catalog.values() {
        validate_manifest(manifest)
            .with_context(|| format!("invalid manifest {}", manifest.model_id))?;
        let engine = if manifest.is_mlx() { "mlx" } else { "gguf" };
        println!("ok  {} ({engine})", manifest.model_id);
    }
    println!(
        "validated {} package(s) across {} model(s)",
        catalog.package_count(),
        catalog.len()
    );
    Ok(())
}

fn print_worker_info(handle: &WorkerHandle) {
    println!("network_id={}", handle.network_id);
    println!("worker_id={}", handle.worker_id);
    if let Some(model) = &handle.model_id {
        println!("model_id={model}");
        println!("Use this model id in curl /v1/chat/completions requests");
    }
    if let Some(listen) = &handle.local_listen {
        println!("local_listen={listen}");
        println!("OpenAI base URL: http://{listen}/v1");
    }
}

const MAX_SHARD_BYTES: u64 = 12 * 1024 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct HfModelResponse {
    siblings: Option<Vec<HfSibling>>,
    #[serde(rename = "baseModels")]
    base_models: Option<HfBaseModels>,
    #[serde(rename = "cardData")]
    card_data: Option<HfCardData>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
}

#[derive(Debug, Deserialize)]
struct HfBaseModels {
    models: Option<Vec<HfBaseModelRef>>,
}

#[derive(Debug, Deserialize)]
struct HfBaseModelRef {
    id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfCardData {
    base_model: Option<HfCardBaseModel>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HfCardBaseModel {
    One(String),
    Many(Vec<String>),
}

struct HfModelInfo {
    siblings: Vec<HfSibling>,
    /// Upstream Hub repo from model card / `expand=baseModels` (not the GGUF packager).
    base_model_repo: Option<String>,
}

#[derive(Debug, Serialize)]
struct InstalledModelRow {
    model_id: String,
    path: String,
    manifest_path: String,
    size_bytes: u64,
}

#[derive(Debug, Serialize)]
struct InstalledModelsJson {
    models_dir: String,
    results: Vec<InstalledModelRow>,
}

fn is_layer_slice_gguf_name(name: &str) -> bool {
    // Matches layer-slice filenames: …-layers-{start}-{endExclusive}.gguf
    let lower = name.to_ascii_lowercase();
    if let Some(idx) = lower.rfind("-layers-") {
        let rest = &lower[idx + "-layers-".len()..];
        return rest.strip_suffix(".gguf").is_some_and(|body| {
            let mut parts = body.split('-');
            matches!(
                (parts.next(), parts.next(), parts.next()),
                (Some(a), Some(b), None) if a.parse::<u32>().is_ok() && b.parse::<u32>().is_ok()
            )
        });
    }
    false
}

/// Prefer a full-model GGUF in `model_dir` when both full weights and layer
/// slices are present. When only slices exist, prefer an on-disk shard (not
/// always `shards[0]`, which may be missing after a single-stage download).
fn preferred_installed_gguf_path(
    model_dir: &Path,
    manifest: &ModelPackageManifest,
) -> std::path::PathBuf {
    let layer_slice_names: std::collections::HashSet<&str> = manifest
        .shards
        .iter()
        .filter(|shard| shard.shard_kind.as_deref() == Some(SHARD_KIND_LAYER_SLICE))
        .filter_map(|shard| std::path::Path::new(&shard.path).file_name())
        .filter_map(|name| name.to_str())
        .collect();

    if manifest.is_mlx() {
        if let Some(source) = &manifest.source_weights {
            let path = model_dir.join(&source.path);
            if path.is_file() {
                return path;
            }
        }
        if let Ok(entries) = std::fs::read_dir(model_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                {
                    return path;
                }
            }
        }
        return manifest
            .shards
            .first()
            .map(|s| model_dir.join(&s.path))
            .unwrap_or_else(|| model_dir.to_path_buf());
    }

    if let Some(source) = &manifest.source_weights {
        let path = model_dir.join(&source.path);
        if path.is_file() {
            return path;
        }
    }

    let mut full_candidates: Vec<(u64, std::path::PathBuf)> = Vec::new();
    let mut layer_candidates: Vec<(usize, std::path::PathBuf)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(model_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || path.extension().is_none_or(|ext| ext != "gguf") {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if layer_slice_names.contains(name) || is_layer_slice_gguf_name(name) {
                let stage = manifest
                    .shards
                    .iter()
                    .position(|shard| {
                        std::path::Path::new(&shard.path)
                            .file_name()
                            .and_then(|n| n.to_str())
                            == Some(name)
                    })
                    .unwrap_or(999);
                layer_candidates.push((stage, path));
                continue;
            }
            let bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            full_candidates.push((bytes, path));
        }
    }
    if let Some((_, path)) = full_candidates.iter().find(|(_, path)| {
        path.file_name()
            .and_then(|n| n.to_str())
            .and_then(parse_gguf_split_name)
            .is_some_and(|info| info.index == 1)
    }) {
        return path.clone();
    }
    if let Some((_, path)) = full_candidates.into_iter().max_by_key(|(bytes, _)| *bytes) {
        return path;
    }

    layer_candidates.sort_by_key(|(stage, _)| *stage);
    if let Some((_, path)) = layer_candidates.into_iter().next() {
        return path;
    }

    let shard_path = manifest
        .shards
        .first()
        .map(|s| s.path.as_str())
        .unwrap_or("model.gguf");
    model_dir.join(shard_path)
}

#[derive(Serialize)]
struct MemoryReportJson {
    detected_bytes: u64,
    detected_gb: f64,
}

fn run_memory(json: bool) -> Result<()> {
    let budget = aqd_hardware::MemoryBudget::from_max_vram_gb(None);
    if budget.detected_bytes == 0 {
        anyhow::bail!("could not detect usable memory on this worker");
    }
    if json {
        let payload = MemoryReportJson {
            detected_bytes: budget.detected_bytes,
            detected_gb: budget.detected_gb(),
        };
        println!("{}", serde_json::to_string(&payload)?);
        return Ok(());
    }
    println!(
        "detected {:.2} GB ({} bytes)",
        budget.detected_gb(),
        budget.detected_bytes
    );
    Ok(())
}

fn run_models_installed(models_dir: &Path, json: bool) -> Result<()> {
    let mut results = Vec::new();
    if models_dir.is_dir() {
        for entry in std::fs::read_dir(models_dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let manifest_path = path.join(MANIFEST_FILENAME);
            if !manifest_path.is_file() {
                continue;
            }
            let manifest = ModelPackageManifest::from_file(&manifest_path)?;
            // Prefer a full (non-layer_slice) GGUF when both full weights and
            // split shards sit in the same model directory. `shards[0]` is
            // usually stage 0 and must not win over a full install.
            let gguf_path = preferred_installed_gguf_path(&path, &manifest);
            let size_bytes = if gguf_path.is_file() {
                std::fs::metadata(&gguf_path)?.len()
            } else {
                manifest.total_bytes
            };
            results.push(InstalledModelRow {
                model_id: manifest.model_id.clone(),
                path: gguf_path.display().to_string(),
                manifest_path: manifest_path.display().to_string(),
                size_bytes,
            });
        }
    }
    results.sort_by(|a, b| a.model_id.cmp(&b.model_id));
    if json {
        let payload = InstalledModelsJson {
            models_dir: models_dir.display().to_string(),
            results,
        };
        println!("{}", serde_json::to_string(&payload)?);
        return Ok(());
    }
    if results.is_empty() {
        println!("no installed models in {}", models_dir.display());
        return Ok(());
    }
    for row in &results {
        println!(
            "{} path={} size_bytes={}",
            row.model_id, row.path, row.size_bytes
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct DownloadProgressEvent {
    #[serde(rename = "type")]
    event_type: &'static str,
    phase: &'static str,
    file: String,
    bytes: u64,
    total: Option<u64>,
    pct: Option<f64>,
}

#[derive(Debug, Serialize)]
struct DownloadCompleteEvent {
    #[serde(rename = "type")]
    event_type: &'static str,
    model_id: String,
    gguf_path: String,
    manifest_path: String,
}

fn emit_progress_event(progress_events: bool, file: &str, bytes: u64, total: Option<u64>) {
    if !progress_events {
        return;
    }
    let pct = total.filter(|t| *t > 0).map(|t| bytes as f64 / t as f64);
    let event = DownloadProgressEvent {
        event_type: "progress",
        phase: "download",
        file: file.to_string(),
        bytes,
        total,
        pct,
    };
    if let Ok(line) = serde_json::to_string(&event) {
        println!("{line}");
    }
}

fn emit_complete_event(
    progress_events: bool,
    model_id: &str,
    gguf_path: &Path,
    manifest_path: &Path,
) {
    if !progress_events {
        return;
    }
    let event = DownloadCompleteEvent {
        event_type: "complete",
        model_id: model_id.to_string(),
        gguf_path: gguf_path.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
    };
    if let Ok(line) = serde_json::to_string(&event) {
        println!("{line}");
    }
}

fn is_mlx_snapshot_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(lower.as_str());
    lower.ends_with(".safetensors")
        || lower.ends_with(".safetensors.index.json")
        || matches!(
            base,
            "config.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "special_tokens_map.json"
                | "tokenizer.model"
                | "generation_config.json"
                | "model-package.json"
                | "readme.md"
                | "chat_template.jinja"
                | "vocab.json"
                | "merges.txt"
        )
        || lower.contains("tokenizer")
}

/// When `slice` is a split-shard path like `layers-0-32/model.safetensors`, keep that
/// shard directory and the root package manifest — not the sibling slice or the
/// full Hub parts (`model-00001-of-00003.safetensors`).
fn mlx_keeps_snapshot_file(name: &str, slice: Option<&str>, final_stage: bool) -> bool {
    if !is_mlx_snapshot_file(name) || name.contains("/.huggingface/") {
        return false;
    }
    let Some(want) = slice.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let want = want.trim_start_matches('/');
    if name == want {
        return true;
    }
    if name.eq_ignore_ascii_case("model-package.json") {
        return true;
    }
    // the final stage runs the MTP head (MTP across the pipe); it lives at the package root
    if final_stage && name.eq_ignore_ascii_case(aqd_model_package::MLX_MTP_HEAD_FILE) {
        return true;
    }
    if let Some((dir, _)) = want.rsplit_once('/') {
        if !dir.is_empty() {
            return name.starts_with(&format!("{dir}/"));
        }
    }
    false
}

/// Layer end of an MLX slice folder name (`layers-{start}-{end}/...`).
fn mlx_slice_layer_end(path: &str) -> Option<u32> {
    let dir = path.trim_start_matches('/').split('/').next()?;
    let rest = dir.strip_prefix("layers-")?;
    let (a, b) = rest.split_once('-')?;
    a.parse::<u32>().ok()?;
    b.parse::<u32>().ok()
}

/// True when `slice` is the last layer slice among the repo's files (the stage that runs the MTP head).
fn mlx_slice_is_final(names: &[String], slice: Option<&str>) -> bool {
    let Some(end) = slice.and_then(mlx_slice_layer_end) else {
        return false;
    };
    names.iter().filter_map(|n| mlx_slice_layer_end(n)).all(|e| e <= end)
}

async fn run_download_mlx(
    source: &str,
    out_dir: &Path,
    progress_events: bool,
    slice: Option<&str>,
) -> Result<()> {
    let (repo, _) = parse_source(source)?;
    let model = fetch_hf_model_info(&repo).await?;
    let names: Vec<String> = model.siblings.into_iter().map(|s| s.rfilename).collect();
    let final_stage = mlx_slice_is_final(&names, slice);
    let files: Vec<String> = names
        .into_iter()
        .filter(|name| mlx_keeps_snapshot_file(name, slice, final_stage))
        .collect();
    // A repo without weights (a GGUF repo's README and model-package.json) is not an MLX package.
    if !files.iter().any(|name| name.ends_with(".safetensors")) {
        anyhow::bail!(
            "{}",
            match slice {
                Some(path) => format!("no MLX snapshot files matching {path} in {repo}"),
                None => format!(
                    "no MLX snapshot files (config.json / *.safetensors) in {repo}; for a GGUF repo pass --tag or --format gguf"
                ),
            }
        );
    }
    if slice.is_some()
        && !files
            .iter()
            .any(|name| name.to_ascii_lowercase().ends_with(".safetensors"))
    {
        anyhow::bail!(
            "MLX slice {} has no safetensors in {repo}",
            slice.unwrap_or("")
        );
    }
    let stem = repo.split('/').next_back().unwrap_or("model");
    let model_dir = out_dir.join(stem);
    tokio::fs::create_dir_all(&model_dir).await?;
    for file in &files {
        let dest = model_dir.join(file);
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        download_hf_file(&repo, file, &dest, progress_events).await?;
    }
    let manifest_path = model_dir.join("model-package.json");
    let manifest = manifest_path
        .is_file()
        .then(|| ModelPackageManifest::from_file(&manifest_path).ok())
        .flatten();
    if let Some(head) = manifest.as_ref().and_then(|m| m.mtp_head.as_ref()) {
        verify_mtp_head(&model_dir, head)?;
    }
    let model_id = manifest
        .map(|m| m.model_id)
        .unwrap_or_else(|| stem.to_string());
    emit_complete_event(progress_events, &model_id, &model_dir, &manifest_path);
    println!("downloaded={}", model_dir.display());
    println!("format=mlx");
    Ok(())
}

/// Check a downloaded MTP head against the manifest (size, and SHA-256 when listed). A head that was not downloaded
/// (a non-final stage) is fine: that stage never loads it.
fn verify_mtp_head(model_dir: &Path, head: &aqd_model_package::MtpHeadFile) -> Result<()> {
    let path = model_dir.join(&head.path);
    if !path.is_file() {
        return Ok(());
    }
    let bytes = std::fs::metadata(&path)?.len();
    anyhow::ensure!(
        bytes == head.bytes,
        "MTP head {} is {bytes} bytes, manifest says {}",
        path.display(),
        head.bytes
    );
    if let Some(expected) = head.sha256.as_deref() {
        let got = sha256_file(&path)?;
        anyhow::ensure!(
            got.eq_ignore_ascii_case(expected),
            "MTP head digest mismatch for {}: expected {expected}, got {got}",
            path.display()
        );
    }
    Ok(())
}

async fn run_download(
    source: &str,
    tag: Option<&str>,
    file_name: Option<&str>,
    out_dir: &Path,
    progress_events: bool,
    with_draft: bool,
    draft_repo: Option<&str>,
    draft_tag: Option<&str>,
    draft_file_name: Option<&str>,
    mtp: u32,
) -> Result<()> {
    let (repo, source_file_from_url) = parse_source(source)?;
    let files = match (file_name, tag, source_file_from_url.as_deref()) {
        (Some(file), _, _) => expand_hf_gguf_set(&repo, file).await?,
        (None, _, Some(file)) => expand_hf_gguf_set(&repo, file).await?,
        (None, Some(tag), None) => resolve_gguf_files_by_tag(&repo, tag).await?,
        (None, None, None) => default_gguf_files(&repo).await?,
    };
    let file = files
        .first()
        .cloned()
        .context("resolved GGUF set is empty")?;
    let local_name = hf_gguf_basename(&file).to_string();

    tokio::fs::create_dir_all(out_dir)
        .await
        .with_context(|| format!("create {}", out_dir.display()))?;

    let filename_model_id = model_dir_stem_for_gguf(&local_name);
    let (model_dir, gguf_path, shard_manifest_path) =
        layer_shard_install_paths(out_dir, &filename_model_id, &local_name);
    if let Some(parent) = gguf_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("create {}", parent.display()))?;
    }

    if files.len() > 1 {
        tracing::info!(
            parts = files.len(),
            primary = %file,
            "downloading llama.cpp multi-file GGUF split set"
        );
        if !progress_events {
            println!("gguf_split_parts={}", files.len());
        }
    }
    for hf_file in &files {
        let dest = model_dir.join(hf_gguf_basename(hf_file));
        download_hf_file(&repo, hf_file, &dest, progress_events).await?;
    }

    // Prefer the repo's published hybrid model-package.json so every worker
    // (full GGUF or layer shard) installs the same manifest — single source of truth.
    let mut gguf_path = gguf_path;
    let mut manifest = match try_fetch_hf_model_package(&repo).await {
        Ok(Some(package)) => {
            let matched = stage_manifest_for_shard(&package, &shard_manifest_path)
                .or_else(|| stage_manifest_for_shard(&package, &file));
            match matched {
                Some(full) => {
                    if let Some(published) = published_weight_path(&full, &file) {
                        let published_path = model_dir.join(published);
                        if published_path != gguf_path {
                            if let Some(parent) = published_path.parent() {
                                tokio::fs::create_dir_all(parent)
                                    .await
                                    .with_context(|| format!("create {}", parent.display()))?;
                            }
                            tokio::fs::rename(&gguf_path, &published_path)
                                .await
                                .with_context(|| {
                                    format!(
                                        "move {} -> {}",
                                        gguf_path.display(),
                                        published_path.display()
                                    )
                                })?;
                            gguf_path = published_path;
                        }
                    }
                    tracing::info!(
                        model_id = %full.model_id,
                        file = %file,
                        shards = full.shards.len(),
                        "installed published HF model-package.json (hybrid package)"
                    );
                    Some(full)
                }
                None => {
                    tracing::warn!(
                        repo = %repo,
                        file = %file,
                        "HF model-package.json has no matching shard or source_weights; generating from GGUF"
                    );
                    None
                }
            }
        }
        Ok(None) => None,
        Err(err) => {
            tracing::warn!(
                %err,
                repo = %repo,
                "could not fetch HF model-package.json; generating from GGUF"
            );
            None
        }
    };

    if manifest.is_none() {
        let hf_base_repo = match fetch_hf_model_info(&repo).await {
            Ok(info) => match info.base_model_repo {
                // Climb packaging parents only (GGUF/mirror → release). Seed with
                // `immediate` so we don't re-fetch hop 1.
                Some(immediate) => Some(crawl_hf_base_model_chain(&repo, &immediate).await),
                None => None,
            },
            Err(err) => {
                tracing::warn!(
                    %err,
                    repo = %repo,
                    "could not fetch Hugging Face base model metadata; falling back to GGUF / download source"
                );
                None
            }
        };

        let (model_id, family) =
            resolve_model_id_and_family(source, &repo, &gguf_path, hf_base_repo.as_deref())?;
        let mut generated = build_manifest_from_gguf(&gguf_path, &model_id, &family)?;
        if shard_manifest_path != file {
            for shard in &mut generated.shards {
                shard.path = shard_manifest_path.clone();
            }
        }
        manifest = Some(generated);
    }

    let mut manifest = manifest.expect("manifest must be set");
    let model_id = manifest.model_id.clone();

    if let Some((draft_file, draft_repo_id, n_draft)) =
        resolve_draft_download(&model_id, tag, draft_repo, draft_tag, draft_file_name).await?
    {
        let draft_manifest_path = speculative_draft_sibling_path(hf_gguf_basename(&draft_file));
        let pairing = lookup_pairing(&model_id, tag);
        manifest.speculative_draft = Some(SpeculativeDraftConfig {
            draft_model_path: draft_manifest_path.clone(),
            n_draft: Some(n_draft.unwrap_or(4)),
            draft_n_ctx: Some(pairing.as_ref().and_then(|p| p.draft_n_ctx).unwrap_or(2048)),
            draft_gpu_layers: None,
        });
        println!(
            "speculative_draft={draft_manifest_path} (repo {draft_repo_id}); use --with-draft to download"
        );
        if with_draft {
            let draft_files = expand_hf_gguf_set(&draft_repo_id, &draft_file).await?;
            let draft_primary = draft_files
                .first()
                .cloned()
                .unwrap_or_else(|| draft_file.clone());
            let draft_local = hf_gguf_basename(&draft_primary);
            let draft_model_id = model_dir_stem_for_gguf(draft_local);
            let draft_dir = out_dir.join(&draft_model_id);
            tokio::fs::create_dir_all(&draft_dir)
                .await
                .with_context(|| format!("create {}", draft_dir.display()))?;
            let draft_gguf_path = draft_dir.join(draft_local);
            if !draft_gguf_path.is_file() {
                for hf_file in &draft_files {
                    let dest = draft_dir.join(hf_gguf_basename(hf_file));
                    download_hf_file(&draft_repo_id, hf_file, &dest, progress_events).await?;
                }
                println!("draft_downloaded={}", draft_gguf_path.display());
            }
            let draft_manifest_path = draft_dir.join("model-package.json");
            if !draft_manifest_path.is_file() {
                let draft_family = family_from_gguf_or_hf_repo(&draft_gguf_path, &draft_repo_id)
                    .context("derive draft family from GGUF metadata or download repo")?;
                let draft_manifest =
                    build_manifest_from_gguf(&draft_gguf_path, &draft_model_id, &draft_family)?;
                let json = serde_json::to_string_pretty(&draft_manifest)?;
                tokio::fs::write(&draft_manifest_path, json)
                    .await
                    .with_context(|| format!("write {}", draft_manifest_path.display()))?;
                println!("draft_manifest={}", draft_manifest_path.display());
            }
        }
    }

    apply_mtp_flag(&mut manifest, &gguf_path, mtp, progress_events)?;

    let manifest_path = model_dir.join("model-package.json");
    let json = serde_json::to_string_pretty(&manifest)?;
    tokio::fs::write(&manifest_path, json)
        .await
        .with_context(|| format!("write {}", manifest_path.display()))?;

    emit_complete_event(
        progress_events,
        &manifest.model_id,
        &gguf_path,
        &manifest_path,
    );
    if !progress_events {
        println!("downloaded={}", gguf_path.display());
        println!("manifest={}", manifest_path.display());
        println!("model_id={}", manifest.model_id);
        println!("shards={}", manifest.shards.len());
        println!("valid_split_layers={:?}", manifest.valid_split_layers);
    }
    Ok(())
}

/// Layer halves share one model directory and sit directly beside their manifest.
fn layer_shard_install_paths(
    out_dir: &Path,
    file_stem: &str,
    file: &str,
) -> (std::path::PathBuf, std::path::PathBuf, String) {
    let local = hf_gguf_basename(file).to_string();
    if let Some(base) = strip_layer_shard_suffix(file_stem) {
        let model_dir = out_dir.join(base);
        let gguf_path = model_dir.join(&local);
        return (model_dir, gguf_path, local);
    }
    let model_dir = out_dir.join(file_stem);
    let gguf_path = model_dir.join(&local);
    (model_dir, gguf_path, local)
}

fn hf_gguf_basename(rfilename: &str) -> &str {
    rfilename
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(rfilename)
}

fn model_dir_stem_for_gguf(basename: &str) -> String {
    let stem = basename
        .strip_suffix(".gguf")
        .or_else(|| basename.strip_suffix(".GGUF"))
        .unwrap_or(basename);
    if let Some(prefix) = strip_gguf_split_suffix(stem) {
        return Path::new(&prefix)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(stem)
            .to_string();
    }
    if let Some(base) = strip_layer_shard_suffix(stem) {
        return base.to_string();
    }
    stem.to_string()
}

/// `Model-Q4_K_M-layers-0-16` → `Model-Q4_K_M`.
fn strip_layer_shard_suffix(stem: &str) -> Option<&str> {
    const MARKER: &str = "-layers-";
    let idx = stem.rfind(MARKER)?;
    let rest = &stem[idx + MARKER.len()..];
    let mut parts = rest.split('-');
    let start = parts.next()?;
    let end = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if start.parse::<u32>().is_ok() && end.parse::<u32>().is_ok() && !stem[..idx].is_empty() {
        Some(&stem[..idx])
    } else {
        None
    }
}

fn parse_source(source: &str) -> Result<(String, Option<String>)> {
    if source.starts_with("http://") || source.starts_with("https://") {
        let parsed =
            reqwest::Url::parse(source).with_context(|| format!("parse source url {source}"))?;
        let mut segs = parsed
            .path_segments()
            .context("source URL missing repo path")?;
        let owner = segs.next().context("source URL missing owner")?;
        let repo = segs.next().context("source URL missing repo")?;
        let repo_id = format!("{owner}/{repo}");
        let show_file = parsed
            .query_pairs()
            .find(|(k, _)| k == "show_file_info")
            .map(|(_, v)| v.to_string());
        return Ok((repo_id, show_file));
    }

    if source.contains('/') {
        return Ok((source.to_string(), None));
    }
    anyhow::bail!("source must be a Hugging Face repo id (owner/repo) or full model URL");
}

async fn resolve_gguf_files_by_tag(repo: &str, tag: &str) -> Result<Vec<String>> {
    let model = fetch_hf_model_info(repo).await?;
    let all_ggufs: Vec<String> = model
        .siblings
        .into_iter()
        .map(|s| s.rfilename)
        .filter(|f| f.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    let tag_lc = tag.to_ascii_lowercase();
    let normalized_tag = normalize_tag(&tag_lc);
    let mut matches: Vec<String> = all_ggufs
        .iter()
        .filter(|f| is_primary_weight_gguf(f))
        .filter(|f| {
            let f_lc = f.to_ascii_lowercase();
            f_lc.contains(&tag_lc) || normalize_tag(&f_lc).contains(&normalized_tag)
        })
        .cloned()
        .collect();

    matches.sort();
    matches.dedup();
    match matches.as_slice() {
        [] => anyhow::bail!("no .gguf files in {repo} match tag {tag}"),
        [single] => hf_split_set_for(single, &all_ggufs)
            .map_err(|err| anyhow::anyhow!("tag {tag} in {repo}: {err}")),
        _ => resolve_logical_gguf_files(&matches)
            .map_err(|err| anyhow::anyhow!("tag {tag} in {repo}: {err}")),
    }
}

async fn resolve_gguf_file_by_tag(repo: &str, tag: &str) -> Result<String> {
    let files = resolve_gguf_files_by_tag(repo, tag).await?;
    files
        .into_iter()
        .next()
        .context("resolved GGUF set is empty")
}

async fn expand_hf_gguf_set(repo: &str, selected: &str) -> Result<Vec<String>> {
    if parse_gguf_split_name(selected).is_none() {
        return Ok(vec![selected.to_string()]);
    }
    let model = fetch_hf_model_info(repo).await?;
    let all: Vec<String> = model
        .siblings
        .into_iter()
        .map(|s| s.rfilename)
        .filter(|f| f.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    hf_split_set_for(selected, &all)
}

/// The GGUF to download when no file or tag is named: the repo's model-package.json full weights, otherwise the
/// repo's only full-model GGUF (layer slices and auxiliary files left out, a multi-file set counted once).
async fn default_gguf_files(repo: &str) -> Result<Vec<String>> {
    let names = hf_repo_file_names(repo).await?;
    let packaged = try_fetch_hf_model_package(repo)
        .await
        .ok()
        .flatten()
        .and_then(|manifest| manifest.source_weights)
        .map(|weights| weights.path);
    pick_default_gguf(repo, &names, packaged.as_deref())
}

fn pick_default_gguf(repo: &str, names: &[String], packaged: Option<&str>) -> Result<Vec<String>> {
    let ggufs: Vec<String> = names
        .iter()
        .filter(|n| n.to_ascii_lowercase().ends_with(".gguf"))
        .cloned()
        .collect();
    if let Some(path) = packaged.filter(|path| ggufs.iter().any(|g| g == path)) {
        return hf_split_set_for(path, &ggufs);
    }
    let full: Vec<String> = ggufs
        .iter()
        .filter(|f| is_primary_weight_gguf(f) && !is_layer_slice_gguf_name(f))
        .cloned()
        .collect();
    if full.is_empty() {
        anyhow::bail!("no full-model GGUF in {repo}; pass --file-name <name>");
    }
    resolve_logical_gguf_files(&full).map_err(|_| {
        let choices: Vec<&str> = full
            .iter()
            .filter(|f| parse_gguf_split_name(f).is_none_or(|split| split.index == 1))
            .map(String::as_str)
            .collect();
        anyhow::anyhow!(
            "{repo} has more than one GGUF; pass --file-name <name> or --tag <quantization>. Choices: {}",
            choices.join(", ")
        )
    })
}

async fn hf_repo_file_names(repo: &str) -> Result<Vec<String>> {
    Ok(fetch_hf_model_info(repo)
        .await?
        .siblings
        .into_iter()
        .map(|s| s.rfilename)
        .collect())
}

fn is_primary_weight_gguf(rfilename: &str) -> bool {
    let name = hf_gguf_basename(rfilename).to_ascii_lowercase();
    name.ends_with(".gguf")
        && !name.contains("mmproj")
        && !name.contains("imatrix")
        && !name.contains("mtp-")
        && !name.contains("eagle3-")
        && !name.contains("dflash-")
}

/// Fetch Hub model info: siblings + card/`expand=baseModels` base model (preferred over GGUF).
async fn fetch_hf_model_info(repo: &str) -> Result<HfModelInfo> {
    let url = format!(
        "https://huggingface.co/api/models/{repo}?expand[]=baseModels&expand[]=cardData&expand[]=siblings"
    );
    let model: HfModelResponse = reqwest::get(&url)
        .await
        .with_context(|| format!("request {url}"))?
        .error_for_status()
        .with_context(|| format!("Hugging Face API returned error for repo {repo}"))?
        .json()
        .await
        .context("decode Hugging Face API response")?;

    let base_model_repo = base_model_repo_from_hf_response(&model);
    Ok(HfModelInfo {
        siblings: model.siblings.unwrap_or_default(),
        base_model_repo,
    })
}

/// Download published `model-package.json` from a Hub repo when present (split HF packages).
async fn try_fetch_hf_model_package(repo: &str) -> Result<Option<ModelPackageManifest>> {
    let url =
        format!("https://huggingface.co/{repo}/resolve/main/{MANIFEST_FILENAME}?download=true");
    let response = reqwest::get(&url)
        .await
        .with_context(|| format!("request {url}"))?;
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if !response.status().is_success() {
        anyhow::bail!(
            "Hugging Face returned {} for {repo}/{MANIFEST_FILENAME}",
            response.status()
        );
    }
    let text = response
        .text()
        .await
        .with_context(|| format!("read {repo}/{MANIFEST_FILENAME}"))?;
    let manifest = ModelPackageManifest::from_json_str(&text)
        .with_context(|| format!("parse {repo}/{MANIFEST_FILENAME}"))?;
    Ok(Some(manifest))
}

/// Follow Hub `base_model` parents through packaging derivatives (`*-GGUF` mirrors)
/// until the first real model release (or until no parent / cycle / depth cap).
///
/// Does not follow training ancestry (e.g. instruct → pretrained `-Base`).
///
/// `first_parent` is the already-fetched `base_model` of `start` (hop 1).
/// Used only on the GGUF-probe fallback path (when no published `model-package.json`).
async fn crawl_hf_base_model_chain(start: &str, first_parent: &str) -> String {
    use aqd_model_package::is_hf_packaging_derivative;
    use std::collections::HashMap;

    let mut parent_by_norm: HashMap<String, Option<String>> = HashMap::new();

    // Seed hop 1 from the download-repo fetch the caller already performed.
    if let Some(norm) = normalize_hf_repo_id(start) {
        tracing::info!(
            from = %start,
            to = %first_parent,
            depth = 1,
            "following Hub base_model parent"
        );
        parent_by_norm.insert(norm, Some(first_parent.to_string()));
    }

    let mut cursor = first_parent.trim().to_string();

    // Prefetch further parents only while still on packaging repos (mirror → GGUF → …).
    for depth in 1..HF_BASE_MODEL_CRAWL_MAX_DEPTH {
        if !is_hf_packaging_derivative(&cursor) {
            break;
        }

        let Some(norm) = normalize_hf_repo_id(&cursor) else {
            break;
        };
        if parent_by_norm.contains_key(&norm) {
            tracing::warn!(
                repo = %cursor,
                "base_model crawl hit cycle while prefetching; stopping"
            );
            break;
        }

        let parent = match fetch_hf_model_info(&cursor).await {
            Ok(info) => info.base_model_repo,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    repo = %cursor,
                    "base_model parent fetch failed; stopping crawl"
                );
                parent_by_norm.insert(norm, None);
                break;
            }
        };

        if let Some(ref next) = parent {
            tracing::info!(
                from = %cursor,
                to = %next,
                depth = depth + 1,
                "following Hub base_model parent"
            );
        }
        let next = parent.clone();
        parent_by_norm.insert(norm, parent);
        match next {
            Some(p) if !p.trim().is_empty() => cursor = p,
            _ => break,
        }
    }

    let resolved = resolve_root_hf_base_model(start, |repo| {
        let key = normalize_hf_repo_id(repo)?;
        parent_by_norm.get(&key).cloned().flatten()
    });

    if normalize_hf_repo_id(&resolved) != normalize_hf_repo_id(start) {
        tracing::info!(
            start = %start,
            resolved = %resolved,
            "resolved Hub base model via base_model crawl"
        );
    }
    resolved
}

fn base_model_repo_from_hf_response(model: &HfModelResponse) -> Option<String> {
    let mut ids: Vec<&str> = Vec::new();
    if let Some(base_models) = model.base_models.as_ref() {
        for entry in base_models.models.as_deref().unwrap_or_default() {
            if let Some(id) = entry.id.as_deref() {
                ids.push(id);
            }
        }
    }
    match model.card_data.as_ref().and_then(|c| c.base_model.as_ref()) {
        Some(HfCardBaseModel::One(id)) => ids.push(id.as_str()),
        Some(HfCardBaseModel::Many(many)) => {
            for id in many {
                ids.push(id.as_str());
            }
        }
        None => {}
    }
    first_hf_base_model_repo(ids).map(str::to_string)
}

/// Resolve canonical model id + family: Hub base model → GGUF metadata → download source.
fn resolve_model_id_and_family(
    source: &str,
    download_repo: &str,
    gguf_path: &Path,
    hf_base_repo: Option<&str>,
) -> Result<(String, String)> {
    if let Some(base) = hf_base_repo {
        let model_id = canonical_model_id_from_hf_repo(base).with_context(|| {
            format!("parse canonical model id from Hugging Face base model {base:?}")
        })?;
        let family = family_from_hf_repo(base)
            .with_context(|| format!("parse family from Hugging Face base model {base:?}"))?;
        tracing::info!(
            base_model = %base,
            model_id = %model_id,
            family = %family,
            "resolved model_id from Hugging Face Hub base model"
        );
        return Ok((model_id, family));
    }

    match canonical_model_id_from_gguf(gguf_path) {
        Ok(model_id) => {
            let family = family_from_gguf_or_hf_repo(gguf_path, download_repo)
                .context("derive family from GGUF metadata or download repo")?;
            Ok((model_id, family))
        }
        Err(err) => {
            let model_id = canonical_model_id_from_download_source(source).with_context(|| {
                format!("derive model_id from GGUF metadata or download source {source:?}")
            })?;
            let family = family_from_gguf_or_hf_repo(gguf_path, download_repo)
                .context("derive family from GGUF metadata or download repo")?;
            tracing::warn!(
                gguf = %gguf_path.display(),
                %err,
                fallback = %model_id,
                source,
                "Hub and GGUF missing base model metadata; using download source as model_id"
            );
            Ok((model_id, family))
        }
    }
}

fn normalize_tag(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// Resolve draft repo + filename from curated pairing and/or CLI overrides.
async fn resolve_draft_download(
    model_id: &str,
    target_tag: Option<&str>,
    draft_repo: Option<&str>,
    draft_tag: Option<&str>,
    draft_file_name: Option<&str>,
) -> Result<Option<(String, String, Option<u32>)>> {
    let effective_draft_tag = draft_tag.or(target_tag);
    let pairing = lookup_pairing(model_id, target_tag);

    if draft_file_name.is_none() && draft_repo.is_none() && pairing.is_none() {
        return Ok(None);
    }

    if let Some(notes) = pairing.as_ref().and_then(|p| p.notes.as_ref()) {
        println!("speculative_notes={notes}");
    }

    let repo = draft_repo
        .map(str::to_string)
        .or_else(|| pairing.as_ref().map(|p| p.draft_repo.clone()))
        .context("draft: set --draft-repo or download a target with a curated pairing")?;

    let file = if let Some(name) = draft_file_name {
        name.to_string()
    } else if let Some(ref p) = pairing {
        if let Some(f) = p.draft_hf_file(effective_draft_tag) {
            f.to_string()
        } else {
            resolve_gguf_file_by_tag(
                &repo,
                effective_draft_tag.context("draft: set --draft-tag or --tag")?,
            )
            .await?
        }
    } else {
        resolve_gguf_file_by_tag(
            &repo,
            effective_draft_tag.context("draft: set --draft-tag or --tag")?,
        )
        .await?
    };

    let n_draft = pairing.as_ref().and_then(|p| p.n_draft);
    Ok(Some((file, repo, n_draft)))
}

/// Same URL the Hub website uses: `GET /{repo}/resolve/main/{file}?download=true`.
/// Follows the CDN redirect and streams the assembled blob (not Xet chunk reconstruction).
fn hf_resolve_url(repo: &str, file: &str) -> Result<url::Url> {
    let repo = repo.trim().trim_matches('/');
    if !repo.contains('/') || repo.starts_with('/') {
        anyhow::bail!("Hugging Face repo id must be owner/name, got {repo}");
    }
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let mut url = url::Url::parse(&format!("{endpoint}/{repo}/resolve/main"))
        .with_context(|| format!("invalid Hugging Face repo id {repo}"))?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("Hugging Face resolve URL cannot-be-a-base"))?;
        for seg in file.split('/').filter(|s| !s.is_empty()) {
            segments.push(seg);
        }
    }
    url.query_pairs_mut().append_pair("download", "true");
    Ok(url)
}

fn hf_auth_token() -> Option<String> {
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(token) = std::env::var(key) {
            let token = token.trim().to_string();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    if let Ok(path) = std::env::var("HF_TOKEN_PATH") {
        if let Ok(token) = std::fs::read_to_string(path) {
            let token = token.trim().to_string();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    let home = std::env::var("HF_HOME")
        .ok()
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|home| PathBuf::from(home).join(".cache/huggingface"))
        });
    if let Some(token_path) = home.map(|dir| dir.join("token")) {
        if let Ok(token) = std::fs::read_to_string(token_path) {
            let token = token.trim().to_string();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    None
}

fn hf_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(format!("aqd/{}", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::limited(16))
        .build()
        .context("build Hugging Face HTTP client")
}

fn hf_request(
    client: &reqwest::Client,
    method: reqwest::Method,
    url: &url::Url,
    token: Option<&str>,
    resume_from: u64,
) -> reqwest::RequestBuilder {
    let mut request = client.request(method, url.clone());
    if let Some(token) = token.map(str::trim).filter(|token| !token.is_empty()) {
        request = request.bearer_auth(token);
    }
    if resume_from > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={resume_from}-"));
    }
    request
}

/// A cached `hf auth login` token is optional. Public Hub files download without
/// it, and an expired OAuth token makes Hugging Face return 401 for those files
/// too. Retry that 401 once with no `Authorization` header.
async fn send_hf(
    client: &reqwest::Client,
    method: reqwest::Method,
    url: &url::Url,
    resume_from: u64,
    token: Option<&str>,
) -> Result<(reqwest::Response, Option<String>)> {
    let response = hf_request(client, method.clone(), url, token, resume_from)
        .send()
        .await
        .with_context(|| format!("{method} {url}"))?;
    let had_token = token.map(str::trim).is_some_and(|token| !token.is_empty());
    if response.status() != reqwest::StatusCode::UNAUTHORIZED || !had_token {
        return Ok((response, None));
    }
    let detail = response.text().await.unwrap_or_default();
    tracing::warn!(
        %url,
        detail = %detail.trim(),
        "Hugging Face rejected the cached token; retrying without authentication"
    );
    let retry = hf_request(client, method.clone(), url, None, resume_from)
        .send()
        .await
        .with_context(|| format!("{method} {url} without authentication"))?;
    Ok((retry, Some(detail)))
}

fn hf_download_failure(
    repo: &str,
    file: &str,
    status: reqwest::StatusCode,
    body: &str,
    rejected_token: Option<&str>,
) -> String {
    let rejected = rejected_token
        .map(str::trim)
        .filter(|detail| !detail.is_empty());
    let hint = if status == reqwest::StatusCode::UNAUTHORIZED
        || status == reqwest::StatusCode::FORBIDDEN
    {
        match rejected {
            Some(_) => {
                " (cached Hugging Face token was rejected; anonymous access also failed — set a valid HF_TOKEN if the repo is gated or private)"
            }
            None => " (set HF_TOKEN if the repo is gated or private)",
        }
    } else {
        ""
    };
    let cached = rejected
        .map(|detail| format!(" Cached token: {detail}."))
        .unwrap_or_default();
    format!(
        "download {repo}/{file}: Hugging Face returned {status}{hint} {}{cached}",
        body.trim()
    )
}

fn partial_download_path(out: &Path) -> PathBuf {
    let mut name = out
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_else(|| "download".into());
    name.push(".partial");
    out.with_file_name(name)
}

fn content_length(response: &reqwest::Response) -> Option<u64> {
    response
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse().ok())
        .filter(|len| *len > 0)
}

fn content_range_total(response: &reqwest::Response) -> Option<u64> {
    let value = response
        .headers()
        .get(reqwest::header::CONTENT_RANGE)?
        .to_str()
        .ok()?;
    let total = value.rsplit('/').next()?;
    if total == "*" {
        return None;
    }
    total.parse().ok()
}

fn emit_throttled_progress(file: &str, bytes: u64, total: Option<u64>, last_emit_bytes: &mut u64) {
    let at_end = total.is_some_and(|t| t > 0 && bytes >= t);
    if !at_end && bytes.saturating_sub(*last_emit_bytes) < PROGRESS_EMIT_BYTES {
        return;
    }
    *last_emit_bytes = bytes;
    emit_progress_event(true, file, bytes, total);
}

/// Stream the Hub resolve URL (CDN), matching a browser download. Xet chunk
/// reconstruction is much slower for cold / newly uploaded GGUFs.
async fn download_hf_file(repo: &str, file: &str, out: &Path, progress_events: bool) -> Result<()> {
    let parent = out.parent().with_context(|| {
        format!(
            "download output missing parent directory: {}",
            out.display()
        )
    })?;
    tokio::fs::create_dir_all(parent)
        .await
        .with_context(|| format!("create {}", parent.display()))?;

    let url = hf_resolve_url(repo, file)?;
    let client = hf_http_client()?;
    let token = hf_auth_token();
    let partial = partial_download_path(out);

    if out.is_file() {
        let existing = tokio::fs::metadata(out).await?.len();
        if existing > 0 {
            let remote_len =
                match send_hf(&client, reqwest::Method::HEAD, &url, 0, token.as_deref()).await {
                    Ok((head, _)) if head.status().is_success() => {
                        content_length(&head).or_else(|| content_range_total(&head))
                    }
                    _ => None,
                };
            if remote_len.unwrap_or(existing) == existing {
                tracing::info!(
                    path = %out.display(),
                    bytes = existing,
                    "gguf already on disk, skipping Hub download"
                );
                if progress_events {
                    emit_progress_event(true, file, existing, Some(existing));
                }
                return Ok(());
            }
            tokio::fs::remove_file(out).await.ok();
        }
    }

    let resume_from = match tokio::fs::metadata(&partial).await {
        Ok(meta) => meta.len(),
        Err(_) => 0,
    };

    let (mut response, rejected_token) = send_hf(
        &client,
        reqwest::Method::GET,
        &url,
        resume_from,
        token.as_deref(),
    )
    .await?;
    tracing::info!(%url, status = %response.status(), "streaming Hugging Face resolve URL");
    let status = response.status();
    if resume_from > 0 && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        let existing = resume_from;
        tokio::fs::rename(&partial, out)
            .await
            .with_context(|| format!("move {} -> {}", partial.display(), out.display()))?;
        if progress_events {
            emit_progress_event(true, file, existing, Some(existing));
        }
        return Ok(());
    }
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        anyhow::bail!(
            "{}",
            hf_download_failure(repo, file, status, &body, rejected_token.as_deref())
        );
    }

    let restart = resume_from > 0 && status != reqwest::StatusCode::PARTIAL_CONTENT;
    let start_at = if restart { 0 } else { resume_from };
    let total = content_range_total(&response)
        .or_else(|| content_length(&response).map(|len| start_at.saturating_add(len)));

    if progress_events {
        emit_progress_event(true, file, start_at, total);
    }

    use tokio::io::AsyncWriteExt;
    let mut file_handle = if start_at > 0 {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&partial)
            .await
            .with_context(|| format!("open {}", partial.display()))?
    } else {
        tokio::fs::File::create(&partial)
            .await
            .with_context(|| format!("create {}", partial.display()))?
    };

    let mut downloaded = start_at;
    let mut last_emit = start_at;
    while let Some(chunk) = response
        .chunk()
        .await
        .with_context(|| format!("read body {repo}/{file}"))?
    {
        file_handle
            .write_all(&chunk)
            .await
            .with_context(|| format!("write {}", partial.display()))?;
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        if progress_events {
            emit_throttled_progress(file, downloaded, total, &mut last_emit);
        }
    }
    file_handle
        .flush()
        .await
        .with_context(|| format!("flush {}", partial.display()))?;
    drop(file_handle);

    if let Some(total) = total {
        if downloaded != total {
            anyhow::bail!(
                "download {repo}/{file}: incomplete file ({downloaded} of {total} bytes); retry to resume"
            );
        }
    }

    tokio::fs::rename(&partial, out)
        .await
        .with_context(|| format!("move {} -> {}", partial.display(), out.display()))?;

    if progress_events {
        emit_progress_event(true, file, downloaded, total.or(Some(downloaded)));
    }
    Ok(())
}

/// `--mtp 0` is off. `--mtp N` (N>0) writes `mtp.enabled` only when the GGUF has NextN tensors.
fn apply_mtp_flag(
    manifest: &mut ModelPackageManifest,
    gguf_path: &Path,
    mtp_n: u32,
    progress_events: bool,
) -> Result<()> {
    let has_nextn = gguf_split_parts_on_disk(gguf_path)
        .with_context(|| format!("discover GGUF split parts for {}", gguf_path.display()))?
        .iter()
        .map(|part| {
            GgufFile::open(part)
                .with_context(|| format!("open {} to detect NextN tensors", part.display()))
        })
        .collect::<Result<Vec<_>>>()?
        .iter()
        .any(GgufFile::has_nextn_tensors);
    if !has_nextn {
        if mtp_n > 0 {
            tracing::info!(mtp_n, path = %gguf_path.display(), "ignoring --mtp; GGUF has no NextN tensors");
            if !progress_events {
                println!("mtp ignored (--mtp {mtp_n}; GGUF has no NextN tensors)");
            }
        }
        return Ok(());
    }
    if mtp_n == 0 {
        manifest.mtp = None;
        return Ok(());
    }
    manifest.mtp = Some(MtpConfig {
        enabled: true,
        draft_model_path: None,
        n_max: Some(mtp_n),
    });
    tracing::info!(n_max = mtp_n, path = %gguf_path.display(), "native MTP enabled in model-package.json");
    if !progress_events {
        println!("mtp=enabled n_max={mtp_n}");
    }
    Ok(())
}

fn build_manifest_from_gguf(
    gguf_path: &Path,
    model_id: &str,
    family: &str,
) -> Result<ModelPackageManifest> {
    let probe = probe_gguf(gguf_path, Some(model_id))
        .with_context(|| format!("probe gguf {}", gguf_path.display()))?;
    let part_paths = gguf_split_parts_on_disk(gguf_path)
        .with_context(|| format!("discover GGUF split parts for {}", gguf_path.display()))?;
    let total_bytes = if part_paths.len() > 1 {
        part_paths
            .iter()
            .map(|part| {
                std::fs::metadata(part)
                    .with_context(|| format!("stat {}", part.display()))
                    .map(|meta| meta.len())
            })
            .sum::<Result<u64>>()?
    } else {
        probe.total_bytes
    };
    let weight_sha256 =
        sha256_file(gguf_path).with_context(|| format!("hash gguf {}", gguf_path.display()))?;
    let shard_count = required_shard_count(total_bytes, probe.n_layers)?;
    let filename = gguf_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    let shards = make_even_shards(
        filename,
        total_bytes,
        probe.n_layers,
        shard_count,
        Some(weight_sha256.clone()),
    );

    let weight_samples = generate_weight_samples_with_digest(
        gguf_path,
        WEIGHT_SAMPLE_COUNT,
        WEIGHT_SAMPLE_LEN,
        Some(&weight_sha256),
    )
    .with_context(|| format!("sample gguf {}", gguf_path.display()))?;

    let mut manifest = ModelPackageManifest {
        model_id: model_id.to_string(),
        family: family.to_string(),
        total_bytes,
        n_layers: probe.n_layers,
        hidden_dim: probe.hidden_dim,
        n_kv_heads: probe.n_kv_heads,
        n_attn_heads: probe.n_attn_heads,
        head_dim: probe.head_dim,
        head_dim_v: probe.head_dim_v,
        kv_layers: probe.kv_layers,
        kv_elems_per_layer: probe.kv_elems_per_layer,
        vocab_size: 0,
        valid_split_layers: vec![],
        shards,
        moe_layers: vec![],
        expert_shards: vec![],
        speculative_draft: None,
        mtp: None,
        mtp_head: None,
        package_format: Some("layer-package-v1".into()),
        engine: None,
        weight_samples,
        source_weights: None,
    };
    // Align with the two-half package workflow: certified midpoint only.
    manifest.valid_split_layers = midpoint_valid_split_layers(probe.n_layers);
    Ok(manifest)
}

fn required_shard_count(total_bytes: u64, n_layers: u32) -> Result<u32> {
    let mut count = 1u32;
    while (total_bytes + u64::from(count) - 1) / u64::from(count) > MAX_SHARD_BYTES {
        count += 1;
        if count > n_layers.max(2) {
            anyhow::bail!(
                "cannot satisfy <=12GB shard budget: total_bytes={total_bytes}, n_layers={n_layers}"
            );
        }
    }
    Ok(count)
}

fn make_even_shards(
    filename: &str,
    total_bytes: u64,
    n_layers: u32,
    shard_count: u32,
    sha256: Option<String>,
) -> Vec<ShardRef> {
    let mut shards = Vec::with_capacity(shard_count as usize);
    let mut assigned_bytes = 0u64;
    for i in 0..shard_count {
        let start = i * n_layers / shard_count;
        let end = ((i + 1) * n_layers / shard_count).saturating_sub(1);
        let layer_count = end.saturating_sub(start) + 1;
        let mut bytes = total_bytes * u64::from(layer_count) / u64::from(n_layers.max(1));
        if i + 1 == shard_count {
            bytes = total_bytes.saturating_sub(assigned_bytes);
        } else {
            assigned_bytes = assigned_bytes.saturating_add(bytes);
        }
        shards.push(ShardRef {
            path: filename.to_string(),
            layer_start: start,
            layer_end: end,
            bytes,
            shard_kind: None,
            sha256: sha256.clone(),
            weight_samples: Vec::new(),
        });
    }
    shards
}

#[cfg(test)]
mod tests {
    use super::{
        hf_download_failure, hf_gguf_basename, hf_http_client, hf_resolve_url,
        mlx_keeps_snapshot_file, mlx_slice_is_final, model_dir_stem_for_gguf, send_hf, verify_mtp_head,
        MemoryReportJson,
    };

    fn names(files: &[&str]) -> Vec<String> {
        files.iter().map(|f| f.to_string()).collect()
    }

    #[test]
    fn download_format_follows_the_repo() {
        use super::{is_gguf_name, repo_download_format, DownloadFormat};
        let gguf = names(&["README.md", "model-package.json", "m-Q4_K_M.gguf", "m-Q4_K_M-layers-0-16.gguf"]);
        let mlx = names(&["config.json", "model.safetensors", "layers-0-16/model.safetensors"]);
        let both = [gguf.clone(), mlx.clone()].concat();
        let r = "o/r";
        assert_eq!(repo_download_format(r, &gguf, true).unwrap(), DownloadFormat::Gguf);
        assert_eq!(repo_download_format(r, &gguf, false).unwrap(), DownloadFormat::Gguf);
        assert_eq!(repo_download_format(r, &mlx, true).unwrap(), DownloadFormat::Mlx);
        assert_eq!(repo_download_format(r, &both, true).unwrap(), DownloadFormat::Mlx);
        assert_eq!(repo_download_format(r, &both, false).unwrap(), DownloadFormat::Gguf);
        assert!(repo_download_format(r, &mlx, false).is_err());
        assert!(repo_download_format(r, &names(&["README.md"]), true).is_err());
        assert!(is_gguf_name("Qwen3-14B-Q4_K_M.gguf"));
        assert!(is_gguf_name("https://huggingface.co/a/b?show_file_info=x.GGUF"));
        assert!(!is_gguf_name("layers-0-20/model.safetensors"));
    }

    #[test]
    fn default_gguf_is_the_full_model() {
        use super::pick_default_gguf;
        let r = "o/r";
        // the package's full weights win
        let repo = names(&["m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-Q4_K_M-layers-0-16.gguf"]);
        assert_eq!(pick_default_gguf(r, &repo, Some("m-Q4_K_M.gguf")).unwrap(), names(&["m-Q4_K_M.gguf"]));
        // a packaged path that is not in the repo is ignored
        let err = pick_default_gguf(r, &repo, Some("gone.gguf")).unwrap_err().to_string();
        assert!(err.contains("m-Q4_K_M.gguf, m-Q8_0.gguf"), "{err}");
        // one full model among slices and auxiliary files
        let repo = names(&["m-Q4_K_M.gguf", "m-Q4_K_M-layers-0-16.gguf", "m-Q4_K_M-layers-16-32.gguf", "mmproj-m.gguf"]);
        assert_eq!(pick_default_gguf(r, &repo, None).unwrap(), names(&["m-Q4_K_M.gguf"]));
        // a multi-file set counts once
        let repo = names(&["Q8/m-00002-of-00002.gguf", "Q8/m-00001-of-00002.gguf"]);
        assert_eq!(
            pick_default_gguf(r, &repo, None).unwrap(),
            names(&["Q8/m-00001-of-00002.gguf", "Q8/m-00002-of-00002.gguf"])
        );
        // only slices
        assert!(pick_default_gguf(r, &names(&["m-layers-0-16.gguf"]), None).is_err());
    }

    #[test]
    fn resolve_url_matches_hub_browser_download() {
        let url =
            hf_resolve_url("aquaduck/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf").unwrap();
        assert_eq!(
            url.as_str(),
            "https://huggingface.co/aquaduck/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf?download=true"
        );
    }

    #[test]
    fn resolve_url_encodes_nested_filename() {
        let url = hf_resolve_url("org/model", "subdir/weights #1.gguf").unwrap();
        assert_eq!(
            url.path(),
            "/org/model/resolve/main/subdir/weights%20%231.gguf"
        );
        assert_eq!(url.query(), Some("download=true"));
    }

    #[test]
    fn resolve_url_rejects_unqualified_repo() {
        assert!(hf_resolve_url("gpt2", "model.gguf").is_err());
    }

    #[test]
    fn basename_strips_unsloth_quant_folder() {
        assert_eq!(
            hf_gguf_basename("UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf"),
            "Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf"
        );
    }

    #[test]
    fn memory_report_json_uses_decimal_gb() {
        let payload = MemoryReportJson {
            detected_bytes: 55_000_000_000,
            detected_gb: 55.0,
        };
        let json = serde_json::to_string(&payload).unwrap();
        assert!(json.contains("\"detected_bytes\":55000000000"));
        assert!(json.contains("\"detected_gb\":55.0") || json.contains("\"detected_gb\":55"));
    }

    #[test]
    fn model_dir_stem_strips_llama_split_suffix() {
        assert_eq!(
            model_dir_stem_for_gguf("Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf"),
            "Qwen3.8-Flash-Next-UD-Q3_K_XL"
        );
        assert_eq!(
            model_dir_stem_for_gguf("qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            "qwen2.5-0.5b-instruct-q4_k_m"
        );
    }

    #[test]
    fn mlx_slice_download_skips_sibling_shard_and_full_parts() {
        let slice = Some("layers-0-32/model.safetensors");
        assert!(mlx_keeps_snapshot_file(
            "layers-0-32/model.safetensors",
            slice,
            false
        ));
        assert!(mlx_keeps_snapshot_file("layers-0-32/config.json", slice, false));
        assert!(mlx_keeps_snapshot_file("layers-0-32/tokenizer.json", slice, false));
        assert!(mlx_keeps_snapshot_file("model-package.json", slice, false));
        assert!(!mlx_keeps_snapshot_file(
            "layers-32-64/model.safetensors",
            slice,
            false
        ));
        assert!(!mlx_keeps_snapshot_file(
            "model-00001-of-00003.safetensors",
            slice,
            false
        ));
        assert!(!mlx_keeps_snapshot_file("config.json", slice, false));
    }

    #[test]
    fn download_failure_names_a_rejected_cached_token() {
        let message = hf_download_failure(
            "aquaduck/Ornith-1.5-9B-GGUF",
            "Ornith-1.5-9B-Q4_K_M.gguf",
            reqwest::StatusCode::UNAUTHORIZED,
            "access denied",
            Some("OAuth token has expired"),
        );
        assert!(message.contains("401 Unauthorized"));
        assert!(message.contains("cached Hugging Face token was rejected"));
        assert!(message.contains("OAuth token has expired"));
    }

    #[tokio::test]
    async fn expired_token_retries_public_download_without_auth() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buf = vec![0u8; 8192];
                    let mut n = 0usize;
                    loop {
                        if n == buf.len() {
                            break;
                        }
                        let read = socket.read(&mut buf[n..]).await.unwrap_or(0);
                        if read == 0 {
                            break;
                        }
                        n += read;
                        if buf[..n].windows(4).any(|window| window == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let authed = req.to_ascii_lowercase().contains("authorization:");
                    let (status, body) = if authed {
                        (
                            "401 Unauthorized",
                            "OAuth token has expired: \"exp\" claim timestamp check failed",
                        )
                    } else {
                        ("200 OK", "gguf-bytes")
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let client = hf_http_client().unwrap();
        let url = url::Url::parse(&format!(
            "http://{addr}/aquaduck/Ornith-1.5-9B-GGUF/resolve/main/weights.gguf?download=true"
        ))
        .unwrap();
        let (response, rejected) = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            send_hf(
                &client,
                reqwest::Method::GET,
                &url,
                0,
                Some("expired-oauth-token"),
            ),
        )
        .await
        .expect("download retry timed out")
        .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let detail = rejected.expect("expired token detail");
        assert!(detail.contains("OAuth token has expired"));
        assert_eq!(response.text().await.unwrap(), "gguf-bytes");
    }

    #[tokio::test]
    async fn missing_token_does_not_retry_unauthorized() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_task = std::sync::Arc::clone(&hits);
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                hits_task.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut buf = vec![0u8; 8192];
                let _ = socket.read(&mut buf).await;
                let body = "gated";
                let resp = format!(
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            }
        });

        let client = hf_http_client().unwrap();
        let url =
            url::Url::parse(&format!("http://{addr}/org/gated/resolve/main/file.gguf")).unwrap();
        let (response, rejected) = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            send_hf(&client, reqwest::Method::GET, &url, 0, None),
        )
        .await
        .expect("unauthenticated request timed out")
        .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::UNAUTHORIZED);
        assert!(rejected.is_none());
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn mlx_final_slice_keeps_mtp_head_only() {
        let names: Vec<String> = ["layers-0-32/model.safetensors", "layers-32-64/model.safetensors", "mtp.safetensors"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(mlx_slice_is_final(&names, Some("layers-32-64/model.safetensors")));
        assert!(!mlx_slice_is_final(&names, Some("layers-0-32/model.safetensors")));
        assert!(!mlx_slice_is_final(&names, None));
        assert!(mlx_keeps_snapshot_file("mtp.safetensors", Some("layers-32-64/model.safetensors"), true));
        assert!(!mlx_keeps_snapshot_file("mtp.safetensors", Some("layers-0-32/model.safetensors"), false));
        assert!(mlx_keeps_snapshot_file("mtp.safetensors", None, false));
    }

    #[test]
    fn mtp_head_verification_checks_size_and_digest() {
        let root = std::env::temp_dir().join(format!("aqd-mtp-head-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        struct Dir(std::path::PathBuf);
        impl Dir {
            fn path(&self) -> &std::path::Path {
                &self.0
            }
        }
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = Dir(root);
        let head = |bytes: u64, sha: Option<&str>| aqd_model_package::MtpHeadFile {
            path: "mtp.safetensors".into(),
            bytes,
            sha256: sha.map(str::to_string),
        };
        // absent (non-final stage): fine
        verify_mtp_head(dir.path(), &head(3, None)).unwrap();
        std::fs::write(dir.path().join("mtp.safetensors"), b"abc").unwrap();
        verify_mtp_head(dir.path(), &head(3, None)).unwrap();
        assert!(verify_mtp_head(dir.path(), &head(4, None)).is_err());
        let sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        verify_mtp_head(dir.path(), &head(3, Some(sha))).unwrap();
        assert!(verify_mtp_head(dir.path(), &head(3, Some(&"0".repeat(64)))).is_err());
    }

    #[test]
    fn mlx_full_download_keeps_entire_snapshot() {
        assert!(mlx_keeps_snapshot_file(
            "model-00001-of-00003.safetensors", None, false));
        assert!(mlx_keeps_snapshot_file(
            "layers-0-32/model.safetensors", None, false));
        assert!(mlx_keeps_snapshot_file(
            "layers-32-64/model.safetensors", None, false));
        assert!(mlx_keeps_snapshot_file("config.json", None, false));
        assert!(mlx_keeps_snapshot_file("layers-0-32/config.json", None, false));
        assert!(mlx_keeps_snapshot_file("layers-32-64/tokenizer.json", None, false));
    }
}
