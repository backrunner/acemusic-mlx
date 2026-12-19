use acemusic_mlx::{
    default_models_root, ensure_flash_weights, probe_hardware, resolve_flash_dir,
    write_wav_24bit_atomic, AceError, AceMusicEngine, DitSampler, EngineConfig, GenerationRequest,
    DEFAULT_TARGET_LUFS,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 23767;

struct TaskState {
    action_id: String,
    args: Value,
    status: String,
    finished_at: Option<Instant>,
    cancelled: Arc<AtomicBool>,
    result_payload: Option<Value>,
    error: Option<String>,
}

struct DaemonManager {
    models_dir: Option<PathBuf>,
    staging_root: PathBuf,
    tasks: Mutex<HashMap<String, Arc<Mutex<TaskState>>>>,
    tx: mpsc::Sender<Option<String>>,
    engine: Arc<Mutex<Option<AceMusicEngine>>>,
    seq: AtomicU64,
}

impl DaemonManager {
    fn new(models_dir: Option<PathBuf>, staging_root: PathBuf, idle_ttl_secs: u64) -> Arc<Self> {
        let _ = std::fs::create_dir_all(&staging_root);
        let (tx, rx) = mpsc::channel::<Option<String>>();
        let engine_slot: Arc<Mutex<Option<AceMusicEngine>>> = Arc::new(Mutex::new(None));

        let mgr = Arc::new(Self {
            models_dir,
            staging_root,
            tasks: Mutex::new(HashMap::new()),
            tx,
            engine: engine_slot,
            seq: AtomicU64::new(1),
        });

        let worker_mgr = Arc::clone(&mgr);
        std::thread::Builder::new()
            .name("acemusic-mlx-gpu-worker".into())
            .spawn(move || worker_mgr.worker_loop(rx, Duration::from_secs(idle_ttl_secs)))
            .expect("failed to spawn GPU worker thread");

        mgr
    }

    fn unload_models(&self) {
        if let Ok(mut guard) = self.engine.lock() {
            if let Some(eng) = guard.as_ref() {
                eng.unload_all();
            }
            *guard = None;
        }
    }

    fn submit(&self, action_id: String, args: Value) -> Value {
        let id_num = self.seq.fetch_add(1, Ordering::Relaxed);
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let task_id = format!("ace_{now_ms:x}_{id_num:04x}");

        let st = Arc::new(Mutex::new(TaskState {
            action_id,
            args,
            status: "Queued...".into(),
            finished_at: None,
            cancelled: Arc::new(AtomicBool::new(false)),
            result_payload: None,
            error: None,
        }));

        {
            let mut map = self.tasks.lock().unwrap();
            if map.len() > 64 {
                let expired: Vec<String> = map
                    .iter()
                    .filter_map(|(k, v)| {
                        v.lock()
                            .ok()
                            .and_then(|g| g.finished_at.map(|t| (k.clone(), t)))
                    })
                    .map(|(k, _)| k)
                    .take(16)
                    .collect();
                for k in expired {
                    map.remove(&k);
                    let _ = std::fs::remove_dir_all(self.staging_root.join(&k));
                }
            }
            map.insert(task_id.clone(), st);
        }
        let _ = self.tx.send(Some(task_id.clone()));
        json!({ "taskId": task_id, "status": "Queued..." })
    }

    fn status(&self, task_id: &str) -> Value {
        let map = self.tasks.lock().unwrap();
        let Some(rec) = map.get(task_id) else {
            return json!({
                "taskId": task_id,
                "status": "failed",
                "error": format!("Unknown taskId: {task_id}")
            });
        };
        let g = rec.lock().unwrap();
        if let Some(payload) = &g.result_payload {
            let mut out = payload.clone();
            if let Some(obj) = out.as_object_mut() {
                obj.insert("taskId".into(), json!(task_id));
                obj.insert("status".into(), json!("completed"));
            }
            return out;
        }
        if let Some(err) = &g.error {
            return json!({
                "taskId": task_id,
                "status": g.status,
                "error": err,
            });
        }
        json!({ "taskId": task_id, "status": g.status })
    }

    fn cancel(&self, task_id: &str) -> Value {
        let map = self.tasks.lock().unwrap();
        let Some(rec) = map.get(task_id) else {
            return json!({ "ok": false, "taskId": task_id });
        };
        let mut g = rec.lock().unwrap();
        g.cancelled.store(true, Ordering::SeqCst);
        if g.finished_at.is_none() {
            g.status = "cancelled".into();
            g.error = Some("Task cancelled".into());
        }
        json!({ "ok": true, "taskId": task_id, "status": "cancelled" })
    }

    fn execute_generate_direct(
        &self,
        args: &Value,
        out_wav_override: Option<&Path>,
    ) -> Result<Value, String> {
        let prompt = args
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if prompt.is_empty() {
            return Err("Prompt is required".into());
        }

        let precision = args
            .get("precision")
            .and_then(Value::as_str)
            .unwrap_or("4-bit");
        let bits: u8 = if precision == "8-bit" { 8 } else { 4 };
        let loop_depth: u8 = args
            .get("loopDepth")
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
            })
            .unwrap_or(2) as u8;

        let mut guard = self.engine.lock().unwrap();
        let needs_reload = match guard.as_ref() {
            None => true,
            Some(eng) => eng.config().weight_bits != bits || eng.config().loop_depth != loop_depth,
        };
        if needs_reload {
            *guard = None;
            let eng = AceMusicEngine::new(
                self.models_dir.as_deref(),
                EngineConfig {
                    weight_bits: bits,
                    loop_depth,
                    use_custom_metal: true,
                    keep_models_resident: None,
                },
            )
            .map_err(|e| e.to_string())?;
            *guard = Some(eng);
        }
        let eng = guard.as_ref().unwrap();

        let bpm = args.get("bpm").and_then(Value::as_f64).map(|v| v as f32);
        let dur_sec = args
            .get("durationSeconds")
            .and_then(Value::as_f64)
            .unwrap_or(24.0) as f32;
        let dur_beats = args.get("durationBeats").and_then(Value::as_f64);
        let time_sig = args
            .get("timeSignature")
            .and_then(Value::as_array)
            .and_then(|arr| {
                if arr.len() >= 2 {
                    Some((arr[0].as_u64()? as u32, arr[1].as_u64()? as u32))
                } else {
                    None
                }
            });
        let seed = args
            .get("seed")
            .and_then(Value::as_i64)
            .filter(|&s| s >= 0)
            .map(|s| s as u64);
        let dit_sampler = args
            .get("sampler")
            .and_then(Value::as_str)
            .and_then(DitSampler::from_name)
            .unwrap_or(DitSampler::Midpoint);
        let steps = args
            .get("steps")
            .and_then(Value::as_u64)
            .map(|s| s as u32)
            .unwrap_or_else(|| dit_sampler.default_steps());
        let streaming = args
            .get("streaming")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let req = GenerationRequest {
            prompt: prompt.clone(),
            lyrics: args
                .get("lyrics")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            abc_score: args
                .get("abcScore")
                .and_then(Value::as_str)
                .map(str::to_string),
            instrumental: args
                .get("instrumental")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            duration_seconds: dur_sec,
            bpm,
            time_signature: time_sig,
            keyscale: args
                .get("keyscale")
                .and_then(Value::as_str)
                .map(str::to_string),
            seed,
            dit_sampler,
            steps,
            cfg_scale: 1.0,
            use_abc_planning: args
                .get("useAbcPlanning")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            streaming_first_chunk: streaming,
            fast_plan: args
                .get("fastPlan")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            master_target_lufs: Some(DEFAULT_TARGET_LUFS),
        };

        let out = eng.generate(&req).map_err(|e| e.to_string())?;
        let wav_path = match out_wav_override {
            Some(p) => p.to_path_buf(),
            None => self
                .staging_root
                .join(format!("direct_{}/00-generated-mix.wav", out.seed)),
        };
        write_wav_24bit_atomic(&wav_path, &out.pcm_interleaved_f32, out.sample_rate)
            .map_err(|e| e.to_string())?;

        let actual_beats = bpm
            .map(|b| {
                ((out.duration_seconds as f64) * (b as f64) / 60.0 * 10000.0).round() / 10000.0
            })
            .or(dur_beats);
        let label_prompt: String = prompt.chars().take(36).collect();
        let mut take = json!({
            "label": format!("ACE V1 · {} (seed {})", label_prompt, out.seed),
            "path": wav_path.to_string_lossy(),
        });
        if let Some(ab) = actual_beats.filter(|&b| b > 0.0) {
            take.as_object_mut()
                .unwrap()
                .insert("durationBeats".into(), json!(ab));
        }

        Ok(json!({
            "ok": true,
            "kind": "audioTakes",
            "path": wav_path.to_string_lossy(),
            "sampleRate": out.sample_rate,
            "durationSeconds": out.duration_seconds,
            "seed": out.seed,
            "planText": out.plan_text,
            "abcScore": out.abc_score,
            "takes": [take],
            "metrics": out.metrics,
        }))
    }

    fn worker_loop(&self, rx: mpsc::Receiver<Option<String>>, idle_ttl: Duration) {
        let mut last_active = Instant::now();
        loop {
            match rx.recv_timeout(Duration::from_secs(15)) {
                Ok(Some(task_id)) => {
                    let rec_opt = { self.tasks.lock().unwrap().get(&task_id).cloned() };
                    let Some(rec) = rec_opt else { continue };
                    let (action_id, args, cancel_flag) = {
                        let g = rec.lock().unwrap();
                        if g.cancelled.load(Ordering::SeqCst) {
                            continue;
                        }
                        (
                            g.action_id.clone(),
                            g.args.clone(),
                            Arc::clone(&g.cancelled),
                        )
                    };
                    let res = self.run_queued_task(&task_id, &action_id, &args, &rec, &cancel_flag);
                    let mut g = rec.lock().unwrap();
                    match res {
                        Ok(payload) => {
                            if g.cancelled.load(Ordering::SeqCst) {
                                g.status = "cancelled".into();
                                g.error = Some("Task cancelled".into());
                            } else {
                                g.status = "completed".into();
                                g.result_payload = Some(payload);
                            }
                        }
                        Err(AceError::Cancelled) => {
                            g.status = "cancelled".into();
                            g.error = Some("Task cancelled".into());
                        }
                        Err(err) => {
                            g.status = "failed".into();
                            g.error = Some(err.to_string());
                        }
                    }
                    g.finished_at = Some(Instant::now());
                    last_active = Instant::now();
                }
                Ok(None) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if last_active.elapsed() > idle_ttl {
                        self.unload_models();
                        last_active = Instant::now();
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    fn run_queued_task(
        &self,
        task_id: &str,
        action_id: &str,
        args: &Value,
        rec: &Arc<Mutex<TaskState>>,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<Value, AceError> {
        if !matches!(action_id, "generate_music" | "retake_music") {
            return Err(AceError::Inference(format!(
                "Unsupported acemusic-mlx action: {action_id}"
            )));
        }

        let prompt = args
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if prompt.is_empty() {
            return Err(AceError::PlanParse("Prompt is required".into()));
        }

        let precision = args
            .get("precision")
            .and_then(Value::as_str)
            .unwrap_or("4-bit");
        let bits: u8 = if precision == "8-bit" { 8 } else { 4 };
        let loop_depth: u8 = args
            .get("loopDepth")
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
            })
            .unwrap_or(2) as u8;

        let mut guard = self.engine.lock().unwrap();
        let needs_reload = match guard.as_ref() {
            None => true,
            Some(eng) => eng.config().weight_bits != bits || eng.config().loop_depth != loop_depth,
        };
        if needs_reload {
            {
                let mut g = rec.lock().unwrap();
                g.status = "Loading native ACE-Music-V1 MLX weights...".into();
            }
            *guard = None;
            let eng = AceMusicEngine::new(
                self.models_dir.as_deref(),
                EngineConfig {
                    weight_bits: bits,
                    loop_depth,
                    use_custom_metal: true,
                    keep_models_resident: None,
                },
            )?;
            *guard = Some(eng);
        }
        let eng = guard.as_ref().unwrap();

        let bpm = args.get("bpm").and_then(Value::as_f64).map(|v| v as f32);
        let dur_sec = args
            .get("durationSeconds")
            .and_then(Value::as_f64)
            .unwrap_or(24.0) as f32;
        let dur_beats = args.get("durationBeats").and_then(Value::as_f64);
        let time_sig = args
            .get("timeSignature")
            .and_then(Value::as_array)
            .and_then(|arr| {
                if arr.len() >= 2 {
                    Some((arr[0].as_u64()? as u32, arr[1].as_u64()? as u32))
                } else {
                    None
                }
            });
        let seed = args
            .get("seed")
            .and_then(Value::as_i64)
            .filter(|&s| s >= 0)
            .map(|s| s as u64);

        let dit_sampler = args
            .get("sampler")
            .and_then(Value::as_str)
            .and_then(DitSampler::from_name)
            .unwrap_or(DitSampler::Midpoint);
        let steps = args
            .get("steps")
            .and_then(Value::as_u64)
            .map(|s| s as u32)
            .unwrap_or_else(|| dit_sampler.default_steps());

        let req = GenerationRequest {
            prompt: prompt.clone(),
            lyrics: args
                .get("lyrics")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            abc_score: args
                .get("abcScore")
                .and_then(Value::as_str)
                .map(str::to_string),
            instrumental: args
                .get("instrumental")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            duration_seconds: dur_sec,
            bpm,
            time_signature: time_sig,
            keyscale: None,
            seed,
            dit_sampler,
            steps,
            cfg_scale: 1.0,
            use_abc_planning: false,
            streaming_first_chunk: false,
            fast_plan: args
                .get("fastPlan")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            master_target_lufs: Some(DEFAULT_TARGET_LUFS),
        };

        let rec_prog = Arc::clone(rec);
        let mut progress_cb = |msg: &str| {
            if let Ok(mut g) = rec_prog.lock() {
                if !g.cancelled.load(Ordering::Relaxed) && g.finished_at.is_none() {
                    g.status = msg.chars().take(240).collect();
                }
            }
        };
        let cancel_fn = || cancel_flag.load(Ordering::Relaxed);

        let out =
            eng.generate_with_callbacks(&req, Some(&mut progress_cb), None, Some(&cancel_fn))?;

        let wav_path = self.staging_root.join(task_id).join("00-generated-mix.wav");
        write_wav_24bit_atomic(&wav_path, &out.pcm_interleaved_f32, out.sample_rate)?;

        let actual_beats = bpm
            .map(|b| {
                ((out.duration_seconds as f64) * (b as f64) / 60.0 * 10000.0).round() / 10000.0
            })
            .or(dur_beats);
        let label_prompt: String = prompt.chars().take(36).collect();
        let mut take = json!({
            "label": format!("ACE V1 · {} (seed {})", label_prompt, out.seed),
            "path": wav_path.to_string_lossy(),
        });
        if let Some(ab) = actual_beats.filter(|&b| b > 0.0) {
            take.as_object_mut()
                .unwrap()
                .insert("durationBeats".into(), json!(ab));
        }

        Ok(json!({
            "kind": "audioTakes",
            "takes": [take],
            "metrics": out.metrics,
        }))
    }
}

fn parse_flag(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn has_switch(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn respond_json(req: tiny_http::Request, status: u16, body: &Value) {
    let data = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let header = tiny_http::Header::from_bytes(
        &b"Content-Type"[..],
        &b"application/json; charset=utf-8"[..],
    )
    .unwrap();
    let resp = tiny_http::Response::from_data(data)
        .with_status_code(status)
        .with_header(header);
    let _ = req.respond(resp);
}

pub fn serve_daemon(
    host: &str,
    port: u16,
    models_dir: Option<PathBuf>,
    staging_dir: Option<PathBuf>,
) {
    let staging = staging_dir.unwrap_or_else(|| {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("Library/Caches/AceMusicMLX/staging")
    });
    let mgr = DaemonManager::new(models_dir.clone(), staging, 900);
    let bind_addr = format!("{host}:{port}");
    let server = tiny_http::Server::http(&bind_addr)
        .unwrap_or_else(|e| panic!("Failed to bind acemusic-mlx daemon on {bind_addr}: {e}"));
    eprintln!("[acemusic-mlx] Native C++20/Metal MLX daemon listening on http://{bind_addr}");

    for mut req in server.incoming_requests() {
        let mgr_ref = Arc::clone(&mgr);
        let models_ref = models_dir.clone();
        std::thread::spawn(move || {
            let url_path = req.url().split('?').next().unwrap_or("/").to_string();
            if req.method() == &tiny_http::Method::Get && url_path.starts_with("/health") {
                let hw = probe_hardware().ok();
                let flash = resolve_flash_dir(models_ref.as_deref(), 4)
                    .ok()
                    .map(|p| p.to_string_lossy().into_owned());
                respond_json(
                    req,
                    200,
                    &json!({
                        "ok": true,
                        "service": "acemusic-mlx.native",
                        "engine": "rust-cpp20-libmlx-metal",
                        "flashDir": flash,
                        "hardware": hw,
                    }),
                );
                return;
            }

            if req.method() != &tiny_http::Method::Post {
                respond_json(req, 404, &json!({ "error": "Not found" }));
                return;
            }

            let mut body_bytes = Vec::new();
            if req.as_reader().read_to_end(&mut body_bytes).is_err() {
                respond_json(req, 400, &json!({ "error": "Failed to read request body" }));
                return;
            }
            let body: Value = if body_bytes.is_empty() {
                json!({})
            } else {
                match serde_json::from_slice(&body_bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        respond_json(req, 400, &json!({ "error": format!("Invalid JSON: {e}") }));
                        return;
                    }
                }
            };

            match url_path.as_str() {
                "/v1/generate" => {
                    let out_wav = body
                        .get("outputPath")
                        .and_then(Value::as_str)
                        .map(PathBuf::from);
                    match mgr_ref.execute_generate_direct(&body, out_wav.as_deref()) {
                        Ok(res) => respond_json(req, 200, &res),
                        Err(err) => respond_json(req, 500, &json!({ "ok": false, "error": err })),
                    }
                }
                "/tasks/submit" => {
                    let action = body
                        .get("actionId")
                        .and_then(Value::as_str)
                        .unwrap_or("generate_music")
                        .to_string();
                    let args = body.get("arguments").cloned().unwrap_or_else(|| json!({}));
                    respond_json(req, 200, &mgr_ref.submit(action, args));
                }
                "/tasks/status" => {
                    let tid = body.get("taskId").and_then(Value::as_str).unwrap_or("");
                    respond_json(req, 200, &mgr_ref.status(tid));
                }
                "/tasks/cancel" => {
                    let tid = body.get("taskId").and_then(Value::as_str).unwrap_or("");
                    respond_json(req, 200, &mgr_ref.cancel(tid));
                }
                "/models/unload" => {
                    mgr_ref.unload_models();
                    respond_json(req, 200, &json!({ "ok": true }));
                }
                "/mcp" => {
                    let rpc_id = body.get("id").cloned();
                    let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                    let params = body.get("params").cloned().unwrap_or_else(|| json!({}));
                    let Some(id_val) = rpc_id else {
                        let _ = req.respond(tiny_http::Response::empty(202));
                        return;
                    };
                    let result = match method {
                        "initialize" => Ok(json!({
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "acemusic-mlx", "version": "0.1.0" }
                        })),
                        "ping" => Ok(json!({})),
                        "tools/list" => Ok(json!({ "tools": mcp_tools_schema() })),
                        "tools/call" => {
                            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                            let args = params
                                .get("arguments")
                                .cloned()
                                .unwrap_or_else(|| json!({}));
                            let payload = match name {
                                "get_task_status" => mgr_ref.status(
                                    args.get("taskId").and_then(Value::as_str).unwrap_or(""),
                                ),
                                "cancel_task" => mgr_ref.cancel(
                                    args.get("taskId").and_then(Value::as_str).unwrap_or(""),
                                ),
                                other => mgr_ref.submit(other.to_string(), args),
                            };
                            Ok(json!({
                                "content": [{ "type": "text", "text": payload.to_string() }],
                                "structuredContent": payload,
                            }))
                        }
                        other => Err(format!("Unknown MCP method: {other}")),
                    };
                    match result {
                        Ok(res) => respond_json(
                            req,
                            200,
                            &json!({ "jsonrpc": "2.0", "id": id_val, "result": res }),
                        ),
                        Err(msg) => respond_json(
                            req,
                            200,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id_val,
                                "error": { "code": -32601, "message": msg }
                            }),
                        ),
                    }
                }
                _ => respond_json(
                    req,
                    404,
                    &json!({ "error": format!("Unknown endpoint: {url_path}") }),
                ),
            }
        });
    }
}

pub fn run_cli_from_env() {
    let args: Vec<String> = std::env::args().collect();
    run_cli_with_args(&args);
}

pub fn run_cli_with_args(args: &[String]) {
    let subcmd = args.get(1).map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 2 { &args[2..] } else { &[] };

    let models_dir = parse_flag(rest, "--models-dir").map(PathBuf::from);

    match subcmd {
        "doctor" => {
            let hw = probe_hardware();
            let flash = resolve_flash_dir(models_dir.as_deref(), 4);
            let report = json!({
                "ok": hw.is_ok() && flash.is_ok(),
                "defaultModelsRoot": default_models_root(),
                "resolvedFlashDir": flash.as_ref().ok(),
                "flashError": flash.as_ref().err().map(ToString::to_string),
                "hardware": hw.as_ref().ok(),
                "hardwareError": hw.as_ref().err().map(ToString::to_string),
            });
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        "generate" => {
            let prompt = parse_flag(rest, "--prompt").unwrap_or_else(|| {
                "warm relaxing late-night lofi hip hop, dusty Rhodes electric piano, soft brushed boom-bap drums, mellow upright bass, subtle tape warmth, instrumental, no vocals".into()
            });
            let duration: f32 = parse_flag(rest, "--duration")
                .and_then(|s| s.parse().ok())
                .unwrap_or(16.0);
            let bpm: Option<f32> = parse_flag(rest, "--bpm").and_then(|s| s.parse().ok());
            let seed: Option<u64> = parse_flag(rest, "--seed").and_then(|s| s.parse().ok());
            let out_path = PathBuf::from(
                parse_flag(rest, "--out").unwrap_or_else(|| "acemusic_output.wav".into()),
            );
            let streaming = has_switch(rest, "--streaming");
            let instrumental = !has_switch(rest, "--with-vocals");
            let dit_sampler = parse_flag(rest, "--sampler")
                .as_deref()
                .and_then(DitSampler::from_name)
                .unwrap_or(DitSampler::Midpoint);
            let steps = parse_flag(rest, "--steps")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or_else(|| dit_sampler.default_steps());

            let engine = AceMusicEngine::new(models_dir.as_deref(), EngineConfig::default())
                .expect("Failed to initialize AceMusicEngine");
            let req = GenerationRequest {
                prompt,
                instrumental,
                duration_seconds: duration,
                bpm,
                seed,
                dit_sampler,
                steps,
                streaming_first_chunk: streaming,
                ..Default::default()
            };

            let mut on_prog = |msg: &str| eprintln!("[acemusic-mlx] {msg}");
            let mut on_chunk = |chunk: acemusic_mlx::AudioStreamChunk| {
                eprintln!(
                    "[acemusic-mlx] chunk #{} emitted {:.2}s audio @ +{:.3}s (final={})",
                    chunk.chunk_index,
                    (chunk.pcm_interleaved_f32.len() / 2) as f32 / (chunk.sample_rate as f32),
                    chunk.elapsed_sec,
                    chunk.is_final
                );
            };
            let out = engine
                .generate_with_callbacks(&req, Some(&mut on_prog), Some(&mut on_chunk), None)
                .expect("Generation failed");
            write_wav_24bit_atomic(&out_path, &out.pcm_interleaved_f32, out.sample_rate)
                .expect("Failed to write WAV");
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "output": out_path,
                    "duration_seconds": out.duration_seconds,
                    "seed": out.seed,
                    "metadata": out.metadata,
                    "metrics": out.metrics,
                }))
                .unwrap()
            );
        }
        "benchmark" => {
            let dit_sampler = parse_flag(rest, "--sampler")
                .as_deref()
                .and_then(DitSampler::from_name)
                .unwrap_or(DitSampler::Midpoint);
            let steps = parse_flag(rest, "--steps")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or_else(|| dit_sampler.default_steps());
            let fast_plan = has_switch(rest, "--fast-plan");

            let engine = AceMusicEngine::new(models_dir.as_deref(), EngineConfig::default())
                .expect("Failed to initialize AceMusicEngine");

            // Warm-up Metal shader JIT compilation
            eprintln!(
                "[bench] Warming up custom Metal shaders & MLX graph cache ({:?} {} steps)...",
                dit_sampler, steps
            );
            let warmup_req = GenerationRequest {
                prompt: "mellow ambient lofi Rhodes piano loop, soft brushed drums, instrumental"
                    .into(),
                instrumental: true,
                duration_seconds: 8.0,
                bpm: Some(72.0),
                seed: Some(42),
                dit_sampler,
                steps,
                streaming_first_chunk: true,
                ..Default::default()
            };
            let _ = engine
                .generate(&warmup_req)
                .expect("Warm-up generation failed");

            // 1. Official Full-Context 12.0s Batch Song Benchmark
            eprintln!("[bench] Running 12.0s 48 kHz Stereo Full-Context Batch Benchmark...");
            let batch_req = GenerationRequest {
                prompt: "warm nostalgic study lofi chillhop, felt upright piano, dusty vinyl rimshot beat, deep sub bass, instrumental, no vocals".into(),
                instrumental: true,
                duration_seconds: 12.0,
                bpm: Some(74.0),
                seed: Some(20261213),
                dit_sampler,
                steps,
                streaming_first_chunk: false,
                ..Default::default()
            };
            let batch_out = engine.generate(&batch_req).expect("Batch benchmark failed");

            // 2. Official Lossless 24.0s Streaming Benchmark (256f Window 0 + instant 4.48s first_piece!)
            eprintln!("[bench] Running 24.0s Official Lossless Streaming Benchmark...");
            let stream_req = GenerationRequest {
                prompt: "rainy midnight jazzhop lofi, warm hollow-body jazz guitar 9th chords, soft brushed snare, mellow bass, instrumental, no vocals".into(),
                instrumental: true,
                duration_seconds: 24.0,
                bpm: Some(70.0),
                keyscale: Some("D minor".into()),
                seed: Some(20261214),
                dit_sampler,
                steps,
                streaming_first_chunk: true,
                fast_plan,
                ..Default::default()
            };
            let mut stream_chunks = Vec::new();
            let mut record_chunk = |c: acemusic_mlx::AudioStreamChunk| {
                stream_chunks.push(json!({
                    "chunk_index": c.chunk_index,
                    "audio_seconds": ((c.pcm_interleaved_f32.len() / 2) as f64 / 48000.0 * 1000.0).round() / 1000.0,
                    "emitted_at_sec": (c.elapsed_sec * 1000.0).round() / 1000.0,
                    "is_final": c.is_final,
                }));
            };
            let stream_out = engine
                .generate_with_callbacks(&stream_req, None, Some(&mut record_chunk), None)
                .expect("Streaming benchmark failed");

            let summary = json!({
                "hardware": engine.hardware(),
                "sampler": dit_sampler,
                "steps": steps,
                "fast_plan": fast_plan,
                "batch_12s": batch_out.metrics,
                "streaming_24s": {
                    "metrics": stream_out.metrics,
                    "chunks": stream_chunks,
                }
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        }
        "setup" => {
            let precision = parse_flag(rest, "--precision").unwrap_or_else(|| "4-bit".into());
            let bits = if precision == "8-bit" { 8 } else { 4 };
            let flash_dir = ensure_flash_weights(models_dir.as_deref(), bits)
                .expect("Failed to download ACE-Music-V1-Flash MLX weights");
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "precision": precision,
                    "flashDir": flash_dir,
                }))
                .unwrap()
            );
        }
        "mcp-stdio" => {
            let staging = parse_flag(rest, "--staging-dir").map(PathBuf::from);
            serve_mcp_stdio(models_dir, staging);
        }
        "daemon" | "serve" => {
            let host = parse_flag(rest, "--host").unwrap_or_else(|| DEFAULT_HOST.into());
            let port: u16 = parse_flag(rest, "--port")
                .and_then(|s| s.parse().ok())
                .unwrap_or(DEFAULT_PORT);
            let staging = parse_flag(rest, "--staging-dir").map(PathBuf::from);
            serve_daemon(&host, port, models_dir, staging);
        }
        _ => {
            println!(
                "acemusic-mlx — Native Apple Silicon Rust + C++20/Metal ACE-Music-V1-Flash Engine\n\n\
                 Commands:\n  \
                   setup       Download ACE-Music-V1-Flash MLX weights in pure Rust (--models-dir, --precision)\n  \
                   doctor      Inspect Apple Silicon Metal capabilities and resolved model paths\n  \
                   generate    Generate a 48 kHz mastered 24-bit WAV (--prompt, --duration, --bpm, --streaming, --out)\n  \
                   benchmark   Run 12s batch & 24s <1s fast-start streaming benchmarks\n  \
                   daemon      Run the resident HTTP & MCP JSON-RPC 2.0 inference server (--host, --port)\n  \
                   mcp-stdio   Run the MCP JSON-RPC 2.0 NDJSON stdio server"
            );
        }
    }
}

pub fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "generate_music",
            "title": "Generate Song / Loop",
            "description": "Generate 48 kHz stereo WAV songs or loops using native Apple Silicon C++20/Metal ACE-Music-V1-Flash.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string", "title": "Style & Instrumentation Prompt", "maxLength": 4096 },
                    "lyrics": { "type": "string", "title": "Lyrics (optional [Verse] / [Chorus] tags)", "maxLength": 8192 },
                    "abcScore": { "type": "string", "title": "ABC Melody / Chord Score (optional)", "maxLength": 8192 },
                    "instrumental": { "type": "boolean", "title": "Instrumental Only", "default": false },
                    "precision": { "type": "string", "enum": ["4-bit", "8-bit"], "default": "4-bit" },
                    "loopDepth": { "type": "string", "enum": ["2", "1", "3"], "default": "2" },
                    "seed": { "type": "integer", "default": -1, "minimum": -1, "maximum": 2147483647 },
                    "bpm": { "type": "number" },
                    "timeSignature": { "type": "array", "items": { "type": "number" } },
                    "durationBeats": { "type": "number" },
                    "durationSeconds": { "type": "number" }
                }
            }
        },
        {
            "name": "retake_music",
            "title": "Retake / Variation",
            "description": "Generate a fresh musical variation aligned to BPM and duration.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string", "maxLength": 4096 },
                    "lyrics": { "type": "string", "maxLength": 8192 },
                    "instrumental": { "type": "boolean", "default": false },
                    "seed": { "type": "integer", "default": -1, "minimum": -1, "maximum": 2147483647 },
                    "bpm": { "type": "number" },
                    "timeSignature": { "type": "array", "items": { "type": "number" } },
                    "durationBeats": { "type": "number" },
                    "durationSeconds": { "type": "number" }
                }
            }
        }
    ])
}

pub fn serve_mcp_stdio(models_dir: Option<PathBuf>, staging_dir: Option<PathBuf>) {
    let staging = staging_dir.unwrap_or_else(|| {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("Library/Caches/AceMusicMLX/staging")
    });
    let mgr = DaemonManager::new(models_dir, staging, 900);
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut active_tasks: HashSet<String> = HashSet::new();

    for line_res in stdin.lock().lines() {
        let Ok(raw_line) = line_res else { break };
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let rpc_id = msg.get("id").cloned().filter(|v| !v.is_null());
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let Some(id_val) = rpc_id else {
            if method == "notifications/cancelled" {
                for tid in active_tasks.drain() {
                    let _ = mgr.cancel(&tid);
                }
            }
            continue;
        };

        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
        let reply = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "acemusic-mlx", "version": "0.1.0" }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id_val, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": { "tools": mcp_tools_schema() }
            }),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let payload = match name {
                    "get_task_status" => {
                        let tid = args.get("taskId").and_then(Value::as_str).unwrap_or("");
                        let st = mgr.status(tid);
                        if matches!(
                            st.get("status").and_then(Value::as_str),
                            Some("completed" | "failed" | "cancelled")
                        ) {
                            active_tasks.remove(tid);
                        }
                        st
                    }
                    "cancel_task" => {
                        let tid = args.get("taskId").and_then(Value::as_str).unwrap_or("");
                        active_tasks.remove(tid);
                        mgr.cancel(tid)
                    }
                    other => {
                        let started = mgr.submit(other.to_string(), args);
                        if let Some(tid) = started.get("taskId").and_then(Value::as_str) {
                            active_tasks.insert(tid.to_string());
                        }
                        started
                    }
                };
                json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "content": [{ "type": "text", "text": payload.to_string() }],
                        "structuredContent": payload,
                    }
                })
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": { "code": -32601, "message": format!("Method not found: {other}") }
            }),
        };
        let _ = writeln!(stdout, "{reply}");
        let _ = stdout.flush();
    }

    for tid in active_tasks.drain() {
        let _ = mgr.cancel(&tid);
    }
}
