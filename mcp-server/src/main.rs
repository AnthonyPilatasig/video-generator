use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

fn resolve_repo_root() -> PathBuf {
    if let Ok(raw) = env::var("VIDEO_PIPELINE_ROOT") {
        let p = PathBuf::from(raw.trim());
        if p.join("pyproject.toml").is_file() {
            return p;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("pyproject.toml").is_file() && anc.join("src").join("video_pipeline").is_dir() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("pyproject.toml").is_file() && anc.join("src").join("video_pipeline").is_dir() {
                return anc.to_path_buf();
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_cli_command(root: &Path) -> (String, Vec<String>) {
    #[cfg(windows)]
    let venv_cli = root.join(".venv").join("Scripts").join("video-pipeline.exe");
    #[cfg(not(windows))]
    let venv_cli = root.join(".venv").join("bin").join("video-pipeline");

    if venv_cli.is_file() {
        return (venv_cli.to_string_lossy().into_owned(), Vec::new());
    }
    (
        "uv".to_string(),
        vec!["run".to_string(), "--no-sync".to_string(), "video-pipeline".to_string()],
    )
}

fn run_pipeline_cli(args: &[String]) -> Result<String, String> {
    let root = resolve_repo_root();
    let (bin, mut full_args) = resolve_cli_command(&root);
    full_args.extend_from_slice(args);

    let output = Command::new(&bin)
        .args(&full_args)
        .current_dir(&root)
        .output()
        .map_err(|e| format!("Failed to spawn '{bin}': {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

    if output.status.success() {
        if stdout.is_empty() {
            Ok(stderr)
        } else {
            Ok(stdout)
        }
    } else {
        Err(format!(
            "Command exited with {}: {}\n{}",
            output.status, stderr, stdout
        ))
    }
}

fn tool_definitions() -> Value {
    json!({
        "tools": [
            {
                "name": "catalog_summary",
                "description": "List available templates, designs, themes, Blender presets/moods, SFX, and 37 scene components in compact JSON.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            },
            {
                "name": "local_tts",
                "description": "Synthesize zero-cost local WAV 48kHz narration using Piper TTS or Windows SAPI fallback.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string", "description": "Direct text to synthesize" },
                        "script": { "type": "string", "description": "Optional path to long .txt script" },
                        "output": { "type": "string", "description": "Output WAV path" },
                        "model": { "type": "string", "description": "Optional Piper .onnx model path" }
                    },
                    "required": ["output"],
                    "additionalProperties": false
                }
            },
            {
                "name": "blender_render",
                "description": "Render a Blender EEVEE 3D scene preset or Python script to MP4/WebM with SHA-256 cache.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "script": { "type": "string", "description": "Preset name or path to .py script" },
                        "project": { "type": "string", "description": "Target project slug or path" },
                        "aspect": { "type": "string", "enum": ["9:16", "16:9"] },
                        "quality": { "type": "string", "enum": ["draft", "hd", "prod"] },
                        "duration": { "type": "number" },
                        "mood": { "type": "string" }
                    },
                    "required": ["script"],
                    "additionalProperties": false
                }
            },
            {
                "name": "render_chapters",
                "description": "Render long videos (up to 20+ min) by splitting storyboard.json into resumable chapters, redirecting temp frames, and concatenating with NVENC/libx264.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "project": { "type": "string", "description": "Project slug or path" },
                        "chunk_duration": { "type": "number", "description": "Max seconds per chapter (default 120)" },
                        "temp_dir": { "type": "string", "description": "Temp dir for intermediate frames" },
                        "encoder": { "type": "string", "enum": ["auto", "h264_nvenc", "hevc_nvenc", "libx264"] },
                        "output": { "type": "string", "description": "Optional master MP4 path" }
                    },
                    "required": ["project"],
                    "additionalProperties": false
                }
            },
            {
                "name": "check_project",
                "description": "Run fast static preflight checks or full HyperFrames check on a project.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "project": { "type": "string" },
                        "preflight_only": { "type": "boolean" }
                    },
                    "required": ["project"],
                    "additionalProperties": false
                }
            },
            {
                "name": "preview_sheet",
                "description": "Generate a contact sheet JPG with stamped timestamps for rapid visual QA.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "project": { "type": "string" },
                        "count": { "type": "integer" },
                        "cols": { "type": "integer" }
                    },
                    "required": ["project"],
                    "additionalProperties": false
                }
            }
        ]
    })
}

fn build_tool_args(name: &str, args: &Value) -> Result<Vec<String>, String> {
    match name {
        "catalog_summary" => Ok(vec!["--json".into(), "catalog".into()]),
        "local_tts" => {
            let output = args["output"]
                .as_str()
                .ok_or("Missing required string 'output'")?;
            let mut cmd = vec!["--json".into(), "local-tts".into(), "-o".into(), output.into()];
            if let Some(script) = args["script"].as_str() {
                cmd.push("--script".into());
                cmd.push(script.into());
            } else if let Some(text) = args["text"].as_str() {
                cmd.push(text.into());
            } else {
                return Err("Provide either 'text' or 'script'".into());
            }
            if let Some(model) = args["model"].as_str() {
                cmd.push("--model".into());
                cmd.push(model.into());
            }
            Ok(cmd)
        }
        "blender_render" => {
            let script = args["script"]
                .as_str()
                .ok_or("Missing required string 'script'")?;
            let mut cmd = vec!["--json".into(), "blender".into(), "render".into(), script.into()];
            if let Some(p) = args["project"].as_str() {
                cmd.extend(["-p".into(), p.into()]);
            }
            if let Some(a) = args["aspect"].as_str() {
                cmd.extend(["--aspect".into(), a.into()]);
            }
            if let Some(q) = args["quality"].as_str() {
                cmd.extend(["--quality".into(), q.into()]);
            }
            if let Some(d) = args["duration"].as_f64() {
                cmd.extend(["--duration".into(), d.to_string()]);
            }
            if let Some(m) = args["mood"].as_str() {
                cmd.extend(["--mood".into(), m.into()]);
            }
            Ok(cmd)
        }
        "render_chapters" => {
            let project = args["project"]
                .as_str()
                .ok_or("Missing required string 'project'")?;
            let mut cmd = vec!["--json".into(), "render-chapters".into(), project.into()];
            if let Some(cd) = args["chunk_duration"].as_f64() {
                cmd.extend(["--chunk-duration".into(), cd.to_string()]);
            }
            if let Some(td) = args["temp_dir"].as_str() {
                cmd.extend(["--temp-dir".into(), td.into()]);
            }
            if let Some(enc) = args["encoder"].as_str() {
                cmd.extend(["--encoder".into(), enc.into()]);
            }
            if let Some(out) = args["output"].as_str() {
                cmd.extend(["-o".into(), out.into()]);
            }
            Ok(cmd)
        }
        "check_project" => {
            let project = args["project"]
                .as_str()
                .ok_or("Missing required string 'project'")?;
            let mut cmd = vec!["--json".into(), "check".into(), project.into()];
            if args["preflight_only"].as_bool().unwrap_or(false) {
                cmd.push("--preflight-only".into());
            }
            Ok(cmd)
        }
        "preview_sheet" => {
            let project = args["project"]
                .as_str()
                .ok_or("Missing required string 'project'")?;
            let mut cmd = vec![
                "--json".into(),
                "preview-sheet".into(),
                project.into(),
                "--stamp".into(),
            ];
            if let Some(c) = args["count"].as_i64() {
                cmd.extend(["--count".into(), c.to_string()]);
            }
            if let Some(cols) = args["cols"].as_i64() {
                cmd.extend(["--cols".into(), cols.to_string()]);
            }
            Ok(cmd)
        }
        _ => Err(format!("Unknown tool: {name}")),
    }
}

fn handle_request(req: JsonRpcRequest) -> Option<JsonRpcResponse> {
    let id = req.id?;
    let resp = match req.method.as_str() {
        "initialize" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "video-pipeline-mcp", "version": "0.1.0" }
            })),
            error: None,
        },
        "ping" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({})),
            error: None,
        },
        "tools/list" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(tool_definitions()),
            error: None,
        },
        "tools/call" => {
            let tool_name = req.params["name"].as_str().unwrap_or("");
            let tool_args = &req.params["arguments"];
            match build_tool_args(tool_name, tool_args).and_then(|cli| run_pipeline_cli(&cli)) {
                Ok(text) => JsonRpcResponse {
                    jsonrpc: "2.0",
                    id,
                    result: Some(json!({
                        "content": [{ "type": "text", "text": text }],
                        "isError": false
                    })),
                    error: None,
                },
                Err(err) => JsonRpcResponse {
                    jsonrpc: "2.0",
                    id,
                    result: Some(json!({
                        "content": [{ "type": "text", "text": err }],
                        "isError": true
                    })),
                    error: None,
                },
            }
        }
        other => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32601,
                message: format!("Method not found: {other}"),
            }),
        },
    };
    Some(resp)
}

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(raw) = line else { break };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = JsonRpcResponse {
                    jsonrpc: "2.0",
                    id: Value::Null,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("Parse error: {e}"),
                    }),
                };
                if let Ok(s) = serde_json::to_string(&err_resp) {
                    let _ = writeln!(stdout, "{s}");
                    let _ = stdout.flush();
                }
                continue;
            }
        };
        if let Some(resp) = handle_request(req) {
            if let Ok(s) = serde_json::to_string(&resp) {
                let _ = writeln!(stdout, "{s}");
                let _ = stdout.flush();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initialize_and_tools_list() {
        let init = handle_request(JsonRpcRequest {
            jsonrpc: Some("2.0".into()),
            id: Some(json!(1)),
            method: "initialize".into(),
            params: json!({}),
        })
        .unwrap();
        assert_eq!(
            init.result.unwrap()["serverInfo"]["name"],
            json!("video-pipeline-mcp")
        );

        let list = handle_request(JsonRpcRequest {
            jsonrpc: Some("2.0".into()),
            id: Some(json!(2)),
            method: "tools/list".into(),
            params: json!({}),
        })
        .unwrap();
        let tools = list.result.unwrap()["tools"].as_array().unwrap().clone();
        assert_eq!(tools.len(), 6);
    }

    #[test]
    fn test_build_render_chapters_args() {
        let args = build_tool_args(
            "render_chapters",
            &json!({
                "project": "docu-20min",
                "chunk_duration": 90,
                "encoder": "h264_nvenc",
                "temp_dir": "E:/tmp"
            }),
        )
        .unwrap();
        assert_eq!(
            args,
            vec![
                "--json",
                "render-chapters",
                "docu-20min",
                "--chunk-duration",
                "90",
                "--temp-dir",
                "E:/tmp",
                "--encoder",
                "h264_nvenc"
            ]
        );
    }
}
