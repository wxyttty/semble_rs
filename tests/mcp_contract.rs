//! Structural contract tests for the MCP search payload: the
//! coverage/weak_match field semantics must hold across the single-query,
//! multi-query, and fused response shapes. Runs the real stdio server
//! against this repo's examples fixture (small; no model-download
//! variance). These are contract tests, not behavior tests — ranking
//! quality belongs to the regression harness.

use std::io::{BufRead, Write, BufReader};

fn spawn_server() -> std::process::Child {
    let bin = env!("CARGO_BIN_EXE_semble_rs");
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    std::process::Command::new(bin)
        .arg("mcp")
        .arg("--path")
        .arg(fixture.to_string_lossy().to_string())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn mcp server")
}

struct Rpc {
    child: std::process::Child,
}

impl Rpc {
    fn send(&mut self, v: serde_json::Value) {
        let stdin = self.child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "{v}").expect("write rpc");
    }
    fn read(&mut self) -> serde_json::Value {
        let stdout = self.child.stdout.as_mut().expect("stdout");
        let mut line = String::new();
        BufReader::new(stdout).read_line(&mut line).expect("read rpc");
        serde_json::from_str(&line).expect("parse rpc")
    }
    fn call(&mut self, id: i64, name: &str, args: serde_json::Value) -> serde_json::Value {
        self.send(serde_json::json!({
            "jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": {"name": name, "arguments": args}
        }));
        self.read()
    }
}

impl Drop for Rpc {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

fn init(rpc: &mut Rpc) {
    rpc.send(serde_json::json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "contract-test", "version": "0"}}
    }));
    let _ = rpc.read();
    rpc.send(serde_json::json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
}

fn payload_text(resp: &serde_json::Value) -> serde_json::Value {
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("content text");
    serde_json::from_str(text).expect("payload json")
}

#[test]
fn search_payload_contract_coverage_fields() {
    let mut rpc = Rpc { child: spawn_server() };
    init(&mut rpc);

    // Single query: coverage present-and-number or absent — never null.
    let resp = rpc.call(2, "search", serde_json::json!({"query": "chunk", "top_k": 3}));
    let payload = payload_text(&resp);
    assert!(payload["results"].is_array(), "results array present");
    match payload.get("coverage") {
        Some(v) => assert!(v.is_number(), "coverage must be a number: {v}"),
        None => {}
    }
    // weak_match: present only as true (absence = false contract).
    if let Some(v) = payload.get("weak_match") {
        assert_eq!(v, &serde_json::json!(true), "weak_match only appears as true");
    }

    // Multi-query (no fuse): {"groups": [...]} — each group keeps the
    // same field contract.
    let resp = rpc.call(
        3,
        "search",
        serde_json::json!({"query": "chunk", "queries": ["chunk", "digest"], "top_k": 3}),
    );
    let payload = payload_text(&resp);
    let groups = payload["groups"].as_array().expect("groups array");
    assert!(groups.len() >= 2, "multi-query returns per-group payloads");
    for g in groups {
        match g.get("coverage") {
            Some(v) => assert!(v.is_number(), "group coverage number: {v}"),
            None => {}
        }
        if let Some(v) = g.get("weak_match") {
            assert_eq!(v, &serde_json::json!(true));
        }
    }
}

#[test]
fn impact_payload_contract_default_array() {
    let mut rpc = Rpc { child: spawn_server() };
    init(&mut rpc);

    // Default impact: flat affected list (the documented contract).
    let resp = rpc.call(2, "impact", serde_json::json!({"file_path": "main.rs"}));
    let payload = payload_text(&resp);
    assert!(payload["affected"].is_array(), "default impact shape");
    assert!(payload.get("cochange").is_none(), "cochange absent by default");
}
