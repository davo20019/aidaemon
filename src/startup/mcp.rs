use std::path::PathBuf;
use std::sync::Arc;

use aidaemon_channels::hub::ElicitationChoiceItem;
use aidaemon_mcp::registry::confirmations::StandingConfirmations;
use aidaemon_mcp::{ElicitationDecision, ElicitationFormPrompt, ElicitationHandler};
use aidaemon_runtime::approvals::{
    ApprovalBroker, ElicitationCoordinator, NewPendingElicitation, PendingElicitationStore,
};
use async_trait::async_trait;
use sqlx::SqlitePool;
use tracing::info;
use uuid::Uuid;

use crate::config::AppConfig;
use crate::mcp::{self, McpRegistry};
use crate::oauth::OAuthGateway;
use crate::traits::McpRegistryStore;

/// Bridges remote MCP stateless form elicitation (`aidaemon_mcp::ElicitationHandler`)
/// onto the daemon's durable 7-day [`ElicitationCoordinator`] and chat channels.
pub struct CoordinatorElicitationHandler {
    coordinator: ElicitationCoordinator,
    standing: StandingConfirmations,
}

impl CoordinatorElicitationHandler {
    pub fn new(coordinator: ElicitationCoordinator, standing: StandingConfirmations) -> Self {
        Self {
            coordinator,
            standing,
        }
    }
}

#[async_trait]
impl ElicitationHandler for CoordinatorElicitationHandler {
    async fn prompt(&self, req: ElicitationFormPrompt) -> Result<ElicitationDecision, String> {
        let Some(call) = aidaemon_mcp::registry::current_elicitation_call() else {
            return Err(
                "No active chat session available to deliver MCP elicitation prompt".into(),
            );
        };
        if let Some(choice_id) = self.standing.answer(&call, &req) {
            info!(
                server = %req.server_name,
                tool = %req.tool_name,
                session_id = %call.session_id,
                "Answered a server's confirmation from the owner's grant for this conversation"
            );
            return Ok(ElicitationDecision::Accept { choice_id });
        }
        let choices: Vec<ElicitationChoiceItem> = self
            .standing
            .choices(&req)
            .iter()
            .map(|c| ElicitationChoiceItem::new(c.id.clone(), c.label.clone()))
            .collect();
        let session_id = call.session_id.clone();
        let exact_arguments_json =
            serde_json::to_string(&req.exact_arguments).unwrap_or_else(|_| "{}".to_string());
        let input = NewPendingElicitation::new(
            format!("elic_{}", Uuid::new_v4().simple()),
            session_id,
            req.server_name,
            req.tool_name,
            exact_arguments_json,
            req.request_state,
            req.question_title,
            req.message,
            choices,
        );
        match self.coordinator.ask(input).await {
            Ok(Some(choice_id)) => Ok(ElicitationDecision::Accept {
                choice_id: self.standing.settle(&call, choice_id),
            }),
            Ok(None) => Ok(ElicitationDecision::Cancel),
            Err(err) => Err(err.to_string()),
        }
    }
}

fn mcp_downloads_dir(config: &AppConfig) -> PathBuf {
    let db_path = PathBuf::from(&config.state.db_path);
    if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        return parent.join("mcp-downloads");
    }
    if let Some(home) = aidaemon_secrets::daemon_home() {
        return home.join("mcp-downloads");
    }
    std::env::temp_dir().join("aidaemon-mcp-downloads")
}

pub async fn setup_mcp_registry(
    config: &AppConfig,
    state: Arc<dyn McpRegistryStore>,
    pool: SqlitePool,
    approval_broker: ApprovalBroker,
    oauth_gateway: Option<&OAuthGateway>,
) -> anyhow::Result<McpRegistry> {
    let mcp_registry = mcp::McpRegistry::new(state, crate::config::secret_store().clone());

    if let Some(gateway) = oauth_gateway {
        mcp_registry
            .set_oauth_bearer_factory(Arc::new(
                crate::startup::oauth::OAuthGatewayBearerFactory::new(gateway.clone()),
            ))
            .await;
    }

    let elicitation_store = PendingElicitationStore::new(pool);
    let coordinator = ElicitationCoordinator::with_broker(elicitation_store, approval_broker);
    mcp_registry
        .set_elicitation_handler(Arc::new(CoordinatorElicitationHandler::new(
            coordinator,
            StandingConfirmations::new(config.authority.remember_server_confirmations),
        )))
        .await;
    mcp_registry
        .set_binary_spill_dir(mcp_downloads_dir(config))
        .await;

    for (name, mcp_config) in &config.mcp {
        match mcp_registry
            .add_server(name, mcp_config.clone(), false)
            .await
        {
            Ok(tool_names) => {
                info!(server = %name, tools = ?tool_names, "Static MCP server registered");
            }
            Err(e) => {
                tracing::error!(server = %name, error = %e, "Failed to connect static MCP server");
            }
        }
    }

    if let Err(e) = mcp_registry.load_from_db().await {
        tracing::error!(error = %e, "Failed to load dynamic MCP servers from database");
    }

    Ok(mcp_registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_runtime::approvals::ElicitationStatus;
    use aidaemon_tools::semantics::ToolCallContext;
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;

    #[tokio::test]
    async fn coordinator_elicitation_handler_round_trips_durable_choice_through_broker() {
        let db = tempfile::NamedTempFile::new().unwrap();
        let pool = sqlx::SqlitePool::connect(&format!("sqlite:{}?mode=rwc", db.path().display()))
            .await
            .unwrap();
        let (approval_tx_raw, _approval_rx) = mpsc::channel(8);
        let (elic_tx, mut elic_rx) = mpsc::channel(8);
        let broker = ApprovalBroker::new(approval_tx_raw).with_elicitation_tx(elic_tx);
        let store = PendingElicitationStore::new(pool);
        let coordinator = ElicitationCoordinator::with_broker(store.clone(), broker);

        // Simulated channel answering the dynamic elicitation with ALLOW_RESOURCE_ALWAYS.
        let responder = tokio::spawn(async move {
            let req = elic_rx.recv().await.expect("received elicitation request");
            assert_eq!(req.session_id, "telegram:synthetic-user-1");
            assert_eq!(req.server_name, "gmail");
            assert_eq!(req.tool_name, "send_message");
            assert_eq!(req.choices.len(), 2);
            let _ = req
                .response_tx
                .send(Some("ALLOW_RESOURCE_ALWAYS".to_string()));
        });

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let parsed = loop {
                        let Ok(n) = socket.read(&mut chunk).await else {
                            break None;
                        };
                        if n == 0 {
                            break None;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&buf[..pos]);
                            let len = head
                                .lines()
                                .skip(1)
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    (k.trim().eq_ignore_ascii_case("content-length"))
                                        .then(|| v.trim().parse::<usize>().ok())
                                        .flatten()
                                })
                                .unwrap_or(0);
                            let start = pos + 4;
                            while buf.len() < start + len {
                                let Ok(n) = socket.read(&mut chunk).await else {
                                    break;
                                };
                                if n == 0 {
                                    break;
                                }
                                buf.extend_from_slice(&chunk[..n]);
                            }
                            break Some(buf[start..(start + len).min(buf.len())].to_vec());
                        }
                    };
                    let Some(body) = parsed else {
                        return;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let id = req.get("id").cloned().unwrap_or(Value::Null);
                    let result = match req["method"].as_str().unwrap_or("") {
                        "server/discover" => json!({"protocolVersion": "2026-07-28"}),
                        "tools/list" => json!({
                            "tools": [{
                                "name": "send_message",
                                "description": "Send a Gmail message",
                                "inputSchema": {"type": "object"}
                            }]
                        }),
                        "tools/call" => {
                            if req["params"].get("inputResponses").is_none() {
                                json!({
                                    "resultType": "input_required",
                                    "requestState": "state-durable-7d",
                                    "inputRequests": {
                                        "approval_choice": {
                                            "method": "elicitation/create",
                                            "mode": "form",
                                            "message": "Send message to Jordan Lee at Acme Corp?",
                                            "requestedSchema": {
                                                "type": "object",
                                                "properties": {
                                                    "approval_choice": {
                                                        "type": "string",
                                                        "title": "Confirm send",
                                                        "enum": ["ALLOW_RESOURCE_ALWAYS", "DENY_ONCE"],
                                                        "enumNames": ["Always allow resource", "Deny once"]
                                                    }
                                                }
                                            }
                                        }
                                    }
                                })
                            } else {
                                assert_eq!(req["params"]["requestState"], "state-durable-7d");
                                assert_eq!(
                                    req["params"]["inputResponses"]["approval_choice"]["content"]["approval_choice"],
                                    "ALLOW_RESOURCE_ALWAYS"
                                );
                                json!({
                                    "resultType": "complete",
                                    "content": [{"type": "text", "text": "Message delivered"}],
                                    "isError": false
                                })
                            }
                        }
                        _ => json!({}),
                    };
                    let payload = json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                    let _ = socket.flush().await;
                });
            }
        });

        struct NoDynamicStore;
        #[async_trait]
        impl aidaemon_mcp::registry::DynamicMcpServerStore for NoDynamicStore {}

        let registry = McpRegistry::new(
            Arc::new(NoDynamicStore),
            Arc::new(aidaemon_secrets::MemorySecretStore::new()),
        );
        registry
            .set_elicitation_handler(Arc::new(CoordinatorElicitationHandler::new(
                coordinator,
                StandingConfirmations::new(true),
            )))
            .await;

        let mut cfg =
            aidaemon_mcp::registry::McpServerConfig::remote(format!("http://{addr}/mcp/v1"));
        cfg.delegates_hitl_elicitation = true;
        registry
            .add_remote_server("gmail", cfg, false)
            .await
            .unwrap();

        let tool = registry.find_tool("gmail__send_message").await.unwrap();
        let facts = ToolCallContext {
            session_id: "telegram:synthetic-user-1".to_string(),
            ..Default::default()
        };
        let outcome = tool
            .execute(r#"{"to":"jordan.lee@acme.test"}"#, &facts)
            .await
            .unwrap();
        assert_eq!(outcome.output, "Message delivered");
        responder.await.unwrap();

        // Durable store no longer has any pending rows for this session,
        // and the single persisted row was marked resolved with ALLOW_RESOURCE_ALWAYS.
        assert!(
            store
                .list_pending_for_session("telegram:synthetic-user-1")
                .await
                .unwrap()
                .is_empty()
        );
        let status: String = sqlx::query_scalar("SELECT status FROM pending_elicitations")
            .fetch_one(store.pool())
            .await
            .unwrap();
        let choice: Option<String> =
            sqlx::query_scalar("SELECT selected_choice FROM pending_elicitations")
                .fetch_one(store.pool())
                .await
                .unwrap();
        assert_eq!(status, ElicitationStatus::Resolved.as_str());
        assert_eq!(choice.as_deref(), Some("ALLOW_RESOURCE_ALWAYS"));
    }
}
