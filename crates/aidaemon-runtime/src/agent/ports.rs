//! The agent as the channels' and tools' ports.

use aidaemon_channels::ports::{
    AgentIngress, AssistantNoteSink, ChannelAgentRuntime, InboundMessageRequest,
};
use aidaemon_events::traits::AgentRole;
use async_trait::async_trait;

use super::Agent;
use crate::spawn::{
    ChildAgentRequest, ChildAgentRun, ChildAgentRuntime, ConversationRequest, ConversationRuntime,
    SalvagedTaskOutcome,
};
use crate::turn::notes::TurnNotes;

fn returned_generated_response(
    captured: Vec<aidaemon_events::store::CapturedGeneratedResponse>,
    _returned_text: &str,
) -> anyhow::Result<aidaemon_events::store::CapturedGeneratedResponse> {
    captured.into_iter().next_back().ok_or_else(|| {
        anyhow::anyhow!("returned assistant response lacks an identity from its ingress lifecycle")
    })
}

#[async_trait]
impl ChildAgentRuntime for Agent {
    fn depth(&self) -> usize {
        self.depth()
    }

    fn max_depth(&self) -> usize {
        self.max_depth()
    }

    fn role(&self) -> AgentRole {
        self.role()
    }

    fn tool_names(&self) -> Option<Vec<String>> {
        Some(
            self.tools
                .iter()
                .map(|tool| tool.name().to_string())
                .collect(),
        )
    }

    fn specialist_descriptions(&self) -> Vec<(String, String)> {
        self.specialists
            .llm_visible_kinds()
            .into_iter()
            .map(|(name, description)| (name.to_string(), description))
            .collect()
    }

    async fn validate_executor_task_for_spawn(
        &self,
        task_id: &str,
        expected_goal_id: Option<&str>,
    ) -> anyhow::Result<()> {
        Agent::validate_executor_task_for_spawn(self, task_id, expected_goal_id).await
    }

    async fn run_child(&self, request: ChildAgentRequest) -> anyhow::Result<ChildAgentRun> {
        let result = self.engine().spawn_child(request).await?;
        Ok(ChildAgentRun {
            session: result.session,
            response: result.response,
            outcome: result.outcome,
            trust: result.trust,
            end: result.end,
            evidence: result.evidence,
            claim: result.claim,
        })
    }

    async fn resolve_child_scope(&self, scope: Vec<String>) -> Vec<String> {
        let mut resolved = Vec::with_capacity(scope.len());
        for path in scope {
            resolved.push(
                crate::coordination::canonical_path(&self.execution_backend, &path)
                    .await
                    .unwrap_or(path),
            );
        }
        resolved
    }

    async fn background_cancel_token(
        &self,
        id: &str,
    ) -> Option<tokio_util::sync::CancellationToken> {
        match self.goal_token_registry.as_ref() {
            Some(registry) => Some(registry.register(id).await),
            None => None,
        }
    }

    async fn release_background_cancel_token(&self, id: &str) {
        if let Some(registry) = self.goal_token_registry.as_ref() {
            registry.remove(id).await;
        }
    }

    /// A child answers to the chat its chain started from; its own session
    /// has no chat to deliver to.
    fn background_delivery_session(&self, call_session: &str) -> String {
        self.approval_session_id
            .clone()
            .unwrap_or_else(|| call_session.to_string())
    }

    async fn salvage_executor_task_outcome(
        &self,
        task_id: &str,
        timeout_secs: u64,
    ) -> Option<SalvagedTaskOutcome> {
        self.engine()
            .salvage_executor_task_outcome(task_id, timeout_secs)
            .await
            .map(|result| SalvagedTaskOutcome {
                status: result.status,
                details: result.details,
            })
    }

    async fn mark_executor_task_timeout(&self, task_id: &str, timeout_secs: u64) {
        self.engine()
            .mark_executor_task_timeout(task_id, timeout_secs)
            .await;
    }

    fn helper_runs(&self) -> std::sync::Arc<crate::run_state::RunStates> {
        self.running_children.runs()
    }
}

#[async_trait]
impl crate::helper_run::delivery::RunResultSink for Agent {
    async fn deliver_background_child_result(
        &self,
        router: Option<&std::sync::Weak<dyn aidaemon_channels::ports::OutboundRouter>>,
        parent_session_id: &str,
        text: &str,
        trust: aidaemon_core::SourceTrust,
    ) -> anyhow::Result<bool> {
        Ok(self
            .deliver_background_spawn_result(router, parent_session_id, text, trust)
            .await?
            .sent)
    }

    /// The runs one chat turn started all ended: the chat's request is
    /// continued once (an internal continuation of that turn's task, a turn
    /// of the chat with the same idle budget as every background
    /// continuation),
    /// and its reply is sent to the chat with its delivery recorded.
    async fn answer_after_runs(&self, answer: crate::spawn::RunsAnswer) -> anyhow::Result<bool> {
        let Some(hub) = answer.hub.as_ref().and_then(std::sync::Weak::upgrade) else {
            return Ok(false);
        };
        // The follow-up's end is told once its reply is delivered (drop).
        let (continued, _followup_end) = crate::tools::terminal::run_background_continuation(
            self,
            ConversationRequest {
                session_id: answer.chat.clone(),
                user_text: answer.followup,
                status_tx: None,
                user_role: aidaemon_tools::semantics::UserRole::Owner,
                channel_ctx: crate::device_cap::continuation_context(answer.capped),
                heartbeat: None,
                parent_task_id: answer.parent_task_id,
                parent_tool_call_id: None,
                parent_result_id: None,
                clock: answer.clock,
            },
        )
        .await;
        let envelope = continued?;
        let reply = aidaemon_tools::sanitize::sanitize_user_facing_reply(&envelope.text);
        if reply.trim().is_empty() {
            return Ok(false);
        }
        let record = |state, ids: Vec<String>, reason: Option<&str>| {
            envelope.delivery("background_router", state, ids, reason.map(str::to_string))
        };
        let _ = self
            .record_continuation_delivery(
                &answer.chat,
                record(
                    aidaemon_events::ResponseDeliveryState::Queued,
                    Vec::new(),
                    None,
                ),
            )
            .await;
        match hub.send_text_tracked(&answer.chat, &reply).await {
            Ok(platform_id) => {
                let _ = self
                    .record_continuation_delivery(
                        &answer.chat,
                        record(
                            aidaemon_events::ResponseDeliveryState::PlatformAcknowledged,
                            platform_id.into_iter().collect(),
                            None,
                        ),
                    )
                    .await;
                Ok(true)
            }
            Err(error) => {
                let _ = self
                    .record_continuation_delivery(
                        &answer.chat,
                        record(
                            aidaemon_events::ResponseDeliveryState::Failed,
                            Vec::new(),
                            Some("transport_error"),
                        ),
                    )
                    .await;
                Err(error)
            }
        }
    }
}

#[async_trait]
impl ConversationRuntime for Agent {
    async fn continue_conversation(
        &self,
        request: ConversationRequest,
    ) -> anyhow::Result<aidaemon_channels::ports::AgentResponseEnvelope> {
        let (text, captured) = aidaemon_events::store::capture_generated_responses(
            &request.session_id,
            self.handle_internal_continuation(&request),
        )
        .await;
        let returned_text = text?;
        let captured = returned_generated_response(captured, &returned_text)?;
        let text = captured.content;
        let generated = captured.response;
        Ok(aidaemon_channels::ports::AgentResponseEnvelope {
            response_id: generated.response_id,
            task_id: generated.task_id,
            turn_id: generated.turn_id,
            text,
            referenced_receipts: generated.referenced_receipts,
            disposition: generated.disposition,
            model: generated.model,
        })
    }

    async fn record_continuation_delivery(
        &self,
        session_id: &str,
        delivery: aidaemon_events::ResponseDeliveryData,
    ) -> anyhow::Result<()> {
        <Self as AgentIngress>::record_response_delivery(self, session_id, delivery).await
    }

    async fn interpret_background_result(&self, command: &str, output: &str) -> Option<String> {
        Agent::interpret_background_result(self, command, output).await
    }

    async fn record_delivered_result(
        &self,
        session_id: &str,
        text: &str,
        trust: aidaemon_core::SourceTrust,
    ) -> anyhow::Result<()> {
        let turn_id = match trust {
            aidaemon_core::SourceTrust::Trusted => None,
            aidaemon_core::SourceTrust::Untrusted => {
                Some(self.tainted_note_turn(session_id).await?)
            }
        };
        self.record_parent_visible_result_note_in_turn(
            session_id,
            crate::turn::notes::ParentDeliveryKind::CodingAgentResult.note_prefix(),
            text,
            turn_id.as_deref(),
        )
        .await
    }

    async fn record_run_result(
        &self,
        session_id: &str,
        result: &crate::spawn::RunResultRecord,
    ) -> anyhow::Result<()> {
        self.record_agent_run_result(session_id, result).await
    }

    async fn record_conversation_message(
        &self,
        session_id: &str,
        message: &crate::spawn::ConversationMessageRecord,
    ) -> anyhow::Result<()> {
        crate::turn::notes::TurnNotes::record_conversation_message(self, session_id, message)
            .await?;
        self.mark_history(aidaemon_channels::turns::HistoryMark {
            session_id: session_id.to_string(),
            id: uuid::Uuid::new_v4().to_string(),
            text: message.body.clone(),
            at_ms: chrono::Utc::now().timestamp_millis().max(0) as u64,
            kind: aidaemon_channels::turns::HistoryMarkKind::FromConversation {
                conversation: message.from.clone(),
                label: message.from_label.clone(),
                message: message.id.clone(),
                in_reply_to: message.in_reply_to.clone(),
            },
        });
        Ok(())
    }

    async fn record_sent_conversation_message(
        &self,
        session_id: &str,
        to: &str,
        to_label: &str,
        message: &crate::spawn::ConversationMessageRecord,
    ) -> anyhow::Result<()> {
        crate::turn::notes::TurnNotes::record_sent_conversation_message(
            self, session_id, to, to_label, message,
        )
        .await?;
        self.mark_history(aidaemon_channels::turns::HistoryMark {
            session_id: session_id.to_string(),
            id: uuid::Uuid::new_v4().to_string(),
            text: message.body.clone(),
            at_ms: chrono::Utc::now().timestamp_millis().max(0) as u64,
            kind: aidaemon_channels::turns::HistoryMarkKind::ToConversation {
                conversation: to.to_string(),
                label: to_label.to_string(),
                message: message.id.clone(),
                in_reply_to: message.in_reply_to.clone(),
            },
        });
        Ok(())
    }

    fn turn_watch(&self) -> Option<aidaemon_channels::turns::TurnWatch> {
        Agent::turn_watch(self)
    }
}

#[async_trait]
impl AgentIngress for Agent {
    async fn handle_inbound_message(
        &self,
        request: InboundMessageRequest,
    ) -> anyhow::Result<aidaemon_channels::ports::AgentResponseEnvelope> {
        let (text, captured) = aidaemon_events::store::capture_generated_responses(
            &request.session_id,
            self.handle_message_with_attachments_and_ingress(
                &request.session_id,
                &request.user_text,
                &request.attachments,
                request.status_tx,
                request.user_role,
                request.channel_ctx,
                request.heartbeat,
                request.ingress_timing,
            ),
        )
        .await;
        let returned_text = text?;
        let captured = returned_generated_response(captured, &returned_text)?;
        let text = captured.content;
        let generated = captured.response;
        Ok(aidaemon_channels::ports::AgentResponseEnvelope {
            response_id: generated.response_id,
            task_id: generated.task_id,
            turn_id: generated.turn_id,
            text,
            referenced_receipts: generated.referenced_receipts,
            disposition: generated.disposition,
            model: generated.model,
        })
    }

    async fn record_response_delivery(
        &self,
        session_id: &str,
        delivery: aidaemon_events::ResponseDeliveryData,
    ) -> anyhow::Result<()> {
        self.record_delivery_with_outcome(session_id, delivery)
            .await
            .map(|_| ())
    }

    async fn record_delivery_with_outcome(
        &self,
        session_id: &str,
        delivery: aidaemon_events::ResponseDeliveryData,
    ) -> anyhow::Result<Option<aidaemon_events::TaskOutcome>> {
        anyhow::ensure!(
            delivery.task_id.trim() != "" && delivery.response_id.trim() != "",
            "delivery event requires generated response and task identities"
        );
        let task_id = delivery.task_id.clone();
        let response_id = delivery.response_id.clone();
        aidaemon_events::EventEmitter::new(self.event_store.clone(), session_id.to_string())
            .with_task_id(task_id.clone())
            .emit(aidaemon_events::EventType::ResponseDelivery, delivery)
            .await?;
        if let Ok(aggregate) = self
            .event_store
            .task_run_aggregate(session_id, &task_id)
            .await
        {
            tracing::info!(
                session_id,
                task_id,
                response_id,
                task_kernel_phase = ?aggregate.lifecycle_phase(),
                "Recorded durable response-delivery transition"
            );
            return Ok(aggregate.recorded_task_outcome);
        }
        Ok(None)
    }
}

#[async_trait]
impl ChannelAgentRuntime for Agent {
    async fn complete_pasted_sign_in(&self, text: &str) -> Option<String> {
        let outcome = self
            .oauth_gateway
            .get()?
            .complete_pasted_callback(text)
            .await?;
        Some(if outcome.is_connected() {
            format!("✅ {}", outcome.message())
        } else {
            format!("❌ Sign-in not finished: {}", outcome.message())
        })
    }

    async fn needs_missing_model(&self, session_id: &str) -> bool {
        use crate::host::TurnHost as _;
        !self.llm_runtime().has_model()
            && crate::session_model::needs_model(self.settings(), session_id).await
    }

    async fn record_control_exchange(
        &self,
        session_id: &str,
        owner_text: &str,
        user_role: aidaemon_tools::semantics::UserRole,
        channel_ctx: &aidaemon_channels::context::ChannelContext,
        reply: &str,
    ) {
        if let Err(error) = crate::turn::notes::TurnNotes::record_control_exchange(
            self,
            session_id,
            owner_text,
            user_role,
            channel_ctx,
            reply,
        )
        .await
        {
            tracing::warn!(session_id, %error, "Could not keep a stop or status exchange in history");
        }
    }

    async fn read_mid_run_message(
        &self,
        _session_id: &str,
        text: &str,
        work: &aidaemon_channels::ports::RunningWork,
    ) -> Option<aidaemon_channels::ports::MidRunReading> {
        crate::mid_run::read_mid_run_message(&self.side_calls, text, work).await
    }

    async fn terminalize_supervised_task(
        &self,
        session_id: &str,
        status: aidaemon_events::TaskStatus,
        error: String,
    ) -> anyhow::Result<Option<String>> {
        self.event_store
            .terminalize_active_task(
                session_id,
                status,
                Some(error),
                Some("Channel supervisor terminated the running task".to_string()),
            )
            .await
    }

    async fn cancel_active_finite_work_for_session(&self, session_id: &str) -> Vec<String> {
        crate::engine::chat_work::ChatWorkControl::cancel_active_finite_work_for_session(
            self, session_id,
        )
        .await
    }

    async fn running_children(
        &self,
        session_id: &str,
    ) -> Vec<aidaemon_channels::ports::RunningChild> {
        self.running_children.for_session(session_id)
    }

    async fn chat_runs(&self, session_id: &str) -> aidaemon_channels::ports::ChatRuns {
        crate::engine::chat_work::ChatWorkControl::chat_runs(self, session_id).await
    }

    async fn chat_work(&self, session_id: &str) -> aidaemon_channels::ports::ChatWorkView {
        crate::engine::chat_work::ChatWorkControl::chat_work(self, session_id).await
    }

    async fn stop_chat_work(&self, session_id: &str, key: &str) -> bool {
        crate::engine::chat_work::ChatWorkControl::stop_chat_work(self, session_id, key).await
    }

    async fn cancel_finite_goals_for_session(&self, session_id: &str) -> Vec<String> {
        crate::engine::chat_work::ChatWorkControl::cancel_session_finite_goals(self, session_id)
            .await
    }

    async fn current_model(&self) -> String {
        self.engine().current_model().await
    }

    async fn context_debug_settings(
        &self,
        session_id: &str,
        model: &str,
    ) -> (bool, usize, usize, usize, Option<i64>) {
        Agent::context_debug_settings(self, session_id, model).await
    }

    async fn set_model(&self, model: String) {
        self.engine().set_model(model).await;
    }

    async fn list_models(&self) -> anyhow::Result<Vec<String>> {
        Agent::list_models(self).await
    }

    async fn clear_model_override(&self) {
        self.engine().clear_model_override().await;
    }

    async fn clear_session_context(&self, session_id: &str) -> anyhow::Result<()> {
        Agent::clear_session_context(self, session_id).await
    }

    async fn clear_session(&self, session_id: &str) -> anyhow::Result<()> {
        Agent::clear_session(self, session_id).await
    }
}

#[async_trait]
impl AssistantNoteSink for Agent {
    async fn record_assistant_note(&self, session_id: &str, note: &str) -> anyhow::Result<()> {
        self.record_auxiliary_assistant_note(session_id, note).await
    }

    async fn record_delivered_files(
        &self,
        session_id: &str,
        note: &str,
        caption: &str,
        files: Vec<aidaemon_tools::semantics::MessageAttachment>,
    ) -> anyhow::Result<()> {
        crate::turn::notes::TurnNotes::record_delivered_files(
            self, session_id, note, caption, files,
        )
        .await
    }
}

impl Agent {
    /// The owner made coding agent `to` the lead of `session_id` in place of
    /// `from` (names): a note in its history, shown live to whoever watches.
    pub async fn record_lead_change(
        &self,
        session_id: &str,
        from: &str,
        to: &str,
    ) -> anyhow::Result<()> {
        crate::turn::notes::TurnNotes::record_lead_change(self, session_id, from, to).await?;
        self.mark_history(aidaemon_channels::turns::HistoryMark {
            session_id: session_id.to_string(),
            id: uuid::Uuid::new_v4().to_string(),
            text: crate::turn::notes::lead_change_text(from, to),
            at_ms: chrono::Utc::now().timestamp_millis().max(0) as u64,
            kind: aidaemon_channels::turns::HistoryMarkKind::LeadChange {
                from: from.to_string(),
                to: to.to_string(),
            },
        });
        Ok(())
    }

    /// Tell whoever watches this daemon's conversations about `mark`.
    fn mark_history(&self, mark: aidaemon_channels::turns::HistoryMark) {
        if let Some(observer) = Agent::turn_watch(self).and_then(|watch| watch.observer()) {
            observer.history_marked(&mark);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persisted_response_is_the_authoritative_delivery_envelope() {
        let captured = aidaemon_events::store::CapturedGeneratedResponse {
            content: "pre-transform response".to_string(),
            response: aidaemon_events::store::GeneratedResponseRef {
                response_id: "response-synthetic".to_string(),
                task_id: "task-synthetic".to_string(),
                turn_id: Some("turn-synthetic".to_string()),
                referenced_receipts: Vec::new(),
                disposition: aidaemon_events::AssistantResponseDisposition::Terminal,
                model: None,
            },
        };

        let selected = returned_generated_response(
            vec![captured],
            "sanitized user-facing response with different text",
        )
        .expect("causal identity");
        assert_eq!(selected.response.response_id, "response-synthetic");
        assert_eq!(selected.response.task_id, "task-synthetic");
        assert_eq!(selected.content, "pre-transform response");
    }
}
