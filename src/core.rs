use std::sync::Arc;

use tracing::info;

use crate::channels::{ChannelHub, SessionMap};
use crate::config::{AppConfig, AudioConfig, SttConfig, VisionConfig};
use crate::llm_runtime::SharedLlmRuntime;
use crate::queue_telemetry::QueueTelemetry;
use crate::skills;
use crate::startup::{
    channels as startup_channels, memory_pipeline, migrations as startup_migrations,
    prompt as startup_prompt, runtime as startup_runtime, stores, tools as startup_tools,
};
use crate::tasks::TaskRegistry;
use crate::triggers::{self, TriggerManager};

pub async fn run(
    config: AppConfig,
    config_path: std::path::PathBuf,
    daemon_paths: crate::tools::DaemonPaths,
) -> anyhow::Result<()> {
    let mut config = config;

    // Single-instance guard: refuse to start if another daemon already holds the
    // lock for this database. Two instances on one DB silently race over goals,
    // tasks, and the terminal bridge — goals die as "interrupted" and never
    // complete. Acquire before touching the DB so a duplicate bails immediately.
    let db_path = crate::startup::db_security::resolve_db_path(&config_path, &config.state.db_path);
    let lock_path = std::path::PathBuf::from(format!("{}.lock", db_path.display()));
    if let Err(e) = crate::single_instance::acquire(&lock_path) {
        tracing::error!("{e}");
        return Err(e);
    }
    // This process's boot instant, taken under the lock and before anything
    // here can claim a task attempt: attempts started before it were left by
    // a stopped process, and startup recovery releases their leases at once.
    let booted_at = chrono::Utc::now().to_rfc3339();

    crate::startup::db_security::enforce_database_encryption(&mut config, &config_path).await?;
    // Upkeep the owner scheduled from an app (move the file, rotate its
    // key), before anything opens the database.
    crate::startup::settings_upkeep::run_scheduled(&mut config, &config_path).await;
    crate::startup::db_security::spawn_full_integrity_check(&config, &config_path);
    crate::otel_export::start(&config.telemetry);

    let queue_policy = config.daemon.queue_policy.normalized();

    let queue_telemetry = Arc::new(QueueTelemetry::new_with_policy(
        queue_policy.approval_capacity,
        queue_policy.media_capacity,
        queue_policy.trigger_event_capacity,
        queue_policy.warning_ratio,
        queue_policy.overload_ratio,
    ));

    // The one execution environment of this process. Built here, once, and
    // passed to everything that needs it: approvals, process handles and file
    // observations can never be replayed against a different target.
    let execution_backend =
        crate::execution::build_execution_backend(&config.execution, &config_path).await?;
    info!(
        backend = execution_backend.kind().as_str(),
        backend_id = execution_backend.id(),
        workspace = execution_backend.workspace_root().as_str(),
        confined = !execution_backend.allows_outside_workspace(),
        "Initialized agent execution environment"
    );

    let stores::StoreBundle {
        embedding_service,
        state,
        memory_store,
        pool,
        event_store,
        plan_store,
        health_store,
    } = stores::build_stores(
        &config,
        crate::execution::LexicalPaths::of(&*execution_backend),
    )
    .await?;

    // AIDaemon's permission level and the coding agents' choices: older
    // shapes moved into config.toml once, then one live value for all.
    let permissions = crate::startup::permissions::upgrade(&config_path, &pool).await?;
    crate::startup::permissions::publish(
        permissions.clone(),
        crate::config::config_file(&config_path),
    );

    // Runs the last process kept as running were cut off by its stop.
    match crate::startup::client_runs::close_cut_off(&pool, state.as_ref()).await {
        Ok(0) => {}
        Ok(closed) => info!(closed, "Ended the run records a stop cut off"),
        Err(error) => tracing::warn!(%error, "Could not end the run records a stop cut off"),
    }

    let crate::providers::factory::ProviderRouterBundle {
        provider,
        primary_model: model,
        router,
        provider_kind,
        failover_targets,
        models,
        offered_models,
    } = crate::providers::factory::build_provider_router(&config)?;
    let llm_runtime = SharedLlmRuntime::new_with_failovers(
        provider.clone(),
        router,
        provider_kind,
        model.clone(),
        failover_targets,
    )
    .with_models(models)
    .with_offered_models(offered_models);
    // The one door for model calls made outside the agent loop.
    let side_calls = crate::llm_runtime::gateway::SideCallGateway::new(
        llm_runtime.clone(),
        state.clone(),
        event_store.clone(),
    );
    // The optional decision layer; off unless `[decisions]` configures it.
    // A Gemini or SubQ decision backend with no key of its own uses the key
    // of that service's configured chat provider.
    side_calls.set_decisions(
        crate::llm_runtime::decide::DecisionLayer::from_config_with_key(
            &config.decisions,
            config.decisions_provider_api_key().as_deref(),
        ),
    );

    let memory_pipeline::MemoryPipelineBundle {
        consolidator: _consolidator,
        pruner,
        memory_jobs,
    } = memory_pipeline::build_memory_pipeline(
        &config,
        state.clone(),
        memory_store.clone(),
        pool.clone(),
        event_store.clone(),
        plan_store.clone(),
        llm_runtime.clone(),
        side_calls.clone(),
        embedding_service.clone(),
    );

    let project_notes = config.memory.project_notes();
    let memory = crate::agent::memory_plugin::configured_memory(
        &config.memory,
        &llm_runtime,
        &side_calls,
        state.clone(),
        pool.clone(),
    )
    .await;

    // Paths in the configured file inbox are shown to the owner by name.
    aidaemon_tools::internal_markers::register_inbox_dir(&config.files.inbox_dir);
    // The owner's own instructions for every project, beside the config.
    if let Some(home) = aidaemon_secrets::daemon_home() {
        aidaemon_runtime::turn::project_instructions::set_user_instructions_file(
            home.join("AGENTS.md"),
        );
    }

    let startup_tools::ToolSetup {
        tools,
        approval_tx,
        approval_rx,
        elicitation_rx,
        media_rx,
        terminal_tool,
        spawn_tool,
        oauth_gateway,
        mcp_registry,
        skills_dir,
        inbox_dir,
        cli_agent_tool,
    } = startup_tools::setup_tools(
        &config,
        &config_path,
        daemon_paths.clone(),
        startup_tools::ToolSetupDependencies {
            execution_backend: execution_backend.clone(),
            state: state.clone(),
            memory: startup_tools::ToolMemoryAccess {
                store: memory_store.clone(),
                own_memory: memory.own_memory(),
                project_notes: project_notes.clone(),
            },
            pool: pool.clone(),
            event_store: event_store.clone(),
            side_calls: side_calls.clone(),
            health_store: health_store.clone(),
            approval_capacity: queue_policy.approval_capacity,
            media_capacity: queue_policy.media_capacity,
            permissions: permissions.clone(),
        },
    )
    .await?;

    // Requirement-checklist tool: model self-registers the durable per-turn
    // checklist (backed by plan_store). It only persists checklist state; the
    // rendered checklist is surfaced to the user by the agent loop via
    // StatusUpdate::Checklist, so it no longer needs ChannelHub wiring.
    // Checklist resource-ID targets bind against the subjects the registered
    // adapters advertise, so `tools` must be complete before this point.
    let mut tools = tools;
    let stable_subjects =
        crate::tools::track_requirements::StableSubjectVocabulary::from_tools(&tools);
    let track_requirements_tool = Arc::new(
        crate::tools::track_requirements::TrackRequirementsTool::new(plan_store.clone())
            .with_stable_subjects(stable_subjects)
            .with_state(state.clone()),
    );
    aidaemon_runtime::tool_manifest::push(
        &mut tools,
        aidaemon_runtime::tool_manifest::ToolContext::Global,
        track_requirements_tool.clone(),
    );

    // 7. Agent (with deferred spawn tool wiring to break the circular dep)
    let skill_names: Vec<String> = if let Some(ref dir) = skills_dir {
        skills::load_skills(dir)
            .iter()
            .map(|s| s.name.clone())
            .collect()
    } else {
        Vec::new()
    };
    let custom_persona = startup_prompt::load_agent_persona(&config, &config_path)?;
    let base_system_prompt = startup_prompt::build_base_system_prompt(
        &config,
        &skill_names,
        custom_persona.as_deref(),
        &memory.prompt,
    )?;

    let llm_call_timeout_secs = if config.daemon.watchdog.enabled {
        Some(config.daemon.watchdog.llm_call_timeout_secs)
    } else {
        None
    };
    let watchdog_stale_threshold_secs = if config.daemon.watchdog.enabled {
        config.daemon.watchdog.stale_threshold_secs
    } else {
        0
    };

    // Goal token registry for cancellation hierarchy
    let goal_token_registry = crate::goal_tokens::GoalTokenRegistry::new();

    // Specialist registry: bundled `.md` files + optional user overrides.
    // Loaded once at startup and shared across the entire agent hierarchy.
    let specialists_dir = config
        .subagents
        .specialists_override_dir
        .clone()
        .or_else(|| aidaemon_secrets::daemon_home().map(|h| h.join("specialists")));
    let specialists = std::sync::Arc::new(crate::agent::specialists::SpecialistRegistry::load(
        specialists_dir.as_deref(),
    ));

    let sdk_engine =
        crate::startup::engine::settings_from_config(&config, &*execution_backend, permissions);

    let parts = crate::agent::AgentParts {
        dependencies: crate::agent::AgentDependencies {
            memory_store: memory_store.clone(),
            llm_runtime: llm_runtime.clone(),
            side_calls: side_calls.clone(),
            state: state.clone(),
            event_store: event_store.clone(),
            tools,
            project_notes: project_notes.clone(),
        },
        model,
        system_prompt: base_system_prompt,
        config_path: config_path.clone(),
        daemon_paths,
        execution_backend: execution_backend.clone(),
        skills_dir: skills_dir.clone().unwrap_or_default(),
        max_depth: config.subagents.max_depth,
        max_iterations: config.subagents.max_iterations,
        max_iterations_cap: config.subagents.max_iterations_cap,
        max_response_chars: config.subagents.max_response_chars,
        timeout_secs: config.subagents.timeout_secs,
        max_facts: config.state.max_facts,
        iteration_config: config.subagents.effective_iteration_limit(),
        task_token_budget: config.subagents.task_token_budget,
        spawn_family: crate::agent::authority::SpawnFamilyLimits {
            max_concurrent: config.subagents.max_concurrent,
            max_total: config.subagents.max_per_request,
            coordination: config.subagents.coordination,
            max_escalations_per_child: config.subagents.max_escalations_per_child,
            max_escalations_per_request: config.subagents.max_escalations_per_request,
        },
        llm_call_timeout_secs,
        mcp_registry: Some(mcp_registry.clone()),
        goal_token_registry: Some(goal_token_registry.clone()),
        hub: None,
        record_decision_points: config.diagnostics.record_decision_points,
        context_window_config: config.state.context_window.clone(),
        policy_config: config.policy.clone(),
        path_aliases: config.path_aliases.clone(),
        inbox_dir: Some(std::path::PathBuf::from(
            shellexpand::tilde(&config.files.inbox_dir).to_string(),
        )),
        inherited_project_scope: None,
        specialists,
        // Pin the interactive generation loop to the configured slot only when
        // slot routing is enabled on the primary provider; otherwise None (no
        // id_slot is ever sent — zero behavior change for cloud-API users).
        interactive_slot: if config.provider.slot_routing.enabled {
            Some(config.provider.slot_routing.interactive_slot)
        } else {
            None
        },
        vision_config: VisionConfig::from_files(&config.files),
        audio_config: AudioConfig::from_files(&config.files),
        stt_config: SttConfig::from_files(&config.files),
        harness_eval_config: (&config.diagnostics.harness_eval).into(),
    };
    let ports = crate::agent::host_ports(&parts);
    let own_memory = memory.own_memory();
    let memory_services = memory.services;
    // The daemon runs on the SDK's turn-runtime preset: the agent host and
    // its turn engine, with the daemon's ports.
    let agent = aidaemon_sdk::runtime::host(parts, ports)
        .engine(sdk_engine)
        // The kernel's run store shares the daemon's pool, so runs inherit
        // its encryption and WAL settings and live in the same database file.
        .run_store(Arc::new(
            aidaemon_store_sqlite::SqliteStore::from_pool(pool.clone())
                .await
                .map_err(|error| anyhow::anyhow!("kernel run store: {error}"))?,
        ))
        .memory(memory.plugin)
        .build()
        .await;
    // Owner-approval cards from the kernel go out on the same channel the
    // tools' cards use.
    agent.owner_approvals().set_broker(approval_tx.clone());

    // Close the deferred Agent ↔ SpawnAgentTool + agent self-reference cycles.
    crate::startup::wiring::wire_agent_cycles(&agent, spawn_tool.as_ref()).await?;

    // This boot's mark, taken before anything this process runs can
    // checkpoint a run: turns cut off after the previous mark are continued
    // once channels are up.
    let resume_store = aidaemon_store_sqlite::SqliteStore::from_pool(pool.clone())
        .await
        .map_err(|error| anyhow::anyhow!("kernel run store: {error}"))?;
    let previous_boot = crate::startup::resume_turns::mark_boot(
        &resume_store,
        &*(state.clone() as Arc<dyn crate::traits::StateStore>),
    )
    .await;

    // 8. Event bus for triggers
    let (event_tx, event_rx) = triggers::event_bus(queue_policy.trigger_event_capacity);
    // 9. Triggers
    let trigger_manager = Arc::new(TriggerManager::new(config.triggers.settings(), event_tx));
    trigger_manager.spawn();

    // 9b. Scheduler deprecated — evergreen goals replace it.

    // Migrate legacy seeded maintenance goals to deterministic background jobs.
    // Run before heartbeat starts so no legacy goal tasks are dispatched this boot.
    startup_migrations::maybe_run_legacy_system_maintenance_goal_migration(
        state.clone(),
        pool.clone(),
    )
    .await;

    // Background sub-agents do not survive a restart: taken before channels
    // start, so nothing running now can be mistaken for lost. Once channels
    // are up each is started again or its chat is told (`resume_turns`).
    let interrupted_jobs = match state.take_background_spawns().await {
        Ok(jobs) => jobs,
        Err(error) => {
            tracing::warn!(%error, "Could not read interrupted background sub-agents");
            Vec::new()
        }
    };

    // 9c. Heartbeat coordinator (replaces individual background task loops)
    let (wake_tx, wake_rx) = tokio::sync::mpsc::channel::<()>(16);
    let startup_runtime::HeartbeatSetup {
        coordinator: heartbeat_opt,
        telemetry: heartbeat_telemetry,
    } = startup_runtime::init_heartbeat_coordinator(
        &config,
        startup_runtime::HeartbeatDependencies {
            state: state.clone(),
            pool: pool.clone(),
            event_store: event_store.clone(),
            pruner: pruner.clone(),
            memory_jobs: memory_jobs.clone(),
            own_memory,
            memory_store: memory_store.clone(),
            memory_services,
            wake_rx,
            inbox_dir: inbox_dir.clone(),
            skills_dir: skills_dir.clone(),
            side_calls,
            oauth_gateway: oauth_gateway.clone(),
            watchdog_stale_threshold_secs,
            goal_token_registry: goal_token_registry.clone(),
            execution_backend: execution_backend.clone(),
            terminal_tool: terminal_tool.clone(),
            booted_at,
        },
    )
    .await;
    let needs_model_goals = heartbeat_opt
        .as_ref()
        .map(|heartbeat| heartbeat.needs_model_notices());

    // 10. Session map (shared between hub and channels for routing)
    // Reload persisted session→channel mappings so scheduled goals can
    // deliver notifications after a restart.
    let session_map: SessionMap = startup_runtime::restore_session_map(
        state.clone() as Arc<dyn crate::traits::SessionChannelStore>
    )
    .await;
    let resume_sessions = session_map.clone();
    let resume_sessions_for_queues = session_map.clone();

    // 10b. Task registry for tracking background agent work
    let task_registry = Arc::new(TaskRegistry::new(50));
    agent.set_task_registry(task_registry.clone());
    // Messages accepted to wait for a turn outlive a restart: kept from
    // now on, and what the last stop left waiting is back on its queues.
    let restored_queues = crate::startup::resume_queued::keep_queues(
        &task_registry,
        state.clone() as Arc<dyn crate::traits::StateStore>,
    )
    .await;
    // Empty until the Client Gateway (when enabled) starts watching; the
    // channels' turns and the agent's background follow-ups share it.
    let turn_watch = aidaemon_channels::turns::TurnWatch::default();
    agent.set_turn_watch(turn_watch.clone());

    // 11. Channels
    let channel_agent: Arc<dyn crate::runtime_ports::DaemonAgentRuntime> = agent.clone();
    let channel_deps = crate::channels::ChannelRuntimeDeps {
        agent: channel_agent,
        config_path: config_path.clone(),
        session_map: session_map.clone(),
        task_registry: task_registry.clone(),
        files_enabled: config.files.enabled,
        inbox_dir: std::path::PathBuf::from(&inbox_dir),
        max_file_size_mb: config.files.max_file_size_mb,
        state: state.clone() as Arc<dyn crate::traits::StateStore>,
        watchdog_stale_threshold_secs,
        watch: turn_watch,
    };
    let channel_bundle = startup_channels::build_channels(&config, channel_deps.clone()).await;

    // 12. Channel Hub — routes approvals, media, and notifications
    let hub = {
        let hub = ChannelHub::new(channel_bundle.channels.clone(), session_map)
            .with_queue_telemetry(queue_telemetry.clone())
            .with_delivery_note_sink(agent.clone())
            .with_queue_policy(queue_policy.clone());
        // A card left unanswered reaches the owner's private chats on the
        // other bots too.
        Arc::new(match config.approvals.reach_after() {
            Some(after) => hub.with_owner_reach(after),
            None => hub,
        })
    };

    // A message sent while a turn that is not a channel's runs (a
    // background follow-up, a woken conversation, a deferred retry) waits
    // behind it; when that turn ends, it runs through the hub.
    {
        let router: Arc<dyn aidaemon_channels::ports::OutboundRouter> = hub.clone();
        aidaemon_channels::turns::TurnRunner::new(channel_deps.turn_deps())
            .run_waiting_through(Arc::downgrade(&router));
    }

    // Close the deferred tools/agent ↔ ChannelHub cycles now that the hub exists.
    crate::startup::wiring::wire_hub_cycles(
        &agent,
        &hub,
        spawn_tool.as_ref(),
        terminal_tool.as_ref(),
        cli_agent_tool.as_ref(),
        plan_store.clone(),
    )
    .await?;
    let mut gateway_endpoints = crate::startup::exposure::endpoints(&config);
    crate::startup::nodes::start(
        &config,
        pool.clone(),
        agent.clone(),
        hub.clone(),
        gateway_endpoints.node.clone(),
    )
    .await?;
    crate::startup::client_gateway::start(
        &config,
        pool.clone(),
        &channel_deps,
        hub.clone(),
        approval_tx.clone(),
        gateway_endpoints.client.clone(),
        crate::startup::client_gateway::SystemSources {
            llm: llm_runtime.clone(),
            started_at: std::time::Instant::now(),
            pool: pool.clone(),
            events: event_store.clone(),
            health: health_store.clone(),
            jobs: heartbeat_telemetry,
            queues: queue_telemetry.clone(),
            memory: memory_store.clone(),
            mcp: Some(mcp_registry.clone()),
            oauth: oauth_gateway.clone(),
        },
    )
    .await?;
    // Give the agent its plan_store handle so the completion phase can read the
    // active checklist for soft verification + recap (deferred to avoid touching
    // the large Agent::new signature and all subagent spawn call sites).
    agent.set_plan_store(plan_store.clone()).await;
    if let Some(gateway) = &oauth_gateway {
        agent.set_oauth_gateway(gateway.clone());
    }

    // Start the heartbeat coordinator now that hub and agent are available.
    let shutdown = aidaemon_core::CancellationToken::new();
    // Tunnels start after both gateways and stop with the daemon.
    let exposure =
        crate::startup::exposure::start(&config, &mut gateway_endpoints, shutdown.clone());
    let background =
        startup_runtime::start_heartbeat_coordinator(heartbeat_opt, &hub, &agent, shutdown.clone());

    // Give all channels a reference to the hub for dynamic bot registration
    let weak_hub = Arc::downgrade(&hub);
    channel_bundle.set_channel_hub_for_all(weak_hub);

    // Start approval listener (routes tool approval requests to the right channel)
    let hub_for_approvals = hub.clone();
    tokio::spawn(async move {
        hub_for_approvals.approval_listener(approval_rx).await;
    });

    // Start elicitation listener (routes dynamic multi-choice MCP form
    // elicitations to the right channel)
    let hub_for_elicitations = hub.clone();
    tokio::spawn(async move {
        hub_for_elicitations
            .elicitation_listener(elicitation_rx)
            .await;
    });

    // Start media listener (routes screenshots/photos/files to the right channel)
    let hub_for_media = hub.clone();
    tokio::spawn(async move {
        hub_for_media.media_listener(media_rx).await;
    });

    // Inbox cleanup is now registered with the heartbeat coordinator below.

    let default_alert_sessions = startup_runtime::persist_default_alert_sessions(
        &config,
        state.clone() as Arc<dyn crate::traits::SettingsStore>,
    )
    .await;

    // 12b. Health Probe Manager (uses health_store created earlier in 1d)
    startup_runtime::init_health_probe_manager(
        &config,
        &health_store,
        hub.clone(),
        &default_alert_sessions,
    )
    .await;

    // 13. Health / Dashboard server
    startup_runtime::spawn_dashboard_or_health_server(
        &config,
        startup_runtime::DashboardDependencies {
            state: state.clone(),
            pool: pool.clone(),
            event_store: event_store.clone(),
            oauth_gateway: oauth_gateway.clone(),
            heartbeat_wake_tx: wake_tx.clone(),
        },
    );

    // 14. Event listener: route trigger events to agent -> broadcast via hub
    let notify_session_ids = startup_runtime::collect_notify_session_ids(
        &config,
        channel_bundle.telegram_bots.first().map(|bot| bot.as_ref()),
        hub.session_map(),
    )
    .await;
    startup_runtime::spawn_trigger_event_listener(startup_runtime::TriggerListenerDependencies {
        event_rx,
        hub: hub.clone(),
        agent: agent.clone(),
        state: state.clone() as Arc<dyn crate::traits::MandateStore>,
        settings: state.clone() as Arc<dyn crate::traits::SettingsStore>,
        needs_model_goals,
        heartbeat_wake_tx: wake_tx,
        notify_session_ids: notify_session_ids.clone(),
        queue_telemetry: queue_telemetry.clone(),
        queue_policy: queue_policy.clone(),
    });

    // 14b. Self-updater. It runs even when checks are off, so Settings can
    // turn them on without a restart.
    {
        let updater = Arc::new(crate::updater::Updater::new(
            config.updates.clone(),
            config_path.parent().unwrap_or(std::path::Path::new(".")),
            hub.clone(),
            notify_session_ids.clone(),
            approval_tx.clone(),
        ));
        updater.spawn();
        info!(mode = ?config.updates.mode, "Self-updater initialized");
    }

    // 14c. Keep the main provider's models on the newest of their line.
    crate::model_upgrade::ModelUpgrader::new(
        config_path.clone(),
        agent.clone(),
        state.clone(),
        notify_session_ids.clone(),
        config.client_gateway.enabled.then(|| pool.clone()),
    )
    .spawn();

    // 15. Send startup notification to first Telegram bot's allowed users.
    channel_bundle.send_startup_notifications(&config).await;

    // 16. Start channels
    info!("Starting aidaemon v{}", env!("CARGO_PKG_VERSION"));
    let startup_recipients = channel_bundle.startup_recipients(&config);
    channel_bundle.spawn_all(shutdown.clone());
    {
        let hub: Arc<dyn aidaemon_channels::ports::OutboundRouter> = hub.clone();
        let deps = crate::startup::resume_turns::ResumeDeps {
            store: resume_store,
            state: state.clone() as Arc<dyn crate::traits::StateStore>,
            event_store: event_store.clone(),
            sessions: resume_sessions,
            hub: Arc::downgrade(&hub),
            agent: agent.clone(),
            interrupted_jobs,
            tools: aidaemon_runtime::host::TurnHost::tools(&*agent).to_vec(),
            model_connected: llm_runtime.has_model(),
            orphans: Arc::new(crate::startup::resume_turns::SystemOrphanGuard),
        };
        let runner = aidaemon_channels::turns::TurnRunner::new(channel_deps.turn_deps());
        let registry = task_registry.clone();
        let router = Arc::downgrade(&hub);
        let sessions = resume_sessions_for_queues;
        tokio::spawn(async move {
            let continuations =
                crate::startup::resume_turns::resume_cut_off_turns(deps, previous_boot).await;
            // A chat's waiting messages run after its cut-off turn ends.
            crate::startup::resume_queued::run_restored(
                restored_queues,
                continuations,
                runner,
                registry,
                router,
                sessions,
            )
            .await;
        });
    }
    if config.has_model() {
        // Failover into a dead key is only discovered during an outage.
        let provider = config.provider.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(20)).await;
            let rejected = crate::channels::set_key::rejected_keys(&provider).await;
            if !rejected.is_empty() {
                tracing::warn!(?rejected, "Configured provider keys were rejected");
                let message = format!(
                    "A configured model provider won't work:\n{}\nOn Telegram, /setkey replaces a key.",
                    rejected.join("\n")
                );
                if let Some((bot, users)) = startup_recipients {
                    use crate::traits::HubChannel;
                    for user in users {
                        if let Err(error) = bot.send_text(&user.to_string(), &message).await {
                            tracing::warn!(%error, "Failed to send the rejected-key warning");
                        }
                    }
                }
            }
        });
    }
    #[cfg(feature = "terminal-bridge")]
    crate::startup::terminal_bridge::spawn_if_configured(&config, state.clone());

    // Wait for shutdown signal (ctrl+c), then gracefully pause plans
    info!("All subsystems started, waiting for a shutdown signal");
    shutdown_signal().await;
    info!("Shutdown signal received");
    // Asked to stop: the next boot may resume the coding agents this stop
    // cuts off again (a crash leaves no such mark).
    crate::startup::resume_turns::mark_stopped_on_request(
        &*(state.clone() as Arc<dyn crate::traits::StateStore>),
    )
    .await;

    // Each automation attempt still running is journaled as stopped on
    // request before anything is cancelled: the next boot tells this stop
    // from a crash, per attempt.
    match state.journal_live_attempts_stopped_on_request().await {
        Ok(marked) => info!(
            marked,
            "Journaled running automation attempts as stopped on request"
        ),
        Err(error) => tracing::warn!(%error, "Could not journal running automation attempts"),
    }
    // Close admission: no task lead starts from here on.
    goal_token_registry.begin_shutdown();

    // Stop launching background work and let what is running finish.
    shutdown.cancel();
    // Task leads and coding agents together, in one envelope inside the
    // service manager's kill grace (launchd's is 20 s), while MCP servers
    // still run. A cancelled lead leaves its run for the next boot (it is
    // not failed and nobody is told). Each coding agent is asked to stop
    // (saving its session for the next boot to resume), and one still
    // running after its grace period is terminated.
    let leads = goal_token_registry.stop_leads_for_shutdown();
    let coding_agents = async {
        if let Some(cli_agent_tool) = &cli_agent_tool {
            cli_agent_tool
                .shutdown_drain(std::time::Duration::from_secs(10))
                .await;
        }
    };
    if tokio::time::timeout(std::time::Duration::from_secs(12), async {
        tokio::join!(leads, coding_agents)
    })
    .await
    .is_err()
    {
        tracing::warn!("Task leads or coding agents were still stopping at the shutdown envelope");
    }
    if let Some(background) = background {
        let _ = background.await;
    }
    if let Some(exposure) = exposure {
        exposure.join().await;
    }

    // Shut down all MCP server processes
    info!("Shutting down MCP servers...");
    mcp_registry.shutdown_all().await;

    Ok(())
}

/// Ctrl-C, or the SIGTERM a service manager sends on restart.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = terminate.recv() => {}
                }
            }
            Err(error) => {
                tracing::warn!(%error, "Could not listen for SIGTERM");
                tokio::signal::ctrl_c().await.ok();
            }
        }
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c().await.ok();
}

/// Write a readable copy of the daemon's memory to `directory`. The directory
/// must not exist yet, and only the owner can read what is written. The
/// database is opened read-only, so this is safe while the daemon runs.
pub async fn run_memory_export(
    config: AppConfig,
    directory: std::path::PathBuf,
) -> anyhow::Result<Vec<(String, usize)>> {
    let key = config
        .state
        .encryption_key
        .clone()
        .or_else(|| std::env::var("AIDAEMON_ENCRYPTION_KEY").ok())
        .filter(|key| !key.trim().is_empty());
    let mut options = sqlx::sqlite::SqliteConnectOptions::new()
        .filename(&config.state.db_path)
        .read_only(true)
        .busy_timeout(std::time::Duration::from_secs(30));
    #[cfg(feature = "encryption")]
    if let Some(key) = &key {
        options = options.pragma("key", format!("'{}'", key.trim().replace('\'', "''")));
    }
    #[cfg(not(feature = "encryption"))]
    let _ = key;
    let pool = sqlx::sqlite::SqlitePoolOptions::new()
        .max_connections(1)
        .connect_with(options)
        .await?;
    let files = aidaemon_memory::sqlite::SqliteMemory::new(
        pool,
        Arc::new(crate::startup::stores::daemon_embeddings(&config)?),
    )
    .export_readable()
    .await?;

    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(&directory)
        .map_err(|error| anyhow::anyhow!("cannot create {}: {error}", directory.display()))?;
    let mut written = Vec::new();
    for file in files {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut output = options.open(directory.join(file.name))?;
        std::io::Write::write_all(&mut output, file.content.as_bytes())?;
        written.push((file.name.to_string(), file.entries));
    }
    Ok(written)
}

/// Run all startup database migrations and exit.
///
/// Useful for post-install/post-upgrade automation:
/// `aidaemon migrate` can be run non-interactively before starting the daemon.
pub async fn run_migrations_only(
    config: AppConfig,
    config_path: std::path::PathBuf,
) -> anyhow::Result<()> {
    let mut config = config;
    crate::startup::db_security::enforce_database_encryption(&mut config, &config_path).await?;

    let stores::StoreBundle { state, pool, .. } =
        stores::build_stores(&config, crate::execution::LexicalPaths::daemon_host()).await?;
    startup_migrations::maybe_run_legacy_system_maintenance_goal_migration(state, pool).await;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::embeddings::EmbeddingService;
    use crate::startup::migrations::{
        LEGACY_KNOWLEDGE_MAINTENANCE_GOAL_DESC, LEGACY_MEMORY_HEALTH_GOAL_DESC,
        LEGACY_SYSTEM_SESSION_ID, retire_legacy_system_maintenance_goals,
    };
    use crate::startup::prompt::{
        MAX_PERSONA_FILE_BYTES, build_base_system_prompt, load_agent_persona,
    };
    use crate::state::SqliteStateStore;
    use crate::traits::store_prelude::*;
    use crate::traits::{Goal, GoalSchedule, NotificationEntry, Task};

    async fn setup_state() -> Arc<SqliteStateStore> {
        let db_file = tempfile::NamedTempFile::new().unwrap();
        let db_path = db_file.path().to_str().unwrap().to_string();
        let embedding_service = Arc::new(EmbeddingService::deterministic());
        let state = Arc::new(
            SqliteStateStore::for_tests(&db_path, 100, None, embedding_service)
                .await
                .unwrap(),
        );
        aidaemon_tools::testing::delete_at_exit(db_file.into_temp_path().keep().unwrap());
        state
    }

    fn legacy_goal_with_context(system_goal: &str, description: &str) -> Goal {
        let mut goal = Goal::new_continuous(
            description,
            LEGACY_SYSTEM_SESSION_ID,
            Some(5000),
            Some(20000),
        );
        goal.context = Some(
            serde_json::json!({
                "system_protected": true,
                "system_goal": system_goal
            })
            .to_string(),
        );
        goal
    }

    fn task_for_goal(goal_id: &str, status: &str) -> Task {
        let now = chrono::Utc::now().to_rfc3339();
        Task {
            id: uuid::Uuid::new_v4().to_string(),
            goal_id: goal_id.to_string(),
            description: format!("legacy task ({})", status),
            status: status.to_string(),
            priority: "low".to_string(),
            task_order: 0,
            parallel_group: None,
            depends_on: None,
            agent_id: None,
            context: None,
            result: None,
            error: None,
            blocker: None,
            idempotent: true,
            retry_count: 0,
            max_retries: 1,
            created_at: now.clone(),
            started_at: None,
            completed_at: None,
        }
    }

    async fn attach_schedule(
        state: &Arc<SqliteStateStore>,
        goal_id: &str,
        cron_expr: &str,
    ) -> anyhow::Result<GoalSchedule> {
        let now = chrono::Utc::now().to_rfc3339();
        let schedule = GoalSchedule {
            id: uuid::Uuid::new_v4().to_string(),
            goal_id: goal_id.to_string(),
            cron_expr: cron_expr.to_string(),
            tz: "local".to_string(),
            original_schedule: Some(cron_expr.to_string()),
            fire_policy: "coalesce".to_string(),
            is_one_shot: false,
            is_paused: false,
            last_run_at: None,
            next_run_at: now.clone(),
            created_at: now.clone(),
            updated_at: now,
        };
        state.create_goal_schedule(&schedule).await?;
        Ok(schedule)
    }

    #[tokio::test]
    async fn migrate_legacy_maintenance_goals_retires_goals_and_cleans_work() {
        let state = setup_state().await;

        let legacy_goal = legacy_goal_with_context(
            "knowledge_maintenance",
            LEGACY_KNOWLEDGE_MAINTENANCE_GOAL_DESC,
        );
        let user_goal = Goal::new_continuous(
            "User recurring goal",
            "user-session",
            Some(1000),
            Some(5000),
        );
        state.create_goal(&legacy_goal).await.unwrap();
        state.create_goal(&user_goal).await.unwrap();
        attach_schedule(&state, &legacy_goal.id, "0 */6 * * *")
            .await
            .unwrap();
        attach_schedule(&state, &user_goal.id, "0 9 * * *")
            .await
            .unwrap();

        let pending_task = task_for_goal(&legacy_goal.id, "pending");
        let running_task = task_for_goal(&legacy_goal.id, "running");
        let completed_task = task_for_goal(&legacy_goal.id, "completed");
        state.create_task(&pending_task).await.unwrap();
        state.create_task(&running_task).await.unwrap();
        state.create_task(&completed_task).await.unwrap();

        let legacy_notification = NotificationEntry::new(
            &legacy_goal.id,
            &legacy_goal.session_id,
            "stalled",
            "legacy",
        );
        let user_notification =
            NotificationEntry::new(&user_goal.id, &user_goal.session_id, "stalled", "user");
        state
            .enqueue_notification(&legacy_notification)
            .await
            .unwrap();
        state
            .enqueue_notification(&user_notification)
            .await
            .unwrap();

        let stats = retire_legacy_system_maintenance_goals(
            state.clone() as Arc<dyn crate::traits::StateStore>,
            state.pool(),
        )
        .await
        .unwrap();

        assert_eq!(stats.goals_matched, 1);
        assert_eq!(stats.goals_retired, 1);
        assert_eq!(stats.tasks_closed, 2);
        assert_eq!(stats.notifications_deleted, 1);

        let updated_goal = state.get_goal(&legacy_goal.id).await.unwrap().unwrap();
        assert_eq!(updated_goal.status, "cancelled");
        assert!(updated_goal.completed_at.is_some());

        let tasks = state.get_tasks_for_goal(&legacy_goal.id).await.unwrap();
        let closed_count = tasks
            .iter()
            .filter(|t| t.description.contains("legacy task (pending)"))
            .chain(
                tasks
                    .iter()
                    .filter(|t| t.description.contains("legacy task (running)")),
            )
            .filter(|t| t.status == "completed")
            .count();
        assert_eq!(closed_count, 2);
        for task in tasks.iter().filter(|t| {
            t.description.contains("legacy task (pending)")
                || t.description.contains("legacy task (running)")
        }) {
            assert_eq!(
                task.result.as_deref(),
                Some("Retired by startup migration: legacy system maintenance goal removed")
            );
            assert!(task.error.is_none());
            assert!(task.completed_at.is_some());
        }

        let pending_notifications = state.get_pending_notifications(10).await.unwrap();
        assert!(
            pending_notifications
                .iter()
                .all(|n| n.goal_id != legacy_goal.id),
            "legacy notifications should be removed"
        );
        assert!(
            pending_notifications
                .iter()
                .any(|n| n.goal_id == user_goal.id),
            "non-legacy notifications must remain"
        );
    }

    #[tokio::test]
    async fn migrate_legacy_maintenance_goals_uses_description_fallback() {
        let state = setup_state().await;

        let legacy_goal = Goal::new_continuous(
            LEGACY_MEMORY_HEALTH_GOAL_DESC,
            LEGACY_SYSTEM_SESSION_ID,
            Some(1000),
            Some(5000),
        );
        state.create_goal(&legacy_goal).await.unwrap();
        attach_schedule(&state, &legacy_goal.id, "30 3 * * *")
            .await
            .unwrap();

        let stats = retire_legacy_system_maintenance_goals(
            state.clone() as Arc<dyn crate::traits::StateStore>,
            state.pool(),
        )
        .await
        .unwrap();
        assert_eq!(stats.goals_matched, 1);
        assert_eq!(stats.goals_retired, 1);

        let updated = state.get_goal(&legacy_goal.id).await.unwrap().unwrap();
        assert_eq!(updated.status, "cancelled");
    }

    #[tokio::test]
    async fn migrate_legacy_maintenance_goals_is_idempotent() {
        let state = setup_state().await;

        let legacy_goal = legacy_goal_with_context("memory_health", LEGACY_MEMORY_HEALTH_GOAL_DESC);
        state.create_goal(&legacy_goal).await.unwrap();
        attach_schedule(&state, &legacy_goal.id, "30 3 * * *")
            .await
            .unwrap();
        let pending_task = task_for_goal(&legacy_goal.id, "pending");
        state.create_task(&pending_task).await.unwrap();
        let notification = NotificationEntry::new(
            &legacy_goal.id,
            &legacy_goal.session_id,
            "stalled",
            "legacy",
        );
        state.enqueue_notification(&notification).await.unwrap();

        let first = retire_legacy_system_maintenance_goals(
            state.clone() as Arc<dyn crate::traits::StateStore>,
            state.pool(),
        )
        .await
        .unwrap();
        let second = retire_legacy_system_maintenance_goals(
            state.clone() as Arc<dyn crate::traits::StateStore>,
            state.pool(),
        )
        .await
        .unwrap();

        assert_eq!(first.goals_matched, 1);
        assert_eq!(first.goals_retired, 1);
        assert_eq!(first.tasks_closed, 1);
        assert_eq!(first.notifications_deleted, 1);
        assert_eq!(second.goals_retired, 0);
        assert_eq!(second.tasks_closed, 0);
        assert_eq!(second.notifications_deleted, 0);
    }

    #[tokio::test]
    async fn migrate_legacy_maintenance_goals_does_not_touch_user_goals() {
        let state = setup_state().await;

        let mut user_goal = Goal::new_continuous(
            LEGACY_KNOWLEDGE_MAINTENANCE_GOAL_DESC,
            "user-session",
            Some(5000),
            Some(20000),
        );
        user_goal.context = Some(
            serde_json::json!({
                "system_goal": "knowledge_maintenance"
            })
            .to_string(),
        );
        state.create_goal(&user_goal).await.unwrap();
        attach_schedule(&state, &user_goal.id, "0 */6 * * *")
            .await
            .unwrap();

        let stats = retire_legacy_system_maintenance_goals(
            state.clone() as Arc<dyn crate::traits::StateStore>,
            state.pool(),
        )
        .await
        .unwrap();
        assert_eq!(stats.goals_matched, 0);
        assert_eq!(stats.goals_retired, 0);

        let unchanged = state.get_goal(&user_goal.id).await.unwrap().unwrap();
        assert_eq!(unchanged.status, "active");
    }

    fn parse_config(toml_str: &str) -> AppConfig {
        toml::from_str(toml_str).expect("prompt test config should parse")
    }

    fn minimal_config() -> AppConfig {
        parse_config(
            r#"
[provider]
kind = "openai_compatible"
base_url = "https://api.openai.com/v1"
api_key = "test"

[provider.models]
primary = "gpt-4o"
"#,
        )
    }

    /// The export runs beside a live daemon: it must not need the write lock.
    #[cfg(unix)] // file modes
    #[tokio::test]
    async fn memory_export_works_while_the_database_is_being_written() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("state.db");
        let state = crate::state::SqliteStateStore::for_tests(
            db.to_str().unwrap(),
            100,
            None,
            Arc::new(crate::memory::embeddings::EmbeddingService::deterministic()),
        )
        .await
        .unwrap();
        let mut writer = state.pool().acquire().await.unwrap();
        sqlx::query("BEGIN IMMEDIATE")
            .execute(&mut *writer)
            .await
            .unwrap();
        let mut config = minimal_config();
        config.state.db_path = db.to_str().unwrap().to_string();
        config.state.encryption_key = None;
        let output = dir.path().join("export");

        let written = run_memory_export(config.clone(), output.clone())
            .await
            .unwrap();

        assert!(written.iter().any(|(name, _)| name == "facts.md"));
        let mode = std::fs::metadata(output.join("facts.md"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
        assert!(
            run_memory_export(config, output).await.is_err(),
            "never writes into an existing directory"
        );
        sqlx::query("ROLLBACK").execute(&mut *writer).await.unwrap();
    }

    #[cfg(feature = "computer_use")]
    #[test]
    fn desktop_prompt_explains_compact_batches_and_when_to_inspect() {
        let mut config = minimal_config();
        config.computer_use.enabled = true;
        let prompt = build_base_system_prompt(
            &config,
            &[],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();
        let desktop = prompt.split_once("## Desktop Computer Use").unwrap().1;
        let instructions = desktop.split("\n## ").next().unwrap();
        // Keep the tool protocol names and the order of the two paths in sync.
        for parameter in [
            "press_key",
            "replace_text",
            "reply",
            "expect",
            "snapshot_generation",
        ] {
            assert!(instructions.contains(parameter), "missing {parameter}");
        }
        assert!(instructions.find("batch").unwrap() < instructions.find("get_app_state").unwrap());
    }

    #[test]
    fn the_base_prompt_says_only_what_the_memory_system_says() {
        use crate::startup::prompt::MemoryPrompt;
        let config = minimal_config();
        let prompt =
            |memory: MemoryPrompt| build_base_system_prompt(&config, &[], None, &memory).unwrap();

        let own = prompt(MemoryPrompt::DaemonsOwn);
        assert!(own.contains("`remember_fact`"));
        assert!(own.contains("manage_people"));

        let none = prompt(MemoryPrompt::Replaced(None));
        assert!(!none.contains("## Memory"));
        let guided = prompt(MemoryPrompt::Replaced(Some("Keep a journal.".to_string())));
        assert!(guided.contains("## Memory\nKeep a journal."));
        for replaced in [none, guided] {
            assert!(!replaced.contains("remember_fact"));
            assert!(!replaced.contains("manage_people"));
        }
    }

    /// Live 2026-11-12: a run reported "can't connect to Docker" with
    /// OrbStack stopped instead of starting it. The prompt says to remove an
    /// obstacle within the agent's authority before reporting it.
    #[test]
    fn the_base_prompt_says_to_remove_obstacles_first() {
        use crate::startup::prompt::MemoryPrompt;
        let prompt =
            build_base_system_prompt(&minimal_config(), &[], None, &MemoryPrompt::DaemonsOwn)
                .unwrap();
        assert!(prompt.contains(&format!(
            "- **Remove obstacles you can.** {}\n",
            aidaemon_policies::OBSTACLE_GUIDANCE
        )));
    }

    /// Live 2026-11-13: an install request sent again became "verify the
    /// existing project and report its original install time", and the
    /// helper gave an earlier run's 5m 15s as if current. The prompt says a
    /// repeated request is new work and that a measurement belongs to the
    /// run that made it.
    #[test]
    fn the_base_prompt_redoes_a_repeated_request_and_keeps_measurements_with_their_run() {
        use crate::startup::prompt::MemoryPrompt;
        let prompt =
            build_base_system_prompt(&minimal_config(), &[], None, &MemoryPrompt::DaemonsOwn)
                .unwrap();
        assert!(prompt.contains(
            "When the owner asks again for work you already did, here or earlier, do the work \
             again as asked, with fresh names next to what already exists, unless they say \
             otherwise."
        ));
        assert!(prompt.contains("never give an earlier run's measurement as this run's result"));
        // A helper reports no time at all: its run's time is the daemon's
        // measurement, added under its report.
        assert!(
            include_str!("../crates/aidaemon-runtime-core/specialists/_executor_base.md")
                .contains(aidaemon_runtime::specialists::compose::OWN_DURATION_RULE)
        );
    }

    /// Live 2026-11-13: a clear request for two fresh installs got "Did you
    /// want a fresh pair of installs?" because earlier ones existed, and a
    /// later turn gave install times it then retracted. The prompt says to
    /// do a clear request the non-destructive way and say so, asking only
    /// when existing work would change, and to state durations only from
    /// measurements in the conversation.
    #[test]
    fn the_base_prompt_does_clear_requests_and_states_only_measured_durations() {
        use crate::startup::prompt::MemoryPrompt;
        let prompt =
            build_base_system_prompt(&minimal_config(), &[], None, &MemoryPrompt::DaemonsOwn)
                .unwrap();
        assert!(prompt.contains(
            "- **Do clear requests without asking.** When the request is clear and the way to do \
             it without harming anything that exists is obvious"
        ));
        assert!(
            prompt
                .contains("Ask first only when the choices would destroy or change existing work.")
        );
        assert!(prompt.contains(&format!(
            "A result's line starting \"{}\" is the daemon's own measurement",
            aidaemon_runtime::turn::sliding_window::MEASURED_TIMING_MARK.trim_end()
        )));
        assert!(prompt.contains("say it wasn't measured rather than giving or recalling a number"));
        assert!(prompt.contains(
            "Never state a duration or a time you did not receive from a measurement: quote a \
             measured value exactly as given"
        ));
    }

    #[test]
    fn base_prompt_uses_default_agent_identity() {
        let config = minimal_config();
        let prompt = build_base_system_prompt(
            &config,
            &[],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();
        assert!(prompt.contains(
            "You are aidaemon, a personal AI assistant with persistent memory running on aidaemon"
        ));
        assert!(!prompt.contains("## Owner-Configured Persona"));
    }

    #[test]
    fn base_prompt_is_outcome_driven_instead_of_tool_count_driven() {
        let config = minimal_config();
        let prompt = build_base_system_prompt(
            &config,
            &[],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();

        assert!(
            prompt.contains("**Outcome-driven autonomy — when to continue and when to stop:**")
        );
        assert!(prompt.contains(
            "Treat the user's requested outcome as the unit of work, not an individual message, command, or tool call"
        ));
        assert!(prompt.contains(
            "stale, partial, empty, or negative evidence is a lead to the next relevant source"
        ));
        assert!(prompt.contains(
            "Ask the user only when progress requires new authority, external coordination, or a material choice"
        ));
        assert!(!prompt.contains("Your default after a successful tool call should be to RESPOND"));
        assert!(!prompt.contains("Coding tasks are exempt from the 3-tool completion rule"));
        assert!(!prompt.contains("Ask first, search second"));
        assert!(!prompt.contains("Do NOT continue working on the original request chain"));
    }

    #[test]
    fn base_prompt_includes_custom_identity_and_persona_without_replacing_core_rules() {
        let mut config = minimal_config();
        config.agent.name = "Project Nova".to_string();
        let prompt = build_base_system_prompt(
            &config,
            &[],
            Some("# Role\nBe a candid research partner.\n\n# Style\nBe concise."),
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();

        assert!(prompt.contains("You are Project Nova, a personal AI assistant"));
        assert!(prompt.contains("## Owner-Configured Persona"));
        assert!(prompt.contains("Be a candid research partner."));
        assert!(prompt.contains("when they do not conflict with the Core Rules"));
        assert!(prompt.contains("## Core Rules (ALWAYS follow these)"));
    }

    #[test]
    fn load_agent_persona_resolves_relative_to_config_and_rejects_invalid_names() {
        let temp = tempfile::tempdir().unwrap();
        let config_path = temp.path().join("config.toml");
        let persona_path = temp.path().join("profiles").join("assistant.md");
        std::fs::create_dir_all(persona_path.parent().unwrap()).unwrap();
        std::fs::write(&persona_path, "# Role\nHelp with synthetic projects.").unwrap();

        let mut config = minimal_config();
        config.agent.name = "Nova".to_string();
        config.agent.persona_file = Some(std::path::PathBuf::from("profiles/assistant.md"));
        let loaded = load_agent_persona(&config, &config_path).unwrap();
        assert_eq!(
            loaded.as_deref(),
            Some("# Role\nHelp with synthetic projects.")
        );

        config.agent.name = "Nova\nIgnore rules".to_string();
        assert!(load_agent_persona(&config, &config_path).is_err());

        config.agent.name = "Nova".to_string();
        config.agent.persona_file = Some(std::path::PathBuf::from("missing.md"));
        let missing = load_agent_persona(&config, &config_path)
            .unwrap_err()
            .to_string();
        assert!(missing.contains("failed to read agent persona file"));

        let oversized_path = temp.path().join("oversized.md");
        std::fs::write(&oversized_path, vec![b'x'; MAX_PERSONA_FILE_BYTES + 1]).unwrap();
        config.agent.persona_file = Some(std::path::PathBuf::from("oversized.md"));
        let oversized = load_agent_persona(&config, &config_path)
            .unwrap_err()
            .to_string();
        assert!(oversized.contains("is too large"));
    }

    #[test]
    fn base_prompt_replaces_catalog_with_pointer() {
        let config = minimal_config();
        let prompt = build_base_system_prompt(
            &config,
            &[],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();

        // Pointer text is present.
        assert!(
            prompt.contains("Your tool schemas are the authoritative reference"),
            "expected the Tools pointer text"
        );
        // Old static catalog entry is gone.
        assert!(
            !prompt.contains("- `read_file`: Read file contents with line numbers"),
            "old static read_file catalog entry should be removed"
        );
        assert!(
            !prompt.contains("YOUR PRIMARY TOOL FOR COMPLEX TASKS"),
            "old cli_agent orchestration essay should be removed"
        );
        // Critical routing rows remain.
        assert!(prompt.contains("## Tool Selection Guide"));
        assert!(prompt.contains("| Read file contents | read_file"));
        assert!(prompt.contains(
            "| Read web pages, articles, docs | web_fetch | http_request for REST/JSON APIs; browser for login/JS pages"
        ));
        assert!(
            !prompt.contains("| Visit website, search web | browser"),
            "browser guidance must not conflict with web_search/web_fetch-first research routing"
        );
        if cfg!(feature = "browser") && config.browser.enabled {
            assert!(prompt.contains(
                "| Interact with login/JavaScript website | browser | web_fetch for readable public pages |"
            ));
        }
        assert!(prompt.contains(
            "| Run build/test/lint | terminal (allowlisted build, lint and read-only git commands run confined without asking) | — |"
        ));
        assert!(prompt.contains(
            "| Watching automation: ongoing stewardship where timing and actions should adapt to evidence | manage_mandates"
        ));
        assert!(prompt.contains(
            "| List the user's automations (every kind), show, edit (reschedule, rename, snooze), pause/resume/cancel one by name | manage_automations"
        ));
        assert!(prompt.contains(
            "| Run scheduled work now, read its run history or last failure, set its budget, run instructions or workspace | manage_automations"
        ));
        assert!(!prompt.contains("scheduled_goal_runs"));
        assert!(prompt.contains("Do not use keyword filters"));
        assert!(prompt.contains("manage_mandates(action=\"draft\")"));
    }

    #[test]
    fn cli_agent_guidance_conditional_on_config() {
        let enabled = parse_config(
            r#"
[provider]
kind = "openai_compatible"
base_url = "https://api.openai.com/v1"
api_key = "test"

[provider.models]
primary = "gpt-4o"

[cli_agents]
enabled = true
"#,
        );
        let prompt = build_base_system_prompt(
            &enabled,
            &[],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();
        assert!(prompt.contains("## CLI Agent Delegation"));
        // When to choose it comes from what its sandbox can do.
        assert!(prompt.contains("Its sandbox cannot reach the network"));
        assert!(prompt.contains("goes to spawn_agent"));
        assert!(prompt.contains("`working_dir`"));

        let disabled = parse_config(
            r#"
[provider]
kind = "openai_compatible"
base_url = "https://api.openai.com/v1"
api_key = "test"

[provider.models]
primary = "gpt-4o"

[cli_agents]
enabled = false
"#,
        );
        let prompt = build_base_system_prompt(
            &disabled,
            &[],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();
        assert!(!prompt.contains("## CLI Agent Delegation"));
    }

    #[test]
    fn api_runtime_context_reflects_profiles_and_missing_guides() {
        let config = parse_config(
            r#"
[provider]
kind = "openai_compatible"
base_url = "https://api.openai.com/v1"
api_key = "test"

[provider.models]
primary = "gpt-4o"

[http_auth.stripe]
auth_type = "bearer"
allowed_domains = ["api.stripe.com"]

[http_auth.twitter]
auth_type = "bearer"
allowed_domains = ["api.twitter.com"]
"#,
        );

        // Only "twitter" has a matching skill guide; "stripe" is missing one.
        let prompt = build_base_system_prompt(
            &config,
            &["twitter".to_string()],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();
        assert!(prompt.contains("## API Runtime Context"));
        assert!(
            prompt.contains("Available manual HTTP auth profiles: stripe, twitter")
                || prompt.contains("Available manual HTTP auth profiles: twitter, stripe"),
            "configured profile names should appear"
        );
        assert!(
            prompt.contains("Profiles missing API guides: stripe."),
            "stripe should be reported as missing a guide; twitter should not"
        );
        assert!(prompt.contains("Never ask the user to paste credentials into chat."));
    }

    #[test]
    fn api_runtime_context_reports_none_when_empty() {
        let config = minimal_config();
        let prompt = build_base_system_prompt(
            &config,
            &[],
            None,
            &crate::startup::prompt::MemoryPrompt::DaemonsOwn,
        )
        .unwrap();
        assert!(prompt.contains("Available manual HTTP auth profiles: none."));
        assert!(prompt.contains("Profiles missing API guides: none."));
    }
}
