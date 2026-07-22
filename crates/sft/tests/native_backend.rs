use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use sft::{
    select_pytorch_trainer_backend, select_trainer_backend, BackendSession, BackendStartRequest,
    CheckpointCadence, DatasetShardAssignment, DecoderOnlyModelConfigAsset,
    DecoderOnlyPolicyModelAsset, ExportPolicy, HfAdapterKind, HfCausalLmModelAsset,
    HfCausalLmModelFamily, HfCausalLmTrainerAssets, HfLoraAdapterAsset, LocalTrainerBackend,
    NativeAdapterAsset, NativeModelAsset, NativePrecisionRecipe, NativeSftTrainerBackend,
    NativeTrainerAssets, NativeTrainerConfig, NativeTrainingSample, PytorchDecoderOnlyTrainerAssets,
    PytorchSftTrainerBackend, PytorchTrainerAssets, SftLearnerRuntime, SftRuntimeConfig,
    SftRuntimeSecurity, SimpleTokenizer, TrainerWorkerControlPlane,
};
use shared::{
    AdapterVersion, ArtifactAccessPolicyRecord, ArtifactShard, BackendContractDescriptor,
    ExecutionGroupMember, ExecutionIslandClass, ExecutionPlan, ExecutionProtocolClass,
    ExecutionProviderKind, ExternalTrainerBackend, ProviderCompatibilityClass, RoleAssignment,
    RoleGroup, RoleKind, RolePermissionPolicyRecord, RuntimeFamily, RuntimeMode,
    RuntimeOwnershipMode, RuntimeSecuritySnapshot, TrainerWorkerProtocol, TrainerWorkerRpcRequest,
    TrainerWorkerRpcResponse, TrainingJob, TransportCapabilityTier, WorkSegment, WorkerTrustRecord,
    WorkloadKind,
};
use tempfile::tempdir;

#[test]
fn native_backend_packs_response_only_targets_and_publishes_merged_export() {
    let workspace = tempdir().expect("tempdir");
    let dataset_path = write_dataset(
        workspace.path(),
        &[
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
        ],
    );

    let backend = build_backend(workspace.path()).expect("backend");
    let packed = backend
        .prepare_packed_batch(&[
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
        ])
        .expect("packed batch");
    assert_eq!(packed.sample_count, 2);
    assert_eq!(
        packed.response_mask,
        vec![false, false, true, true, true, false, false, true, true, true]
    );

    let (job, assignment, config) = runtime_identity(WorkloadKind::AdapterSft, Some(2), Some(4));
    let dataset_assignments = vec![dataset_assignment(&dataset_path, 4)];
    let mut runtime = SftLearnerRuntime::new(
        job,
        assignment,
        config,
        backend,
        dataset_assignments,
        runtime_security(WorkloadKind::AdapterSft),
    )
    .expect("runtime");

    let report = runtime.run_to_completion().expect("training completes");

    assert_eq!(report.metrics.optimizer_steps_completed, 2);
    assert_eq!(report.metrics.micro_batches_completed, 2);
    assert_eq!(report.metrics.samples_consumed, 4);
    assert_eq!(report.metrics.checkpoints_emitted, 2);
    assert_eq!(report.metrics.exports_published, 1);
    assert_eq!(report.exports[0].artifact_kind, "merged_model");

    let export_path = workspace
        .path()
        .join("artifacts")
        .join("exports")
        .join(&report.exports[0].artifact_id)
        .join("export.json");
    let export = fs::read_to_string(&export_path).expect("export file");
    assert!(export.contains("\"artifact_kind\": \"merged_model\""));
    assert!(export.contains("\"precision\": \"bf16\""));
    let checkpoint_root = workspace
        .path()
        .join("artifacts")
        .join("checkpoints")
        .join(&report.checkpoints[0].record.checkpoint_id);
    let manifest = fs::read_to_string(checkpoint_root.join("manifest.json")).expect("manifest");
    let transfer_session = fs::read_to_string(checkpoint_root.join("transfer_session.json"))
        .expect("transfer session");
    let retention_policy = fs::read_to_string(checkpoint_root.join("retention_policy.json"))
        .expect("retention policy");
    let artifact_lineage = fs::read_to_string(checkpoint_root.join("artifact_lineage.json"))
        .expect("artifact lineage");
    let publication_repo = fs::read_to_string(
        workspace
            .path()
            .join("artifacts")
            .join("exports")
            .join(&report.exports[0].artifact_id)
            .join("publication_repo.json"),
    )
    .expect("publication repo");
    let publication_assets = fs::read_to_string(
        workspace
            .path()
            .join("artifacts")
            .join("exports")
            .join(&report.exports[0].artifact_id)
            .join("publication_assets.json"),
    )
    .expect("publication assets");
    assert!(manifest.contains("\"artifact_kind\": \"adapter_checkpoint\""));
    assert!(transfer_session.contains("\"status\": \"pending\""));
    assert!(retention_policy.contains("\"retention_class\": \"job\""));
    assert!(artifact_lineage.contains("\"source_kind\": \"checkpoint_materialization\""));
    assert!(publication_repo.contains("\"repo_id\": \"net-1/model-v1\""));
    assert!(publication_assets.contains("\"asset_kind\": \"tokenizer\""));
}

#[test]
fn native_backend_restore_from_seeded_checkpoint_resumes_deterministically() {
    let workspace = tempdir().expect("tempdir");
    let dataset_path = write_dataset(
        workspace.path(),
        &[
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
        ],
    );

    let backend_one = build_backend(workspace.path()).expect("backend one");
    let (job_one, assignment_one, config_one) =
        runtime_identity(WorkloadKind::AdapterSft, Some(1), Some(4));
    let mut runtime_one = SftLearnerRuntime::new(
        job_one,
        assignment_one,
        config_one,
        backend_one,
        vec![dataset_assignment(&dataset_path, 4)],
        runtime_security(WorkloadKind::AdapterSft),
    )
    .expect("runtime one");

    let first_report = runtime_one
        .run_to_completion()
        .expect("first step completes");
    let checkpoint = first_report
        .checkpoints
        .last()
        .cloned()
        .expect("checkpoint emitted");

    let backend_two = build_backend(workspace.path()).expect("backend two");
    let (job_two, assignment_two, config_two) =
        runtime_identity(WorkloadKind::AdapterSft, None, Some(4));
    let mut resumed_runtime = SftLearnerRuntime::new(
        job_two,
        assignment_two,
        config_two,
        backend_two,
        vec![dataset_assignment(&dataset_path, 4)],
        runtime_security(WorkloadKind::AdapterSft),
    )
    .expect("resumed runtime");
    resumed_runtime
        .seed_checkpoint(checkpoint)
        .expect("seed checkpoint");

    let resumed_report = resumed_runtime
        .run_to_completion()
        .expect("resume completes");

    assert_eq!(resumed_report.metrics.optimizer_steps_completed, 2);
    assert_eq!(resumed_report.metrics.micro_batches_completed, 2);
    assert_eq!(resumed_report.metrics.samples_consumed, 4);
    assert_eq!(resumed_report.final_cursor.positions[0].next_sample, 4);

    let resumed_export_path = workspace
        .path()
        .join("artifacts")
        .join("exports")
        .join(&resumed_report.exports[0].artifact_id)
        .join("export.json");
    assert!(resumed_export_path.exists());
}

#[test]
fn native_backend_supports_full_weight_checkpoint_and_export_planning() {
    let workspace = tempdir().expect("tempdir");
    let dataset_path = write_dataset(
        workspace.path(),
        &[
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
        ],
    );
    let backend = NativeSftTrainerBackend::new(
        NativeTrainerAssets {
            tokenizer: SimpleTokenizer {
                vocab: vec![
                    "<pad>".to_string(),
                    "<bos>".to_string(),
                    "<eos>".to_string(),
                    "<unk>".to_string(),
                    "user".to_string(),
                    "hi".to_string(),
                    "assistant".to_string(),
                    "hello".to_string(),
                ],
                pad_token_id: 0,
                bos_token_id: 1,
                eos_token_id: 2,
                unk_token_id: 3,
            },
            model: NativeModelAsset {
                model_version_id: "model-v1".to_string(),
                tokenizer_revision: "tok-r1".to_string(),
                sequence_length: 32,
                base_weights: vec![vec![0.0; 8]; 8],
            },
            adapter: None,
        },
        NativeTrainerConfig {
            learning_rate: 0.05,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            warmup_steps: 1,
            precision: NativePrecisionRecipe::Bf16,
            artifact_root: workspace.path().join("artifacts"),
        },
    )
    .expect("backend");
    let (job, assignment, config) = runtime_identity(WorkloadKind::Sft, Some(1), Some(2));
    let mut runtime = SftLearnerRuntime::new(
        job,
        assignment,
        config,
        backend,
        vec![dataset_assignment(&dataset_path, 2)],
        runtime_security(WorkloadKind::Sft),
    )
    .expect("runtime");

    let report = runtime.run_to_completion().expect("training completes");

    assert_eq!(report.exports[0].artifact_kind, "model");
    let checkpoint_root = workspace
        .path()
        .join("artifacts")
        .join("checkpoints")
        .join(&report.checkpoints[0].record.checkpoint_id);
    let manifest = fs::read_to_string(checkpoint_root.join("manifest.json")).expect("manifest");
    assert!(manifest.contains("\"artifact_kind\": \"model_checkpoint\""));
}

#[test]
fn pytorch_backend_client_emits_sft_worker_contract() {
    let workspace = tempdir().expect("tempdir");
    let requests_dir = workspace.path().join("requests");
    let responses_dir = workspace.path().join("responses");
    fs::create_dir_all(&requests_dir).expect("requests dir");
    fs::create_dir_all(&responses_dir).expect("responses dir");

    let assets = decoder_only_pytorch_assets(workspace.path());
    let config = trainer_config(workspace.path());
    let backend = PytorchSftTrainerBackend::new(
        assets,
        config,
        TrainerWorkerControlPlane::new(
            requests_dir.clone(),
            responses_dir.clone(),
            Duration::from_secs(2),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            "runtime-gen-test",
        ),
    )
    .expect("pytorch backend");
    let (job, assignment, _) = runtime_identity(WorkloadKind::AdapterSft, Some(1), Some(2));
    let request = BackendStartRequest {
        identity: sft::RuntimeIdentity {
            job,
            assignment: assignment.clone(),
            update_mode: sft::LearnerUpdateMode::Adapter,
        },
        assignment,
        samples_per_window: 2,
    };

    let responder_requests_dir = requests_dir.clone();
    let responder_responses_dir = responses_dir.clone();
    let responder = thread::spawn(move || {
        let request_path = loop {
            let mut entries = fs::read_dir(&responder_requests_dir)
                .expect("read request dir")
                .filter_map(Result::ok)
                .collect::<Vec<_>>();
            entries.sort_by_key(|entry| entry.file_name());
            if let Some(entry) = entries.into_iter().next() {
                break entry.path();
            }
            thread::sleep(Duration::from_millis(20));
        };
        let request: TrainerWorkerRpcRequest =
            serde_json::from_str(&fs::read_to_string(&request_path).expect("request body"))
                .expect("request json");
        assert_eq!(request.method, shared::TrainerWorkerRpcMethod::StartSession);
        assert_eq!(
            request.protocol,
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1
        );
        assert_eq!(request.runtime_generation, "runtime-gen-test");
        assert_eq!(request.payload["trainer_kind"], "sft");
        assert_eq!(
            request.payload["request"]["identity"]["job"]["job_id"],
            "job-1"
        );
        assert_eq!(
            request.payload["assets"]["model_config"]["revision_identity"],
            "decoder-live-rev"
        );
        assert_eq!(
            request.payload["assets"]["policy_model"]["model_version_id"],
            "model-v1"
        );
        assert_eq!(request.payload["assets"]["adapter"]["adapter_kind"], "lora");
        assert_eq!(request.payload["assets"]["adapter"]["target_modules"][0], "lm_head");

        let response = TrainerWorkerRpcResponse {
            request_id: request.request_id.clone(),
            protocol: request.protocol,
            runtime_generation: request.runtime_generation.clone(),
            worker_version: "0.1.0".to_string(),
            success: true,
            payload: Some(
                serde_json::to_value(BackendSession {
                    session_id: "job-1:pytorch_sft".to_string(),
                    backend_name: "pytorch_sft".to_string(),
                    update_mode: sft::LearnerUpdateMode::Adapter,
                })
                .expect("session payload"),
            ),
            error: None,
        };
        fs::write(
            responder_responses_dir.join(format!("{}.json", request.request_id)),
            serde_json::to_vec_pretty(&response).expect("response bytes"),
        )
        .expect("write response");
    });

    let mut backend = backend;
    let session = backend.start_session(&request).expect("start session");
    assert_eq!(session.backend_name, "pytorch_sft");
    responder.join().expect("responder");
    assert!(fs::read_dir(&requests_dir)
        .expect("requests dir after rpc")
        .next()
        .is_none());
    assert!(fs::read_dir(&responses_dir)
        .expect("responses dir after rpc")
        .next()
        .is_none());
}

#[test]
fn pytorch_backend_client_emits_hf_causal_lm_worker_contract() {
    let workspace = tempdir().expect("tempdir");
    let requests_dir = workspace.path().join("hf-requests");
    let responses_dir = workspace.path().join("hf-responses");
    fs::create_dir_all(&requests_dir).expect("requests dir");
    fs::create_dir_all(&responses_dir).expect("responses dir");

    let backend = PytorchSftTrainerBackend::new_with_assets(
        hf_causal_lm_assets(),
        trainer_config(workspace.path()),
        TrainerWorkerControlPlane::new(
            requests_dir.clone(),
            responses_dir.clone(),
            Duration::from_secs(2),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            "runtime-gen-hf-test",
        ),
    )
    .expect("pytorch hf backend");
    let (job, assignment, _) = runtime_identity(WorkloadKind::AdapterSft, Some(1), Some(2));
    let request = BackendStartRequest {
        identity: sft::RuntimeIdentity {
            job,
            assignment: assignment.clone(),
            update_mode: sft::LearnerUpdateMode::Adapter,
        },
        assignment,
        samples_per_window: 2,
    };

    let responder_requests_dir = requests_dir.clone();
    let responder_responses_dir = responses_dir.clone();
    let responder = thread::spawn(move || {
        let request_path = loop {
            let mut entries = fs::read_dir(&responder_requests_dir)
                .expect("read request dir")
                .filter_map(Result::ok)
                .collect::<Vec<_>>();
            entries.sort_by_key(|entry| entry.file_name());
            if let Some(entry) = entries.into_iter().next() {
                break entry.path();
            }
            thread::sleep(Duration::from_millis(20));
        };
        let request: TrainerWorkerRpcRequest =
            serde_json::from_str(&fs::read_to_string(&request_path).expect("request body"))
                .expect("request json");
        assert_eq!(request.method, shared::TrainerWorkerRpcMethod::StartSession);
        assert_eq!(request.runtime_generation, "runtime-gen-hf-test");
        assert_eq!(request.payload["trainer_kind"], "sft");
        assert_eq!(
            request.payload["assets"]["hf_model"]["model_family"],
            "hf_causal_lm"
        );
        assert_eq!(
            request.payload["assets"]["hf_model"]["pretrained_model_name_or_path"],
            "/models/qwen"
        );
        assert_eq!(
            request.payload["assets"]["hf_model"]["local_files_only"],
            true
        );
        assert_eq!(request.payload["assets"]["adapter"]["adapter_kind"], "lora");
        assert_eq!(
            request.payload["assets"]["adapter"]["target_modules"][0],
            "q_proj"
        );
        assert_eq!(
            request.payload["assets"]["adapter"]["target_modules"][2],
            "o_proj"
        );

        let response = TrainerWorkerRpcResponse {
            request_id: request.request_id.clone(),
            protocol: request.protocol,
            runtime_generation: request.runtime_generation.clone(),
            worker_version: "0.1.0".to_string(),
            success: true,
            payload: Some(
                serde_json::to_value(BackendSession {
                    session_id: "job-1:pytorch_sft".to_string(),
                    backend_name: "pytorch_sft".to_string(),
                    update_mode: sft::LearnerUpdateMode::Adapter,
                })
                .expect("session payload"),
            ),
            error: None,
        };
        fs::write(
            responder_responses_dir.join(format!("{}.json", request.request_id)),
            serde_json::to_vec_pretty(&response).expect("response bytes"),
        )
        .expect("write response");
    });

    let mut backend = backend;
    let session = backend.start_session(&request).expect("start session");
    assert_eq!(session.backend_name, "pytorch_sft");
    responder.join().expect("responder");
}

#[test]
fn pytorch_backend_rejects_hf_causal_lm_full_weight_mode_before_rpc() {
    let workspace = tempdir().expect("tempdir");
    let requests_dir = workspace.path().join("hf-invalid-requests");
    let responses_dir = workspace.path().join("hf-invalid-responses");
    let mut backend = PytorchSftTrainerBackend::new_with_assets(
        hf_causal_lm_assets(),
        trainer_config(workspace.path()),
        TrainerWorkerControlPlane::new(
            requests_dir.clone(),
            responses_dir,
            Duration::from_millis(100),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            "runtime-gen-hf-invalid-test",
        ),
    )
    .expect("pytorch hf backend");
    let (mut job, assignment, _) = runtime_identity(WorkloadKind::Sft, Some(1), Some(2));
    job.adapter_version_id = None;
    let request = BackendStartRequest {
        identity: sft::RuntimeIdentity {
            job,
            assignment: assignment.clone(),
            update_mode: sft::LearnerUpdateMode::FullWeight,
        },
        assignment,
        samples_per_window: 2,
    };

    let error = backend
        .start_session(&request)
        .expect_err("HF causal LM must reject full-weight SFT");
    assert!(error
        .to_string()
        .contains("HF causal-LM PyTorch SFT requires adapter update mode"));
    assert!(fs::read_dir(&requests_dir)
        .expect("requests dir after failed start")
        .next()
        .is_none());
}

#[test]
fn select_trainer_backend_uses_job_backend_kind() {
    let workspace = tempdir().expect("tempdir");
    let (native_job, _, _) = runtime_identity(WorkloadKind::AdapterSft, Some(1), Some(2));
    let native_backend = select_trainer_backend(
        &native_job,
        trainer_assets(),
        trainer_config(workspace.path()),
        None,
    )
    .expect("native backend");
    assert_eq!(native_backend.backend_name(), "native_sft");

    let mut pytorch_job = native_job;
    pytorch_job.trainer_backend = ExternalTrainerBackend::PytorchWorker;
    let requests_dir = workspace.path().join("select-requests");
    let responses_dir = workspace.path().join("select-responses");
    let selector_error = match select_trainer_backend(
        &pytorch_job,
        trainer_assets(),
        trainer_config(workspace.path()),
        Some(TrainerWorkerControlPlane::new(
            requests_dir,
            responses_dir,
            Duration::from_secs(2),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            "runtime-gen-test",
        )),
    ) {
        Ok(_) => panic!("generic selector must reject implicit PyTorch assets"),
        Err(error) => error,
    };
    assert!(selector_error
        .to_string()
        .contains("explicit PyTorch assets"));

    let pytorch_backend = select_pytorch_trainer_backend(
        &pytorch_job,
        decoder_only_pytorch_assets(workspace.path()),
        trainer_config(workspace.path()),
        Some(TrainerWorkerControlPlane::new(
            workspace.path().join("explicit-select-requests"),
            workspace.path().join("explicit-select-responses"),
            Duration::from_secs(2),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            "runtime-gen-test",
        )),
    )
    .expect("explicit pytorch backend");
    assert_eq!(pytorch_backend.backend_name(), "pytorch_sft");
}

#[test]
fn pytorch_backend_runs_against_live_torch_worker() {
    if !python_has_torch() {
        return;
    }

    let workspace = tempdir().expect("tempdir");
    let requests_dir = workspace.path().join("requests");
    let responses_dir = workspace.path().join("responses");
    let control_dir = workspace.path().join("control");
    let checkpoints_dir = control_dir.join("checkpoints");
    fs::create_dir_all(&requests_dir).expect("requests dir");
    fs::create_dir_all(&responses_dir).expect("responses dir");
    fs::create_dir_all(&checkpoints_dir).expect("checkpoints dir");
    let dataset_path = write_dataset(
        workspace.path(),
        &[
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
            NativeTrainingSample {
                prompt: "user hi".to_string(),
                response: "assistant hello".to_string(),
            },
        ],
    );

    let worker_log = fs::File::create(workspace.path().join("torch-worker.log")).expect("log");
    let worker_err = worker_log.try_clone().expect("log clone");
    let python_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python")
        .canonicalize()
        .expect("python root");
    let runtime_generation = "runtime-gen-live-test";
    let mut child = Command::new("python3")
        .arg("-m")
        .arg("torch_worker")
        .arg("--poll-interval-ms")
        .arg("20")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .env("PYTHONPATH", &python_root)
        .env("ZIPML_HOME", workspace.path())
        .env("ZIPML_NODE_ID", "node-test")
        .env("ZIPML_INSTALL_ID", "install-test")
        .env("ZIPML_WORKER_ID", "worker-live")
        .env("ZIPML_RUNTIME_FAMILY", "sft")
        .env("ZIPML_TRAINER_PROTOCOL", "zipml_trainer_worker_v1")
        .env("ZIPML_RUNTIME_GENERATION", runtime_generation)
        .env("ZIPML_RUNTIME_VERSION", "0.1.0")
        .env("ZIPML_WORKER_CONTROL_DIR", &control_dir)
        .env("ZIPML_WORKER_REQUESTS_DIR", &requests_dir)
        .env("ZIPML_WORKER_RESPONSES_DIR", &responses_dir)
        .env(
            "ZIPML_WORKER_HEARTBEAT_PATH",
            control_dir.join("heartbeat.json"),
        )
        .env("ZIPML_WORKER_HEALTH_PATH", control_dir.join("health.json"))
        .env(
            "ZIPML_WORKER_METRICS_PATH",
            control_dir.join("metrics.json"),
        )
        .env(
            "ZIPML_WORKER_TERMINAL_STATE_PATH",
            control_dir.join("terminal-state.json"),
        )
        .env("ZIPML_WORKER_CHECKPOINTS_DIR", &checkpoints_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(worker_log))
        .stderr(Stdio::from(worker_err))
        .spawn()
        .expect("spawn torch worker");

    let mut job = runtime_identity(WorkloadKind::AdapterSft, Some(1), Some(2)).0;
    job.trainer_backend = ExternalTrainerBackend::PytorchWorker;
    let (_, assignment, config) = runtime_identity(WorkloadKind::AdapterSft, Some(1), Some(2));
    let backend = select_pytorch_trainer_backend(
        &job,
        decoder_only_pytorch_assets(workspace.path()),
        trainer_config(workspace.path()),
        Some(TrainerWorkerControlPlane::new(
            requests_dir,
            responses_dir,
            Duration::from_secs(5),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            runtime_generation,
        )),
    )
    .expect("pytorch backend");
    let mut runtime = SftLearnerRuntime::new(
        job,
        assignment,
        config,
        backend,
        vec![dataset_assignment(&dataset_path, 2)],
        runtime_security(WorkloadKind::AdapterSft),
    )
    .expect("runtime");

    let report = runtime.run_to_completion().expect("training completes");
    assert_eq!(report.metrics.optimizer_steps_completed, 1);
    assert_eq!(report.metrics.samples_consumed, 2);
    assert_eq!(report.metrics.checkpoints_emitted, 1);
    assert_eq!(report.exports[0].artifact_kind, "merged_model");

    let export_path = workspace
        .path()
        .join("artifacts")
        .join("exports")
        .join(&report.exports[0].artifact_id)
        .join("export.json");
    assert!(export_path.exists(), "expected live worker export");

    let _ = child.kill();
    let _ = child.wait();
}

fn python_has_torch() -> bool {
    Command::new("python3")
        .arg("-c")
        .arg("import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)")
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn build_backend(root: &Path) -> Result<NativeSftTrainerBackend, sft::SftRuntimeError> {
    NativeSftTrainerBackend::new(trainer_assets(), trainer_config(root))
}

fn trainer_assets() -> NativeTrainerAssets {
    NativeTrainerAssets {
        tokenizer: SimpleTokenizer {
            vocab: vec![
                "<pad>".to_string(),
                "<bos>".to_string(),
                "<eos>".to_string(),
                "<unk>".to_string(),
                "user".to_string(),
                "hi".to_string(),
                "assistant".to_string(),
                "hello".to_string(),
            ],
            pad_token_id: 0,
            bos_token_id: 1,
            eos_token_id: 2,
            unk_token_id: 3,
        },
        model: NativeModelAsset {
            model_version_id: "model-v1".to_string(),
            tokenizer_revision: "tok-r1".to_string(),
            sequence_length: 32,
            base_weights: vec![vec![0.0; 8]; 8],
        },
        adapter: Some(NativeAdapterAsset {
            adapter_version_id: "adapter-v1".to_string(),
            rank: 2,
            alpha: 8.0,
        }),
    }
}

fn decoder_only_pytorch_assets(root: &Path) -> PytorchTrainerAssets {
    let asset_root = root.join("decoder-only-assets");
    fs::create_dir_all(&asset_root).expect("decoder-only asset root");
    let config_path = asset_root.join("config.json");
    let policy_path = asset_root.join("policy-model.json");
    let tokenizer = trainer_assets().tokenizer;
    let vocab_size = tokenizer.vocab.len();
    let hidden_size = vocab_size;
    let max_sequence_length = 32;
    let intermediate_size = 16;
    let revision_identity = "decoder-live-rev".to_string();

    fs::write(
        &config_path,
        serde_json::to_vec_pretty(&serde_json::json!({
            "model_family": "decoder_only_transformer_v1",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "max_sequence_length": max_sequence_length,
            "layer_norm_epsilon": 1e-5,
            "scoring_pooling": "last_token",
            "revision_identity": revision_identity,
        }))
        .expect("decoder-only config bytes"),
    )
    .expect("write decoder-only config");

    let policy_state = serde_json::json!({
        "model.embed_tokens.weight": identity_matrix(vocab_size),
        "model.embed_positions.weight": dense_matrix(max_sequence_length, hidden_size, 0.0),
        "model.norm.weight": dense_vector(hidden_size, 1.0),
        "model.layers.0.input_layernorm.weight": dense_vector(hidden_size, 1.0),
        "model.layers.0.self_attn.q_proj.weight": dense_matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.self_attn.k_proj.weight": dense_matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.self_attn.v_proj.weight": dense_matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.self_attn.o_proj.weight": dense_matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.post_attention_layernorm.weight": dense_vector(hidden_size, 1.0),
        "model.layers.0.mlp.gate_proj.weight": dense_matrix(intermediate_size, hidden_size, 0.0),
        "model.layers.0.mlp.up_proj.weight": dense_matrix(intermediate_size, hidden_size, 0.0),
        "model.layers.0.mlp.down_proj.weight": dense_matrix(hidden_size, intermediate_size, 0.0),
        "lm_head.weight": identity_matrix(vocab_size),
        "lm_head.bias": dense_vector(vocab_size, 0.0),
    });
    fs::write(
        &policy_path,
        serde_json::to_vec_pretty(&serde_json::json!({ "state": policy_state }))
            .expect("decoder-only policy bytes"),
    )
    .expect("write decoder-only policy");

    PytorchTrainerAssets::DecoderOnly(PytorchDecoderOnlyTrainerAssets {
        tokenizer,
        model_config: DecoderOnlyModelConfigAsset {
            path: config_path,
            revision_identity: revision_identity.clone(),
            tokenizer_revision: revision_identity.clone(),
        },
        policy_model: DecoderOnlyPolicyModelAsset {
            path: policy_path,
            revision_identity,
            model_version_id: "model-v1".to_string(),
        },
        adapter: HfLoraAdapterAsset {
            adapter_version_id: "adapter-v1".to_string(),
            adapter_kind: HfAdapterKind::Lora,
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["lm_head".to_string()],
        },
    })
}

fn dense_vector(width: usize, value: f32) -> Vec<f32> {
    vec![value; width]
}

fn dense_matrix(rows: usize, columns: usize, value: f32) -> Vec<Vec<f32>> {
    vec![vec![value; columns]; rows]
}

fn identity_matrix(size: usize) -> Vec<Vec<f32>> {
    (0..size)
        .map(|row| {
            (0..size)
                .map(|column| if row == column { 1.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

fn hf_causal_lm_assets() -> PytorchTrainerAssets {
    PytorchTrainerAssets::HfCausalLm(HfCausalLmTrainerAssets {
        hf_model: HfCausalLmModelAsset {
            model_family: HfCausalLmModelFamily::HfCausalLm,
            model_version_id: "model-v1".to_string(),
            pretrained_model_name_or_path: "/models/qwen".to_string(),
            revision: Some("model-rev-1".to_string()),
            tokenizer_revision: Some("tok-r1".to_string()),
            parameter_count: 1_000_000_000,
            max_sequence_length: 2048,
            local_files_only: true,
            quantization: None,
        },
        adapter: HfLoraAdapterAsset {
            adapter_version_id: "adapter-v1".to_string(),
            adapter_kind: HfAdapterKind::Lora,
            rank: 16,
            alpha: 32.0,
            target_modules: vec![
                "q_proj".to_string(),
                "v_proj".to_string(),
                "o_proj".to_string(),
            ],
        },
    })
}

fn trainer_config(root: &Path) -> NativeTrainerConfig {
    NativeTrainerConfig {
        learning_rate: 0.05,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
        warmup_steps: 1,
        precision: NativePrecisionRecipe::Bf16,
        artifact_root: root.join("artifacts"),
    }
}

fn write_dataset(root: &Path, samples: &[NativeTrainingSample]) -> String {
    let dataset_path = root.join("samples.jsonl");
    let body = samples
        .iter()
        .map(|sample| serde_json::to_string(sample).expect("sample json"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&dataset_path, format!("{body}\n")).expect("write dataset");
    dataset_path.display().to_string()
}

fn dataset_assignment(dataset_path: &str, sample_count: u64) -> DatasetShardAssignment {
    DatasetShardAssignment {
        shard: shared::DatasetShard {
            dataset_shard_id: "dataset-a".to_string(),
            dataset_id: "dataset".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count,
            size_bytes: 1024,
            content_hash: "hash".to_string(),
            storage_uri: dataset_path.to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        },
        start_sample: 0,
        end_sample_exclusive: sample_count,
    }
}

fn runtime_identity(
    workload_kind: WorkloadKind,
    max_steps: Option<u64>,
    max_samples: Option<u64>,
) -> (TrainingJob, RoleAssignment, SftRuntimeConfig) {
    let job = TrainingJob {
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind,
        runtime_family: RuntimeFamily::Sft,
        runtime_mode: RuntimeMode::FitFirst,
        ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
        trainer_backend: ExternalTrainerBackend::ZipmlNative,
        status: "queued".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: (workload_kind == WorkloadKind::AdapterSft).then(|| {
            AdapterVersion {
                adapter_version_id: "adapter-v1".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_kind: "lora".to_string(),
                rank: 2,
                alpha: 8,
                target_modules: vec!["lm_head".to_string()],
                parameter_count: 32,
                created_at: "2026-07-01T00:00:00Z".to_string(),
            }
            .adapter_version_id
        }),
        dataset_shard_ids: vec!["dataset-a".to_string()],
        replay_trace_ids: Vec::new(),
        required_roles: vec![RoleKind::Learner],
        target_global_batch_size: 2,
        target_micro_batch_size: 2,
        gradient_accumulation_steps: 1,
        max_steps,
        max_samples,
        created_at: "2026-07-01T00:00:00Z".to_string(),
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Mps);
    let group = RoleGroup {
        group_id: "group-1".to_string(),
        execution_island_id: "island-1".to_string(),
        workload_kind,
        role: RoleKind::Learner,
        model_family: "toy".to_string(),
        compatibility_class: ProviderCompatibilityClass::MpsFastPath,
        backend_contract_hash: Some(contract.contract_hash.clone()),
        fast_path_eligible: true,
        protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
        island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
        transport_tier: TransportCapabilityTier::DirectPreferred,
        total_capacity_units: 1,
        members: vec![ExecutionGroupMember {
            device_id: "device-1".to_string(),
            peer_id: "peer-1".to_string(),
            ring_position: 0,
            status: "ready".to_string(),
            contributed_memory: 1,
            artifact_shard: ArtifactShard {
                artifact_family: "model".to_string(),
                shard_key: "all".to_string(),
                estimated_memory: 1,
            },
            shard_worker_position: 0,
            shard_total_workers: 1,
            left_neighbor: "device-1".to_string(),
            right_neighbor: "device-1".to_string(),
            connectivity_state: None,
            listen_addrs: Vec::new(),
            direct_candidates: Vec::new(),
            assigned_capacity_units: 1,
            backend_contract: contract,
            supported_roles: vec![RoleKind::Learner],
            throughput_multiplier: Some(1.0),
            observed_tokens_per_second: None,
            observed_deferred_ratio: None,
            observed_fill_ratio: None,
            instability_score: Some(0),
        }],
        peer_punch_plans: Vec::new(),
    };
    let plan = ExecutionPlan {
        plan_id: "plan-1".to_string(),
        runtime_mode: RuntimeMode::SyncTrain,
        role_groups: vec![group],
        auxiliary_groups: Vec::new(),
        segments: vec![WorkSegment {
            segment_id: "segment-1".to_string(),
            session_id: "session-1".to_string(),
            role_group_id: "group-1".to_string(),
            execution_island_id: "island-1".to_string(),
            workload_kind,
            role: RoleKind::Learner,
            model_version_id: "model-v1".to_string(),
            dataset_shard_ids: vec!["dataset-a".to_string()],
            replay_trace_ids: Vec::new(),
            participant_device_ids: vec!["device-1".to_string()],
        }],
        initial_segment_id: "segment-1".to_string(),
    };
    let assignment = RoleAssignment {
        assignment_id: "assignment-1".to_string(),
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        workload_kind,
        role: RoleKind::Learner,
        execution_plan: plan.clone(),
        active_segment: plan.segments[0].clone(),
    };

    (
        job,
        assignment,
        SftRuntimeConfig {
            checkpoint_cadence: CheckpointCadence {
                save_every_steps: 1,
            },
            export_policy: ExportPolicy {
                publish_final_artifact: true,
                publish_merged_model: workload_kind == WorkloadKind::AdapterSft,
            },
        },
    )
}

fn runtime_security(workload_kind: WorkloadKind) -> SftRuntimeSecurity {
    let workload_label = match workload_kind {
        WorkloadKind::AdapterSft => "adapter_sft",
        WorkloadKind::Sft => "sft",
        _ => unreachable!(),
    };
    SftRuntimeSecurity {
        snapshot: RuntimeSecuritySnapshot {
            worker_trust: Some(WorkerTrustRecord {
                device_id: "device-1".to_string(),
                network_id: "net-1".to_string(),
                pool_id: Some("pool-a".to_string()),
                trust_tier: "privileged".to_string(),
                attestation_mode: "signed_heartbeat".to_string(),
                allow_public_peering: false,
                allow_untrusted_artifact_write: true,
                allowed_roles: vec!["learner".to_string()],
                allowed_workloads: vec![workload_label.to_string()],
                verified_at: "2026-07-01T00:00:00Z".to_string(),
                expires_at: None,
            }),
            role_policies: vec![RolePermissionPolicyRecord {
                rule_id: "learner-security".to_string(),
                network_id: "net-1".to_string(),
                role: "learner".to_string(),
                allowed_capabilities: vec![
                    "claim_role".to_string(),
                    "read_dataset".to_string(),
                    "read_artifact".to_string(),
                    "write_artifact".to_string(),
                ],
                required_trust_tier: "standard".to_string(),
                allowed_workloads: vec![workload_label.to_string()],
                allow_cross_pool_claims: false,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            }],
            artifact_policies: vec![
                ArtifactAccessPolicyRecord {
                    policy_id: "dataset-a-read".to_string(),
                    network_id: "net-1".to_string(),
                    resource_kind: "dataset_shard".to_string(),
                    resource_id: "dataset-a".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["learner".to_string()],
                    allowed_device_ids: vec!["device-1".to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                },
                ArtifactAccessPolicyRecord {
                    policy_id: "ckpt-1-read".to_string(),
                    network_id: "net-1".to_string(),
                    resource_kind: "checkpoint".to_string(),
                    resource_id: "job-1-ckpt-000001".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["learner".to_string()],
                    allowed_device_ids: vec!["device-1".to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                },
                ArtifactAccessPolicyRecord {
                    policy_id: "ckpt-2-read".to_string(),
                    network_id: "net-1".to_string(),
                    resource_kind: "checkpoint".to_string(),
                    resource_id: "job-1-ckpt-000002".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["learner".to_string()],
                    allowed_device_ids: vec!["device-1".to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                },
            ],
            peer_policies: Vec::new(),
        },
    }
}
