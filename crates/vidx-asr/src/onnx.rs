//! Shared ONNX Runtime setup for the `parakeet-rs` engines.

use std::sync::OnceLock;

use parakeet_rs::ort::environment::Environment;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use parakeet_rs::ort::ep::{self, ExecutionProviderDispatch};
use parakeet_rs::{ExecutionConfig, ExecutionProvider};
use vidx_core::VidxError;

use crate::adapter::GPU_FALLBACK_WARNING;
use crate::native::effective_threads;

/// ONNX Runtime allows a single environment per process, so every engine shares this one.
fn environment() -> Result<Environment, VidxError> {
    static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| {
            parakeet_rs::ort::init()
                .with_telemetry(false)
                .build()
                .map_err(|e| e.to_string())
        })
        .clone()
        .map_err(|e| VidxError::Asr(format!("failed to initialize ONNX Runtime: {e}")))
}

/// Execution provider to try first.
///
/// On macOS the CPU stays the default even with `use_gpu`: these graphs have dynamic input
/// shapes, which CoreML claims but then runs slower than the CPU provider (see the notes on
/// `parakeet_rs::ExecutionProvider`). Building with `--features coreml` opts in.
fn preferred_provider(use_gpu: bool) -> ExecutionProvider {
    if !use_gpu {
        return ExecutionProvider::Cpu;
    }
    #[cfg(feature = "cuda")]
    return ExecutionProvider::Cuda;
    #[cfg(all(target_os = "macos", feature = "coreml", not(feature = "cuda")))]
    return ExecutionProvider::CoreML;
    #[cfg(not(any(feature = "cuda", all(target_os = "macos", feature = "coreml"))))]
    ExecutionProvider::Cpu
}

/// Result of an inference job.
#[derive(Debug)]
pub(crate) struct InferenceRun<T> {
    pub value: T,
    /// Why the result was computed on the CPU although a GPU was to be used.
    pub warning: Option<String>,
}

/// Run `job` on the preferred provider, retrying once on the CPU if the GPU attempt fails
/// (missing driver, out of memory, unsupported operator).
///
/// `job` must own every session it creates, so that the failed attempt's VRAM is released
/// before the retry and all of it before this returns.
pub(crate) fn run_with_fallback<T>(
    use_gpu: bool,
    threads: usize,
    job: impl Fn(ExecutionConfig) -> parakeet_rs::Result<T>,
) -> Result<InferenceRun<T>, VidxError> {
    let base = ExecutionConfig::new()
        .with_environment(environment()?)
        .with_intra_threads(effective_threads(threads));
    run_providers(preferred_provider(use_gpu), |provider| {
        job(configure_provider(base.clone(), provider))
    })
}

/// Make sessions of `config` run on `provider`, or fail to build.
///
/// `parakeet_rs` registers GPU providers so that a failure is only logged and the session
/// silently runs on the CPU. Registering them here instead turns that into an error, which
/// [`run_providers`] reports.
fn configure_provider(config: ExecutionConfig, provider: ExecutionProvider) -> ExecutionConfig {
    match provider {
        #[cfg(feature = "cuda")]
        ExecutionProvider::Cuda => require_provider(config, ep::CUDA::default().build()),
        #[cfg(target_os = "macos")]
        ExecutionProvider::CoreML => require_provider(
            config,
            ep::CoreML::default()
                // What `parakeet_rs` uses by default.
                .with_compute_units(ep::coreml::ComputeUnits::CPUAndGPU)
                .build(),
        ),
        provider => config.with_execution_provider(provider),
    }
}

/// Register `provider`, with the CPU for operators it lacks. The CPU setting of `config` only
/// keeps `parakeet_rs` from registering anything itself; explicitly registered providers
/// take precedence over its device policy.
#[cfg(any(target_os = "macos", feature = "cuda"))]
fn require_provider(
    config: ExecutionConfig,
    provider: ExecutionProviderDispatch,
) -> ExecutionConfig {
    let providers = [
        provider.error_on_failure(),
        ep::CPU::default().build().error_on_failure(),
    ];
    config
        .with_execution_provider(ExecutionProvider::Cpu)
        .with_custom_configure(move |builder| Ok(builder.with_execution_providers(&providers)?))
}

fn run_providers<T>(
    preferred: ExecutionProvider,
    job: impl Fn(ExecutionProvider) -> parakeet_rs::Result<T>,
) -> Result<InferenceRun<T>, VidxError> {
    let gpu_error = match job(preferred) {
        Ok(value) => {
            return Ok(InferenceRun {
                value,
                warning: None,
            });
        }
        Err(err) if preferred == ExecutionProvider::Cpu => {
            return Err(VidxError::Asr(err.to_string()));
        }
        Err(err) => err,
    };
    let warning = format!("{GPU_FALLBACK_WARNING} ({preferred:?}: {gpu_error})");
    eprintln!("warning: {preferred:?} inference failed, retrying on CPU: {gpu_error}");
    match job(ExecutionProvider::Cpu) {
        Ok(value) => Ok(InferenceRun {
            value,
            warning: Some(warning),
        }),
        Err(err) => Err(VidxError::Asr(format!(
            "{err} (before that, {preferred:?} failed: {gpu_error})"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any provider but the CPU; nothing is executed on it here.
    #[cfg(target_os = "macos")]
    const GPU: ExecutionProvider = ExecutionProvider::CoreML;
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    const GPU: ExecutionProvider = ExecutionProvider::Cuda;

    /// Hand-encoded ONNX protobuf: `y = Identity(x)` on `float[1]`, opset 13, IR 8.
    fn identity_model() -> Vec<u8> {
        fn field(tag: u8, payload: &[u8]) -> Vec<u8> {
            let mut out = vec![tag, payload.len() as u8];
            out.extend_from_slice(payload);
            out
        }
        fn value_info(name: &str) -> Vec<u8> {
            let dim = field(0x0A, &[0x08, 1]);
            let shape = field(0x12, &dim);
            let tensor = [vec![0x08, 1], shape].concat();
            let type_proto = field(0x0A, &tensor);
            [field(0x0A, name.as_bytes()), field(0x12, &type_proto)].concat()
        }
        let node = [
            field(0x0A, b"x"),
            field(0x12, b"y"),
            field(0x22, b"Identity"),
        ]
        .concat();
        let graph = [
            field(0x0A, &node),
            field(0x12, b"g"),
            field(0x5A, &value_info("x")),
            field(0x62, &value_info("y")),
        ]
        .concat();
        [vec![0x08, 8], field(0x3A, &graph), field(0x42, &[0x10, 13])].concat()
    }

    #[test]
    fn test_sessions_share_one_environment_and_load_on_preferred_provider() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("identity.onnx");
        std::fs::write(&model, identity_model()).unwrap();

        for use_gpu in [false, true, true] {
            let inputs = run_with_fallback(use_gpu, 1, |config| {
                Ok(config.build_session(&model)?.inputs().len())
            })
            .unwrap();
            assert_eq!(inputs.value, 1);
        }
    }

    /// A GPU provider that ONNX Runtime refuses to register, like CUDA without its driver.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_gpu_registration_failure_falls_back_to_cpu_with_a_warning() {
        use parakeet_rs::ort::ep::ArbitrarilyConfigurableExecutionProvider;

        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("identity.onnx");
        std::fs::write(&model, identity_model()).unwrap();
        let base = ExecutionConfig::new().with_environment(environment().unwrap());
        let refused = || {
            ep::CoreML::default()
                .with_arbitrary_config("NoSuchOption", "1")
                .build()
        };
        // Without `error_on_failure` the same registration goes unnoticed.
        let lenient = base.clone().with_custom_configure(move |builder| {
            Ok(builder.with_execution_providers([refused()])?)
        });
        assert!(lenient.build_session(&model).is_ok());

        let run = run_providers(GPU, |provider| {
            let config = match provider {
                ExecutionProvider::Cpu => configure_provider(base.clone(), provider),
                _ => require_provider(base.clone(), refused()),
            };
            config.build_session(&model).map(|_| provider)
        })
        .unwrap();

        assert_eq!(run.value, ExecutionProvider::Cpu);
        let warning = run.warning.unwrap();
        assert!(warning.starts_with(GPU_FALLBACK_WARNING), "{warning}");
        assert!(warning.contains("NoSuchOption"), "{warning}");
    }

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[test]
    fn test_gpu_providers_are_registered_by_us_and_not_by_parakeet() {
        let config = configure_provider(ExecutionConfig::new(), GPU);
        assert_eq!(config.execution_provider, ExecutionProvider::Cpu);
        assert!(config.configure.is_some());

        let cpu = configure_provider(ExecutionConfig::new(), ExecutionProvider::Cpu);
        assert!(cpu.configure.is_none());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_strict_coreml_session_builds_where_coreml_exists() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("identity.onnx");
        std::fs::write(&model, identity_model()).unwrap();
        let base = ExecutionConfig::new().with_environment(environment().unwrap());
        let session = configure_provider(base, GPU).build_session(&model);
        assert!(session.is_ok(), "{:?}", session.err());
    }

    #[test]
    fn test_invalid_graph_is_an_asr_error_not_a_panic() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("broken.onnx");
        std::fs::write(&model, b"not an onnx graph").unwrap();

        let result = run_with_fallback(false, 1, |config| config.build_session(&model).map(|_| ()));

        assert!(matches!(result, Err(VidxError::Asr(_))));
    }

    #[test]
    fn test_cpu_is_used_without_gpu_and_failures_are_not_retried_on_same_provider() {
        assert_eq!(preferred_provider(false), ExecutionProvider::Cpu);

        let attempts = std::cell::Cell::new(0);
        let result: Result<InferenceRun<()>, _> = run_providers(ExecutionProvider::Cpu, |_| {
            attempts.set(attempts.get() + 1);
            Err(parakeet_rs::Error::Model("boom".to_string()))
        });
        assert!(result.unwrap_err().to_string().contains("boom"));
        assert_eq!(attempts.get(), 1);
    }

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[test]
    fn test_gpu_failure_retries_on_cpu_and_says_so() {
        fn fail<T>(message: &str) -> parakeet_rs::Result<T> {
            Err(parakeet_rs::Error::Model(message.to_string()))
        }
        let run = run_providers(GPU, |provider| match provider {
            ExecutionProvider::Cpu => Ok(provider),
            _ => fail("out of memory"),
        })
        .unwrap();
        assert_eq!(run.value, ExecutionProvider::Cpu);
        let warning = run.warning.unwrap();
        assert!(warning.starts_with(GPU_FALLBACK_WARNING), "{warning}");
        assert!(warning.contains("out of memory"), "{warning}");

        let healthy = run_providers(GPU, Ok).unwrap();
        assert_eq!((healthy.value, healthy.warning), (GPU, None));

        let both: Result<InferenceRun<()>, _> = run_providers(GPU, |provider| match provider {
            ExecutionProvider::Cpu => fail("bad graph"),
            _ => fail("no driver"),
        });
        let error = both.unwrap_err().to_string();
        assert!(error.contains("bad graph") && error.contains("no driver"));
    }
}
