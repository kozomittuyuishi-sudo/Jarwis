pub mod config;
pub mod error;
pub mod logging;
pub mod runtime;
pub mod target_resolution;
pub mod target_resolver;

pub use config::{discover_config_dir, RuntimeConfig};
pub use error::RuntimeError;
pub use runtime::{ModuleId, ModuleRegistry, Runtime};
pub use target_resolution::{
    ActionHint, ExistenceState, ResolutionMethod, ResolutionMode, ResolutionStatus, ResolvedTarget,
    TargetReference, TargetType,
};
pub use target_resolver::{
    looks_absolute, normalize_target_string, TargetResolver, WorkspaceProvider,
};
