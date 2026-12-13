pub mod config;
pub mod directory_control_contract;
pub mod directory_control_mutations;
pub mod directory_control_read_only;
pub mod error;
pub mod logging;
pub mod preprocessor;
pub mod runtime;
pub mod target_resolution;
pub mod target_resolver;

pub use config::{discover_config_dir, RuntimeConfig};
pub use directory_control_contract::{
    unsupported_delete_error, validate_contract_request, DirectoryEntry, DirectoryEntryKind,
    DirectoryExecutionError, DirectoryExecutionOutcome, DirectoryExecutionRequest, PathPolicy,
    TargetMetadata,
};
pub use directory_control_mutations::{
    execute_copy, execute_create, execute_delete, execute_move, execute_rename,
    execute_write_update,
};
pub use directory_control_read_only::execute_read_only;
pub use error::RuntimeError;
pub use runtime::{ModuleId, ModuleRegistry, Runtime};
pub use target_resolution::{
    ActionHint, ExistenceState, ResolutionMethod, ResolutionMode, ResolutionStatus, ResolvedTarget,
    TargetReference, TargetType,
};
pub use target_resolver::{
    looks_absolute, normalize_target_string, TargetResolver, WorkspaceProvider,
};
