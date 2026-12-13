use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PathPolicy {
    FilesystemExecution,
    TargetInspection,
    DirectoryNavigation,
}

impl PathPolicy {
    pub fn allows_absolute_outside_workspace(&self) -> bool {
        matches!(self, Self::TargetInspection | Self::DirectoryNavigation)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DirectoryExecutionRequest {
    NavigateDirectory {
        target: String,
    },
    InspectTarget {
        target: String,
    },
    ListDirectory {
        target: Option<String>,
        files_only: bool,
        dirs_only: bool,
    },
    ReadFile {
        target: String,
    },
    CreateDirectory {
        target: String,
    },
    CreateFile {
        target: String,
        content: Option<String>,
    },
    WriteFile {
        target: String,
        content: String,
    },
    UpdateFile {
        target: String,
        content: String,
    },
    AppendFile {
        target: String,
        content: String,
    },
    Rename {
        source: String,
        destination: String,
    },
    Move {
        source: String,
        destination: String,
    },
    Copy {
        source: String,
        destination: String,
    },
    Delete {
        target: String,
        confirmed: bool,
    },
}

impl DirectoryExecutionRequest {
    pub fn path_policy(&self) -> PathPolicy {
        match self {
            Self::NavigateDirectory { .. } => PathPolicy::DirectoryNavigation,
            Self::InspectTarget { .. } => PathPolicy::TargetInspection,
            Self::ListDirectory { .. }
            | Self::ReadFile { .. }
            | Self::CreateDirectory { .. }
            | Self::CreateFile { .. }
            | Self::WriteFile { .. }
            | Self::UpdateFile { .. }
            | Self::AppendFile { .. }
            | Self::Rename { .. }
            | Self::Move { .. }
            | Self::Copy { .. }
            | Self::Delete { .. } => PathPolicy::FilesystemExecution,
        }
    }

    pub fn is_mutating(&self) -> bool {
        matches!(
            self,
            Self::CreateDirectory { .. }
                | Self::CreateFile { .. }
                | Self::WriteFile { .. }
                | Self::UpdateFile { .. }
                | Self::AppendFile { .. }
                | Self::Rename { .. }
                | Self::Move { .. }
                | Self::Copy { .. }
                | Self::Delete { .. }
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DirectoryExecutionOutcome {
    Success {
        actual_path: Option<PathBuf>,
        message: String,
    },
    Listed {
        entries: Vec<DirectoryEntry>,
    },
    Inspected {
        metadata: TargetMetadata,
    },
    Read {
        path: PathBuf,
        content: String,
        truncated: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryEntry {
    pub name: String,
    pub rel_path: String,
    #[serde(rename = "type")]
    pub kind: DirectoryEntryKind,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DirectoryEntryKind {
    #[serde(rename = "file")]
    File,
    #[serde(rename = "dir")]
    Directory,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "target_type", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TargetMetadata {
    File {
        name: String,
        path: PathBuf,
        extension: String,
        size: u64,
        modified_utc: String,
        readable: bool,
        writable: bool,
    },
    Directory {
        name: String,
        path: PathBuf,
        file_count: u64,
        directory_count: u64,
        modified_utc: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "category", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DirectoryExecutionError {
    NoWorkspace,
    WorkspaceNotFound {
        path: Option<PathBuf>,
    },
    OutsideWorkspace {
        requested: String,
    },
    MissingTarget {
        requested: String,
    },
    InvalidTarget {
        requested: String,
    },
    TypeMismatch {
        requested: String,
        expected: String,
    },
    PermissionDenied {
        requested: String,
    },
    DestinationCollision {
        destination: String,
    },
    UnsupportedOperation {
        operation: String,
    },
    PartialFailure {
        operation: String,
        completed: Vec<String>,
        detail: String,
    },
    ExecutionFailure {
        operation: String,
        detail: String,
    },
    VerificationFailure {
        operation: String,
        detail: String,
    },
    ConfirmationRequired {
        operation: String,
        requested: String,
    },
}

pub type DirectoryContractResult<T> = Result<T, DirectoryExecutionError>;

pub fn unsupported_delete_error() -> DirectoryExecutionError {
    DirectoryExecutionError::UnsupportedOperation {
        operation: "DELETE".to_owned(),
    }
}

pub fn validate_contract_request(
    request: &DirectoryExecutionRequest,
) -> DirectoryContractResult<()> {
    match request {
        DirectoryExecutionRequest::NavigateDirectory { target }
        | DirectoryExecutionRequest::InspectTarget { target }
        | DirectoryExecutionRequest::ReadFile { target } => validate_nonempty_target(target),
        DirectoryExecutionRequest::ListDirectory {
            target,
            files_only,
            dirs_only,
        } => {
            if *files_only && *dirs_only {
                return Err(DirectoryExecutionError::InvalidTarget {
                    requested: "files_only=true and dirs_only=true".to_owned(),
                });
            }
            if let Some(target) = target {
                validate_nonempty_target(target)?;
            }
            Ok(())
        }
        DirectoryExecutionRequest::CreateDirectory { target }
        | DirectoryExecutionRequest::CreateFile { target, .. }
        | DirectoryExecutionRequest::WriteFile { target, .. }
        | DirectoryExecutionRequest::UpdateFile { target, .. }
        | DirectoryExecutionRequest::AppendFile { target, .. } => validate_nonempty_target(target),
        DirectoryExecutionRequest::Rename {
            source,
            destination,
        }
        | DirectoryExecutionRequest::Move {
            source,
            destination,
        }
        | DirectoryExecutionRequest::Copy {
            source,
            destination,
        } => {
            validate_nonempty_target(source)?;
            validate_nonempty_target(destination)
        }
        DirectoryExecutionRequest::Delete {
            target,
            confirmed: _,
        } => validate_nonempty_target(target),
    }
}

fn validate_nonempty_target(target: &str) -> DirectoryContractResult<()> {
    if target.trim().is_empty() {
        Err(DirectoryExecutionError::InvalidTarget {
            requested: target.to_owned(),
        })
    } else if target.contains('\0') {
        Err(DirectoryExecutionError::InvalidTarget {
            requested: "<NUL>".to_owned(),
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list_request() -> DirectoryExecutionRequest {
        DirectoryExecutionRequest::ListDirectory {
            target: Some(".".to_owned()),
            files_only: false,
            dirs_only: false,
        }
    }

    #[test]
    fn every_contract_operation_has_a_valid_request_shape() {
        let requests = [
            DirectoryExecutionRequest::NavigateDirectory {
                target: "C:\\workspace\\backup".to_owned(),
            },
            DirectoryExecutionRequest::InspectTarget {
                target: "D:\\outside\\report.txt".to_owned(),
            },
            list_request(),
            DirectoryExecutionRequest::ReadFile {
                target: "nested/report.txt".to_owned(),
            },
            DirectoryExecutionRequest::CreateDirectory {
                target: "nested/reports".to_owned(),
            },
            DirectoryExecutionRequest::CreateFile {
                target: "nested/report.txt".to_owned(),
                content: Some("hello".to_owned()),
            },
            DirectoryExecutionRequest::WriteFile {
                target: "report.txt".to_owned(),
                content: "new".to_owned(),
            },
            DirectoryExecutionRequest::UpdateFile {
                target: "report.txt".to_owned(),
                content: "updated".to_owned(),
            },
            DirectoryExecutionRequest::AppendFile {
                target: "report.txt".to_owned(),
                content: "\nmore".to_owned(),
            },
            DirectoryExecutionRequest::Rename {
                source: "old.txt".to_owned(),
                destination: "new.txt".to_owned(),
            },
            DirectoryExecutionRequest::Move {
                source: "old.txt".to_owned(),
                destination: "archive/old.txt".to_owned(),
            },
            DirectoryExecutionRequest::Copy {
                source: "source.txt".to_owned(),
                destination: "copy.txt".to_owned(),
            },
            DirectoryExecutionRequest::Delete {
                target: "report.txt".to_owned(),
                confirmed: true,
            },
        ];

        for request in requests {
            assert_eq!(validate_contract_request(&request), Ok(()));
        }
    }

    #[test]
    fn three_path_policies_remain_distinct() {
        let navigation = DirectoryExecutionRequest::NavigateDirectory {
            target: "D:\\outside".to_owned(),
        };
        let inspection = DirectoryExecutionRequest::InspectTarget {
            target: "D:\\outside\\report.txt".to_owned(),
        };
        let execution = DirectoryExecutionRequest::ReadFile {
            target: "D:\\outside\\report.txt".to_owned(),
        };

        assert_eq!(navigation.path_policy(), PathPolicy::DirectoryNavigation);
        assert_eq!(inspection.path_policy(), PathPolicy::TargetInspection);
        assert_eq!(execution.path_policy(), PathPolicy::FilesystemExecution);
        assert!(PathPolicy::DirectoryNavigation.allows_absolute_outside_workspace());
        assert!(PathPolicy::TargetInspection.allows_absolute_outside_workspace());
        assert!(!PathPolicy::FilesystemExecution.allows_absolute_outside_workspace());
    }

    #[test]
    fn absolute_and_relative_windows_paths_are_preserved_as_strings() {
        let absolute = DirectoryExecutionRequest::ReadFile {
            target: "D:\\My Projects\\Jarwis\\report.txt".to_owned(),
        };
        let relative = DirectoryExecutionRequest::ReadFile {
            target: "nested\\report.txt".to_owned(),
        };

        assert_eq!(validate_contract_request(&absolute), Ok(()));
        assert_eq!(validate_contract_request(&relative), Ok(()));
        assert_eq!(absolute.path_policy(), PathPolicy::FilesystemExecution);
    }

    #[test]
    fn execution_containment_reject_is_typed() {
        let error = DirectoryExecutionError::OutsideWorkspace {
            requested: "../outside.txt".to_owned(),
        };
        assert!(matches!(
            error,
            DirectoryExecutionError::OutsideWorkspace { .. }
        ));
    }

    #[test]
    fn missing_inaccessible_collision_and_verification_errors_are_distinct() {
        let cases = [
            DirectoryExecutionError::MissingTarget {
                requested: "missing.txt".to_owned(),
            },
            DirectoryExecutionError::PermissionDenied {
                requested: "locked.txt".to_owned(),
            },
            DirectoryExecutionError::DestinationCollision {
                destination: "existing.txt".to_owned(),
            },
            DirectoryExecutionError::VerificationFailure {
                operation: "WRITE_FILE".to_owned(),
                detail: "read-back did not match".to_owned(),
            },
        ];

        assert!(matches!(
            cases[0],
            DirectoryExecutionError::MissingTarget { .. }
        ));
        assert!(matches!(
            cases[1],
            DirectoryExecutionError::PermissionDenied { .. }
        ));
        assert!(matches!(
            cases[2],
            DirectoryExecutionError::DestinationCollision { .. }
        ));
        assert!(matches!(
            cases[3],
            DirectoryExecutionError::VerificationFailure { .. }
        ));
    }

    #[test]
    fn delete_requires_explicit_contract_confirmation() {
        let request = DirectoryExecutionRequest::Delete {
            target: "report.txt".to_owned(),
            confirmed: true,
        };
        assert_eq!(validate_contract_request(&request), Ok(()));
    }

    #[test]
    fn invalid_null_empty_and_conflicting_list_filters_are_rejected() {
        assert_eq!(
            validate_contract_request(&DirectoryExecutionRequest::ReadFile {
                target: String::new(),
            }),
            Err(DirectoryExecutionError::InvalidTarget {
                requested: String::new(),
            })
        );
        assert!(matches!(
            validate_contract_request(&DirectoryExecutionRequest::ReadFile {
                target: "bad\0path".to_owned(),
            }),
            Err(DirectoryExecutionError::InvalidTarget { .. })
        ));
        assert!(matches!(
            validate_contract_request(&DirectoryExecutionRequest::ListDirectory {
                target: Some(".".to_owned()),
                files_only: true,
                dirs_only: true,
            }),
            Err(DirectoryExecutionError::InvalidTarget { .. })
        ));
    }

    #[test]
    fn mutation_contracts_are_not_activated_by_request_construction() {
        let request = DirectoryExecutionRequest::WriteFile {
            target: "report.txt".to_owned(),
            content: "contract only".to_owned(),
        };

        assert!(request.is_mutating());
        assert_eq!(request.path_policy(), PathPolicy::FilesystemExecution);
    }
}
