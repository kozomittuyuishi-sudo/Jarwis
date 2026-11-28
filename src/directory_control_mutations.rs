use crate::directory_control_contract::{
    validate_contract_request, DirectoryExecutionError, DirectoryExecutionOutcome,
    DirectoryExecutionRequest,
};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::Normal(part) => normalized.push(part),
        }
    }
    normalized
}

fn canonical_destination(
    workspace_real: &Path,
    target: &str,
) -> Result<PathBuf, DirectoryExecutionError> {
    let target_path = Path::new(target);
    let absolute = if target_path.is_absolute() {
        target_path.to_path_buf()
    } else {
        workspace_real.join(target_path)
    };
    let absolute = normalize_lexical(&absolute);

    if let Ok(canonical) = fs::canonicalize(&absolute) {
        return Ok(canonical);
    }

    let mut existing = absolute.as_path();
    let mut suffix = Vec::<std::ffi::OsString>::new();
    while !existing.exists() {
        if let Some(name) = existing.file_name() {
            suffix.push(name.to_os_string());
        }
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
    }
    if let Ok(existing_real) = fs::canonicalize(existing) {
        let mut resolved = existing_real;
        for component in suffix.iter().rev() {
            resolved.push(component);
        }
        return Ok(normalize_lexical(&resolved));
    }
    Ok(absolute)
}

fn resolve_execution_destination(
    workspace: Option<&str>,
    target: &str,
) -> Result<PathBuf, DirectoryExecutionError> {
    let workspace = workspace.ok_or(DirectoryExecutionError::NoWorkspace)?;
    if workspace.trim().is_empty() {
        return Err(DirectoryExecutionError::NoWorkspace);
    }
    let workspace_real =
        fs::canonicalize(workspace).map_err(|_| DirectoryExecutionError::WorkspaceNotFound {
            path: Some(PathBuf::from(workspace)),
        })?;
    if !workspace_real.is_dir() {
        return Err(DirectoryExecutionError::WorkspaceNotFound {
            path: Some(workspace_real),
        });
    }

    let resolved = canonical_destination(&workspace_real, target)?;
    if resolved != workspace_real && !resolved.starts_with(&workspace_real) {
        return Err(DirectoryExecutionError::OutsideWorkspace {
            requested: target.to_owned(),
        });
    }
    Ok(resolved)
}

pub fn execute_create(
    request: &DirectoryExecutionRequest,
    workspace: Option<&str>,
) -> Result<DirectoryExecutionOutcome, DirectoryExecutionError> {
    validate_contract_request(request)?;
    match request {
        DirectoryExecutionRequest::CreateDirectory { target } => {
            let resolved = resolve_execution_destination(workspace, target)?;
            if resolved.exists() {
                return Err(DirectoryExecutionError::DestinationCollision {
                    destination: target.to_owned(),
                });
            }
            if let Err(error) = fs::create_dir_all(&resolved) {
                return Err(create_io_error("CREATE_DIRECTORY", target, error));
            }
            if !resolved.is_dir() {
                return Err(DirectoryExecutionError::VerificationFailure {
                    operation: "CREATE_DIRECTORY".to_owned(),
                    detail: "created target is not a directory".to_owned(),
                });
            }
            Ok(DirectoryExecutionOutcome::Success {
                actual_path: Some(resolved),
                message: "Directory created".to_owned(),
            })
        }
        DirectoryExecutionRequest::CreateFile { target, content } => {
            let resolved = resolve_execution_destination(workspace, target)?;
            if resolved.exists() && resolved.is_file() {
                return Err(DirectoryExecutionError::DestinationCollision {
                    destination: target.to_owned(),
                });
            }
            if let Some(parent) = resolved.parent() {
                if let Err(error) = fs::create_dir_all(parent) {
                    return Err(create_io_error("CREATE_FILE", target, error));
                }
            }
            if resolved.is_dir() {
                return Err(DirectoryExecutionError::ExecutionFailure {
                    operation: "CREATE_FILE".to_owned(),
                    detail: format!("Could not create file: {target}: target is a directory"),
                });
            }
            if let Err(error) = fs::write(resolved.as_path(), content.as_deref().unwrap_or("")) {
                return Err(create_io_error("CREATE_FILE", target, error));
            }
            if !resolved.is_file() {
                return Err(DirectoryExecutionError::VerificationFailure {
                    operation: "CREATE_FILE".to_owned(),
                    detail: "created target is missing or is not a file".to_owned(),
                });
            }
            Ok(DirectoryExecutionOutcome::Success {
                actual_path: Some(resolved),
                message: "File created".to_owned(),
            })
        }
        _ => Err(DirectoryExecutionError::UnsupportedOperation {
            operation: "CREATE_ONLY".to_owned(),
        }),
    }
}

fn create_io_error(operation: &str, target: &str, error: io::Error) -> DirectoryExecutionError {
    if error.kind() == io::ErrorKind::PermissionDenied {
        DirectoryExecutionError::PermissionDenied {
            requested: target.to_owned(),
        }
    } else if error.kind() == io::ErrorKind::AlreadyExists {
        DirectoryExecutionError::DestinationCollision {
            destination: target.to_owned(),
        }
    } else {
        DirectoryExecutionError::ExecutionFailure {
            operation: operation.to_owned(),
            detail: error.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_workspace() -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("jarwis-create-{stamp}"));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn creates_directory_and_file_with_parents() {
        let workspace = temp_workspace();
        let directory = execute_create(
            &DirectoryExecutionRequest::CreateDirectory {
                target: "nested/created".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(
            directory,
            DirectoryExecutionOutcome::Success { .. }
        ));
        assert!(workspace.join("nested/created").is_dir());

        let file = execute_create(
            &DirectoryExecutionRequest::CreateFile {
                target: "nested/report.txt".to_owned(),
                content: Some("created".to_owned()),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(file, DirectoryExecutionOutcome::Success { .. }));
        assert_eq!(
            fs::read_to_string(workspace.join("nested/report.txt")).unwrap(),
            "created"
        );
        let _ = fs::remove_dir_all(workspace);
    }

    #[test]
    fn rejects_existing_file_and_directory_collisions() {
        let workspace = temp_workspace();
        fs::write(workspace.join("existing.txt"), "old").unwrap();
        fs::create_dir(workspace.join("existing-dir")).unwrap();

        assert!(matches!(
            execute_create(
                &DirectoryExecutionRequest::CreateFile {
                    target: "existing.txt".to_owned(),
                    content: Some("new".to_owned()),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::DestinationCollision { .. })
        ));
        assert!(matches!(
            execute_create(
                &DirectoryExecutionRequest::CreateDirectory {
                    target: "existing-dir".to_owned(),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::DestinationCollision { .. })
        ));
        assert_eq!(
            fs::read_to_string(workspace.join("existing.txt")).unwrap(),
            "old"
        );
        let _ = fs::remove_dir_all(workspace);
    }

    #[test]
    fn rejects_outside_workspace_and_supports_unicode() {
        let workspace = temp_workspace();
        let outside = temp_workspace();
        let outside_target = outside.join("outside.txt");

        assert!(matches!(
            execute_create(
                &DirectoryExecutionRequest::CreateFile {
                    target: outside_target.to_string_lossy().into_owned(),
                    content: Some("bad".to_owned()),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::OutsideWorkspace { .. })
        ));
        assert!(matches!(
            execute_create(
                &DirectoryExecutionRequest::CreateFile {
                    target: "unicodé-\u{1f680}.txt".to_owned(),
                    content: Some("ok".to_owned()),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Ok(DirectoryExecutionOutcome::Success { .. })
        ));

        let _ = fs::remove_dir_all(outside);
        let _ = fs::remove_dir_all(workspace);
    }
}
