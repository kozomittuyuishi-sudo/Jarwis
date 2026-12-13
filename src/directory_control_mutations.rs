use crate::directory_control_contract::{
    validate_contract_request, DirectoryExecutionError, DirectoryExecutionOutcome,
    DirectoryExecutionRequest,
};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

fn python_write_bytes(content: &str) -> Vec<u8> {
    #[cfg(windows)]
    {
        content.replace('\n', "\r\n").into_bytes()
    }
    #[cfg(not(windows))]
    {
        content.as_bytes().to_vec()
    }
}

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

pub fn execute_write_update(
    request: &DirectoryExecutionRequest,
    workspace: Option<&str>,
) -> Result<DirectoryExecutionOutcome, DirectoryExecutionError> {
    validate_contract_request(request)?;
    match request {
        DirectoryExecutionRequest::WriteFile { target, content } => {
            let resolved = resolve_execution_destination(workspace, target)?;
            if resolved.is_dir() {
                return Err(DirectoryExecutionError::ExecutionFailure {
                    operation: "WRITE_FILE".to_owned(),
                    detail: format!("Could not write file: {target}: target is a directory"),
                });
            }
            if let Some(parent) = resolved.parent() {
                if let Err(error) = fs::create_dir_all(parent) {
                    return Err(create_io_error("WRITE_FILE", target, error));
                }
            }
            if let Err(error) = fs::write(&resolved, python_write_bytes(content)) {
                return Err(create_io_error("WRITE_FILE", target, error));
            }
            if !resolved.is_file() {
                return Err(DirectoryExecutionError::VerificationFailure {
                    operation: "WRITE_FILE".to_owned(),
                    detail: "written target is missing or is not a file".to_owned(),
                });
            }
            Ok(DirectoryExecutionOutcome::Success {
                actual_path: Some(resolved),
                message: "File written".to_owned(),
            })
        }
        DirectoryExecutionRequest::UpdateFile { target, content } => {
            let resolved = resolve_execution_destination(workspace, target)?;
            if !resolved.exists() {
                return Err(DirectoryExecutionError::MissingTarget {
                    requested: target.to_owned(),
                });
            }
            if !resolved.is_file() {
                return Err(DirectoryExecutionError::TypeMismatch {
                    requested: target.to_owned(),
                    expected: "FILE".to_owned(),
                });
            }
            if let Err(error) = fs::write(&resolved, python_write_bytes(content)) {
                return Err(create_io_error("UPDATE_FILE", target, error));
            }
            if !resolved.is_file() {
                return Err(DirectoryExecutionError::VerificationFailure {
                    operation: "UPDATE_FILE".to_owned(),
                    detail: "updated target is missing or is not a file".to_owned(),
                });
            }
            Ok(DirectoryExecutionOutcome::Success {
                actual_path: Some(resolved),
                message: "File updated".to_owned(),
            })
        }
        _ => Err(DirectoryExecutionError::UnsupportedOperation {
            operation: "WRITE_UPDATE_ONLY".to_owned(),
        }),
    }
}

pub fn execute_rename(
    request: &DirectoryExecutionRequest,
    workspace: Option<&str>,
) -> Result<DirectoryExecutionOutcome, DirectoryExecutionError> {
    validate_contract_request(request)?;
    let (source, destination) = match request {
        DirectoryExecutionRequest::Rename {
            source,
            destination,
        } => (source, destination),
        _ => {
            return Err(DirectoryExecutionError::UnsupportedOperation {
                operation: "RENAME_ONLY".to_owned(),
            })
        }
    };
    let src = resolve_execution_destination(workspace, source)?;
    let dst = resolve_execution_destination(workspace, destination)?;
    if !src.exists() {
        return Err(DirectoryExecutionError::MissingTarget {
            requested: source.to_owned(),
        });
    }
    if dst.exists() {
        return Err(DirectoryExecutionError::DestinationCollision {
            destination: destination.to_owned(),
        });
    }
    if let Some(parent) = dst.parent() {
        if let Err(error) = fs::create_dir_all(parent) {
            return Err(create_io_error("RENAME", destination, error));
        }
    }
    if let Err(error) = fs::rename(&src, &dst) {
        return Err(create_io_error("RENAME", source, error));
    }
    if !dst.exists() {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "RENAME".to_owned(),
            detail: "destination does not exist after rename".to_owned(),
        });
    }
    if src.exists() {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "RENAME".to_owned(),
            detail: "source still exists after rename".to_owned(),
        });
    }
    Ok(DirectoryExecutionOutcome::Success {
        actual_path: Some(dst),
        message: "Renamed".to_owned(),
    })
}

pub fn execute_move(
    request: &DirectoryExecutionRequest,
    workspace: Option<&str>,
) -> Result<DirectoryExecutionOutcome, DirectoryExecutionError> {
    validate_contract_request(request)?;
    let (source, destination) = match request {
        DirectoryExecutionRequest::Move {
            source,
            destination,
        } => (source, destination),
        _ => {
            return Err(DirectoryExecutionError::UnsupportedOperation {
                operation: "MOVE_ONLY".to_owned(),
            })
        }
    };
    let src = resolve_execution_destination(workspace, source)?;
    let dst = resolve_execution_destination(workspace, destination)?;
    if !src.exists() {
        return Err(DirectoryExecutionError::MissingTarget {
            requested: source.to_owned(),
        });
    }
    let actual_dst = if dst.is_dir() {
        dst.join(src.file_name().unwrap_or_default())
    } else {
        dst
    };
    if let Some(parent) = actual_dst.parent() {
        if let Err(error) = fs::create_dir_all(parent) {
            return Err(create_io_error("MOVE", destination, error));
        }
    }

    let rename_result = fs::rename(&src, &actual_dst);
    if let Err(error) = rename_result {
        if error.kind() == io::ErrorKind::PermissionDenied {
            return Err(create_io_error("MOVE", source, error));
        }
        if src.is_dir() {
            if let Err(copy_error) = copy_directory_tree(&src, &actual_dst) {
                return Err(create_io_error("MOVE", source, copy_error));
            }
            if let Err(remove_error) = fs::remove_dir_all(&src) {
                return Err(DirectoryExecutionError::PartialFailure {
                    operation: "MOVE".to_owned(),
                    completed: vec!["destination copied".to_owned()],
                    detail: remove_error.to_string(),
                });
            }
        } else {
            if let Err(copy_error) = fs::copy(&src, &actual_dst) {
                return Err(create_io_error("MOVE", source, copy_error));
            }
            if let Err(remove_error) = fs::remove_file(&src) {
                return Err(DirectoryExecutionError::PartialFailure {
                    operation: "MOVE".to_owned(),
                    completed: vec!["destination copied".to_owned()],
                    detail: remove_error.to_string(),
                });
            }
        }
    }
    if !actual_dst.exists() {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "MOVE".to_owned(),
            detail: "destination does not exist after move".to_owned(),
        });
    }
    if src.exists() {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "MOVE".to_owned(),
            detail: "source still exists after move".to_owned(),
        });
    }
    Ok(DirectoryExecutionOutcome::Success {
        actual_path: Some(actual_dst),
        message: "Moved".to_owned(),
    })
}

fn copy_directory_tree(source: &Path, destination: &Path) -> io::Result<()> {
    if destination.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Copy destination already exists",
        ));
    }
    fs::create_dir(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let to = destination.join(entry.file_name());
        let metadata = fs::symlink_metadata(&from)?;
        if metadata.file_type().is_symlink() {
            copy_symlink(&from, &to)?;
        } else if metadata.is_dir() {
            copy_directory_tree(&from, &to)?;
        } else {
            fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

fn copy_symlink(source: &Path, destination: &Path) -> io::Result<()> {
    let link = fs::read_link(source)?;
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(link, destination)
    }
    #[cfg(windows)]
    {
        if source.is_dir() {
            std::os::windows::fs::symlink_dir(link, destination)
        } else {
            std::os::windows::fs::symlink_file(link, destination)
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (link, destination);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Symlink creation is unsupported",
        ))
    }
}

fn verify_copy(source: &Path, destination: &Path) -> Result<(), DirectoryExecutionError> {
    let source_metadata = fs::symlink_metadata(source).map_err(|error| {
        DirectoryExecutionError::ExecutionFailure {
            operation: "COPY".to_owned(),
            detail: error.to_string(),
        }
    })?;
    if source_metadata.file_type().is_symlink() {
        if !fs::symlink_metadata(destination)
            .map(|metadata| metadata.file_type().is_symlink())
            .unwrap_or(false)
        {
            let source_bytes =
                fs::read(source).map_err(|error| DirectoryExecutionError::ExecutionFailure {
                    operation: "COPY".to_owned(),
                    detail: error.to_string(),
                })?;
            let destination_bytes = fs::read(destination).map_err(|error| {
                DirectoryExecutionError::VerificationFailure {
                    operation: "COPY".to_owned(),
                    detail: error.to_string(),
                }
            })?;
            if source_bytes != destination_bytes {
                return Err(DirectoryExecutionError::VerificationFailure {
                    operation: "COPY".to_owned(),
                    detail: "Copied file content did not match source".to_owned(),
                });
            }
            return Ok(());
        }
        let source_link = fs::read_link(source).map_err(|error| {
            DirectoryExecutionError::VerificationFailure {
                operation: "COPY".to_owned(),
                detail: error.to_string(),
            }
        })?;
        let destination_link = fs::read_link(destination).map_err(|error| {
            DirectoryExecutionError::VerificationFailure {
                operation: "COPY".to_owned(),
                detail: error.to_string(),
            }
        })?;
        if source_link != destination_link {
            return Err(DirectoryExecutionError::VerificationFailure {
                operation: "COPY".to_owned(),
                detail: "Copied symlink did not match source".to_owned(),
            });
        }
        return Ok(());
    }
    if source_metadata.is_file() {
        let source_bytes =
            fs::read(source).map_err(|error| DirectoryExecutionError::ExecutionFailure {
                operation: "COPY".to_owned(),
                detail: error.to_string(),
            })?;
        let destination_bytes = fs::read(destination).map_err(|error| {
            DirectoryExecutionError::VerificationFailure {
                operation: "COPY".to_owned(),
                detail: error.to_string(),
            }
        })?;
        if source_bytes != destination_bytes {
            return Err(DirectoryExecutionError::VerificationFailure {
                operation: "COPY".to_owned(),
                detail: "Copied file content did not match source".to_owned(),
            });
        }
        return Ok(());
    }
    if !source_metadata.is_dir() || !destination.is_dir() {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "COPY".to_owned(),
            detail: "Copied directory is missing or has wrong type".to_owned(),
        });
    }
    let source_entries = collect_relative_entries(source)?;
    let destination_entries = collect_relative_entries(destination)?;
    if source_entries != destination_entries {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "COPY".to_owned(),
            detail: "Copied directory entries did not match source".to_owned(),
        });
    }
    for relative in source_entries {
        verify_copy(&source.join(&relative), &destination.join(&relative))?;
    }
    Ok(())
}

fn collect_relative_entries(root: &Path) -> Result<Vec<PathBuf>, DirectoryExecutionError> {
    fn walk(
        root: &Path,
        current: &Path,
        entries: &mut Vec<PathBuf>,
    ) -> Result<(), DirectoryExecutionError> {
        for entry in
            fs::read_dir(current).map_err(|error| DirectoryExecutionError::ExecutionFailure {
                operation: "COPY".to_owned(),
                detail: error.to_string(),
            })?
        {
            let entry = entry.map_err(|error| DirectoryExecutionError::ExecutionFailure {
                operation: "COPY".to_owned(),
                detail: error.to_string(),
            })?;
            let path = entry.path();
            let relative = path.strip_prefix(root).map_err(|error| {
                DirectoryExecutionError::VerificationFailure {
                    operation: "COPY".to_owned(),
                    detail: error.to_string(),
                }
            })?;
            entries.push(relative.to_path_buf());
            if fs::symlink_metadata(&path)
                .map(|metadata| metadata.is_dir())
                .unwrap_or(false)
            {
                walk(root, &path, entries)?;
            }
        }
        Ok(())
    }
    let mut entries = Vec::new();
    walk(root, root, &mut entries)?;
    entries.sort();
    Ok(entries)
}

pub fn execute_copy(
    request: &DirectoryExecutionRequest,
    workspace: Option<&str>,
) -> Result<DirectoryExecutionOutcome, DirectoryExecutionError> {
    validate_contract_request(request)?;
    let (source, destination) = match request {
        DirectoryExecutionRequest::Copy {
            source,
            destination,
        } => (source, destination),
        _ => {
            return Err(DirectoryExecutionError::UnsupportedOperation {
                operation: "COPY_ONLY".to_owned(),
            })
        }
    };
    let src = resolve_execution_destination(workspace, source)?;
    let dst = resolve_execution_destination(workspace, destination)?;
    if !src.exists() {
        return Err(DirectoryExecutionError::MissingTarget {
            requested: source.to_owned(),
        });
    }
    let source_metadata =
        fs::symlink_metadata(&src).map_err(|error| DirectoryExecutionError::ExecutionFailure {
            operation: "COPY".to_owned(),
            detail: error.to_string(),
        })?;
    let is_directory = source_metadata.is_dir();
    let actual_dst = if dst.is_dir() {
        dst.join(src.file_name().unwrap_or_default())
    } else {
        dst
    };
    if is_directory && (actual_dst == src || actual_dst.starts_with(&src)) {
        return Err(DirectoryExecutionError::ExecutionFailure {
            operation: "COPY".to_owned(),
            detail: "Cannot copy a directory into itself or one of its descendants".to_owned(),
        });
    }
    if let Some(parent) = actual_dst.parent() {
        if let Err(error) = fs::create_dir_all(parent) {
            return Err(create_io_error("COPY", destination, error));
        }
    }
    if is_directory {
        if let Err(error) = copy_directory_tree(&src, &actual_dst) {
            if error.kind() == io::ErrorKind::AlreadyExists {
                return Err(DirectoryExecutionError::DestinationCollision {
                    destination: destination.to_owned(),
                });
            }
            return Err(create_io_error("COPY", source, error));
        }
    } else if let Err(error) = fs::copy(&src, &actual_dst) {
        return Err(create_io_error("COPY", source, error));
    }
    if !actual_dst.exists() {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "COPY".to_owned(),
            detail: "Copied destination does not exist".to_owned(),
        });
    }
    verify_copy(&src, &actual_dst)?;
    Ok(DirectoryExecutionOutcome::Success {
        actual_path: Some(actual_dst),
        message: "Copied".to_owned(),
    })
}

pub fn execute_delete(
    request: &DirectoryExecutionRequest,
    workspace: Option<&str>,
) -> Result<DirectoryExecutionOutcome, DirectoryExecutionError> {
    validate_contract_request(request)?;
    let (target, confirmed) = match request {
        DirectoryExecutionRequest::Delete { target, confirmed } => (target, *confirmed),
        _ => {
            return Err(DirectoryExecutionError::UnsupportedOperation {
                operation: "DELETE_ONLY".to_owned(),
            })
        }
    };
    if !confirmed {
        return Err(DirectoryExecutionError::ConfirmationRequired {
            operation: "DELETE".to_owned(),
            requested: target.to_owned(),
        });
    }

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

    let target_path = Path::new(target);
    let lexical = if target_path.is_absolute() {
        target_path.to_path_buf()
    } else {
        workspace_real.join(target_path)
    };
    let lexical = normalize_lexical(&lexical);

    if lexical == workspace_real || lexical.file_name().is_none() || lexical.parent().is_none() {
        return Err(DirectoryExecutionError::ExecutionFailure {
            operation: "DELETE".to_owned(),
            detail: "Refusing to delete a workspace root or filesystem root".to_owned(),
        });
    }

    match fs::symlink_metadata(&lexical) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(DirectoryExecutionError::ExecutionFailure {
                operation: "DELETE".to_owned(),
                detail: "Refusing to delete a symlink; symlinks are not followed or removed"
                    .to_owned(),
            });
        }
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(DirectoryExecutionError::MissingTarget {
                requested: target.to_owned(),
            });
        }
        Err(error) => return Err(create_io_error("DELETE", target, error)),
    }

    let resolved = canonical_destination(&workspace_real, target)?;
    if resolved != workspace_real && !resolved.starts_with(&workspace_real) {
        return Err(DirectoryExecutionError::OutsideWorkspace {
            requested: target.to_owned(),
        });
    }
    if resolved == workspace_real || resolved.file_name().is_none() || resolved.parent().is_none() {
        return Err(DirectoryExecutionError::ExecutionFailure {
            operation: "DELETE".to_owned(),
            detail: "Refusing to delete a workspace root or filesystem root".to_owned(),
        });
    }

    let metadata = fs::symlink_metadata(&resolved).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            DirectoryExecutionError::MissingTarget {
                requested: target.to_owned(),
            }
        } else {
            create_io_error("DELETE", target, error)
        }
    })?;
    if metadata.file_type().is_symlink() {
        return Err(DirectoryExecutionError::ExecutionFailure {
            operation: "DELETE".to_owned(),
            detail: "Refusing to delete a symlink".to_owned(),
        });
    }

    if metadata.is_file() {
        fs::remove_file(&resolved).map_err(|error| create_io_error("DELETE", target, error))?;
    } else if metadata.is_dir() {
        match fs::read_dir(&resolved) {
            Ok(mut entries) => {
                if entries.next().is_some() {
                    return Err(DirectoryExecutionError::UnsupportedOperation {
                        operation: "DELETE_DIRECTORY_NOT_EMPTY".to_owned(),
                    });
                }
            }
            Err(error) => return Err(create_io_error("DELETE", target, error)),
        }
        fs::remove_dir(&resolved).map_err(|error| create_io_error("DELETE", target, error))?;
    } else {
        return Err(DirectoryExecutionError::TypeMismatch {
            requested: target.to_owned(),
            expected: "FILE_OR_EMPTY_DIRECTORY".to_owned(),
        });
    }

    if resolved.exists() || resolved.is_symlink() {
        return Err(DirectoryExecutionError::VerificationFailure {
            operation: "DELETE".to_owned(),
            detail: "target still exists after delete".to_owned(),
        });
    }
    Ok(DirectoryExecutionOutcome::Success {
        actual_path: Some(resolved),
        message: "Deleted".to_owned(),
    })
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
            if let Err(error) = fs::write(
                resolved.as_path(),
                python_write_bytes(content.as_deref().unwrap_or("")),
            ) {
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
    fn writes_create_overwrite_empty_unicode_and_updates_existing_only() {
        let workspace = temp_workspace();
        let outcome = execute_write_update(
            &DirectoryExecutionRequest::WriteFile {
                target: "deep/new.txt".to_owned(),
                content: "héllo 🚀\r\nline2".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(outcome, DirectoryExecutionOutcome::Success { .. }));
        #[cfg(windows)]
        assert_eq!(
            fs::read_to_string(workspace.join("deep/new.txt")).unwrap(),
            "héllo 🚀\r\r\nline2"
        );
        #[cfg(not(windows))]
        assert_eq!(
            fs::read_to_string(workspace.join("deep/new.txt")).unwrap(),
            "héllo 🚀\r\nline2"
        );

        fs::write(workspace.join("deep/new.txt"), "old").unwrap();
        execute_write_update(
            &DirectoryExecutionRequest::WriteFile {
                target: "deep/new.txt".to_owned(),
                content: String::new(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert_eq!(fs::read(workspace.join("deep/new.txt")).unwrap(), b"");

        execute_write_update(
            &DirectoryExecutionRequest::UpdateFile {
                target: "deep/new.txt".to_owned(),
                content: "updated".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(workspace.join("deep/new.txt")).unwrap(),
            "updated"
        );

        assert!(matches!(
            execute_write_update(
                &DirectoryExecutionRequest::UpdateFile {
                    target: "missing.txt".to_owned(),
                    content: "bad".to_owned(),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::MissingTarget { .. })
        ));
        let _ = fs::remove_dir_all(workspace);
    }

    #[test]
    fn rename_move_and_copy_preserve_source_destination_rules() {
        let workspace = temp_workspace();
        fs::write(workspace.join("old.txt"), "rename").unwrap();
        let renamed = execute_rename(
            &DirectoryExecutionRequest::Rename {
                source: "old.txt".to_owned(),
                destination: "new.txt".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(renamed, DirectoryExecutionOutcome::Success { .. }));
        assert!(!workspace.join("old.txt").exists());
        assert_eq!(
            fs::read_to_string(workspace.join("new.txt")).unwrap(),
            "rename"
        );

        fs::create_dir(workspace.join("archive")).unwrap();
        let moved = execute_move(
            &DirectoryExecutionRequest::Move {
                source: "new.txt".to_owned(),
                destination: "archive".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(moved, DirectoryExecutionOutcome::Success { .. }));
        assert!(!workspace.join("new.txt").exists());
        assert_eq!(
            fs::read_to_string(workspace.join("archive/new.txt")).unwrap(),
            "rename"
        );

        fs::create_dir(workspace.join("copy-source")).unwrap();
        fs::write(workspace.join("copy-source/a.txt"), "a").unwrap();
        fs::create_dir(workspace.join("copy-source/nested")).unwrap();
        fs::write(workspace.join("copy-source/nested/b.txt"), "b").unwrap();
        let copied = execute_copy(
            &DirectoryExecutionRequest::Copy {
                source: "copy-source".to_owned(),
                destination: "copy-result".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(copied, DirectoryExecutionOutcome::Success { .. }));
        assert_eq!(
            fs::read_to_string(workspace.join("copy-result/a.txt")).unwrap(),
            "a"
        );
        assert_eq!(
            fs::read_to_string(workspace.join("copy-result/nested/b.txt")).unwrap(),
            "b"
        );

        assert!(matches!(
            execute_copy(
                &DirectoryExecutionRequest::Copy {
                    source: "copy-source".to_owned(),
                    destination: "copy-source/descendant".to_owned(),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::ExecutionFailure { .. })
        ));
        let _ = fs::remove_dir_all(workspace);
    }

    #[cfg(unix)]
    #[test]
    fn copy_preserves_symlinks() {
        let workspace = temp_workspace();
        fs::create_dir(workspace.join("source")).unwrap();
        std::os::unix::fs::symlink("a.txt", workspace.join("source/link.txt")).unwrap();
        fs::write(workspace.join("source/a.txt"), "a").unwrap();
        let copied = execute_copy(
            &DirectoryExecutionRequest::Copy {
                source: "source".to_owned(),
                destination: "copy-result".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(copied, DirectoryExecutionOutcome::Success { .. }));
        assert!(fs::symlink_metadata(workspace.join("copy-result/link.txt"))
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            fs::read_link(workspace.join("copy-result/link.txt")).unwrap(),
            PathBuf::from("a.txt")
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

    #[test]
    fn delete_requires_confirmation_and_supports_file_and_empty_directory_only() {
        let workspace = temp_workspace();
        fs::write(workspace.join("report.txt"), "delete me").unwrap();
        fs::create_dir(workspace.join("empty")).unwrap();
        fs::create_dir(workspace.join("non-empty")).unwrap();
        fs::write(workspace.join("non-empty/item.txt"), "keep").unwrap();

        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: "report.txt".to_owned(),
                    confirmed: false,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::ConfirmationRequired { .. })
        ));
        assert!(workspace.join("report.txt").exists());

        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: "report.txt".to_owned(),
                    confirmed: true,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Ok(DirectoryExecutionOutcome::Success { .. })
        ));
        assert!(!workspace.join("report.txt").exists());
        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: "report.txt".to_owned(),
                    confirmed: true,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::MissingTarget { .. })
        ));

        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: "empty".to_owned(),
                    confirmed: true,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Ok(DirectoryExecutionOutcome::Success { .. })
        ));
        assert!(!workspace.join("empty").exists());

        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: "non-empty".to_owned(),
                    confirmed: true,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::UnsupportedOperation { .. })
        ));
        assert!(workspace.join("non-empty/item.txt").exists());

        let _ = fs::remove_dir_all(workspace);
    }

    #[test]
    fn delete_rejects_roots_outside_targets_and_missing_targets() {
        let workspace = temp_workspace();
        let outside = temp_workspace();
        fs::write(outside.join("outside.txt"), "outside").unwrap();

        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: ".".to_owned(),
                    confirmed: true,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::ExecutionFailure { .. })
        ));
        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: outside.join("outside.txt").to_string_lossy().into_owned(),
                    confirmed: true,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::OutsideWorkspace { .. })
        ));
        assert!(matches!(
            execute_delete(
                &DirectoryExecutionRequest::Delete {
                    target: "missing.txt".to_owned(),
                    confirmed: true,
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::MissingTarget { .. })
        ));

        let _ = fs::remove_dir_all(outside);
        let _ = fs::remove_dir_all(workspace);
    }

    #[cfg(unix)]
    #[test]
    fn delete_rejects_symlinks_including_links_outside_workspace() {
        let workspace = temp_workspace();
        let outside = temp_workspace();
        fs::write(outside.join("outside.txt"), "outside").unwrap();
        std::os::unix::fs::symlink(
            outside.join("outside.txt"),
            workspace.join("outside-link.txt"),
        )
        .unwrap();
        fs::write(workspace.join("inside.txt"), "inside").unwrap();
        std::os::unix::fs::symlink("inside.txt", workspace.join("inside-link.txt")).unwrap();

        for target in ["outside-link.txt", "inside-link.txt"] {
            assert!(matches!(
                execute_delete(
                    &DirectoryExecutionRequest::Delete {
                        target: target.to_owned(),
                        confirmed: true,
                    },
                    Some(workspace.to_str().unwrap()),
                ),
                Err(DirectoryExecutionError::ExecutionFailure { .. })
            ));
        }
        assert!(workspace.join("inside.txt").exists());
        assert!(outside.join("outside.txt").exists());

        let _ = fs::remove_dir_all(outside);
        let _ = fs::remove_dir_all(workspace);
    }
}
