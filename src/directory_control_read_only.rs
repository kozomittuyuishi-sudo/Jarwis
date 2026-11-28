use crate::directory_control_contract::{
    validate_contract_request, DirectoryEntry, DirectoryEntryKind, DirectoryExecutionError,
    DirectoryExecutionOutcome, DirectoryExecutionRequest, TargetMetadata,
};
use chrono::{SecondsFormat, Utc};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

const MAX_READ_BYTES: u64 = 131_072;

fn lexical_absolute(path: &Path) -> io::Result<PathBuf> {
    if path.is_absolute() {
        Ok(normalize_lexical(path))
    } else {
        Ok(normalize_lexical(&std::env::current_dir()?.join(path)))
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

fn canonical_existing_or_lexical(path: &Path) -> io::Result<PathBuf> {
    if let Ok(canonical) = fs::canonicalize(path) {
        return Ok(canonical);
    }
    if path.exists() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "path exists but could not be resolved",
        ));
    }
    let absolute = lexical_absolute(path)?;
    if let Some(parent) = absolute.parent() {
        if let Ok(canonical_parent) = fs::canonicalize(parent) {
            if let Some(name) = absolute.file_name() {
                return Ok(canonical_parent.join(name));
            }
        }
    }
    Ok(absolute)
}

fn resolve_execution_path(
    workspace: Option<&str>,
    target: &str,
) -> Result<PathBuf, DirectoryExecutionError> {
    let workspace = workspace.ok_or(DirectoryExecutionError::NoWorkspace)?;
    if workspace.trim().is_empty() {
        return Err(DirectoryExecutionError::NoWorkspace);
    }
    let workspace_path = Path::new(workspace);
    let workspace_real = fs::canonicalize(workspace_path).map_err(|_| {
        DirectoryExecutionError::WorkspaceNotFound {
            path: Some(workspace_path.to_path_buf()),
        }
    })?;
    if !workspace_real.is_dir() {
        return Err(DirectoryExecutionError::WorkspaceNotFound {
            path: Some(workspace_real),
        });
    }

    let target_path = Path::new(target);
    let candidate = if target_path.is_absolute() {
        target_path.to_path_buf()
    } else {
        workspace_real.join(target_path)
    };
    let resolved = canonical_existing_or_lexical(&candidate).map_err(|error| {
        if error.kind() == io::ErrorKind::PermissionDenied {
            DirectoryExecutionError::PermissionDenied {
                requested: target.to_owned(),
            }
        } else {
            DirectoryExecutionError::ExecutionFailure {
                operation: "PATH_RESOLUTION".to_owned(),
                detail: error.to_string(),
            }
        }
    })?;
    if resolved != workspace_real && !resolved.starts_with(&workspace_real) {
        return Err(DirectoryExecutionError::OutsideWorkspace {
            requested: target.to_owned(),
        });
    }
    Ok(resolved)
}

fn resolve_inspection_path(
    workspace: Option<&str>,
    target: &str,
) -> Result<PathBuf, DirectoryExecutionError> {
    let target_path = Path::new(target);
    if target_path.is_absolute() {
        return canonical_existing_or_lexical(target_path).map_err(|error| {
            DirectoryExecutionError::ExecutionFailure {
                operation: "INSPECT_TARGET".to_owned(),
                detail: error.to_string(),
            }
        });
    }
    resolve_execution_path(workspace, target)
}

fn modified_utc(metadata: &fs::Metadata) -> String {
    match metadata.modified() {
        Ok(modified) => {
            let datetime = chrono::DateTime::<Utc>::from(modified);
            let nanos = modified
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.subsec_nanos() % 1000)
                .unwrap_or(0);
            let datetime = if nanos >= 500 {
                datetime + chrono::Duration::microseconds(1)
            } else {
                datetime
            };
            datetime.to_rfc3339_opts(SecondsFormat::Micros, true)
        }
        Err(_) => Utc::now().to_rfc3339_opts(SecondsFormat::Micros, true),
    }
}

fn read_file(path: &Path) -> io::Result<(String, bool)> {
    let metadata = fs::metadata(path)?;
    let bytes = fs::read(path)?;
    let truncated = metadata.len() > MAX_READ_BYTES;
    let slice = &bytes[..(bytes.len().min(MAX_READ_BYTES as usize))];
    let mut content = String::from_utf8_lossy(slice).into_owned();
    if truncated {
        content.push_str("\n\n[NOTE: File truncated at 131072 bytes.]");
    }
    Ok((content, truncated))
}

pub fn execute_read_only(
    request: &DirectoryExecutionRequest,
    workspace: Option<&str>,
) -> Result<DirectoryExecutionOutcome, DirectoryExecutionError> {
    validate_contract_request(request)?;

    match request {
        DirectoryExecutionRequest::ListDirectory {
            target,
            files_only,
            dirs_only,
        } => {
            let target = target.as_deref().unwrap_or(".");
            let resolved = resolve_execution_path(workspace, target)?;
            if !resolved.exists() {
                return Err(DirectoryExecutionError::MissingTarget {
                    requested: target.to_owned(),
                });
            }
            if !resolved.is_dir() {
                return Err(DirectoryExecutionError::TypeMismatch {
                    requested: target.to_owned(),
                    expected: "DIRECTORY".to_owned(),
                });
            }
            let workspace_real = fs::canonicalize(
                workspace.ok_or(DirectoryExecutionError::NoWorkspace)?,
            )
            .map_err(|_| DirectoryExecutionError::WorkspaceNotFound {
                path: workspace.map(PathBuf::from),
            })?;
            let mut entries = Vec::new();
            let mut children: Vec<_> = fs::read_dir(&resolved)
                .map_err(|error| DirectoryExecutionError::ExecutionFailure {
                    operation: "LIST_DIRECTORY".to_owned(),
                    detail: error.to_string(),
                })?
                .filter_map(Result::ok)
                .collect();
            children.sort_by_key(|entry| entry.file_name());
            for entry in children {
                let path = entry.path();
                let kind = if path.is_dir() {
                    DirectoryEntryKind::Directory
                } else if path.is_file() {
                    DirectoryEntryKind::File
                } else {
                    continue;
                };
                if *files_only && kind != DirectoryEntryKind::File {
                    continue;
                }
                if *dirs_only && kind != DirectoryEntryKind::Directory {
                    continue;
                }
                let rel_path = path
                    .strip_prefix(&workspace_real)
                    .map(|path| path.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| entry.file_name().to_string_lossy().into_owned());
                let size = if kind == DirectoryEntryKind::File {
                    fs::metadata(&path)
                        .map(|metadata| metadata.len())
                        .unwrap_or(0)
                } else {
                    0
                };
                entries.push(DirectoryEntry {
                    name: entry.file_name().to_string_lossy().into_owned(),
                    rel_path,
                    kind,
                    size_bytes: size,
                });
            }
            Ok(DirectoryExecutionOutcome::Listed { entries })
        }
        DirectoryExecutionRequest::InspectTarget { target } => {
            let resolved = resolve_inspection_path(workspace, target)?;
            if !resolved.exists() {
                return Err(DirectoryExecutionError::MissingTarget {
                    requested: target.clone(),
                });
            }
            let metadata = fs::metadata(&resolved).map_err(|_error| {
                DirectoryExecutionError::PermissionDenied {
                    requested: target.clone(),
                }
            })?;
            let modified = modified_utc(&metadata);
            if metadata.is_file() {
                Ok(DirectoryExecutionOutcome::Inspected {
                    metadata: TargetMetadata::File {
                        name: resolved
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                        path: resolved.clone(),
                        extension: resolved
                            .extension()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                        size: metadata.len(),
                        modified_utc: modified,
                        readable: !resolved.is_file() || fs::metadata(&resolved).is_ok(),
                        writable: fs::metadata(&resolved)
                            .map(|metadata| !metadata.permissions().readonly())
                            .unwrap_or(false),
                    },
                })
            } else if metadata.is_dir() {
                let mut file_count = 0;
                let mut directory_count = 0;
                if let Ok(children) = fs::read_dir(&resolved) {
                    for child in children.filter_map(Result::ok) {
                        if child.path().is_file() {
                            file_count += 1;
                        } else if child.path().is_dir() {
                            directory_count += 1;
                        }
                    }

                    #[cfg(any())]
                    mod tests {
                        use super::*;
                        use std::time::{SystemTime, UNIX_EPOCH};

                        fn temp_workspace() -> PathBuf {
                            let stamp = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .unwrap()
                                .as_nanos();
                            let path =
                                std::env::temp_dir().join(format!("jarwis-read-only-{stamp}"));
                            fs::create_dir_all(&path).unwrap();
                            path
                        }

                        #[test]
                        fn lists_nested_and_empty_directories() {
                            let workspace = temp_workspace();
                            fs::create_dir(workspace.join("nested")).unwrap();
                            fs::write(workspace.join("nested").join("a.txt"), "a").unwrap();

                            let outcome = execute_read_only(
                                &DirectoryExecutionRequest::ListDirectory {
                                    target: Some(".".to_owned()),
                                    files_only: false,
                                    dirs_only: false,
                                },
                                Some(workspace.to_str().unwrap()),
                            );
                            assert!(matches!(
                                outcome,
                                Ok(DirectoryExecutionOutcome::Listed { .. })
                            ));

                            let _ = fs::remove_dir_all(workspace);
                        }

                        #[test]
                        fn reads_truncated_and_missing_files_with_typed_errors() {
                            let workspace = temp_workspace();
                            fs::write(workspace.join("small.txt"), "hello").unwrap();
                            fs::write(workspace.join("large.txt"), vec![b'x'; 131073]).unwrap();

                            let small = execute_read_only(
                                &DirectoryExecutionRequest::ReadFile {
                                    target: "small.txt".to_owned(),
                                },
                                Some(workspace.to_str().unwrap()),
                            )
                            .unwrap();
                            assert!(matches!(
                                small,
                                DirectoryExecutionOutcome::Read {
                                    truncated: false,
                                    ..
                                }
                            ));

                            let large = execute_read_only(
                                &DirectoryExecutionRequest::ReadFile {
                                    target: "large.txt".to_owned(),
                                },
                                Some(workspace.to_str().unwrap()),
                            )
                            .unwrap();
                            assert!(matches!(
                                large,
                                DirectoryExecutionOutcome::Read {
                                    truncated: true,
                                    ..
                                }
                            ));

                            assert!(matches!(
                                execute_read_only(
                                    &DirectoryExecutionRequest::ReadFile {
                                        target: "missing.txt".to_owned(),
                                    },
                                    Some(workspace.to_str().unwrap()),
                                ),
                                Err(DirectoryExecutionError::MissingTarget { .. })
                            ));
                            let _ = fs::remove_dir_all(workspace);
                        }

                        #[test]
                        fn execution_containment_and_inspection_exception_are_separate() {
                            let workspace = temp_workspace();
                            fs::write(workspace.join("inside.txt"), "inside").unwrap();
                            let outside = workspace.parent().unwrap().join(format!(
                                "jarwis-outside-{}",
                                SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .unwrap()
                                    .as_nanos()
                            ));
                            fs::write(&outside, "outside").unwrap();

                            assert!(matches!(
                                execute_read_only(
                                    &DirectoryExecutionRequest::ReadFile {
                                        target: outside.to_string_lossy().into_owned(),
                                    },
                                    Some(workspace.to_str().unwrap()),
                                ),
                                Err(DirectoryExecutionError::OutsideWorkspace { .. })
                            ));
                            assert!(matches!(
                                execute_read_only(
                                    &DirectoryExecutionRequest::InspectTarget {
                                        target: outside.to_string_lossy().into_owned(),
                                    },
                                    Some(workspace.to_str().unwrap()),
                                ),
                                Ok(DirectoryExecutionOutcome::Inspected { .. })
                            ));

                            let _ = fs::remove_file(outside);
                            let _ = fs::remove_dir_all(workspace);
                        }

                        #[test]
                        fn navigation_accepts_outside_directory_and_rejects_file() {
                            let workspace = temp_workspace();
                            let outside = temp_workspace();
                            let marker = outside.join("not-a-directory-marker");
                            fs::write(&marker, "x").unwrap();

                            assert!(matches!(
                                execute_read_only(
                                    &DirectoryExecutionRequest::NavigateDirectory {
                                        target: outside.to_string_lossy().into_owned(),
                                    },
                                    Some(workspace.to_str().unwrap()),
                                ),
                                Ok(DirectoryExecutionOutcome::Success { .. })
                            ));
                            assert!(matches!(
                                execute_read_only(
                                    &DirectoryExecutionRequest::NavigateDirectory {
                                        target: marker.to_string_lossy().into_owned(),
                                    },
                                    Some(workspace.to_str().unwrap()),
                                ),
                                Err(DirectoryExecutionError::WorkspaceNotFound { .. })
                            ));

                            let _ = fs::remove_dir_all(outside);
                            let _ = fs::remove_dir_all(workspace);
                        }
                    }
                }
                Ok(DirectoryExecutionOutcome::Inspected {
                    metadata: TargetMetadata::Directory {
                        name: resolved
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                        path: resolved,
                        file_count,
                        directory_count,
                        modified_utc: modified,
                    },
                })
            } else {
                Err(DirectoryExecutionError::ExecutionFailure {
                    operation: "INSPECT_TARGET".to_owned(),
                    detail: "Target is not a regular file or directory".to_owned(),
                })
            }
        }
        DirectoryExecutionRequest::ReadFile { target } => {
            let resolved = resolve_execution_path(workspace, target)?;
            if !resolved.exists() {
                return Err(DirectoryExecutionError::MissingTarget {
                    requested: target.clone(),
                });
            }
            if !resolved.is_file() {
                return Err(DirectoryExecutionError::TypeMismatch {
                    requested: target.clone(),
                    expected: "FILE".to_owned(),
                });
            }
            match read_file(&resolved) {
                Ok((content, truncated)) => Ok(DirectoryExecutionOutcome::Read {
                    path: resolved,
                    content,
                    truncated,
                }),
                Err(error) => {
                    let category = if error.kind() == io::ErrorKind::PermissionDenied {
                        DirectoryExecutionError::PermissionDenied {
                            requested: target.clone(),
                        }
                    } else {
                        DirectoryExecutionError::ExecutionFailure {
                            operation: "READ_FILE".to_owned(),
                            detail: error.to_string(),
                        }
                    };
                    Err(category)
                }
            }
        }
        DirectoryExecutionRequest::NavigateDirectory { target } => {
            let stripped = target.trim().trim_matches(['"', '\'']);
            let stripped_lower = stripped.to_lowercase();
            let navigation_target = if stripped_lower == "parent" {
                ".."
            } else {
                stripped
            };
            if navigation_target.is_empty() {
                return Err(DirectoryExecutionError::InvalidTarget {
                    requested: target.clone(),
                });
            }
            let target_path = Path::new(navigation_target);
            let candidate = if target_path.is_absolute() {
                target_path.to_path_buf()
            } else {
                let current = workspace
                    .filter(|value| !value.trim().is_empty())
                    .map(PathBuf::from)
                    .ok_or(DirectoryExecutionError::NoWorkspace)?;
                if navigation_target == "." {
                    current
                } else if navigation_target == ".." {
                    current.parent().map(PathBuf::from).unwrap_or(current)
                } else {
                    current.join(target_path)
                }
            };
            let resolved = fs::canonicalize(&candidate).map_err(|error| {
                if error.kind() == io::ErrorKind::PermissionDenied {
                    DirectoryExecutionError::PermissionDenied {
                        requested: target.clone(),
                    }
                } else {
                    DirectoryExecutionError::WorkspaceNotFound {
                        path: Some(candidate),
                    }
                }
            })?;
            if !resolved.is_dir() {
                return Err(DirectoryExecutionError::WorkspaceNotFound {
                    path: Some(resolved),
                });
            }
            Ok(DirectoryExecutionOutcome::Success {
                actual_path: Some(resolved),
                message: "Navigation succeeded".to_owned(),
            })
        }
        _ => Err(DirectoryExecutionError::UnsupportedOperation {
            operation: "MUTATING_OR_UNKNOWN".to_owned(),
        }),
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
        let path = std::env::temp_dir().join(format!("jarwis-read-only-{stamp}"));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn lists_nested_and_empty_directories() {
        let workspace = temp_workspace();
        fs::create_dir(workspace.join("nested")).unwrap();
        fs::write(workspace.join("nested").join("a.txt"), "a").unwrap();

        let outcome = execute_read_only(
            &DirectoryExecutionRequest::ListDirectory {
                target: Some(".".to_owned()),
                files_only: false,
                dirs_only: false,
            },
            Some(workspace.to_str().unwrap()),
        );
        assert!(matches!(
            outcome,
            Ok(DirectoryExecutionOutcome::Listed { .. })
        ));
        let _ = fs::remove_dir_all(workspace);
    }

    #[test]
    fn reads_truncated_and_missing_files_with_typed_errors() {
        let workspace = temp_workspace();
        fs::write(workspace.join("small.txt"), "hello").unwrap();
        fs::write(workspace.join("large.txt"), vec![b'x'; 131073]).unwrap();

        let small = execute_read_only(
            &DirectoryExecutionRequest::ReadFile {
                target: "small.txt".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(
            small,
            DirectoryExecutionOutcome::Read {
                truncated: false,
                ..
            }
        ));

        let large = execute_read_only(
            &DirectoryExecutionRequest::ReadFile {
                target: "large.txt".to_owned(),
            },
            Some(workspace.to_str().unwrap()),
        )
        .unwrap();
        assert!(matches!(
            large,
            DirectoryExecutionOutcome::Read {
                truncated: true,
                ..
            }
        ));

        assert!(matches!(
            execute_read_only(
                &DirectoryExecutionRequest::ReadFile {
                    target: "missing.txt".to_owned()
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::MissingTarget { .. })
        ));
        let _ = fs::remove_dir_all(workspace);
    }

    #[test]
    fn execution_containment_and_inspection_exception_are_separate() {
        let workspace = temp_workspace();
        fs::write(workspace.join("inside.txt"), "inside").unwrap();
        let outside = workspace.parent().unwrap().join(format!(
            "jarwis-outside-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::write(&outside, "outside").unwrap();

        assert!(matches!(
            execute_read_only(
                &DirectoryExecutionRequest::ReadFile {
                    target: outside.to_string_lossy().into_owned(),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::OutsideWorkspace { .. })
        ));
        assert!(matches!(
            execute_read_only(
                &DirectoryExecutionRequest::InspectTarget {
                    target: outside.to_string_lossy().into_owned(),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Ok(DirectoryExecutionOutcome::Inspected { .. })
        ));

        let _ = fs::remove_file(outside);
        let _ = fs::remove_dir_all(workspace);
    }

    #[test]
    fn navigation_accepts_outside_directory_and_rejects_file() {
        let workspace = temp_workspace();
        let outside = temp_workspace();
        let marker = outside.join("not-a-directory-marker");
        fs::write(&marker, "x").unwrap();

        assert!(matches!(
            execute_read_only(
                &DirectoryExecutionRequest::NavigateDirectory {
                    target: outside.to_string_lossy().into_owned(),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Ok(DirectoryExecutionOutcome::Success { .. })
        ));
        assert!(matches!(
            execute_read_only(
                &DirectoryExecutionRequest::NavigateDirectory {
                    target: marker.to_string_lossy().into_owned(),
                },
                Some(workspace.to_str().unwrap()),
            ),
            Err(DirectoryExecutionError::WorkspaceNotFound { .. })
        ));

        let _ = fs::remove_dir_all(outside);
        let _ = fs::remove_dir_all(workspace);
    }
}
