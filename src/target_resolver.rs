use crate::target_resolution::{
    ActionHint, ExistenceState, ResolutionMethod, ResolutionMode, ResolutionStatus, ResolvedTarget,
    TargetReference, TargetType,
};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use unicode_casefold::UnicodeCaseFold;

const EXISTENCE_REQUIRED_ACTIONS: &[&str] = &[
    "ACCESS",
    "READ",
    "LIST",
    "DELETE",
    "MOVE_SOURCE",
    "COPY_SOURCE",
    "RENAME_SOURCE",
];

#[derive(Default)]
pub struct WorkspaceProvider {
    source: Option<Box<dyn Fn() -> Option<String> + Send + Sync>>,
}

impl WorkspaceProvider {
    pub fn none() -> Self {
        Self::default()
    }

    pub fn from_path(path: impl Into<String>) -> Self {
        let path = path.into();
        Self::from_fn(move || Some(path.clone()))
    }

    pub fn from_fn(source: impl Fn() -> Option<String> + Send + Sync + 'static) -> Self {
        Self {
            source: Some(Box::new(source)),
        }
    }

    pub fn get_active_directory(&self) -> Option<String> {
        self.source.as_ref().and_then(|source| source())
    }
}

pub struct TargetResolver {
    workspace: WorkspaceProvider,
    scope_registry: Vec<(String, String)>,
    max_search_depth: usize,
}

impl Default for TargetResolver {
    fn default() -> Self {
        Self::new(WorkspaceProvider::none(), Vec::new(), 3)
    }
}

impl TargetResolver {
    pub fn new(
        workspace: WorkspaceProvider,
        scope_registry: Vec<(String, String)>,
        max_search_depth: isize,
    ) -> Self {
        Self {
            workspace,
            scope_registry,
            max_search_depth: max_search_depth.max(0) as usize,
        }
    }

    pub fn register_scope(&mut self, name: impl Into<String>, path: impl Into<String>) {
        let name = name.into();
        let path = path.into();
        if let Some((_, current_path)) = self
            .scope_registry
            .iter_mut()
            .find(|(registered_name, _)| registered_name == &name)
        {
            *current_path = path;
        } else {
            self.scope_registry.push((name, path));
        }
    }

    pub fn active_workspace(&self) -> Option<String> {
        self.workspace.get_active_directory()
    }

    pub fn resolve(&self, reference: &TargetReference) -> ResolvedTarget {
        match self.resolve_inner(reference) {
            Ok(result) => result,
            Err(error) => {
                let mut result = new_result(
                    reference,
                    ResolutionStatus::InvalidTarget,
                    ResolutionMethod::NoResolution,
                );
                result.error = Some(format!("Unexpected resolver error: {error}"));
                result
            }
        }
    }

    fn resolve_inner(&self, reference: &TargetReference) -> Result<ResolvedTarget, String> {
        let target = &reference.original_target;
        if target.trim().is_empty() {
            let mut result = new_result(
                reference,
                ResolutionStatus::InvalidTarget,
                ResolutionMethod::NoResolution,
            );
            result.target_type = TargetType::Unknown;
            result.error = Some("Empty or missing target.".to_owned());
            return Ok(result);
        }

        if target.contains('\0') {
            let mut result = new_result(
                reference,
                ResolutionStatus::InvalidTarget,
                ResolutionMethod::NoResolution,
            );
            result.error = Some("Target contains an invalid character.".to_owned());
            return Ok(result);
        }

        let mode = if mode_is_truthy(&reference.resolution_mode) {
            reference.resolution_mode.clone()
        } else {
            ResolutionMode::Unspecified
        };
        let mode = if mode == ResolutionMode::Unspecified {
            self.classify_mode(reference)
        } else {
            mode
        };

        let mut result = match mode {
            ResolutionMode::AbsolutePath => self.resolve_absolute(reference),
            ResolutionMode::RelativePath => self.resolve_relative(reference)?,
            ResolutionMode::WorkspaceRelative => self.resolve_workspace_relative(reference)?,
            ResolutionMode::NamedScope => self.resolve_named_scope(reference)?,
            ResolutionMode::SmartSearch => self.resolve_smart_search(reference)?,
            ResolutionMode::ContextReference => self.resolve_context_reference(reference)?,
            ResolutionMode::Other(mode) => {
                let mut result = new_result(
                    reference,
                    ResolutionStatus::UnsupportedReference,
                    ResolutionMethod::NoResolution,
                );
                result.error = Some(format!(
                    "Unrecognized resolution_mode: {}",
                    python_repr(&mode)
                ));
                result
            }
            ResolutionMode::Unspecified => unreachable!("unspecified mode is classified"),
        };

        self.apply_action_policy(reference, &mut result);
        Ok(result)
    }

    fn classify_mode(&self, reference: &TargetReference) -> ResolutionMode {
        if looks_absolute(&reference.original_target) {
            ResolutionMode::AbsolutePath
        } else if reference
            .scope
            .as_ref()
            .is_some_and(|scope| !scope.is_empty())
        {
            ResolutionMode::NamedScope
        } else if self.active_workspace().is_some() {
            ResolutionMode::WorkspaceRelative
        } else {
            ResolutionMode::RelativePath
        }
    }

    fn resolve_absolute(&self, reference: &TargetReference) -> ResolvedTarget {
        let normalized = normalize_target_string(&reference.original_target);
        self.finalize(
            reference,
            normalized,
            ResolutionMethod::AbsolutePath,
            true,
            None,
        )
    }

    fn resolve_relative(&self, reference: &TargetReference) -> Result<ResolvedTarget, String> {
        let base = match reference.context.get("base_dir") {
            Some(value) if json_truthy(value) => Some(
                value
                    .as_str()
                    .ok_or_else(|| "context.base_dir must be a string".to_owned())?
                    .to_owned(),
            ),
            _ => self
                .active_workspace()
                .filter(|workspace| !workspace.is_empty()),
        };
        let Some(base) = base else {
            let mut result = new_result(
                reference,
                ResolutionStatus::MissingContext,
                ResolutionMethod::NoResolution,
            );
            result.error = Some(
                "No base directory available to resolve a relative target (no explicit context.base_dir and no active workspace)."
                    .to_owned(),
            );
            return Ok(result);
        };

        let combined = join_and_normalize(&base, &reference.original_target);
        let workspace = self.active_workspace();
        Ok(self.finalize(
            reference,
            combined,
            ResolutionMethod::RelativePath,
            workspace
                .as_ref()
                .is_some_and(|workspace| !workspace.is_empty()),
            workspace,
        ))
    }

    fn resolve_workspace_relative(
        &self,
        reference: &TargetReference,
    ) -> Result<ResolvedTarget, String> {
        let Some(workspace) = self
            .active_workspace()
            .filter(|workspace| !workspace.is_empty())
        else {
            let mut result = new_result(
                reference,
                ResolutionStatus::MissingContext,
                ResolutionMethod::NoResolution,
            );
            result.error =
                Some("No active workspace to resolve a workspace-relative target.".to_owned());
            return Ok(result);
        };

        let combined = join_and_normalize(&workspace, &reference.original_target);
        let ambiguous = extension_collision_candidates(reference, &combined, &workspace)?;
        if !ambiguous.is_empty() {
            let mut result = new_result(
                reference,
                ResolutionStatus::Ambiguous,
                ResolutionMethod::WorkspaceRelative,
            );
            result.target_type = TargetType::Unknown;
            result.candidates = ambiguous;
            result.error = Some(format!(
                "Multiple exact/stem matches for {}; disambiguation required.",
                python_repr(&reference.original_target)
            ));
            result
                .metadata
                .insert("workspace".to_owned(), json!(workspace));
            return Ok(result);
        }

        Ok(self.finalize(
            reference,
            combined,
            ResolutionMethod::WorkspaceRelative,
            true,
            Some(workspace),
        ))
    }

    fn resolve_named_scope(&self, reference: &TargetReference) -> Result<ResolvedTarget, String> {
        let Some(scope) = reference.scope.as_deref().filter(|scope| !scope.is_empty()) else {
            let mut result = new_result(
                reference,
                ResolutionStatus::MissingContext,
                ResolutionMethod::NoResolution,
            );
            result.error =
                Some("resolution_mode is NAMED_SCOPE but no scope was provided.".to_owned());
            return Ok(result);
        };

        let Some(scope_root) = self.lookup_scope(scope)? else {
            let mut result = new_result(
                reference,
                ResolutionStatus::ScopeNotFound,
                ResolutionMethod::NoResolution,
            );
            result.error = Some(format!(
                "Scope {} is not a registered scope, the active workspace, or a subdirectory of it.",
                python_repr(scope)
            ));
            result.metadata.insert("scope".to_owned(), json!(scope));
            return Ok(result);
        };

        let combined = join_and_normalize(&scope_root, &reference.original_target);
        let mut result = self.finalize(
            reference,
            combined,
            ResolutionMethod::NamedScope,
            true,
            Some(scope_root.clone()),
        );
        result.metadata.insert("scope".to_owned(), json!(scope));
        result
            .metadata
            .insert("scope_root".to_owned(), json!(scope_root));
        Ok(result)
    }

    fn lookup_scope(&self, name: &str) -> Result<Option<String>, String> {
        let name_lower = name.to_lowercase();
        if let Some((_, path)) = self
            .scope_registry
            .iter()
            .find(|(registered_name, _)| registered_name.to_lowercase() == name_lower)
        {
            return Ok(Some(path.clone()));
        }

        if let Some(workspace) = self
            .active_workspace()
            .filter(|workspace| !workspace.is_empty())
        {
            let workspace_name = basename(workspace.trim_end_matches(['\\', '/']));
            if workspace_name.to_lowercase() == name_lower {
                return Ok(Some(workspace));
            }

            let candidate = join_and_normalize(&workspace, name);
            match fs::metadata(Path::new(&candidate)) {
                Ok(metadata) if metadata.is_dir() => return Ok(Some(candidate)),
                Ok(_) => {}
                Err(error) if expected_filesystem_absence(&error) => {}
                Err(_) => {}
            }
        }
        Ok(None)
    }

    fn resolve_smart_search(&self, reference: &TargetReference) -> Result<ResolvedTarget, String> {
        let mut roots = match reference.context.get("search_roots") {
            Some(value) if json_truthy(value) => roots_from_context(value)?,
            _ => Vec::new(),
        };
        if roots.is_empty() {
            if let Some(workspace) = self
                .active_workspace()
                .filter(|workspace| !workspace.is_empty())
            {
                roots.push(workspace);
            }
        }
        if roots.is_empty() {
            let mut result = new_result(
                reference,
                ResolutionStatus::MissingContext,
                ResolutionMethod::NoResolution,
            );
            result.error = Some(
                "No search roots available (no context.search_roots and no active workspace)."
                    .to_owned(),
            );
            return Ok(result);
        }

        let target_name = basename(&reference.original_target);
        let mut matches = Vec::new();
        for root in &roots {
            let root_path = Path::new(root);
            let is_directory = match fs::metadata(root_path) {
                Ok(metadata) => metadata.is_dir(),
                Err(_) => false,
            };
            if !is_directory {
                continue;
            }
            matches.extend(scoped_walk(root_path, &target_name, self.max_search_depth));
        }
        matches.sort();
        matches.dedup();

        if matches.is_empty() {
            let mut result = new_result(
                reference,
                ResolutionStatus::NotFound,
                ResolutionMethod::SmartSearch,
            );
            result.existence_state = ExistenceState::NotExists;
            result.error = Some(format!(
                "No match for {} found within {} search root(s) (max depth {}).",
                python_repr(&target_name),
                roots.len(),
                self.max_search_depth
            ));
            result
                .metadata
                .insert("search_roots".to_owned(), json!(roots));
            return Ok(result);
        }

        if matches.len() > 1 {
            let mut result = new_result(
                reference,
                ResolutionStatus::Ambiguous,
                ResolutionMethod::SmartSearch,
            );
            result.candidates = matches;
            result.error = Some(format!(
                "Multiple matches for {}; disambiguation required.",
                python_repr(&target_name)
            ));
            result
                .metadata
                .insert("search_roots".to_owned(), json!(roots));
            return Ok(result);
        }

        let mut result = self.finalize(
            reference,
            matches.remove(0),
            ResolutionMethod::SmartSearch,
            false,
            None,
        );
        result
            .metadata
            .insert("search_roots".to_owned(), json!(roots));
        Ok(result)
    }

    fn resolve_context_reference(
        &self,
        reference: &TargetReference,
    ) -> Result<ResolvedTarget, String> {
        let referenced = ["reference_path", "referenced_target"]
            .iter()
            .find_map(|key| {
                reference
                    .context
                    .get(*key)
                    .filter(|value| json_truthy(value))
            });
        let Some(referenced) = referenced else {
            let mut result = new_result(
                reference,
                ResolutionStatus::MissingContext,
                ResolutionMethod::NoResolution,
            );
            result.error = Some(
                "resolution_mode is CONTEXT_REFERENCE but no concrete context.reference_path / context.referenced_target was supplied by the caller."
                    .to_owned(),
            );
            return Ok(result);
        };
        let referenced = referenced
            .as_str()
            .ok_or_else(|| "context reference path must be a string".to_owned())?
            .to_owned();

        let mut delegated = reference.clone();
        delegated.original_target = referenced.clone();
        let mut result = if looks_absolute(&referenced) {
            self.resolve_absolute(&delegated)
        } else if self
            .active_workspace()
            .is_some_and(|workspace| !workspace.is_empty())
        {
            self.resolve_workspace_relative(&delegated)?
        } else {
            self.resolve_relative(&delegated)?
        };
        result.original_target = reference.original_target.clone();
        result.method = ResolutionMethod::ContextReference;
        result
            .metadata
            .insert("dereferenced_to".to_owned(), json!(referenced));
        Ok(result)
    }

    fn finalize(
        &self,
        reference: &TargetReference,
        normalized_path: String,
        method: ResolutionMethod,
        enforce_boundary: bool,
        boundary_root: Option<String>,
    ) -> ResolvedTarget {
        let workspace = boundary_root
            .filter(|workspace| !workspace.is_empty())
            .or_else(|| {
                self.active_workspace()
                    .filter(|workspace| !workspace.is_empty())
            });
        if enforce_boundary {
            if let Some(root) = workspace.as_deref() {
                if !is_within(root, &normalized_path) {
                    let mut result = new_result(reference, ResolutionStatus::OutsideScope, method);
                    result.resolved_path = Some(normalized_path);
                    result.error = Some(format!(
                        "Resolved path falls outside the permitted workspace ({}).",
                        python_repr(root)
                    ));
                    result.metadata.insert("workspace".to_owned(), json!(root));
                    return result;
                }
            }
        }

        let (existence_state, target_type) = probe(&normalized_path, &reference.target_type);
        let mut result = new_result(reference, ResolutionStatus::Resolved, method);
        result.resolved_path = Some(normalized_path);
        result.existence_state = existence_state;
        result.target_type = target_type;
        result
    }

    fn apply_action_policy(&self, reference: &TargetReference, result: &mut ResolvedTarget) {
        if result.status != ResolutionStatus::Resolved
            || result.existence_state != ExistenceState::NotExists
        {
            return;
        }
        let action = if action_is_truthy(&reference.action) {
            reference.action.as_str()
        } else {
            "UNSPECIFIED"
        };
        if !EXISTENCE_REQUIRED_ACTIONS.contains(&action) {
            return;
        }

        result.status = ResolutionStatus::NotFound;
        result.error = Some(format!(
            "Target does not exist (required for action={action})."
        ));
        result
            .metadata
            .insert("action_policy_applied".to_owned(), json!(action));
    }
}

fn new_result(
    reference: &TargetReference,
    status: ResolutionStatus,
    method: ResolutionMethod,
) -> ResolvedTarget {
    ResolvedTarget {
        original_target: reference.original_target.clone(),
        resolved_path: None,
        target_type: reference.target_type.clone(),
        status,
        method,
        existence_state: ExistenceState::Unknown,
        candidates: Vec::new(),
        error: None,
        metadata: Map::new(),
    }
}

fn looks_windows(raw: &str) -> bool {
    is_drive_rooted(raw) || raw.starts_with("\\\\") || raw.contains('\\')
}

pub fn looks_absolute(raw: &str) -> bool {
    is_drive_rooted(raw) || raw.starts_with("\\\\") || raw.starts_with("//") || raw.starts_with('/')
}

fn is_drive_rooted(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
}

pub fn normalize_target_string(raw: &str) -> String {
    let raw = raw.trim();
    if raw.is_empty() {
        return raw.to_owned();
    }
    if looks_windows(raw) {
        normalize_nt(raw)
    } else {
        normalize_posix(raw)
    }
}

fn normalize_posix(raw: &str) -> String {
    let leading_slashes = if raw.starts_with('/') {
        if raw.starts_with("///") {
            1
        } else {
            2
        }
    } else {
        0
    };
    let rooted = leading_slashes > 0;
    let mut components: Vec<&str> = Vec::new();
    for component in raw.split('/') {
        match component {
            "" | "." => {}
            ".." if components.last().is_some_and(|last| *last != "..") => {
                components.pop();
            }
            ".." if !rooted => components.push(".."),
            ".." => {}
            _ => components.push(component),
        }
    }
    let joined = components.join("/");
    let prefix = "/".repeat(leading_slashes);
    if joined.is_empty() {
        if rooted {
            prefix
        } else {
            ".".to_owned()
        }
    } else {
        format!("{prefix}{joined}")
    }
}

fn normalize_nt(raw: &str) -> String {
    let path = raw.replace('/', "\\");
    let (drive, tail, unc_prefix) = split_nt_drive(&path);
    let rooted = tail.starts_with('\\') || unc_prefix;
    let trailing_separator = path.ends_with('\\');
    let components_text = tail.trim_start_matches('\\');
    let mut components: Vec<&str> = Vec::new();
    for component in components_text.split('\\') {
        match component {
            "" | "." => {}
            ".." if components.last().is_some_and(|last| *last != "..") => {
                components.pop();
            }
            ".." if !rooted => components.push(".."),
            ".." => {}
            _ => components.push(component),
        }
    }

    let joined = components.join("\\");
    if drive.starts_with("\\\\") {
        if joined.is_empty() {
            if trailing_separator {
                format!("{drive}\\")
            } else {
                drive
            }
        } else {
            format!("{drive}\\{joined}")
        }
    } else if !drive.is_empty() {
        if rooted {
            if joined.is_empty() {
                format!("{drive}\\")
            } else {
                format!("{drive}\\{joined}")
            }
        } else if joined.is_empty() {
            drive
        } else {
            format!("{drive}{joined}")
        }
    } else if unc_prefix {
        if joined.is_empty() {
            "\\\\".to_owned()
        } else {
            format!("\\\\{joined}")
        }
    } else if rooted {
        if joined.is_empty() {
            "\\".to_owned()
        } else {
            format!("\\{joined}")
        }
    } else if joined.is_empty() {
        ".".to_owned()
    } else {
        joined
    }
}

fn split_nt_drive(path: &str) -> (String, String, bool) {
    if let Some(remainder) = path.strip_prefix("\\\\") {
        let Some(server_end) = remainder.find('\\') else {
            return (String::new(), remainder.to_owned(), true);
        };
        let server = &remainder[..server_end];
        let share_start = server_end + 1;
        let share_tail = &remainder[share_start..];
        let share_end = share_tail.find('\\').unwrap_or(share_tail.len());
        let share = &share_tail[..share_end];
        if server.is_empty() || share.is_empty() {
            return (String::new(), path.to_owned(), true);
        }
        let drive = format!("\\\\{server}\\{share}");
        let tail = share_tail[share_end..].to_owned();
        return (drive, tail, false);
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return (path[..2].to_owned(), path[2..].to_owned(), false);
    }
    (String::new(), path.to_owned(), false)
}

fn join_and_normalize(base: &str, relative: &str) -> String {
    if looks_windows(base) || looks_windows(relative) {
        normalize_nt(&join_nt(base, relative))
    } else {
        normalize_posix(&join_posix(base, relative))
    }
}

fn join_posix(base: &str, relative: &str) -> String {
    if relative.starts_with('/') || base.is_empty() {
        relative.to_owned()
    } else if base.ends_with('/') {
        format!("{base}{relative}")
    } else {
        format!("{base}/{relative}")
    }
}

fn join_nt(base: &str, relative: &str) -> String {
    let base = base.replace('/', "\\");
    let relative = relative.replace('/', "\\");
    let (base_drive, base_tail, _) = split_nt_drive(&base);
    let (relative_drive, relative_tail, _) = split_nt_drive(&relative);
    let relative_rooted =
        relative_tail.starts_with('\\') || relative.starts_with('\\') && relative_drive.is_empty();

    if relative_rooted {
        let drive = if relative_drive.is_empty() {
            base_drive
        } else {
            relative_drive
        };
        return format!("{drive}{relative_tail}");
    }
    if !relative_drive.is_empty() {
        if relative_drive.eq_ignore_ascii_case(&base_drive) {
            return join_nt_tails(&relative_drive, &base_tail, &relative_tail);
        }
        return relative;
    }
    join_nt_tails(&base_drive, &base_tail, &relative_tail)
}

fn join_nt_tails(drive: &str, base_tail: &str, relative_tail: &str) -> String {
    if base_tail.is_empty() {
        format!("{drive}{relative_tail}")
    } else if base_tail.ends_with('\\') {
        format!("{drive}{base_tail}{relative_tail}")
    } else {
        format!("{drive}{base_tail}\\{relative_tail}")
    }
}

fn basename(raw: &str) -> String {
    let windows = looks_windows(raw);
    let trimmed = if windows {
        raw.trim_end_matches(['\\', '/'])
    } else {
        raw.trim_end_matches('/')
    };
    let separator = if windows { ['\\', '/'] } else { ['/', '\0'] };
    trimmed
        .rsplit(|character| separator.contains(&character))
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn is_within(root: &str, candidate: &str) -> bool {
    let windows = looks_windows(root) || looks_windows(candidate);
    let (root_normalized, candidate_normalized, separator) = if windows {
        (
            normalize_nt(root).to_lowercase(),
            normalize_nt(candidate).to_lowercase(),
            '\\',
        )
    } else {
        (normalize_posix(root), normalize_posix(candidate), '/')
    };
    if candidate_normalized == root_normalized {
        return true;
    }
    let mut root_prefix = root_normalized;
    if !root_prefix.ends_with(separator) {
        root_prefix.push(separator);
    }
    candidate_normalized.starts_with(&root_prefix)
}

fn extension_collision_candidates(
    reference: &TargetReference,
    normalized_path: &str,
    workspace: &str,
) -> Result<Vec<String>, String> {
    if reference.target_type != TargetType::Unknown
        || Path::new(&reference.original_target).extension().is_some()
        || !is_within(workspace, normalized_path)
    {
        return Ok(Vec::new());
    }

    let exact = Path::new(normalized_path);
    if !exact.exists() {
        return Ok(Vec::new());
    }

    let mut candidates = Vec::new();
    if exact.is_file() || exact.is_dir() {
        candidates.push(path_to_string(exact));
    }
    let exact_name = exact
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let Some(parent) = exact.parent() else {
        return Ok(Vec::new());
    };
    let entries = match read_directory(parent) {
        Ok(entries) => entries,
        Err(_) => return Ok(Vec::new()),
    };
    for sibling in entries {
        if same_path(&sibling, exact) || !sibling.is_file() {
            continue;
        }
        let stem = sibling
            .file_stem()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if casefold(&stem) == casefold(&exact_name) {
            candidates.push(path_to_string(&sibling));
        }
    }
    candidates.sort();
    candidates.dedup();
    if candidates.len() > 1 {
        Ok(candidates)
    } else {
        Ok(Vec::new())
    }
}

fn scoped_walk(root: &Path, name: &str, max_depth: usize) -> Vec<String> {
    let name_lower = name.to_lowercase();
    let mut found = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((current, depth)) = stack.pop() {
        let entries = match read_directory(&current) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        for entry in entries {
            let entry_name = entry
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            if entry_name.to_lowercase() == name_lower {
                found.push(path_to_string(&entry));
            }
            if depth < max_depth {
                match fs::metadata(&entry) {
                    Ok(metadata) if metadata.is_dir() => stack.push((entry, depth + 1)),
                    _ => {}
                }
            }
        }
    }
    found
}

fn read_directory(path: &Path) -> Result<Vec<PathBuf>, std::io::Error> {
    fs::read_dir(path)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect()
}

fn probe(path: &str, hint: &TargetType) -> (ExistenceState, TargetType) {
    match fs::metadata(Path::new(path)) {
        Ok(metadata) if metadata.is_file() => (ExistenceState::ExistsFile, TargetType::File),
        Ok(metadata) if metadata.is_dir() => {
            (ExistenceState::ExistsDirectory, TargetType::Directory)
        }
        Ok(_) => (ExistenceState::NotExists, type_hint_or_unknown(hint)),
        Err(error) if expected_filesystem_absence(&error) => {
            (ExistenceState::NotExists, type_hint_or_unknown(hint))
        }
        Err(_) => (ExistenceState::Unknown, type_hint_or_unknown(hint)),
    }
}

fn expected_filesystem_absence(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::NotFound
            | std::io::ErrorKind::NotADirectory
            | std::io::ErrorKind::InvalidInput
    )
}

fn type_hint_or_unknown(hint: &TargetType) -> TargetType {
    if target_type_truthy(hint) {
        hint.clone()
    } else {
        TargetType::Unknown
    }
}

fn target_type_truthy(target_type: &TargetType) -> bool {
    match target_type {
        TargetType::File | TargetType::Directory | TargetType::Unknown | TargetType::Other(_) => {
            !matches!(target_type, TargetType::Other(value) if value.is_empty())
        }
        TargetType::OtherValue(value) => json_truthy(value),
    }
}

fn mode_is_truthy(mode: &ResolutionMode) -> bool {
    !matches!(mode, ResolutionMode::Other(value) if value.is_empty())
}

fn action_is_truthy(action: &ActionHint) -> bool {
    !matches!(action, ActionHint::Other(value) if value.is_empty())
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => match value.to_string().parse::<f64>() {
            Ok(value) => value != 0.0,
            Err(_) => true,
        },
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn roots_from_context(value: &Value) -> Result<Vec<String>, String> {
    match value {
        Value::Array(values) => values
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "search roots must contain strings".to_owned())
            })
            .collect(),
        Value::String(value) => Ok(value
            .chars()
            .map(|character| character.to_string())
            .collect()),
        _ => Err("search roots must be an iterable of paths".to_owned()),
    }
}

fn path_to_string(path: &Path) -> String {
    let value = path.to_string_lossy().into_owned();
    if cfg!(windows) {
        value.replace('/', "\\")
    } else {
        value
    }
}

fn same_path(left: &Path, right: &Path) -> bool {
    if cfg!(windows) {
        casefold(&path_to_string(left)) == casefold(&path_to_string(right))
    } else {
        left == right
    }
}

fn casefold(value: &str) -> String {
    value.case_fold().collect()
}

fn python_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut repr = String::with_capacity(value.len() + 2);
    repr.push(quote);
    for character in value.chars() {
        match character {
            '\\' => repr.push_str("\\\\"),
            '\n' => repr.push_str("\\n"),
            '\r' => repr.push_str("\\r"),
            '\t' => repr.push_str("\\t"),
            ch if ch == quote => {
                repr.push('\\');
                repr.push(ch);
            }
            ch if ch.is_control() => {
                use std::fmt::Write;
                let _ = write!(repr, "\\x{:02x}", ch as u32);
            }
            ch => repr.push(ch),
        }
    }
    repr.push(quote);
    repr
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn windows_path_helpers_are_host_independent() {
        assert!(looks_absolute(r"D:\AG\test.txt"));
        assert!(looks_absolute("D:/AG/test.txt"));
        assert!(looks_absolute(r"\\server\share\file.txt"));
        assert!(looks_absolute("/home/user/file.txt"));
        assert!(!looks_absolute("C:relative.txt"));
        assert!(!looks_absolute(r"backup\test.txt"));
        assert_eq!(
            normalize_target_string(r"D:\AG\backup\..\test.txt"),
            r"D:\AG\test.txt"
        );
        assert_eq!(
            normalize_target_string("D:/My Projects/AG/test file.txt"),
            r"D:\My Projects\AG\test file.txt"
        );
        assert_eq!(
            normalize_target_string(r"\\server\share\folder\..\file.txt"),
            r"\\server\share\file.txt"
        );
    }

    #[test]
    fn posix_normalization_preserves_double_leading_slash_only() {
        assert_eq!(
            normalize_target_string("//host/share/../file"),
            "//host/file"
        );
        assert_eq!(
            normalize_target_string("///host/share/../file"),
            "/host/file"
        );
        assert_eq!(normalize_target_string("a/../b"), "b");
    }

    #[test]
    fn workspace_provider_is_queried_each_time() {
        let calls = Arc::new(AtomicUsize::new(0));
        let provider_calls = calls.clone();
        let provider = WorkspaceProvider::from_fn(move || {
            let call = provider_calls.fetch_add(1, Ordering::SeqCst);
            Some(format!("workspace-{call}"))
        });
        assert_eq!(
            provider.get_active_directory().as_deref(),
            Some("workspace-0")
        );
        assert_eq!(
            provider.get_active_directory().as_deref(),
            Some("workspace-1")
        );
    }
}
