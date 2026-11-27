use jarwis_runtime::{discover_config_dir, Runtime, RuntimeError};
use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run(env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            jarwis_runtime::logging::event("ERROR", "runtime_failed", &error.to_string());
            ExitCode::FAILURE
        }
    }
}

fn run(mut args: impl Iterator<Item = String>) -> Result<(), RuntimeError> {
    match args.next().as_deref() {
        None | Some("--check-config") => {
            if args.next().is_some() {
                return Err(RuntimeError::InvalidArgument(
                    "unexpected extra argument".to_owned(),
                ));
            }
            let config_dir = discover_config_dir()?;
            let mut runtime = Runtime::initialize(config_dir)?;
            runtime.shutdown();
            Ok(())
        }
        Some("--help") | Some("-h") => {
            println!("Jarwis Rust runtime foundation\n\nUsage: jarwis-runtime [--check-config]\n");
            Ok(())
        }
        Some("--version") | Some("-V") => {
            println!("jarwis-runtime {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some(argument) => Err(RuntimeError::InvalidArgument(format!(
            "unknown argument: {argument}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unexpected_arguments() {
        let result = run(["--check-config", "extra"].into_iter().map(str::to_owned));
        assert!(result.is_err());
    }

    #[test]
    fn help_does_not_initialize_runtime() {
        let result = run(["--help"].into_iter().map(str::to_owned));
        assert!(result.is_ok());
    }
}
