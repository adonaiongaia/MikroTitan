//! In-memory syntax validation for agent file writes.
//!
//! The gate parses the proposed content before either the journal or the disk
//! sees it. Existing syntax errors are deliberately tolerated: a legacy file
//! can still be edited when the edit does not add new `ERROR` or `MISSING`
//! nodes. Unsupported extensions are passed through.

use std::path::Path;

use tree_sitter::{Language, Node, Parser};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum IssueKind {
    Error,
    Missing,
}

#[derive(Debug, Clone)]
struct SyntaxIssue {
    kind: IssueKind,
    line: usize,
    column: usize,
    label: String,
}

fn language_for_path(path: &Path) -> Option<Language> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())?;
    match extension.as_str() {
        "rs" => Some(tree_sitter_rust::LANGUAGE.into()),
        "ts" => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
        "tsx" => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        "js" | "jsx" => Some(tree_sitter_javascript::LANGUAGE.into()),
        "py" => Some(tree_sitter_python::LANGUAGE.into()),
        "json" => Some(tree_sitter_json::LANGUAGE.into()),
        _ => None,
    }
}

fn contains_error(node: Node<'_>) -> bool {
    let mut cursor = node.walk();
    let found = node
        .children(&mut cursor)
        .any(|child| child.is_error() || child.is_missing() || contains_error(child));
    found
}

fn collect_issues(node: Node<'_>, output: &mut Vec<SyntaxIssue>) {
    if node.is_error() {
        // A root ERROR often spans the whole file. Prefer its concrete
        // error/missing descendants; they have the useful line and column.
        if !contains_error(node) {
            // A broad, multi-line ERROR usually starts at line 1. Its end
            // points at the malformed tail (for example, a missing closing
            // brace), which is the actionable location. A one-line error uses
            // its start.
            let start = node.start_position();
            let position = if start.row != node.end_position().row {
                node.end_position()
            } else {
                start
            };
            output.push(SyntaxIssue {
                kind: IssueKind::Error,
                line: position.row + 1,
                column: position.column + 1,
                label: "ERROR".into(),
            });
        }
    } else if node.is_missing() {
        let position = node.start_position();
        output.push(SyntaxIssue {
            kind: IssueKind::Missing,
            line: position.row + 1,
            column: position.column + 1,
            label: format!("MISSING `{}`", node.kind()),
        });
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_issues(child, output);
    }
}

fn parse_issues(path: &Path, source: &str) -> Result<Vec<SyntaxIssue>, String> {
    let Some(language) = language_for_path(path) else {
        return Ok(Vec::new());
    };
    let mut parser = Parser::new();
    parser
        .set_language(&language)
        .map_err(|error| format!("The syntax gate could not load a grammar: {error}"))?;
    let tree = parser
        .parse(source, None)
        .ok_or_else(|| "The syntax gate could not parse the proposed content.".to_string())?;
    let mut issues = Vec::new();
    collect_issues(tree.root_node(), &mut issues);
    Ok(issues)
}

fn count_by_kind(issues: &[SyntaxIssue], kind: IssueKind) -> usize {
    issues.iter().filter(|issue| issue.kind == kind).count()
}

fn first_new_issue(original: &[SyntaxIssue], proposed: &[SyntaxIssue]) -> Option<SyntaxIssue> {
    let mut remaining = [0usize; 2];
    for kind in [IssueKind::Error, IssueKind::Missing] {
        let index = match kind {
            IssueKind::Error => 0,
            IssueKind::Missing => 1,
        };
        remaining[index] = count_by_kind(original, kind);
    }
    for issue in proposed {
        let index = match issue.kind {
            IssueKind::Error => 0,
            IssueKind::Missing => 1,
        };
        if remaining[index] > 0 {
            remaining[index] -= 1;
        } else {
            return Some(issue.clone());
        }
    }
    None
}

fn snippet(content: &str, line: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return "  (the proposed file is empty)".into();
    }
    let line = line.clamp(1, lines.len());
    let first = line.saturating_sub(1).max(1);
    let last = (line + 1).min(lines.len());
    let mut output = String::new();
    for number in first..=last {
        let marker = if number == line { ">" } else { " " };
        output.push_str(&format!(
            "{marker} {:>5} | {}",
            number,
            lines[number - 1]
        ));
        if number < last {
            output.push('\n');
        }
    }
    output
}

/// Reject only when the proposed content has more syntax errors than the
/// original content had. Counts are compared per node kind so a legacy error
/// can be moved or repaired by an edit without blocking the write; a new
/// error of either kind is still rejected.
///
/// The diagnostic is intentionally immediate and local: one line/column plus a
/// three-line excerpt, not a raw parser dump.
pub(crate) fn validate_file_syntax(
    path: &Path,
    original: Option<&str>,
    proposed: &str,
) -> Result<(), String> {
    if language_for_path(path).is_none() {
        return Ok(());
    }
    let proposed_issues = parse_issues(path, proposed)?;
    if proposed_issues.is_empty() {
        return Ok(());
    }
    let original_issues = match original {
        Some(original) => parse_issues(path, original)?,
        None => Vec::new(),
    };
    let Some(issue) = first_new_issue(&original_issues, &proposed_issues) else {
        return Ok(());
    };
    let label = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("file");
    Err(format!(
        "Syntax gate rejected this tool call before writing.\nFile: `{}`\nNew syntax error at line {}, column {}: {}.\n\n{}\n\nThe file and checkpoint were not changed. Fix the syntax error and retry.",
        label,
        issue.line,
        issue.column,
        issue.label,
        snippet(proposed, issue.line)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn path(name: &str) -> PathBuf {
        PathBuf::from(name)
    }

    #[test]
    fn rejects_a_new_rust_error_with_location_and_snippet() {
        let error = validate_file_syntax(
            &path("main.rs"),
            Some("fn main() {\n    println!(\"ok\");\n}\n"),
            "fn main() {\n    println!(\"oops\");\n",
        )
        .expect_err("the missing brace must be rejected");
        assert!(error.contains("line 2"), "{error}");
        assert!(error.contains("column"), "{error}");
        assert!(error.contains("ERROR"), "{error}");
        assert!(error.contains("println"), "{error}");
        assert!(error.contains("not be changed") || error.contains("not changed"), "{error}");
    }

    #[test]
    fn tolerates_preexisting_errors_when_the_edit_adds_none() {
        let original = "fn main( {\n    let value = 1;\n}\n";
        let proposed = "fn main( {\n    let value = 2;\n}\n";
        assert!(
            validate_file_syntax(&path("legacy.rs"), Some(original), proposed).is_ok(),
            "a targeted fix must not be blocked by the legacy error"
        );
    }

    #[test]
    fn rejects_a_new_error_even_when_the_file_already_had_one() {
        let original = "fn main( {\n    let value = 1;\n}\n";
        let proposed = "fn main( {\n    let value = ;\n}\nfn broken( {\n";
        let error = validate_file_syntax(&path("legacy.rs"), Some(original), proposed)
            .expect_err("another syntax error must be rejected");
        assert!(error.contains("Syntax gate"), "{error}");
    }

    #[test]
    fn unsupported_extensions_pass_through() {
        let broken = "this is not valid markdown {{{";
        assert!(validate_file_syntax(&path("notes.md"), None, broken).is_ok());
        assert!(validate_file_syntax(&path("config.toml"), None, "[[[").is_ok());
        assert!(validate_file_syntax(&path("data.yaml"), None, ":\n  - {").is_ok());
        assert!(validate_file_syntax(&path("README"), None, broken).is_ok());
    }

    #[test]
    fn validates_typescript_tsx_javascript_python_and_json() {
        assert!(validate_file_syntax(
            &path("app.ts"),
            None,
            "const value: number = 1;\n"
        )
        .is_ok());
        assert!(validate_file_syntax(
            &path("app.tsx"),
            None,
            "export const App = () => <div>ok</div>;\n"
        )
        .is_ok());
        assert!(validate_file_syntax(
            &path("app.js"),
            None,
            "const value = 1;\n"
        )
        .is_ok());
        assert!(validate_file_syntax(&path("app.py"), None, "def run():\n    return 1\n").is_ok());
        assert!(validate_file_syntax(&path("data.json"), None, "{\"ok\": true}\n").is_ok());

        assert!(validate_file_syntax(&path("data.json"), None, "{\"ok\": }\n").is_err());
        assert!(validate_file_syntax(&path("app.py"), None, "def run(:\n    pass\n").is_err());
    }
}
