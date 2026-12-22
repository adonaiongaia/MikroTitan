//! Shell guard for Agent Mode command approvals.
//!
//! Classifies a shell command as irreversible (always confirm, even under
//! full auto and remembered rules) and detects commands that run a
//! destructive program so "always allow" never stores a rule for them. The
//! parser handles quoting, substitutions, ANSI-C escapes, pipelines,
//! here-strings, here-docs, common wrappers and Windows shells without
//! executing anything. Deeper nesting fails closed.

/// Return the reason a command must always be confirmed, if any.
pub(super) fn irreversible_command_text(command: &str) -> Option<&'static str> {
    irreversible_command_text_depth(command, 0)
}

fn irreversible_command_text_depth(command: &str, depth: usize) -> Option<&'static str> {
    // Fail closed: input nested deeper than the limit is not assumed safe.
    if depth > MAX_SHELL_DEPTH {
        return Some("nested shell commands are too deep to inspect safely");
    }
    let lower = command.to_ascii_lowercase();
    let (segments, substitutions) = shell_segments(&lower);
    for segment in &segments {
        if segment.piped {
            if let Some(reason) = piped_interpreter_reason(&segment.words) {
                return Some(reason);
            }
        }
        if let Some(reason) = irreversible_segment_reason(&segment.words, depth) {
            return Some(reason);
        }
    }
    for body in &substitutions {
        if let Some(reason) = irreversible_command_text_depth(body, depth + 1) {
            return Some(reason);
        }
    }
    for (header, body) in heredoc_inputs(&lower) {
        for segment in shell_segments(&header).0 {
            let words = effective_command_words(&segment.words);
            let Some(first) = words.first() else {
                continue;
            };
            let program = program_basename(first);
            let reason = if is_shell_program(program) {
                irreversible_command_text_depth(&body, depth + 1)
            } else if interpreter_kind(program).is_some() {
                irreversible_inline_code_reason(&body, depth + 1)
            } else {
                None
            };
            if let Some(reason) = reason {
                return Some(reason);
            }
        }
    }
    None
}

/// The name of a program, without a directory prefix, quotes or `.exe`.
fn program_basename(word: &str) -> &str {
    let trimmed = word.trim_matches(|c: char| matches!(c, '"' | '\''));
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed);
    base.strip_suffix(".exe").unwrap_or(base)
}

/// Programs whose purpose is to delete, overwrite or wipe files or devices.
/// They can still be approved once, but "always allow" never stores a rule
/// for them.
fn destructive_program_word(word: &str) -> bool {
    let base = program_basename(word);
    matches!(
        base,
        "rm" | "rmdir"
            | "unlink"
            | "shred"
            | "wipefs"
            | "dd"
            | "truncate"
            | "mv"
            | "chmod"
            | "chown"
            | "chgrp"
            | "kill"
            | "pkill"
            | "killall"
            | "rd"
            | "del"
            | "erase"
            | "remove-item"
            | "ri"
    ) || base.starts_with("mkfs")
}

/// Maximum nesting depth for shell substitutions, `-c` scripts and wrappers.
/// Deeper input fails closed: it is treated as irreversible and never
/// remembered, and the recursive scan stops instead of exhausting the stack.
const MAX_SHELL_DEPTH: usize = 6;
const FLOCK_OPTION_FLAGS: &[&str] = &["-w", "-E", "--timeout", "--conflict-exit-code"];
const ENV_VALUE_FLAGS: &[&str] = &["-u", "-C", "--unset", "--chdir"];

/// True when a command runs a destructive program directly, through a simple
/// wrapper, or inside a command substitution.
pub(super) fn command_runs_destructive_program(command: &str) -> bool {
    command_runs_destructive_program_depth(command, 0)
}

fn command_runs_destructive_program_depth(command: &str, depth: usize) -> bool {
    if depth > MAX_SHELL_DEPTH {
        return true;
    }
    let lower = command.to_ascii_lowercase();
    let (segments, substitutions) = shell_segments(&lower);
    for segment in &segments {
        let words = effective_command_words(&segment.words);
        let Some(first) = words.first() else {
            continue;
        };
        if destructive_program_word(first) {
            return true;
        }
        let program = program_basename(first);
        let args = &words[1..];
        if let Some(inner) = nested_shell_script(program, args) {
            if command_runs_destructive_program_depth(&inner, depth + 1) {
                return true;
            }
        }
        if let Some(kind) = interpreter_kind(program) {
            if let Some(code) = interpreter_input(kind, args) {
                if command_runs_destructive_program_depth(&code, depth + 1) {
                    return true;
                }
            }
        }
    }
    substitutions
        .iter()
        .any(|body| command_runs_destructive_program_depth(body, depth + 1))
}

struct ShellSegment {
    words: Vec<String>,
    /// True when the segment follows an unquoted single `|`.
    piped: bool,
}

fn push_shell_word(words: &mut Vec<String>, current: &mut String, in_token: &mut bool) {
    if *in_token {
        words.push(std::mem::take(current));
        *in_token = false;
    }
}

fn push_shell_segment(
    segments: &mut Vec<ShellSegment>,
    words: &mut Vec<String>,
    piped: &mut bool,
) {
    if !words.is_empty() {
        segments.push(ShellSegment {
            words: std::mem::take(words),
            piped: std::mem::replace(piped, false),
        });
    }
}

/// Split a shell command into simple-command segments of unquoted words and
/// collect the bodies of `$(...)` and backtick substitutions. Quoted
/// separators stay inside their word, backslash escapes are removed (`r\m`
/// becomes `rm`), and ANSI-C `$'...'` quoting is decoded so `$'\x72\x6d'`
/// becomes `rm`.
fn shell_segments(command: &str) -> (Vec<ShellSegment>, Vec<String>) {
    let chars: Vec<char> = command.chars().collect();
    let mut segments: Vec<ShellSegment> = Vec::new();
    let mut substitutions: Vec<String> = Vec::new();
    let mut words: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut pending_pipe = false;
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];
        match c {
            '\\' if i + 1 < chars.len() => {
                current.push(chars[i + 1]);
                in_token = true;
                i += 2;
            }
            '\'' => {
                in_token = true;
                i += 1;
                while i < chars.len() && chars[i] != '\'' {
                    current.push(chars[i]);
                    i += 1;
                }
                if i < chars.len() {
                    i += 1;
                }
            }
            '"' => {
                in_token = true;
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    let ch = chars[i];
                    if ch == '\\'
                        && i + 1 < chars.len()
                        && matches!(chars[i + 1], '"' | '\\' | '$' | '`')
                    {
                        current.push(chars[i + 1]);
                        i += 2;
                    } else if ch == '$' && i + 1 < chars.len() && chars[i + 1] == '(' {
                        let (body, next) = read_command_substitution(&chars, i + 2);
                        substitutions.push(body);
                        i = next;
                    } else if ch == '`' {
                        let (body, next) = read_backtick(&chars, i + 1);
                        substitutions.push(body);
                        i = next;
                    } else {
                        current.push(ch);
                        i += 1;
                    }
                }
                if i < chars.len() {
                    i += 1;
                }
            }
            '$' if i + 1 < chars.len() && chars[i + 1] == '\'' => {
                in_token = true;
                i += 2;
                while i < chars.len() && chars[i] != '\'' {
                    if chars[i] == '\\' && i + 1 < chars.len() {
                        let (decoded, next) = decode_ansi_c_escape(&chars, i);
                        // The command is lowercased before decoding, so a hex
                        // escape such as `\x52` can still produce uppercase.
                        current.push(decoded.to_ascii_lowercase());
                        i = next;
                    } else {
                        current.push(chars[i]);
                        i += 1;
                    }
                }
                if i < chars.len() {
                    i += 1;
                }
            }
            '$' if i + 1 < chars.len() && chars[i + 1] == '(' => {
                let (body, next) = read_command_substitution(&chars, i + 2);
                substitutions.push(body);
                i = next;
            }
            '`' => {
                let (body, next) = read_backtick(&chars, i + 1);
                substitutions.push(body);
                i = next;
            }
            '|' => {
                push_shell_word(&mut words, &mut current, &mut in_token);
                push_shell_segment(&mut segments, &mut words, &mut pending_pipe);
                // `||` is a logical OR, not a pipeline.
                let adjacent_pipe = chars.get(i + 1) == Some(&'|')
                    || (i > 0 && chars.get(i - 1) == Some(&'|'));
                pending_pipe = !adjacent_pipe;
                i += 1;
            }
            ';' | '&' | '\n' | '\r' | '(' | ')' => {
                push_shell_word(&mut words, &mut current, &mut in_token);
                push_shell_segment(&mut segments, &mut words, &mut pending_pipe);
                pending_pipe = false;
                i += 1;
            }
            c if c.is_whitespace() => {
                push_shell_word(&mut words, &mut current, &mut in_token);
                i += 1;
            }
            _ => {
                current.push(c);
                in_token = true;
                i += 1;
            }
        }
    }
    push_shell_word(&mut words, &mut current, &mut in_token);
    push_shell_segment(&mut segments, &mut words, &mut pending_pipe);
    (segments, substitutions)
}

fn read_command_substitution(chars: &[char], start: usize) -> (String, usize) {
    let mut depth = 1usize;
    let mut body = String::new();
    let mut quote: Option<char> = None;
    let mut i = start;
    while i < chars.len() {
        let c = chars[i];
        match quote {
            Some(q) => {
                if c == '\\' && q == '"' && i + 1 < chars.len() {
                    body.push(c);
                    body.push(chars[i + 1]);
                    i += 2;
                    continue;
                }
                if c == q {
                    quote = None;
                }
                body.push(c);
                i += 1;
            }
            None => {
                if c == '\'' || c == '"' {
                    quote = Some(c);
                    body.push(c);
                    i += 1;
                } else if c == '(' {
                    depth += 1;
                    body.push(c);
                    i += 1;
                } else if c == ')' {
                    depth -= 1;
                    if depth == 0 {
                        return (body, i + 1);
                    }
                    body.push(c);
                    i += 1;
                } else {
                    body.push(c);
                    i += 1;
                }
            }
        }
    }
    (body, i)
}

fn read_backtick(chars: &[char], start: usize) -> (String, usize) {
    let mut body = String::new();
    let mut i = start;
    while i < chars.len() && chars[i] != '`' {
        if chars[i] == '\\' && i + 1 < chars.len() {
            body.push(chars[i + 1]);
            i += 2;
        } else {
            body.push(chars[i]);
            i += 1;
        }
    }
    if i < chars.len() {
        i += 1;
    }
    (body, i)
}

fn decode_ansi_c_escape(chars: &[char], start: usize) -> (char, usize) {
    let Some(&next) = chars.get(start + 1) else {
        return ('\\', start + 1);
    };
    let simple = match next {
        'n' => Some('\n'),
        't' => Some('\t'),
        'r' => Some('\r'),
        '\\' => Some('\\'),
        '\'' => Some('\''),
        '"' => Some('"'),
        _ => None,
    };
    if let Some(decoded) = simple {
        return (decoded, start + 2);
    }
    // Octal escapes use up to three digits, for example `\162\155` = `rm`.
    if ('0'..='7').contains(&next) {
        let mut value = 0u32;
        let mut i = start + 1;
        let mut digits = 0;
        while i < chars.len() && digits < 3 {
            if let Some(digit) = chars[i].to_digit(8) {
                value = value * 8 + digit;
                i += 1;
                digits += 1;
            } else {
                break;
            }
        }
        return (char::from_u32(value).unwrap_or('\u{fffd}'), i);
    }
    if next == 'x' {
        let mut value = 0u32;
        let mut i = start + 2;
        let mut digits = 0;
        while i < chars.len() && digits < 2 {
            if let Some(digit) = chars[i].to_digit(16) {
                value = value * 16 + digit;
                i += 1;
                digits += 1;
            } else {
                break;
            }
        }
        if digits > 0 {
            return (char::from_u32(value).unwrap_or('\u{fffd}'), i);
        }
        return ('x', start + 2);
    }
    (next, start + 2)
}

fn is_env_assignment(word: &str) -> bool {
    match word.split_once('=') {
        Some((name, _)) => {
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
        }
        None => false,
    }
}

fn is_shell_flag(word: &str) -> bool {
    word.starts_with('-') && word != "-"
}

fn skip_shell_flags(words: &[String]) -> usize {
    let mut index = 0;
    while index < words.len() && is_shell_flag(&words[index]) {
        let was_end = words[index] == "--";
        index += 1;
        if was_end {
            break;
        }
    }
    index
}

fn skip_shell_options(words: &[String], with_value: &[&str]) -> usize {
    let mut index = 0;
    while index < words.len() {
        let word = &words[index];
        if word == "--" {
            index += 1;
            break;
        }
        if !is_shell_flag(word) {
            break;
        }
        let takes_value = with_value.contains(&word.as_str());
        index += 1;
        if takes_value && index < words.len() {
            index += 1;
        }
    }
    index
}

fn skip_env_arguments(words: &[String]) -> usize {
    let mut index = 0;
    while index < words.len() {
        let word = &words[index];
        if word == "--" {
            index += 1;
            break;
        }
        if ENV_VALUE_FLAGS.contains(&word.as_str()) {
            index += 1;
            if index < words.len() {
                index += 1;
            }
            continue;
        }
        if is_shell_flag(word) || is_env_assignment(word) {
            index += 1;
            continue;
        }
        break;
    }
    index
}

/// `env -S 'command args'` and `env --split-string=...` run a command held in
/// one argument. Return that text plus any trailing words so it can be
/// analyzed as its own shell command.
fn env_split_string(args: &[String]) -> Option<String> {
    let mut index = 0usize;
    while index < args.len() {
        let word = args[index].as_str();
        if word == "--" {
            return None;
        }
        // The command is lowercased before tokenizing, so `-S` arrives as
        // `-s`.
        let (value, consumed) = if word == "-s" || word == "--split-string" {
            (args.get(index + 1)?.clone(), 2)
        } else if let Some(rest) = word.strip_prefix("--split-string=") {
            (rest.to_string(), 1)
        } else if word.len() > 2 && word.starts_with("-s") {
            (word[2..].to_string(), 1)
        } else {
            if ENV_VALUE_FLAGS.contains(&word) {
                index += 2;
            } else if is_shell_flag(word) || is_env_assignment(word) {
                index += 1;
            } else {
                return None;
            }
            continue;
        };
        let mut command = value;
        for trailing in &args[index + consumed..] {
            command.push(' ');
            command.push_str(trailing);
        }
        return Some(command);
    }
    None
}

/// Return the slice starting at the program a segment actually runs, skipping
/// leading `KEY=value` assignments and simple wrappers such as `sudo`, `env`,
/// `timeout` and `xargs`.
fn effective_command_words(words: &[String]) -> &[String] {
    let mut slice = words;
    loop {
        let mut start = 0usize;
        while start < slice.len()
            && (is_env_assignment(&slice[start])
                || matches!(
                    slice[start].as_str(),
                    "!" | "{"
                        | "if"
                        | "elif"
                        | "else"
                        | "then"
                        | "fi"
                        | "while"
                        | "until"
                        | "for"
                        | "do"
                        | "done"
                        | "case"
                        | "esac"
                        | "select"
                ))
        {
            start += 1;
        }
        slice = &slice[start..];
        let Some(first) = slice.first() else {
            return slice;
        };
        let base = program_basename(first);
        let rest = &slice[1..];
        let advance = match base {
            "sudo" | "doas" => skip_shell_options(
                rest,
                &["-u", "-g", "-h", "-p", "-c", "-r", "-t", "-d", "-a", "-C"],
            ),
            "env" => {
                if env_split_string(rest).is_some() {
                    return slice;
                }
                skip_env_arguments(rest)
            }
            "busybox" | "toybox" => skip_shell_options(rest, &[]),
            "command" => {
                if rest.iter().any(|word| word == "-v" || word == "-V") {
                    return &[];
                }
                skip_shell_options(rest, &[])
            }
            "exec" => skip_shell_options(rest, &["-a"]),
            "nohup" | "setsid" | "time" | "caffeinate" | "unbuffer" | "stdbuf" => {
                skip_shell_flags(rest)
            }
            "nice" => skip_shell_options(rest, &["-n"]),
            "ionice" => skip_shell_options(rest, &["-c", "-n", "-p", "-P", "-u"]),
            "timeout" => {
                let mut count = skip_shell_options(rest, &["-s", "-k", "--signal", "--kill-after"]);
                if count < rest.len() {
                    count += 1;
                }
                count
            }
            "taskset" => {
                let mut count = skip_shell_options(rest, &["-p"]);
                if count < rest.len() {
                    count += 1;
                }
                count
            }
            "chrt" => {
                let mut count = skip_shell_options(rest, &["-p"]);
                if count < rest.len() {
                    count += 1;
                }
                count
            }
            "strace" | "ltrace" => {
                skip_shell_options(rest, &["-o", "-p", "-s", "-e", "-u", "-a"])
            }
            "flock" => {
                let count = skip_shell_options(rest, FLOCK_OPTION_FLAGS);
                if count < rest.len() && matches!(rest[count].as_str(), "-c" | "--command") {
                    return slice;
                }
                let count = if count < rest.len() { count + 1 } else { count };
                if count < rest.len() && matches!(rest[count].as_str(), "-c" | "--command") {
                    return slice;
                }
                count
            }
            "xargs" => {
                let count = skip_shell_options(
                    rest,
                    &[
                        "-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s", "--arg-file",
                        "--delimiter", "--eof", "--replace", "--max-lines", "--max-args",
                        "--max-procs", "--max-chars",
                    ],
                );
                slice = &rest[count..];
                continue;
            }
            _ => return slice,
        };
        let consumed = 1 + advance.min(rest.len());
        slice = &slice[consumed..];
        if slice.is_empty() {
            return slice;
        }
    }
}

fn irreversible_segment_reason(segment: &[String], depth: usize) -> Option<&'static str> {
    let words = effective_command_words(segment);
    let Some(first) = words.first() else {
        return None;
    };
    let program = program_basename(first);
    let args = &words[1..];
    match program {
        "git" => return git_irreversible_reason(args),
        "npm" | "yarn" | "pnpm" | "bun" | "cargo" | "poetry" => {
            if first_subcommand(args) == Some("publish") {
                return Some(
                    "publishing a package or image is externally visible and hard to undo",
                );
            }
        }
        "gem" | "docker" => {
            if args.iter().any(|word| word == "push") {
                return Some(
                    "publishing a package or image is externally visible and hard to undo",
                );
            }
        }
        "twine" => {
            if args.iter().any(|word| word == "upload") {
                return Some(
                    "publishing a package or image is externally visible and hard to undo",
                );
            }
        }
        "dotnet" => {
            if args.iter().any(|word| word == "nuget") && args.iter().any(|word| word == "push") {
                return Some(
                    "publishing a NuGet package is externally visible and hard to undo",
                );
            }
        }
        "rm" => return rm_irreversible_reason(args),
        "rd" | "rmdir" => {
            if args.iter().any(|word| has_windows_slash_flag(word, "s")) {
                return Some("rd /s permanently deletes a folder tree");
            }
        }
        "del" | "erase" => {
            if args.iter().any(|word| has_windows_slash_flag(word, "sfq")) {
                return Some(
                    "del with force, quiet or recursive switches permanently deletes files",
                );
            }
        }
        "remove-item" | "ri" => {
            if powershell_remove_item_forced(args) {
                return Some("Remove-Item with recursive or force flags permanently deletes files");
            }
        }
        "powershell" | "pwsh" => {
            if args.iter().any(|word| powershell_encoded_command(word)) {
                return Some("PowerShell encoded commands cannot be inspected safely");
            }
        }
        "find" => return find_irreversible_reason(args, depth),
        "dd" => {
            if args.iter().any(|word| word.starts_with("of=/dev/")) {
                return Some("dd writing to a device overwrites its contents without confirmation");
            }
        }
        "shred" | "wipefs" | "sgdisk" => {
            return Some("this tool erases a disk or its contents");
        }
        _ if program.starts_with("mkfs") => {
            return Some("formatting a filesystem erases the target device");
        }
        _ => {}
    }

    if let Some(script) = nested_shell_script(program, args) {
        if let Some(reason) = irreversible_command_text_depth(&script, depth + 1) {
            return Some(reason);
        }
    }
    if let Some(kind) = interpreter_kind(program) {
        if let Some(code) = interpreter_input(kind, args) {
            if let Some(reason) = irreversible_inline_code_reason(&code, depth + 1) {
                return Some(reason);
            }
        }
    }
    None
}

fn git_irreversible_reason(args: &[String]) -> Option<&'static str> {
    if args.iter().any(|word| word == "reset") && args.iter().any(|word| word == "--hard") {
        return Some("git reset --hard discards uncommitted work");
    }
    if args.iter().any(|word| word == "push")
        && args.iter().any(|word| {
            word == "--force"
                || word.starts_with("--force-with-lease")
                || word.starts_with('+')
                || word == "--delete"
                || word.starts_with(':')
                || word == "--mirror"
                || (word.starts_with('-')
                    && !word.starts_with("--")
                    && word[1..].contains('f'))
        })
    {
        return Some("force-pushing rewrites remote history");
    }
    if args.iter().any(|word| word == "clean")
        && args.iter().any(|word| {
            word == "--force"
                || (word.starts_with('-') && !word.starts_with("--") && word.contains('f'))
        })
    {
        return Some("git clean -f permanently deletes untracked files");
    }
    None
}

fn rm_irreversible_reason(args: &[String]) -> Option<&'static str> {
    let mut recursive = false;
    let mut force = false;
    let mut options_done = false;
    // GNU rm accepts flags after operands, so scan every option word.
    for word in args {
        if options_done {
            continue;
        }
        if word == "--" {
            options_done = true;
            continue;
        }
        if let Some(long) = word.strip_prefix("--") {
            match long {
                "recursive" => recursive = true,
                "force" => force = true,
                "no-preserve-root" => {
                    return Some("rm --no-preserve-root permanently deletes files");
                }
                _ => {}
            }
        } else if let Some(short) = word.strip_prefix('-') {
            if short.is_empty() {
                continue;
            }
            if short.contains('r') || short.contains('R') {
                recursive = true;
            }
            if short.contains('f') {
                force = true;
            }
        }
    }
    if recursive && force {
        return Some("rm -rf permanently deletes files");
    }
    None
}

/// True for a Windows-style `/x` switch that contains one of `letters`.
fn has_windows_slash_flag(word: &str, letters: &str) -> bool {
    let Some(rest) = word.strip_prefix('/') else {
        return false;
    };
    !rest.is_empty() && rest.chars().any(|c| letters.contains(c))
}

/// True for `Remove-Item` / `ri` with a recursive or force switch, including
/// the usual PowerShell abbreviations.
fn powershell_remove_item_forced(args: &[String]) -> bool {
    args.iter().any(|word| {
        let Some(flag) = word.strip_prefix('-') else {
            return false;
        };
        flag.starts_with("recurse")
            || flag == "r"
            || flag == "rec"
            || flag.starts_with("force")
            || flag == "fo"
    })
}

/// Extract the script text passed to `cmd /c`, `powershell -Command` and
/// their siblings. The rest of the words are joined so the script can be
/// analyzed as its own shell command.
fn windows_shell_command_script(args: &[String], triggers: &[&str]) -> Option<String> {
    let position = args.iter().position(|word| {
        let word = word.as_str();
        triggers.iter().any(|trigger| {
            let trigger = *trigger;
            word == trigger
                || (trigger.starts_with('-')
                    && word.starts_with(trigger)
                    && word.len() > trigger.len())
        })
    })?;
    let rest = &args[position + 1..];
    if rest.is_empty() {
        return None;
    }
    Some(rest.join(" "))
}

fn find_irreversible_reason(args: &[String], depth: usize) -> Option<&'static str> {
    if args.iter().any(|word| word == "-delete") {
        return Some("find -delete permanently deletes files");
    }
    let mut index = 0usize;
    while index < args.len() {
        if matches!(
            args[index].as_str(),
            "-exec" | "-execdir" | "-ok" | "-okdir"
        ) {
            let mut end = index + 1;
            while end < args.len() && args[end] != ";" && args[end] != "+" {
                end += 1;
            }
            if let Some(reason) = irreversible_segment_reason(&args[index + 1..end], depth + 1) {
                return Some(reason);
            }
            index = end + 1;
            continue;
        }
        index += 1;
    }
    None
}

fn shell_c_flag_script(args: &[String]) -> Option<String> {
    let mut index = 0usize;
    while index < args.len() {
        let word = args[index].as_str();
        if word == "--" {
            break;
        }
        let short_with_c = word.starts_with('-')
            && !word.starts_with("--")
            && word[1..].contains('c');
        if word == "-c" || word == "--command" || short_with_c {
            return args.get(index + 1).cloned();
        }
        index += 1;
    }
    None
}

fn is_shell_program(program: &str) -> bool {
    matches!(
        program,
        "sh" | "bash" | "zsh" | "dash" | "ksh" | "mksh" | "ash" | "fish"
    )
}

/// Map interpreter names, including version-suffixed ones such as `python3.12`
/// or `lua5.4`, to a family used for flag and marker checks.
fn interpreter_kind(program: &str) -> Option<&'static str> {
    let base = program.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    match base {
        "python" | "pypy" => Some("python"),
        "node" | "nodejs" => Some("node"),
        "bun" => Some("bun"),
        "deno" => Some("deno"),
        "perl" => Some("perl"),
        "ruby" => Some("ruby"),
        "php" => Some("php"),
        "lua" => Some("lua"),
        _ => None,
    }
}

fn interpreter_input(kind: &str, args: &[String]) -> Option<String> {
    here_string(args).or_else(|| interpreter_inline_code(kind, args))
}

/// Return a shell command line that the given program takes as an argument
/// (`sh -c`, `eval`, `watch`, `env -S`, `flock -c`, `cmd /c`, ...).
fn nested_shell_script(program: &str, args: &[String]) -> Option<String> {
    if is_shell_program(program) {
        return shell_c_flag_script(args).or_else(|| here_string(args));
    }
    match program {
        "eval" | "iex" | "invoke-expression" => (!args.is_empty()).then(|| args.join(" ")),
        "watch" => {
            let count = skip_shell_options(args, &["-n", "--interval"]);
            (!args[count..].is_empty()).then(|| args[count..].join(" "))
        }
        "env" => env_split_string(args),
        "cmd" => windows_shell_command_script(args, &["/c", "/k"]),
        "powershell" | "pwsh" => windows_shell_command_script(args, &["-command", "-c"]),
        "su" | "runuser" | "script" => flag_value(args, &["-c", "--command"]),
        "flock" => {
            let mut count = skip_shell_options(args, FLOCK_OPTION_FLAGS);
            if count < args.len() && !matches!(args[count].as_str(), "-c" | "--command") {
                count += 1; // lock file operand
            }
            if matches!(
                args.get(count).map(String::as_str),
                Some("-c") | Some("--command")
            ) {
                args.get(count + 1).cloned()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn flag_value(args: &[String], flags: &[&str]) -> Option<String> {
    let position = args.iter().position(|word| flags.contains(&word.as_str()))?;
    args.get(position + 1).cloned()
}

/// Return the word after a `<<<` here-string redirection (`bash <<< 'cmd'`).
fn here_string(args: &[String]) -> Option<String> {
    let mut index = 0usize;
    while index < args.len() {
        let word = args[index].as_str();
        if word == "<<<" {
            return args.get(index + 1).cloned();
        }
        if let Some(rest) = word.strip_prefix("<<<") {
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
        index += 1;
    }
    None
}

/// True when an interpreter with these arguments reads its program from
/// standard input: only flags or `-` were given, with no script file or inline
/// code operand.
fn script_from_stdin(args: &[String]) -> bool {
    let mut index = 0usize;
    while index < args.len() {
        let word = args[index].as_str();
        if word == "--" {
            return args[index + 1..].is_empty();
        }
        if word == "-" || word.starts_with('-') {
            index += 1;
            continue;
        }
        return false;
    }
    true
}

/// Flag a pipeline whose receiver executes the piped text as a program.
fn piped_interpreter_reason(words: &[String]) -> Option<&'static str> {
    let words = effective_command_words(words);
    let first = words.first()?;
    let program = program_basename(first);
    let args = &words[1..];
    let executes_stdin = if is_shell_program(program) || interpreter_kind(program).is_some() {
        script_from_stdin(args)
    } else {
        matches!(program, "iex" | "invoke-expression")
    };
    executes_stdin.then_some("piping a program into an interpreter executes unreviewed code")
}

fn powershell_encoded_command(word: &str) -> bool {
    let Some(flag) = word.strip_prefix('-') else {
        return false;
    };
    !flag.is_empty() && "encodedcommand".starts_with(flag)
}

/// The subcommand of a package manager, skipping leading options (and values
/// of common value-taking options), so `npm test -- publish` is not confused
/// with `npm publish`.
fn first_subcommand(args: &[String]) -> Option<&str> {
    const VALUE_FLAGS: &[&str] = &[
        "-c",
        "-w",
        "-z",
        "--prefix",
        "--workspace",
        "--cwd",
        "--dir",
        "--filter",
        "--userconfig",
        "--cache",
        "--registry",
        "--loglevel",
        "--manifest-path",
        "--config",
        "--color",
        "--target-dir",
    ];
    let mut index = 0usize;
    while index < args.len() {
        let word = args[index].as_str();
        if word == "--" {
            return None;
        }
        if word.starts_with('-') || word.starts_with('+') {
            if VALUE_FLAGS.contains(&word) {
                index += 2;
            } else {
                index += 1;
            }
            continue;
        }
        return Some(word);
    }
    None
}

/// Find here-document openers (`<<EOF`, `<<'EOF'`, `<<-EOF`) and return each
/// header line with its body. `<<<` here-strings are handled separately.
fn heredoc_delimiter(line: &str) -> Option<String> {
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0usize;
    while i + 1 < chars.len() {
        if chars[i] == '<' && chars[i + 1] == '<' {
            if chars.get(i + 2) == Some(&'<') {
                i += 3;
                continue;
            }
            let mut j = i + 2;
            if chars.get(j) == Some(&'-') {
                j += 1;
            }
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let mut delimiter = String::new();
            while j < chars.len()
                && !chars[j].is_whitespace()
                && !matches!(chars[j], ';' | '|' | '&' | '<' | '>' | '(' | ')')
            {
                if !matches!(chars[j], '\'' | '"' | '\\') {
                    delimiter.push(chars[j]);
                }
                j += 1;
            }
            if !delimiter.is_empty() {
                return Some(delimiter);
            }
            i = j;
            continue;
        }
        i += 1;
    }
    None
}

fn heredoc_inputs(command: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = command.lines().collect();
    let mut inputs = Vec::new();
    let mut index = 0usize;
    while index < lines.len() {
        if let Some(delimiter) = heredoc_delimiter(lines[index]) {
            let mut body = Vec::new();
            let mut end = index + 1;
            while end < lines.len() && lines[end].trim() != delimiter {
                body.push(lines[end]);
                end += 1;
            }
            if end < lines.len() && !body.is_empty() {
                inputs.push((lines[index].to_string(), body.join("\n")));
                index = end + 1;
                continue;
            }
        }
        index += 1;
    }
    inputs
}

fn interpreter_inline_code(kind: &str, args: &[String]) -> Option<String> {
    if kind == "deno" {
        return match args.first().map(String::as_str) {
            Some("eval") => args.get(1).cloned(),
            _ => None,
        };
    }
    let flags: &[&str] = match kind {
        "python" | "php" => &["-c", "-r"],
        "node" | "bun" | "perl" | "ruby" | "lua" => &["-e", "--eval", "-p", "--print"],
        _ => return None,
    };
    let mut index = 0usize;
    while index < args.len() {
        let word = args[index].as_str();
        if word == "--" {
            return None;
        }
        if flags.contains(&word) {
            return args.get(index + 1).cloned();
        }
        for flag in flags {
            if let Some(rest) = word.strip_prefix(flag) {
                if flag.starts_with("--") {
                    if let Some(code) = rest.strip_prefix('=') {
                        return Some(code.to_string());
                    }
                } else if !rest.is_empty() {
                    return Some(rest.to_string());
                }
            }
        }
        index += 1;
    }
    None
}

fn irreversible_inline_code_reason(code: &str, depth: usize) -> Option<&'static str> {
    if let Some(reason) = irreversible_command_text_depth(code, depth) {
        return Some(reason);
    }
    let lower = code.to_ascii_lowercase();
    const MARKERS: &[&str] = &[
        "rmtree",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.system",
        "os.popen",
        "subprocess.",
        "shutil.move",
        ".unlink(",
        "unlinksync",
        "rmdirsync",
        "rmsync",
        "fs.rm",
        "child_process",
        "execsync",
        "spawnsync",
        "fileutils.rm",
        "file.delete",
        "files.delete",
        "system(",
    ];
    if MARKERS.iter().any(|marker| lower.contains(marker)) {
        return Some("inline interpreter code can delete or change files without review");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_irreversible_and_destructive_commands() {
        assert!(irreversible_command_text("rm -rf build").is_some());
        assert!(irreversible_command_text("(rm -rf build)").is_some());
        assert!(irreversible_command_text("echo 'rm -rf build' | bash").is_some());
        assert!(irreversible_command_text("man curl | grep sh").is_none());
        assert!(command_runs_destructive_program("rm notes.txt"));
        assert!(command_runs_destructive_program("sudo mv a b"));
        assert!(!command_runs_destructive_program("npm test"));
    }

    #[test]
    fn deep_nesting_fails_closed() {
        let mut nested = "rm -rf build".to_string();
        for _ in 0..12 {
            nested = format!("$({nested})");
        }
        assert!(command_runs_destructive_program(&nested));
        assert!(irreversible_command_text(&nested).is_some());
    }
}
