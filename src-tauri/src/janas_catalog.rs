//! The Janas model list MikroTitan offers, and the `janas-get` bridge.
//!
//! The list is built in, so Models works without the CLI. When `janas-get` is
//! installed its ids are added too, and both lead to the same download path.
//! `repo` is the Hugging Face repository the id downloads from. For a `.jns`
//! entry it is the pre-converted repository; for a GGUF entry it holds the
//! quantizations to convert.

use std::process::Command;

use serde::Serialize;

/// One model the app can fetch.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    /// `general.architecture`: the engine decides with this.
    pub architecture: &'static str,
    /// `jns` ships converted, `gguf` must be converted here.
    pub format: &'static str,
    pub repo: &'static str,
    pub quant: &'static str,
    /// `in file`, `sidecar`, `separate repo`, `none` or `unknown`.
    pub mtp: &'static str,
    pub ram_gb: u32,
    pub notes: &'static str,
}

const fn entry(
    id: &'static str,
    name: &'static str,
    architecture: &'static str,
    format: &'static str,
    repo: &'static str,
    quant: &'static str,
    mtp: &'static str,
    ram_gb: u32,
    notes: &'static str,
) -> CatalogEntry {
    CatalogEntry {
        id,
        name,
        architecture,
        format,
        repo,
        quant,
        mtp,
        ram_gb,
        notes,
    }
}

pub const CATALOG: &[CatalogEntry] = &[
    entry(
        "qwen4-35b-a3b",
        "Qwen4-35B-A3B",
        "qwen4exp",
        "jns",
        "prabanta-dev/Qwen4-35B-A3B-JNS",
        "GSQ-RCO",
        "separate repo",
        24,
        "Tested here: 74 tok/s generation, 558 tok/s decode. Needs the separate MTP block for speculative decoding.",
    ),
    entry(
        "qwen4-35b-a3b-imatrix",
        "Qwen4-35B-A3B imatrix",
        "qwen4exp",
        "jns",
        "prabanta-dev/Qwen4-35B-A3B-JNS",
        "GSQ-RCO imatrix",
        "separate repo",
        24,
        "Converted from imatrix-calibrated weights with the same recipe. Compare against the default build.",
    ),
    entry(
        "qwen4-35b-a3b-lamq-14.7",
        "Qwen4-35B-A3B LAMQ 14.7 GB",
        "qwen4exp",
        "jns",
        "prabanta-dev/Qwen4-35B-A3B-LookAtMyQuant-JNS",
        "LAMQ",
        "separate repo",
        16,
        "LAMQ expert quantization, 14.7 GB of experts. Smallest Qwen4 file; needs the separate MTP block.",
    ),
    entry(
        "qwen4-35b-a3b-lamq-19.1",
        "Qwen4-35B-A3B LAMQ 19.1 GB",
        "qwen4exp",
        "jns",
        "prabanta-dev/Qwen4-35B-A3B-LookAtMyQuant-JNS",
        "LAMQ",
        "separate repo",
        32,
        "Higher-fidelity LAMQ experts. Pick it when memory allows; needs the separate MTP block.",
    ),
    entry(
        "qwen4-35b-a3b-gsq",
        "Qwen4-35B-A3B GSQ-RCO",
        "qwen4exp",
        "jns",
        "prabanta-dev/Qwen4-35B-A3B-GSQ-RCO-JNS",
        "GSQ-RCO",
        "sidecar",
        24,
        "GSQ-RCO build with its MTP block alongside. The GSQ badge marks the two-part forward pass.",
    ),
    entry(
        "bonsai-2-27b",
        "Ternary-Bonsai-2-27B",
        "qwen35",
        "jns",
        "prabanta-dev/Ternary-Bonsai-2-27B-JNS",
        "PTQ1_0",
        "separate repo",
        8,
        "Ternary weights in panels. Uses Qwen3.8-27B's MTP block from another repository; download it separately.",
    ),
    entry(
        "bonsai-2.5-27b",
        "Ternary-Bonsai-2.5-27B",
        "qwen35",
        "jns",
        "prabanta-dev/Ternary-Bonsai-2.5-27B-JNS",
        "PTQ1_0",
        "in file",
        8,
        "Ternary panels, with its MTP block inside the model file. Fastest low-bandwidth option.",
    ),
    entry(
        "inkling-2-mini",
        "Inkling-2-Mini",
        "inkling2_loop",
        "jns",
        "prabanta-dev/Inkling-2-Mini-JNS",
        "unknown",
        "unknown",
        6,
        "Loop architecture from Inkling. Check the repository for the exact quantization.",
    ),
    entry(
        "deepseek-v4-flash",
        "DeepSeek-V4-Flash",
        "deepseek4",
        "jns",
        "prabanta-dev/DeepSeek-V4-Flash-JNS",
        "unknown",
        "in file",
        24,
        "MoE with its MTP block inside the model. Use the --n-cpu-moe flag family when memory is tight.",
    ),
    entry(
        "nemotron-3.5-bolt-74b",
        "Nemotron 3.5 Bolt 74B",
        "nemotron_h_moe",
        "gguf",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
        "NVFP4",
        "unknown",
        24,
        "No official JNS. The per-quant NVFP4 MXFP4 parts are downloaded and converted here.",
    ),
    entry(
        "qwen3.8-flash-next",
        "Qwen3.8-Flash-Next",
        "qwen4exp",
        "gguf",
        "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        "GSQ-RCO",
        "separate repo",
        24,
        "No JNS in the org: the repo holds GGUF and a smaller MTP head. The head needs its own gguf2jns run.",
    ),
    entry(
        "qwen3.8-27b",
        "Qwen3.8-27B",
        "qwen35",
        "jns",
        "prabanta-dev/Qwen3.8-27B-JNS",
        "Q4_K_M",
        "in file",
        16,
        "Dense Qwen3.8 with its MTP block inside the file. Also the MTP source for Ternary-Bonsai-2.",
    ),
    entry(
        "qwen3.6-35b-a3b",
        "Qwen3.6-35B-A3B",
        "qwen35moe",
        "jns",
        "prabanta-dev/Qwen3.6-35B-A3B-JNS",
        "Q4_K_M",
        "in file",
        24,
        "The GGUF keeps the MTP block, so no sidecar is needed: the .jns carries it.",
    ),
    entry(
        "qwen3.5-9b",
        "Qwen3.5-9B",
        "qwen35",
        "jns",
        "prabanta-dev/Qwen3.5-9B-JNS",
        "Q4_K_M",
        "separate repo",
        16,
        "Dense Qwen3.5. GGUF files leave the MTP block out; use the published sidecar or hf2jns_mtp.",
    ),
    entry(
        "qwen3.5-2b",
        "Qwen3.5-2B",
        "qwen35",
        "jns",
        "prabanta-dev/Qwen3.5-2B-JNS",
        "Q4_K_M",
        "separate repo",
        4,
        "The smallest current Janas-LLM build. Needs its MTP block for speculative decoding.",
    ),
    entry(
        "qwen3-next-80b-a3b",
        "Qwen3-Next-80B-A3B",
        "qwen3next",
        "jns",
        "prabanta-dev/Qwen3-Next-80B-A3B-Instruct-JNS",
        "Q4_K_M",
        "separate repo",
        64,
        "Large MoE. Needs its separate MTP block; load with --n-cpu-moe if memory is short.",
    ),
    entry(
        "qwen3-coder-next",
        "Qwen3-Coder-Next",
        "qwen3next",
        "jns",
        "prabanta-dev/Qwen3-Coder-Next-JNS",
        "Q4_K_M",
        "separate repo",
        64,
        "Code-focused Next. Pair it with the matching MTP block for faster replies.",
    ),
    entry(
        "qwen3-coder-30b-a3b",
        "Qwen3-Coder-30B-A3B",
        "qwen3moe",
        "jns",
        "prabanta-dev/Qwen3-Coder-30B-A3B-Instruct-JNS",
        "Q4_K_M",
        "none",
        32,
        "Code MoE without an MTP block. Speculative decoding would need a separate draft model.",
    ),
    entry(
        "qwen3-30b-a3b",
        "Qwen3-30B-A3B",
        "qwen3moe",
        "jns",
        "prabanta-dev/Qwen3-30B-A3B-JNS",
        "Q4_K_M",
        "none",
        32,
        "Fast MoE, no MTP block. Good default when memory sits at 32 GB.",
    ),
    entry(
        "qwen3-4b",
        "Qwen3-4B",
        "qwen3",
        "jns",
        "prabanta-dev/Qwen3-4B-JNS",
        "Q4_K_M",
        "none",
        8,
        "Small dense model for laptops and quick tests.",
    ),
    entry(
        "qwen3-0.6b",
        "Qwen3-0.6B",
        "qwen3",
        "jns",
        "prabanta-dev/Qwen3-0.6B-JNS",
        "Q4_K_M",
        "none",
        2,
        "Tiny model for smoke tests of the engine and the API.",
    ),
    entry(
        "gemma-4-e2b",
        "Gemma 4 E2B",
        "gemma4",
        "jns",
        "prabanta-dev/gemma-4-E2B-it-JNS",
        "Q4_K_M",
        "sidecar",
        4,
        "Its MTP head is a separate GGUF; convert it once to gemma-4-e2b-mtp.jns.",
    ),
    entry(
        "gemma-4-e4b",
        "Gemma 4 E4B",
        "gemma4",
        "jns",
        "prabanta-dev/gemma-4-E4B-it-JNS",
        "Q4_K_M",
        "sidecar",
        8,
        "Its MTP head is a separate GGUF; convert it once to gemma-4-e4b-mtp.jns.",
    ),
    entry(
        "gemma-4-12b",
        "Gemma 4 12B",
        "gemma4",
        "jns",
        "prabanta-dev/gemma-4-12B-it-JNS",
        "Q4_K_M",
        "sidecar",
        16,
        "Dense Gemma 4 with a separate MTP head in the same repository.",
    ),
    entry(
        "gemma-4-26b-a4b",
        "Gemma 4 26B-A4B",
        "gemma4",
        "jns",
        "prabanta-dev/gemma-4-26B-A4B-it-JNS",
        "Q4_K_M",
        "sidecar",
        24,
        "MoE Gemma 4 with a separate MTP head in the same repository.",
    ),
];

/// The entry an id or a model name names, if the catalog has it. The lookup is
/// case-insensitive, and a unique substring is enough (`janas-get` users often
/// type `qwen4-35b`).
pub fn resolve(query: &str) -> Option<&'static CatalogEntry> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    if let Some(hit) = CATALOG
        .iter()
        .find(|entry| entry.id.eq_ignore_ascii_case(&needle))
    {
        return Some(hit);
    }
    CATALOG
        .iter()
        .find(|entry| entry.name.eq_ignore_ascii_case(&needle))
        .or_else(|| {
            let mut hits = CATALOG
                .iter()
                .filter(|entry| entry.name.to_ascii_lowercase().contains(&needle));
            match (hits.next(), hits.next()) {
                (Some(hit), None) => Some(hit),
                _ => None,
            }
        })
}

/// `janas-get list` prints one id per line, usually with a size and a name.
pub fn parse_list_output(text: &str) -> Vec<String> {
    let mut ids = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(first) = line.split_whitespace().next() else {
            continue;
        };
        if !first.chars().any(|ch| ch.is_ascii_digit()) {
            // Header rows such as "ID SIZE NAME".
            continue;
        }
        if !ids.iter().any(|seen| seen == first) {
            ids.push(first.to_string());
        }
    }
    ids
}

/// True when `janas-get` can list its models on this machine.
pub fn cli_models() -> (bool, Vec<String>, Option<String>) {
    let Some(binary) = crate::settings::resolve_binary("janas-get") else {
        return (false, Vec::new(), None);
    };
    match Command::new(&binary).arg("list").output() {
        Ok(output) if output.status.success() => {
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            (true, parse_list_output(&text), None)
        }
        Ok(output) => (
            true,
            Vec::new(),
            Some(format!("janas-get list exited with {}", output.status)),
        ),
        Err(err) => (
            true,
            Vec::new(),
            Some(format!("janas-get list failed: {err}")),
        ),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CatalogView {
    pub entries: Vec<CatalogEntry>,
    pub cli_installed: bool,
    pub cli_count: usize,
    pub cli_error: Option<String>,
}

/// The catalog plus a count of the extra ids the CLI knows.
pub fn view() -> CatalogView {
    let (cli_installed, cli_ids, cli_error) = cli_models();
    CatalogView {
        entries: CATALOG.to_vec(),
        cli_installed,
        cli_count: cli_ids.len(),
        cli_error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversion_plan;

    #[test]
    fn resolves_ids_and_unique_names() {
        assert_eq!(resolve("qwen4-35b-a3b").unwrap().architecture, "qwen4exp");
        assert_eq!(resolve("QWEN4-35B-A3B").unwrap().format, "jns");
        assert_eq!(resolve("Qwen3-4B").unwrap().id, "qwen3-4b");
        assert_eq!(resolve("bonsai-2.5-27b").unwrap().mtp, "in file");
        // An ambiguous substring resolves to nothing.
        assert!(resolve("qwen3").is_none());
        assert!(resolve("qwen4").is_none());
        assert!(resolve("").is_none());
        assert!(resolve("not-a-model").is_none());
    }

    #[test]
    fn every_catalog_architecture_is_accepted_by_the_engine() {
        for entry in CATALOG {
            assert!(
                conversion_plan::architecture_supported(entry.architecture),
                "{}: {}",
                entry.id,
                entry.architecture
            );
            assert!(!entry.repo.is_empty(), "{}", entry.id);
            if entry.format == "jns" {
                assert!(entry.repo.ends_with("-JNS"), "{}: {}", entry.id, entry.repo);
            }
        }
    }

    #[test]
    fn parsed_ids_are_unique_and_skip_headers() {
        let text = "ID SIZE NAME\nqwen4-35b-a3b 22.7G Qwen4\nqwen4-35b-a3b 22.7G Qwen4\ngemma-4-12b 8.1G Gemma\n\n# note\n";
        assert_eq!(
            parse_list_output(text),
            vec!["qwen4-35b-a3b".to_string(), "gemma-4-12b".to_string()]
        );
    }

    #[test]
    fn a_lookup_prefers_the_exact_id() {
        assert_eq!(resolve("qwen3-30b-a3b").unwrap().id, "qwen3-30b-a3b");
        assert_eq!(resolve("Qwen3.6-35B-A3B").unwrap().id, "qwen3.6-35b-a3b");
    }
}
