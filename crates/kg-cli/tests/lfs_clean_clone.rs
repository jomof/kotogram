#![forbid(unsafe_code)]

//! Local pure-Rust verification harness for `R10-LFS-01..03` (`row10_lfs_clean_clone`,
//! `rubric_points: 0`).
//!
//! Exercises real `git` + `git-lfs` strictly against an isolated local bare `file://`
//! repository under `/tmp/` (`kg-tempdir`) using an unratified starter pack compiled via
//! `kg corpus build-pack --allow-unratified`. Never pushes to any network remote, never
//! edits the real repository's `data/` or `.gitattributes`, and never writes or tracks
//! any `.redb` file in any Git repository.
//!
//! Honest rubric posture: passing this local harness does NOT certify `row10_lfs_clean_clone`
//! on `main`; that subgate remains `blocked_env_or_surface` (hard cap `<= 99`,
//! `lfs_clean_clone_unverified`) until a real ratified `data/corpus.db` snapshot is
//! committed to the repository and clean-clone verified.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kg_contracts::sha256_hex;
use serde_json::Value;
use tempfile::TempDir;

const RESTRICTED_CORPORA_TOKENS: &[&str] = &["jmdict", "bccwj", "cejc", "jawiki"];

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn run_kg(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .args(args)
        .env("NO_COLOR", "1")
        .env("TERM", "dumb")
        .env_remove("CLICOLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("FORCE_COLOR")
        .env_remove("RUST_BACKTRACE")
        .env_remove("RUST_LIB_BACKTRACE")
        .output()
        .expect("execute kg binary")
}

fn run_real_git(args: &[&str]) -> Output {
    Command::new("git")
        .arg("-C")
        .arg(repo_root())
        .args(args)
        .output()
        .expect("execute git against repository root")
}

fn run_isolated_git(isolated_home: &Path, extra_env: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new("git");
    cmd.env("HOME", isolated_home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env_remove("GIT_CONFIG_GLOBAL")
        .env_remove("GIT_CONFIG_COUNT")
        .env_remove("GIT_CONFIG_PARAMETERS")
        .env_remove("GIT_LFS_SKIP_SMUDGE")
        .args(args);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().expect("execute isolated git command")
}

fn assert_git_ok(out: &Output, label: &str) -> String {
    assert!(
        out.status.success(),
        "{label} failed (status {:?})\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout.clone())
        .unwrap_or_else(|e| panic!("{label}: stdout was not valid UTF-8: {e}"))
}

fn expected_lfs_pointer(sha256: &str, size: usize) -> String {
    format!("version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {size}\n")
}

fn assert_no_redb_or_restricted_paths(lines: &[&str], label: &str) {
    for line in lines {
        let lower = line.to_ascii_lowercase();
        assert!(
            !lower.contains(".redb"),
            "{label}: forbidden .redb path detected: {line}"
        );
        for token in RESTRICTED_CORPORA_TOKENS {
            assert!(
                !lower.contains(token),
                "{label}: forbidden restricted corpus payload `{token}` detected: {line}"
            );
        }
    }
}

fn assert_check_preview_passes(pack_path: &Path, expected_sha256: &str, expected_items: u64) {
    let out = run_kg(&[
        "play",
        "--check-preview",
        pack_path.to_str().expect("UTF-8 pack path"),
        "--json",
    ]);
    assert!(
        out.status.success(),
        "kg play --check-preview failed on {}: {}",
        pack_path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "unexpected stderr from kg play --check-preview: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value =
        serde_json::from_slice(&out.stdout).expect("parse kg play --check-preview JSON");
    assert_eq!(report["ok"], true);
    assert_eq!(report["schema"], "kotogram-dev-preview/v1");
    assert_eq!(report["items"], expected_items);
    assert_eq!(report["rubric_points"], 0);
    assert_eq!(report["sha256"], expected_sha256);
}

#[test]
fn r10_lfs_01_git_lfs_installed_and_gitattributes_tracks_corpus_db() {
    let lfs_via_git = Command::new("git")
        .args(["lfs", "version"])
        .output()
        .expect("execute `git lfs version`");
    let version_text = assert_git_ok(&lfs_via_git, "git lfs version");
    assert!(
        version_text.starts_with("git-lfs/3."),
        "expected git-lfs/3.x on PATH, got: {version_text:?}"
    );

    let lfs_direct = Command::new("git-lfs")
        .arg("version")
        .output()
        .expect("execute `git-lfs version`");
    let direct_text = assert_git_ok(&lfs_direct, "git-lfs version");
    assert_eq!(
        direct_text, version_text,
        "`git lfs version` and `git-lfs version` must resolve to the same binary"
    );

    let gitattributes_path = repo_root().join(".gitattributes");
    let gitattributes =
        fs::read_to_string(&gitattributes_path).expect("read repository .gitattributes");
    for expected_rule in [
        "data/corpus.db filter=lfs diff=lfs merge=lfs -text",
        "prior/data/corpus.db filter=lfs diff=lfs merge=lfs -text",
    ] {
        assert!(
            gitattributes
                .lines()
                .any(|line| line.trim() == expected_rule),
            "expected `{expected_rule}` in .gitattributes, got:\n{gitattributes}"
        );
    }

    for target_path in ["data/corpus.db", "prior/data/corpus.db"] {
        let attr_out = run_real_git(&["check-attr", "filter", "diff", "merge", "--", target_path]);
        let attr_text = assert_git_ok(&attr_out, &format!("git check-attr {target_path}"));
        let lines: Vec<&str> = attr_text.lines().map(str::trim).collect();
        assert_eq!(
            lines,
            vec![
                format!("{target_path}: filter: lfs"),
                format!("{target_path}: diff: lfs"),
                format!("{target_path}: merge: lfs"),
            ],
            "unexpected git attributes for {target_path}"
        );
    }

    let audit_out = run_kg(&[
        "audit",
        "--repo-root",
        repo_root().to_str().expect("UTF-8 repo root"),
        "--format",
        "text",
    ]);
    assert!(
        audit_out.status.success(),
        "kg audit --format text failed: {}",
        String::from_utf8_lossy(&audit_out.stderr)
    );
    let audit_text = String::from_utf8(audit_out.stdout).expect("kg audit stdout UTF-8");
    assert!(
        audit_text.contains("data/corpus.db git filter attr : data/corpus.db: filter: lfs"),
        "kg audit missing LFS filter diagnostic:\n{audit_text}"
    );
    assert!(
        audit_text.contains("git-lfs binary on PATH         : true"),
        "kg audit must detect git-lfs on PATH:\n{audit_text}"
    );
    assert!(
        audit_text.contains("tracked *.redb files           : 0"),
        "kg audit must confirm zero tracked *.redb files:\n{audit_text}"
    );
}

#[test]
fn r10_lfs_02_local_bare_repo_clean_clone_materializes_starter_snapshot_sha256_parity() {
    let tmp = TempDir::new().expect("create /tmp tempdir via kg-tempdir");
    assert!(
        tmp.path().starts_with(std::env::temp_dir()),
        "tempdir must stay strictly inside OS temp dir: {}",
        tmp.path().display()
    );

    let isolated_home = tmp.path().join("home");
    let origin_dir = tmp.path().join("origin.git");
    let work_dir = tmp.path().join("work");
    let staged_dir = tmp.path().join("staged");
    let clean_clone_dir = tmp.path().join("clean-clone");
    let lazy_clone_dir = tmp.path().join("clean-clone-lazy");
    fs::create_dir_all(&isolated_home).expect("create isolated HOME");

    // Initialize an isolated test gitconfig inside `/tmp` so host `~/.gitconfig` is
    // untouched. Setting `safe.bareRepository = all` strictly within this test HOME is
    // required when system gitconfig sets `safe.bareRepository = explicit`, because
    // `git-lfs`'s `lfs-standalone-file` worker spawns `git rev-parse --git-dir` inside
    // our local `/tmp/.../origin.git` bare repo while stripping `GIT_CONFIG_*` env vars.
    assert_git_ok(
        &run_isolated_git(&isolated_home, &[], &["lfs", "install", "--skip-repo"]),
        "isolated git lfs install --skip-repo",
    );
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["config", "--global", "safe.bareRepository", "all"],
        ),
        "isolated safe.bareRepository=all",
    );

    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &[
                "init",
                "--bare",
                "-q",
                "-b",
                "main",
                origin_dir.to_str().expect("UTF-8 origin path"),
            ],
        ),
        "git init --bare origin.git",
    );
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &[
                "init",
                "-q",
                "-b",
                "main",
                work_dir.to_str().expect("UTF-8 work path"),
            ],
        ),
        "git init work",
    );

    let work_arg = work_dir.to_str().expect("UTF-8 work path");
    fs::copy(
        repo_root().join(".gitattributes"),
        work_dir.join(".gitattributes"),
    )
    .expect("copy repository .gitattributes into temp work repo");

    for (key, val) in [
        ("user.name", "Kotogram LFS Test"),
        ("user.email", "lfs-test@example.invalid"),
        ("commit.gpgsign", "false"),
    ] {
        assert_git_ok(
            &run_isolated_git(&isolated_home, &[], &["-C", work_arg, "config", key, val]),
            &format!("git config {key}"),
        );
    }
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", work_arg, "lfs", "install", "--local"],
        ),
        "git lfs install --local",
    );

    // Compile the deterministic unratified starter snapshot (0 rubric points, zero licensed
    // third-party corpora, zero `.redb`) directly to `<work>/data/corpus.db`.
    let starter_dst = staged_dir.join("starter");
    fs::create_dir_all(&starter_dst).expect("create temp starter staged dir");
    fs::copy(
        repo_root().join("data/staged/starter/content.json"),
        starter_dst.join("content.json"),
    )
    .expect("copy starter staged content.json");

    let work_corpus_db = work_dir.join("data/corpus.db");
    let build_out = run_kg(&[
        "corpus",
        "build-pack",
        "--staged-dir",
        staged_dir.to_str().expect("UTF-8 staged path"),
        "--out",
        work_corpus_db.to_str().expect("UTF-8 corpus.db path"),
        "--allow-unratified",
        "--edition-id",
        "unratified",
    ]);
    assert!(
        build_out.status.success(),
        "kg corpus build-pack failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    assert!(
        build_out.stderr.is_empty(),
        "unexpected stderr from kg corpus build-pack: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_summary: Value =
        serde_json::from_slice(&build_out.stdout).expect("parse build-pack summary JSON");
    assert_eq!(build_summary["schema"], "kotogram-dev-preview/v1");
    assert_eq!(build_summary["edition_id"], "unratified");
    assert_eq!(build_summary["rubric_eligible"], false);
    assert_eq!(build_summary["pack_count"], 1);
    assert_eq!(build_summary["false_nm_completions"], 0);
    let item_count = build_summary["item_count"]
        .as_u64()
        .expect("item_count u64");
    assert!(item_count > 0, "starter snapshot must contain items");

    let original_bytes = fs::read(&work_corpus_db).expect("read compiled starter corpus.db");
    let original_size = original_bytes.len();
    let original_sha256 = sha256_hex(&original_bytes);
    assert!(
        original_size > 1024,
        "compiled starter snapshot should be larger than a pointer: {original_size} bytes"
    );
    assert_eq!(
        build_summary["pack_sha256"].as_str(),
        Some(original_sha256.as_str()),
        "build-pack summary SHA-256 must match written data/corpus.db"
    );

    let parsed_pack: Value =
        serde_json::from_slice(&original_bytes).expect("parse compiled starter snapshot JSON");
    assert_eq!(parsed_pack["schema"], "kotogram-dev-preview/v1");
    assert_eq!(parsed_pack["edition_id"], "unratified");
    assert_eq!(parsed_pack["rubric_eligible"], false);
    assert_eq!(parsed_pack["rubric_points"], 0);

    // Stage, commit, and push strictly to the local `/tmp/.../origin.git` bare repository.
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", work_arg, "add", ".gitattributes", "data/corpus.db"],
        ),
        "git add .gitattributes data/corpus.db",
    );
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &[
                "-C",
                work_arg,
                "commit",
                "-q",
                "-m",
                "Add unratified starter corpus.db via local LFS test",
            ],
        ),
        "git commit starter corpus.db",
    );

    let origin_url = format!("file://{}", origin_dir.to_str().expect("UTF-8 origin path"));
    assert!(
        origin_url.starts_with("file:///"),
        "origin URL must be strictly local file://, got: {origin_url}"
    );
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", work_arg, "remote", "add", "origin", &origin_url],
        ),
        "git remote add origin file://...",
    );
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", work_arg, "push", "-q", "-u", "origin", "main"],
        ),
        "git push origin main (local bare repo only)",
    );

    // Verify the Git blob in the bare repository is a real v1 LFS pointer (not inline JSON).
    let expected_pointer = expected_lfs_pointer(&original_sha256, original_size);
    let bare_blob = assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &[
                "--git-dir",
                origin_dir.to_str().expect("UTF-8 origin path"),
                "show",
                "main:data/corpus.db",
            ],
        ),
        "git show main:data/corpus.db in bare origin",
    );
    assert_eq!(
        bare_blob, expected_pointer,
        "bare origin blob must be exact Git LFS v1 pointer"
    );
    assert!(
        bare_blob.len() < 256,
        "LFS pointer blob must be compact, got {} bytes",
        bare_blob.len()
    );

    // Verify the LFS object payload landed in the local bare repo object store with matching SHA-256.
    let bare_lfs_obj = origin_dir
        .join("lfs/objects")
        .join(&original_sha256[0..2])
        .join(&original_sha256[2..4])
        .join(&original_sha256);
    assert!(
        bare_lfs_obj.is_file(),
        "expected bare repo LFS object at {}",
        bare_lfs_obj.display()
    );
    let bare_lfs_bytes = fs::read(&bare_lfs_obj).expect("read bare repo LFS object");
    assert_eq!(bare_lfs_bytes.len(), original_size);
    assert_eq!(sha256_hex(&bare_lfs_bytes), original_sha256);

    // Clean clone #1: fresh `git clone file://...` + `git lfs pull`, asserting exact parity.
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &[
                "clone",
                "-q",
                &origin_url,
                clean_clone_dir.to_str().expect("UTF-8 clean-clone path"),
            ],
        ),
        "git clone file://.../origin.git clean-clone",
    );
    let clean_arg = clean_clone_dir.to_str().expect("UTF-8 clean-clone path");
    assert_git_ok(
        &run_isolated_git(&isolated_home, &[], &["-C", clean_arg, "lfs", "pull"]),
        "git lfs pull in clean-clone",
    );

    let clean_blob = assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", clean_arg, "show", "HEAD:data/corpus.db"],
        ),
        "git show HEAD:data/corpus.db in clean-clone",
    );
    assert_eq!(clean_blob, expected_pointer);

    let clean_lfs_ls = assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", clean_arg, "lfs", "ls-files", "--long"],
        ),
        "git lfs ls-files --long in clean-clone",
    );
    assert_eq!(
        clean_lfs_ls.trim(),
        format!("{original_sha256} * data/corpus.db"),
        "clean-clone must report materialized LFS pointer"
    );

    let clean_corpus_db = clean_clone_dir.join("data/corpus.db");
    let clean_bytes = fs::read(&clean_corpus_db).expect("read clean-clone data/corpus.db");
    assert_eq!(clean_bytes.len(), original_size);
    assert_eq!(sha256_hex(&clean_bytes), original_sha256);
    assert_eq!(
        clean_bytes, original_bytes,
        "clean-clone data/corpus.db must match original snapshot byte-for-byte"
    );
    assert_check_preview_passes(&clean_corpus_db, &original_sha256, item_count);

    let clean_redb = assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", clean_arg, "ls-files", "--", "*.redb"],
        ),
        "git ls-files *.redb in clean-clone",
    );
    assert!(
        clean_redb.trim().is_empty(),
        "clean-clone must track zero *.redb files, got: {clean_redb}"
    );

    let clean_audit = run_kg(&["audit", "--repo-root", clean_arg, "--format", "text"]);
    assert!(
        clean_audit.status.success(),
        "kg audit on clean-clone failed: {}",
        String::from_utf8_lossy(&clean_audit.stderr)
    );
    let clean_audit_text =
        String::from_utf8(clean_audit.stdout).expect("clean-clone audit stdout UTF-8");
    assert!(
        clean_audit_text.contains("data/corpus.db git filter attr : data/corpus.db: filter: lfs"),
        "clean-clone audit missing filter attr:\n{clean_audit_text}"
    );
    assert!(
        clean_audit_text.contains("data/corpus.db file present    : true"),
        "clean-clone audit must see materialized data/corpus.db:\n{clean_audit_text}"
    );
    assert!(
        clean_audit_text.contains("tracked *.redb files           : 0"),
        "clean-clone audit must see zero tracked *.redb:\n{clean_audit_text}"
    );

    // Clean clone #2: clone with `GIT_LFS_SKIP_SMUDGE=1` to verify the unmaterialized pointer
    // fails closed before `git lfs pull` and materializes byte-for-byte after `git lfs pull`.
    assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[("GIT_LFS_SKIP_SMUDGE", "1")],
            &[
                "clone",
                "-q",
                &origin_url,
                lazy_clone_dir.to_str().expect("UTF-8 lazy-clone path"),
            ],
        ),
        "git clone with GIT_LFS_SKIP_SMUDGE=1",
    );
    let lazy_arg = lazy_clone_dir.to_str().expect("UTF-8 lazy-clone path");
    let lazy_corpus_db = lazy_clone_dir.join("data/corpus.db");
    let before_pull_text =
        fs::read_to_string(&lazy_corpus_db).expect("read unmaterialized pointer before pull");
    assert_eq!(
        before_pull_text, expected_pointer,
        "skip-smudge clone must leave raw LFS pointer on disk before `git lfs pull`"
    );
    let before_pull_ls = assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", lazy_arg, "lfs", "ls-files", "--long"],
        ),
        "git lfs ls-files before pull",
    );
    assert_eq!(
        before_pull_ls.trim(),
        format!("{original_sha256} - data/corpus.db"),
        "skip-smudge clone must mark LFS object unmaterialized (`-`) before pull"
    );
    let pointer_check = run_kg(&[
        "play",
        "--check-preview",
        lazy_corpus_db.to_str().expect("UTF-8 lazy corpus.db path"),
        "--json",
    ]);
    assert!(
        !pointer_check.status.success(),
        "kg play --check-preview must fail closed on an unmaterialized LFS pointer"
    );

    assert_git_ok(
        &run_isolated_git(&isolated_home, &[], &["-C", lazy_arg, "lfs", "pull"]),
        "git lfs pull in lazy-clone",
    );
    let after_pull_ls = assert_git_ok(
        &run_isolated_git(
            &isolated_home,
            &[],
            &["-C", lazy_arg, "lfs", "ls-files", "--long"],
        ),
        "git lfs ls-files after pull",
    );
    assert_eq!(
        after_pull_ls.trim(),
        format!("{original_sha256} * data/corpus.db"),
        "lazy-clone must mark LFS object materialized (`*`) after `git lfs pull`"
    );
    let after_pull_bytes =
        fs::read(&lazy_corpus_db).expect("read materialized data/corpus.db after pull");
    assert_eq!(after_pull_bytes.len(), original_size);
    assert_eq!(sha256_hex(&after_pull_bytes), original_sha256);
    assert_eq!(after_pull_bytes, original_bytes);
    assert_check_preview_passes(&lazy_corpus_db, &original_sha256, item_count);
}

#[test]
fn r10_lfs_03_zero_tracked_redb_or_licensed_corpora_in_repo_and_lfs_pointers() {
    let tracked_redb = assert_git_ok(
        &run_real_git(&["ls-files", "--", "*.redb"]),
        "git ls-files -- *.redb",
    );
    assert!(
        tracked_redb.trim().is_empty(),
        "repository must track zero *.redb files, found:\n{tracked_redb}"
    );

    let all_tracked = assert_git_ok(&run_real_git(&["ls-files"]), "git ls-files");
    for path in all_tracked.lines().map(str::trim).filter(|l| !l.is_empty()) {
        assert!(
            !path.to_ascii_lowercase().ends_with(".redb"),
            "case-insensitive .redb file tracked in git: {path}"
        );
    }

    // Documentation licensing cards under `docs/data-cards/` document rights prohibitions;
    // `data/` itself must contain zero `.redb` files and zero restricted corpus payloads.
    let data_tracked = assert_git_ok(
        &run_real_git(&["ls-files", "--", "data"]),
        "git ls-files -- data",
    );
    let data_lines: Vec<&str> = data_tracked
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_no_redb_or_restricted_paths(&data_lines, "git ls-files -- data");

    let head_lfs = assert_git_ok(
        &run_real_git(&["lfs", "ls-files", "--long"]),
        "git lfs ls-files --long",
    );
    let head_lfs_lines: Vec<&str> = head_lfs
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_no_redb_or_restricted_paths(&head_lfs_lines, "git lfs ls-files (HEAD)");

    let all_lfs = assert_git_ok(
        &run_real_git(&["lfs", "ls-files", "--all", "--long"]),
        "git lfs ls-files --all --long",
    );
    let all_lfs_lines: Vec<&str> = all_lfs
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_no_redb_or_restricted_paths(&all_lfs_lines, "git lfs ls-files --all");

    let audit_out = run_kg(&[
        "audit",
        "--repo-root",
        repo_root().to_str().expect("UTF-8 repo root"),
        "--format",
        "json",
    ]);
    assert!(
        audit_out.status.success(),
        "kg audit --format json failed: {}",
        String::from_utf8_lossy(&audit_out.stderr)
    );
    let snap: Value =
        serde_json::from_slice(&audit_out.stdout).expect("parse kg audit JSON snapshot");
    assert_eq!(snap["content_edition"], "unratified");
    let active_caps = snap["active_caps"].as_array().expect("active_caps array");
    assert!(
        !active_caps.iter().any(|c| {
            let reason = c["reason"].as_str().unwrap_or_default();
            reason == "private_learner_state_tracked_in_git"
                || reason == "private_learner_state_in_git"
        }),
        "repository baseline must not trigger private learner state cap 59: {active_caps:?}"
    );
}
