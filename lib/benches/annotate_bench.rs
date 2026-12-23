//! Benchmarks `jj file annotate` (via [`FileAnnotator`]) against `git blame`
//! on the same generated histories.
//!
//! Each scenario is built once in a Git-backed test repo, so both tools
//! annotate byte-identical commits. Before timing, the two annotations are
//! checked to attribute every line to the same commit.
//!
//! `git blame` runs as a subprocess, so the `git` timings have the process
//! overhead subtracted. Each iteration pairs the target blame with a blame of a
//! control file that has as many lines but only exists in the tip commit, so
//! process start-up, repo opening and output writing cancel out. The raw
//! control timing is reported as `git_overhead`.
//!
//! Fixtures are built lazily, so filtering (`cargo bench -- linear_sparse`)
//! only builds what it runs. Without `--bench` (`cargo test`, `cargo nextest
//! run --all-targets`), each scenario runs once on a small history as a smoke
//! test of the generator and of jj/git agreement.

use std::cell::OnceCell;
use std::fmt::Write as _;

use std::hint::black_box;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use jj_core::backend::CommitId;
use jj_core::backend::CopyId;
use jj_core::backend::TreeValue;
use jj_core::merged_tree::MergedTree;
use jj_core::merged_tree_builder::MergedTreeBuilder;
use jj_core::object_id::ObjectId as _;
use jj_core::repo_path::RepoPath;
use jj_core::repo_path::RepoPathBuf;
use jj_git_backend::git_backend::GitBackend;
use jj_lib::annotate::FileAnnotation;
use jj_lib::annotate::FileAnnotator;
use jj_lib::default_index::DefaultIndexStore;
use jj_lib::repo::MutableRepo;
use jj_lib::repo::ReadonlyRepo;
use jj_lib::repo::Repo as _;
use jj_lib::revset::RevsetExpression;
use jj_lib::settings::UserSettings;
use pollster::FutureExt as _;
use rand::RngExt as _;
use rand::SeedableRng as _;
use rand_chacha::ChaCha8Rng;
use testutils::CommitBuilderExt as _;
use testutils::TestRepo;
use testutils::TestRepoBackend;
use testutils::write_file;

const SEED: u64 = 42;
const TARGET_FILE: &str = "target.txt";
const CONTROL_FILE: &str = "control.txt";

/// Shape of a generated history.
#[derive(Clone, Copy, Debug)]
struct Scenario {
    name: &'static str,
    /// Commits to generate (normal and merge commits), excluding the final
    /// merges of any remaining heads and the tip commit.
    commits: usize,
    /// Number of files other than the target file.
    other_files: usize,
    /// Number of lines the target file starts with (and hovers around).
    file_lines: usize,
    /// Probability that a commit edits the target file rather than another
    /// file.
    touch_prob: f64,
    /// Probability that a step forks a new branch. 0.0 means linear.
    branch_prob: f64,
    /// Probability that a step merges two branches.
    merge_prob: f64,
    /// Probability that a merge is a criss-cross: both heads are merged into
    /// each other from the same pair of tips, giving later merges two merge
    /// bases.
    criss_cross_prob: f64,
    /// Upper bound on concurrently live branches.
    max_heads: usize,
    /// If set, the target file is created this many commits before the end
    /// of history instead of in the first commit.
    file_born_before_end: Option<usize>,
}

impl Scenario {
    const fn linear(name: &'static str) -> Self {
        Self {
            name,
            commits: 0,
            other_files: 100,
            file_lines: 300,
            touch_prob: 1.0,
            branch_prob: 0.0,
            merge_prob: 0.0,
            criss_cross_prob: 0.0,
            max_heads: 1,
            file_born_before_end: None,
        }
    }

    fn with_commits(self, commits: usize) -> Self {
        Self { commits, ..self }
    }

    /// Small version for smoke tests outside `cargo bench`.
    fn smoke(self) -> Self {
        Self {
            commits: SMOKE_SIZE,
            other_files: self.other_files.min(100),
            ..self
        }
    }
}

const SCENARIOS: &[Scenario] = &[
    // The file exists for only the last few commits of a large, long repo.
    Scenario {
        other_files: 5000,
        file_lines: 200,
        file_born_before_end: Some(5),
        ..Scenario::linear("short_history_large_repo")
    },
    // Every commit edits the file.
    Scenario::linear("linear_frequent"),
    // Few, randomly placed commits edit the file.
    Scenario {
        touch_prob: 0.02,
        ..Scenario::linear("linear_sparse")
    },
    // Most commits edit the file, across many branches, merges and
    // criss-cross merges.
    Scenario {
        touch_prob: 0.9,
        branch_prob: 0.1,
        merge_prob: 0.1,
        criss_cross_prob: 0.3,
        max_heads: 8,
        ..Scenario::linear("nonlinear_frequent")
    },
];

const SIZES: [usize; 2] = [1_000, 10_000];
const SMOKE_SIZE: usize = 200;

/// A generated repo plus what is needed to annotate it with both tools.
struct Fixture {
    test_repo: TestRepo,
    settings: UserSettings,
    head_id: CommitId,
    path: RepoPathBuf,
    git_dir: PathBuf,
}

/// What the generator actually produced, to check each scenario has the
/// shape it claims.
#[derive(Debug, Default)]
struct Stats {
    commits: usize,
    target_edits: usize,
    merges: usize,
    criss_crosses: usize,
    /// Commits since the target file was created.
    file_age: usize,
}

/// The target file is split into blocks. A branch only edits the block it
/// owns, and a merge takes each block from whichever side edited it most
/// recently, so merge commits never contain lines of their own.
#[derive(Clone, Debug, Default)]
struct Block {
    version: usize,
    lines: Vec<String>,
}

#[derive(Clone, Debug)]
struct Head {
    commit_id: CommitId,
    tree: MergedTree,
    /// Empty until the target file is born.
    blocks: Vec<Block>,
    owner: usize,
    /// Version of each other file, keyed by index; content derives from it.
    other_versions: Vec<usize>,
}

impl Head {
    fn file_text(&self) -> String {
        self.blocks
            .iter()
            .flat_map(|b| &b.lines)
            .map(String::as_str)
            .collect()
    }

    fn num_lines(&self) -> usize {
        self.blocks.iter().map(|b| b.lines.len()).sum()
    }
}

fn other_file_path(index: usize) -> RepoPathBuf {
    RepoPathBuf::from_internal_string(format!("src/dir{}/file{index}.txt", index / 100)).unwrap()
}

fn other_file_text(index: usize, version: usize) -> String {
    format!("file {index} version {version}\n")
}

/// Every generated line is unique, so blame attribution is unambiguous and
/// both tools must agree on it.
fn new_line(commit: usize, n: usize) -> String {
    format!("commit {commit} line {n}\n")
}

struct Generator<'a> {
    scenario: &'a Scenario,
    rng: ChaCha8Rng,
    num_blocks: usize,
    /// Counter used for commit descriptions and line contents.
    step: usize,
    /// Step at which the target file was first created.
    birth_step: Option<usize>,
    stats: Stats,
}

impl Generator<'_> {
    fn set_file(builder: &mut MergedTreeBuilder, repo: &MutableRepo, path: &RepoPath, text: &str) {
        let id = write_file(repo.store(), path, text);
        builder.set_or_remove(
            path.to_owned(),
            Some(TreeValue::File {
                id,
                executable: false,
                copy_id: CopyId::placeholder(),
            }),
        );
    }

    fn write_commit(
        &mut self,
        repo: &mut MutableRepo,
        parents: Vec<CommitId>,
        builder: MergedTreeBuilder,
    ) -> (CommitId, MergedTree) {
        let tree = builder.write_tree().block_on().unwrap();
        let commit = repo
            .new_commit(parents, tree.clone())
            .set_description(format!("commit {}", self.step))
            .write_unwrap();
        self.step += 1;
        (commit.id().clone(), tree)
    }

    /// Creates the target file in `head`.
    fn birth(&mut self, repo: &mut MutableRepo, head: &mut Head) {
        self.birth_step.get_or_insert(self.step);
        let lines_per_block = self.scenario.file_lines.div_ceil(self.num_blocks);
        let mut n = 0;
        head.blocks = (0..self.num_blocks)
            .map(|_| Block {
                version: self.step,
                lines: (0..lines_per_block)
                    .map(|_| {
                        n += 1;
                        new_line(self.step, n)
                    })
                    .collect(),
            })
            .collect();
        let mut builder = MergedTreeBuilder::new(head.tree.clone());
        Self::set_file(&mut builder, repo, &target_path(), &head.file_text());
        (head.commit_id, head.tree) =
            self.write_commit(repo, vec![head.commit_id.clone()], builder);
    }

    /// Commits a random insert, delete or modify in the block `head` owns.
    fn edit_target(&mut self, repo: &mut MutableRepo, head: &mut Head) {
        let too_small = head.num_lines() < self.scenario.file_lines / 2;
        let too_big = head.num_lines() > self.scenario.file_lines * 3 / 2;
        let step = self.step;
        let block = &mut head.blocks[head.owner];
        let op = if block.lines.is_empty() || too_small {
            0
        } else if too_big {
            1
        } else {
            self.rng.random_range(0..3)
        };
        let count = self.rng.random_range(1..=3);
        match op {
            // Insert
            0 => {
                let at = self.rng.random_range(0..=block.lines.len());
                let lines = (0..count).map(|n| new_line(step, n));
                block.lines.splice(at..at, lines);
            }
            // Delete
            1 => {
                let at = self.rng.random_range(0..block.lines.len());
                let end = (at + count).min(block.lines.len());
                block.lines.drain(at..end);
            }
            // Modify
            _ => {
                let at = self.rng.random_range(0..block.lines.len());
                let end = (at + count).min(block.lines.len());
                let lines = (0..end - at).map(|n| new_line(step, n));
                block.lines.splice(at..end, lines);
            }
        }
        block.version = step;
        self.stats.target_edits += 1;
        let mut builder = MergedTreeBuilder::new(head.tree.clone());
        Self::set_file(&mut builder, repo, &target_path(), &head.file_text());
        (head.commit_id, head.tree) =
            self.write_commit(repo, vec![head.commit_id.clone()], builder);
    }

    /// Commits a change to a random other file.
    fn edit_other(&mut self, repo: &mut MutableRepo, head: &mut Head) {
        let index = self.rng.random_range(0..self.scenario.other_files);
        head.other_versions[index] = self.step;
        let mut builder = MergedTreeBuilder::new(head.tree.clone());
        Self::set_file(
            &mut builder,
            repo,
            &other_file_path(index),
            &other_file_text(index, self.step),
        );
        (head.commit_id, head.tree) =
            self.write_commit(repo, vec![head.commit_id.clone()], builder);
    }

    /// Merges `other` into `head`, taking each block and other file from the
    /// side that changed it most recently.
    fn merge(&mut self, repo: &mut MutableRepo, head: &mut Head, other: &Head) {
        let mut builder = MergedTreeBuilder::new(head.tree.clone());
        for (index, &version) in other.other_versions.iter().enumerate() {
            if version > head.other_versions[index] {
                head.other_versions[index] = version;
                Self::set_file(
                    &mut builder,
                    repo,
                    &other_file_path(index),
                    &other_file_text(index, version),
                );
            }
        }
        if head.blocks.is_empty() {
            head.blocks.clone_from(&other.blocks);
        } else if !other.blocks.is_empty() {
            for (ours, theirs) in head.blocks.iter_mut().zip(&other.blocks) {
                if theirs.version > ours.version {
                    ours.clone_from(theirs);
                }
            }
        }
        if !head.blocks.is_empty() {
            Self::set_file(&mut builder, repo, &target_path(), &head.file_text());
        }
        self.stats.merges += 1;
        let parents = vec![head.commit_id.clone(), other.commit_id.clone()];
        (head.commit_id, head.tree) = self.write_commit(repo, parents, builder);
    }
}

fn target_path() -> RepoPathBuf {
    RepoPathBuf::from_internal_string(TARGET_FILE).unwrap()
}

fn control_path() -> RepoPathBuf {
    RepoPathBuf::from_internal_string(CONTROL_FILE).unwrap()
}

fn git_backend(repo: &ReadonlyRepo) -> &GitBackend {
    repo.store().backend_impl().unwrap()
}

/// Generates the scenario's history in a fresh Git-backed repo.
fn build_fixture(scenario: &Scenario, seed: u64) -> Fixture {
    let test_repo = TestRepo::init_with_backend(TestRepoBackend::Git);
    let settings = testutils::user_settings();
    let repo = &test_repo.repo;
    let mut tx = repo.start_transaction();
    let mut_repo = tx.repo_mut();

    let mut generator = Generator {
        scenario,
        rng: ChaCha8Rng::seed_from_u64(seed),
        num_blocks: scenario.max_heads.max(1),
        step: 0,
        birth_step: None,
        stats: Stats::default(),
    };

    // Initial commit with all the other files.
    let mut builder = MergedTreeBuilder::new(repo.store().empty_merged_tree());
    for index in 0..scenario.other_files {
        Generator::set_file(
            &mut builder,
            mut_repo,
            &other_file_path(index),
            &other_file_text(index, 0),
        );
    }
    let (commit_id, tree) = generator.write_commit(
        mut_repo,
        vec![repo.store().root_commit_id().clone()],
        builder,
    );
    let mut heads = vec![Head {
        commit_id,
        tree,
        blocks: vec![],
        owner: 0,
        other_versions: vec![0; scenario.other_files],
    }];

    let birth_at = scenario
        .file_born_before_end
        .map_or(0, |n| scenario.commits.saturating_sub(n));
    while generator.step < scenario.commits {
        let rng = &mut generator.rng;
        if heads.len() < scenario.max_heads && rng.random_bool(scenario.branch_prob) {
            // Fork a branch that owns a block no live head owns, if any.
            let from = rng.random_range(0..heads.len());
            let mut head = heads[from].clone();
            head.owner = (0..generator.num_blocks)
                .find(|block| heads.iter().all(|h| h.owner != *block))
                .unwrap_or_else(|| rng.random_range(0..generator.num_blocks));
            heads.push(head);
            continue;
        }
        if heads.len() >= 2 && rng.random_bool(scenario.merge_prob) {
            let a = rng.random_range(0..heads.len());
            let b = (a + rng.random_range(1..heads.len())) % heads.len();
            let criss_cross = rng.random_bool(scenario.criss_cross_prob);
            let (tip_a, tip_b) = (heads[a].clone(), heads[b].clone());
            generator.merge(mut_repo, &mut heads[a], &tip_b);
            if criss_cross {
                // Merge the same two tips the other way round too.
                generator.merge(mut_repo, &mut heads[b], &tip_a);
                generator.stats.criss_crosses += 1;
            } else {
                heads.remove(b);
            }
            continue;
        }
        let index = generator.rng.random_range(0..heads.len());
        let head = &mut heads[index];
        if head.blocks.is_empty() {
            if generator.step >= birth_at {
                generator.birth(mut_repo, head);
            } else {
                generator.edit_other(mut_repo, head);
            }
        } else if generator.rng.random_bool(scenario.touch_prob) {
            generator.edit_target(mut_repo, head);
        } else {
            generator.edit_other(mut_repo, head);
        }
    }

    // Merge the remaining branches into a single head.
    let mut head = heads.remove(0);
    for other in heads {
        generator.merge(mut_repo, &mut head, &other);
    }
    assert!(!head.blocks.is_empty(), "target file was never created");

    // The tip adds a control file with as many lines as the target file. It
    // has no history, so blaming it costs what blaming the target costs
    // minus the history walk.
    let mut control_text = String::new();
    for n in 0..head.num_lines() {
        writeln!(control_text, "control line {n}").unwrap();
    }
    let mut builder = MergedTreeBuilder::new(head.tree.clone());
    Generator::set_file(&mut builder, mut_repo, &control_path(), &control_text);
    let (head_id, _) = generator.write_commit(mut_repo, vec![head.commit_id.clone()], builder);

    let mut stats = generator.stats;
    stats.commits = generator.step;
    stats.file_age = generator.step - generator.birth_step.unwrap();
    eprintln!("{}/{}: {stats:?}", scenario.name, scenario.commits);
    if scenario.merge_prob > 0.0 {
        assert!(stats.merges > 0, "{}: no merges generated", scenario.name);
    }
    if scenario.criss_cross_prob > 0.0 {
        assert!(
            stats.criss_crosses > 0,
            "{}: no criss-cross merges generated",
            scenario.name
        );
    }

    let repo = tx.commit("generate history").block_on().unwrap();
    let git_dir = git_backend(&repo).git_repo_path().to_owned();
    run_git(&git_dir, &["repack", "-a", "-d", "-q"]);
    // jj keeps every commit alive with its own ref; pack them.
    run_git(&git_dir, &["pack-refs", "--all"]);
    // `--changed-paths` adds Bloom filters, so git can skip commits that don't
    // touch the file: its realistic best case.
    run_git(
        &git_dir,
        &["commit-graph", "write", "--reachable", "--changed-paths"],
    );
    // Set JJ_BENCH_NO_CHANGED_PATH_INDEX=1 to measure jj without the index.
    if std::env::var_os("JJ_BENCH_NO_CHANGED_PATH_INDEX").is_none() {
        build_changed_path_index(&repo);
    }

    Fixture {
        test_repo,
        settings,
        head_id,
        path: target_path(),
        git_dir,
    }
}

/// Builds jj's changed-path index over the whole history, as
/// `jj debug index-changed-paths` does, so `files()` checks during annotate
/// are index lookups instead of tree diffs. This is jj's counterpart to git's
/// changed-path Bloom filters.
fn build_changed_path_index(repo: &ReadonlyRepo) {
    let index_store = repo.loader().index_store();
    let index = index_store
        .downcast_ref::<DefaultIndexStore>()
        .unwrap()
        .build_changed_path_index_at_operation(repo.op_id(), repo.store(), u32::MAX, |_| {})
        .block_on()
        .unwrap();
    let range = index.stats().changed_path_commits_range.unwrap();
    // The root commit is not indexed; everything after it must be.
    assert_eq!(
        range.end,
        index.stats().num_commits,
        "changed-path index is incomplete"
    );
}

fn run_git(git_dir: &Path, args: &[&str]) -> Vec<u8> {
    let output = Command::new("git")
        .arg("--git-dir")
        .arg(git_dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn git_blame(fixture: &Fixture, path: &RepoPath) -> Vec<u8> {
    let head = fixture.head_id.hex();
    run_git(
        &fixture.git_dir,
        &[
            "blame",
            "--porcelain",
            &head,
            "--",
            path.as_internal_file_string(),
        ],
    )
}

/// Reloads the repo so the store's commit cache is cold, as in
/// `jj bench revset`.
fn reload_repo(fixture: &Fixture) -> Arc<ReadonlyRepo> {
    let repo = fixture
        .test_repo
        .env
        .load_repo_at_head(&fixture.settings, fixture.test_repo.repo_path());
    repo.readonly_index();
    repo
}

fn jj_annotate(repo: &ReadonlyRepo, fixture: &Fixture) -> FileAnnotation {
    let commit = repo.store().get_commit(&fixture.head_id).unwrap();
    let mut annotator = FileAnnotator::from_commit(&commit, &fixture.path)
        .block_on()
        .unwrap();
    annotator
        .compute(repo, &RevsetExpression::all())
        .block_on()
        .unwrap();
    annotator.to_annotation()
}

/// Commit ids, one per line, in `git blame --porcelain` output.
fn parse_porcelain(output: &[u8]) -> Vec<String> {
    let mut commits = vec![];
    let mut current = None;
    for line in output.split(|&b| b == b'\n') {
        if line.starts_with(b"\t") {
            commits.push(current.clone().unwrap());
            continue;
        }
        let line = String::from_utf8_lossy(line);
        let mut words = line.split(' ');
        let first = words.next().unwrap_or_default();
        let is_header = matches!(first.len(), 40 | 64)
            && first.bytes().all(|b| b.is_ascii_hexdigit())
            && words.next().is_some_and(|w| w.parse::<usize>().is_ok());
        if is_header {
            current = Some(first.to_owned());
        }
    }
    commits
}

/// Asserts that jj and git attribute every line to the same commit.
fn check_tools_agree(fixture: &Fixture) {
    let repo = reload_repo(fixture);
    let jj: Vec<String> = jj_annotate(&repo, fixture)
        .line_origins()
        .map(|(origin, _)| origin.unwrap_or_else(|o| o).commit.id().hex())
        .collect();
    let git = parse_porcelain(&git_blame(fixture, &fixture.path));
    assert_eq!(jj.len(), git.len(), "jj and git disagree on line count");
    if let Some(line) = (0..jj.len()).find(|&i| jj[i] != git[i]) {
        panic!(
            "jj and git disagree on line {}: jj says {}, git says {}",
            line + 1,
            jj[line],
            git[line]
        );
    }
}

/// Builds the fixture and checks jj and git agree on it, on first use.
fn fixture_for<'a>(cell: &'a OnceCell<Fixture>, scenario: &Scenario) -> &'a Fixture {
    cell.get_or_init(|| {
        let fixture = build_fixture(scenario, SEED);
        check_tools_agree(&fixture);
        fixture
    })
}

/// Time of `git blame` on the target minus the time on the control file,
/// measured in pairs so drift and noise affect both alike. The order within
/// each pair alternates, so neither blame always runs on a warmer cache.
///
/// When the history walk costs less than the spawn noise (the short-history
/// case), a sample can come out at or below zero. Criterion rejects zero-time
/// samples, so those are reported as 1ns with a warning: the honest reading
/// is "indistinguishable from zero".
fn git_blame_net(fixture: &Fixture, iters: u64) -> Duration {
    let control = control_path();
    let mut target_total = Duration::ZERO;
    let mut control_total = Duration::ZERO;
    let time = |path: &RepoPath| {
        let start = Instant::now();
        black_box(git_blame(fixture, path));
        start.elapsed()
    };
    for i in 0..iters {
        if i % 2 == 0 {
            control_total += time(&control);
            target_total += time(&fixture.path);
        } else {
            target_total += time(&fixture.path);
            control_total += time(&control);
        }
    }
    // Only the sum is clamped, so per-iteration noise still averages out.
    if target_total > control_total {
        target_total - control_total
    } else {
        eprintln!(
            "warning: git blame net time unresolvable in this sample \
             (target {target_total:?} <= control {control_total:?} over {iters} iterations)"
        );
        Duration::from_nanos(1)
    }
}

fn size_label(size: usize) -> String {
    if size >= 1000 {
        format!("{}k", size / 1000)
    } else {
        size.to_string()
    }
}

fn bench_annotate(c: &mut Criterion) {
    // `cargo bench` passes `--bench`; `cargo test` and nextest do not.
    let benching = std::env::args().any(|arg| arg == "--bench");
    if !benching && !testutils::is_external_tool_installed("git") {
        eprintln!("Skipping annotate_bench smoke test: git is not installed");
        return;
    }
    for base in SCENARIOS {
        let scenarios: Vec<Scenario> = if benching {
            SIZES.iter().map(|&size| base.with_commits(size)).collect()
        } else {
            vec![base.smoke()]
        };
        let mut group = c.benchmark_group(format!("annotate/{}", base.name));
        // Each iteration walks a whole history, so keep the sample count low.
        group.sample_size(10);
        for scenario in &scenarios {
            let cell = OnceCell::new();
            let label = size_label(scenario.commits);
            group.bench_function(BenchmarkId::new("jj", &label), |b| {
                let fixture = fixture_for(&cell, scenario);
                b.iter_batched(
                    || reload_repo(fixture),
                    // Return the repo so dropping it isn't timed.
                    |repo| {
                        let annotation = jj_annotate(&repo, fixture);
                        (repo, annotation)
                    },
                    BatchSize::LargeInput,
                );
            });
            group.bench_function(BenchmarkId::new("git", &label), |b| {
                let fixture = fixture_for(&cell, scenario);
                b.iter_custom(|iters| git_blame_net(fixture, iters));
            });
            group.bench_function(BenchmarkId::new("git_overhead", &label), |b| {
                let fixture = fixture_for(&cell, scenario);
                b.iter(|| git_blame(fixture, &control_path()));
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_annotate);
criterion_main!(benches);
