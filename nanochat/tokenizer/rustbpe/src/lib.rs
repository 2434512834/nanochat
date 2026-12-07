use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap as StdHashMap};
use std::time::Instant;

use dary_heap::OctonaryHeap;
use fancy_regex::Regex;
use pyo3::exceptions::{
    PyMemoryError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyStringMethods};

use ahash::{AHashMap, AHashSet};
use compact_str::CompactString;
use rayon::prelude::*;

// Exact Qwen3 Split pretokenizer contract. In particular, `\p{N}` isolates
// every Unicode numeric character instead of grouping runs of 1-3 digits.
const QWEN3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

type Pair = (u32, u32);

const PAIR_COUNT_CHUNK_SIZE: usize = 4_096;
const SIGNAL_CHECK_WORD_INTERVAL: usize = 4_096;
const SIGNAL_CHECK_HEAP_INTERVAL: u64 = 256;

// These constants intentionally overestimate the retained allocations. The
// budget is a guardrail, not an allocator accounting API: it should reject a
// corpus before building the largest pair-position structures.
const MEMORY_BASE_BYTES: u64 = 16 * 1024 * 1024;
const UNIQUE_PIECE_OVERHEAD_BYTES: u64 = 192;
const UNIQUE_BYTE_MULTIPLIER: u64 = 6;
const PAIR_POSITION_OVERHEAD_BYTES: u64 = 40;
const PAIR_ENTRY_OVERHEAD_BYTES: u64 = 192;
const BUFFER_BYTE_MULTIPLIER: u64 = 3;
const BUFFER_ITEM_OVERHEAD_BYTES: u64 = 96;
const MERGE_RESERVE_BYTES: u64 = 512;

#[derive(Clone, Debug, Default)]
struct TrainingStats {
    total_sequences: u64,
    unique_pieces: u64,
    unique_piece_bytes: u64,
    pair_position_upper_bound: u64,
    initial_pair_positions: u64,
    estimated_peak_bytes: u64,
    memory_limit_bytes: u64,
    merges_requested: u64,
    merges_completed: u64,
    rayon_threads: u64,
    pair_count_ns: u64,
    merge_loop_ns: u64,
}

impl TrainingStats {
    fn as_map(&self) -> StdHashMap<String, u64> {
        StdHashMap::from([
            ("total_sequences".to_string(), self.total_sequences),
            ("unique_pieces".to_string(), self.unique_pieces),
            ("unique_piece_bytes".to_string(), self.unique_piece_bytes),
            (
                "pair_position_upper_bound".to_string(),
                self.pair_position_upper_bound,
            ),
            (
                "initial_pair_positions".to_string(),
                self.initial_pair_positions,
            ),
            (
                "estimated_peak_bytes".to_string(),
                self.estimated_peak_bytes,
            ),
            ("memory_limit_bytes".to_string(), self.memory_limit_bytes),
            ("merges_requested".to_string(), self.merges_requested),
            ("merges_completed".to_string(), self.merges_completed),
            ("rayon_threads".to_string(), self.rayon_threads),
            ("pair_count_ns".to_string(), self.pair_count_ns),
            ("merge_loop_ns".to_string(), self.merge_loop_ns),
        ])
    }
}

#[derive(Debug)]
enum TrainingError {
    CountOverflow(&'static str),
    CountUnderflow {
        pair: Pair,
        current: u64,
        decrement: u64,
    },
    Regex(String),
    MemoryEstimateOverflow(&'static str),
}

impl TrainingError {
    fn into_pyerr(self) -> PyErr {
        match self {
            Self::CountOverflow(context) => PyOverflowError::new_err(format!(
                "BPE frequency count overflow while {context}"
            )),
            Self::CountUnderflow {
                pair,
                current,
                decrement,
            } => PyRuntimeError::new_err(format!(
                "BPE incremental count underflow for pair {pair:?}: current={current}, decrement={decrement}"
            )),
            Self::Regex(message) => PyRuntimeError::new_err(message),
            Self::MemoryEstimateOverflow(context) => PyOverflowError::new_err(format!(
                "BPE memory estimate overflow while {context}"
            )),
        }
    }
}

#[inline]
fn checked_add_count(
    slot: &mut u64,
    amount: u64,
    context: &'static str,
) -> Result<(), TrainingError> {
    *slot = slot
        .checked_add(amount)
        .ok_or(TrainingError::CountOverflow(context))?;
    Ok(())
}

#[inline]
fn checked_add_memory(
    total: &mut u64,
    value: u64,
    multiplier: u64,
    context: &'static str,
) -> Result<(), TrainingError> {
    let component = value
        .checked_mul(multiplier)
        .ok_or(TrainingError::MemoryEstimateOverflow(context))?;
    *total = total
        .checked_add(component)
        .ok_or(TrainingError::MemoryEstimateOverflow(context))?;
    Ok(())
}

fn estimate_training_memory(
    unique_pieces: u64,
    unique_piece_bytes: u64,
    pair_positions: u64,
    pair_entries: u64,
    buffer_bytes: u64,
    buffer_items: u64,
    num_merges: u64,
) -> Result<u64, TrainingError> {
    let mut total = MEMORY_BASE_BYTES;
    checked_add_memory(
        &mut total,
        unique_pieces,
        UNIQUE_PIECE_OVERHEAD_BYTES,
        "accounting for unique pieces",
    )?;
    checked_add_memory(
        &mut total,
        unique_piece_bytes,
        UNIQUE_BYTE_MULTIPLIER,
        "accounting for unique UTF-8 bytes and materialized u32 ids",
    )?;
    checked_add_memory(
        &mut total,
        pair_positions,
        PAIR_POSITION_OVERHEAD_BYTES,
        "accounting for pair-to-word positions",
    )?;
    checked_add_memory(
        &mut total,
        pair_entries,
        PAIR_ENTRY_OVERHEAD_BYTES,
        "accounting for pair maps and heap entries",
    )?;
    checked_add_memory(
        &mut total,
        buffer_bytes,
        BUFFER_BYTE_MULTIPLIER,
        "accounting for the ingestion buffer",
    )?;
    checked_add_memory(
        &mut total,
        buffer_items,
        BUFFER_ITEM_OVERHEAD_BYTES,
        "accounting for buffered strings",
    )?;
    checked_add_memory(
        &mut total,
        num_merges,
        MERGE_RESERVE_BYTES,
        "reserving merge metadata",
    )?;
    // Add 25% slack for allocator load factors and temporary reduction maps.
    total = total
        .checked_mul(5)
        .and_then(|value| value.checked_add(3))
        .map(|value| value / 4)
        .ok_or(TrainingError::MemoryEstimateOverflow(
            "adding allocator safety margin",
        ))?;
    Ok(total)
}

fn enforce_memory_limit(
    stats: &mut TrainingStats,
    memory_limit_bytes: Option<u64>,
    estimate: u64,
    phase: &str,
) -> PyResult<()> {
    stats.estimated_peak_bytes = stats.estimated_peak_bytes.max(estimate);
    if let Some(limit) = memory_limit_bytes {
        if estimate > limit {
            return Err(PyMemoryError::new_err(format!(
                "BPE training memory estimate exceeds memory_limit_bytes during {phase}: estimated={estimate} bytes, limit={limit} bytes, unique_pieces={}, unique_piece_bytes={}, pair_position_upper_bound={}",
                stats.unique_pieces,
                stats.unique_piece_bytes,
                stats.pair_position_upper_bound,
            )));
        }
    }
    Ok(())
}

/// Visit every regex piece while proving that the pattern covers the complete
/// UTF-8 input. BPE must never silently discard unmatched bytes: doing so would
/// make encode/decode non-invertible and would train on a different corpus from
/// the one supplied by the caller.
fn for_each_regex_piece<F>(
    pattern: &Regex,
    text: &str,
    phase: &str,
    mut visit: F,
) -> Result<(), TrainingError>
where
    F: FnMut(&str) -> Result<(), TrainingError>,
{
    let mut covered_until = 0usize;
    for result in pattern.find_iter(text) {
        let matched = result.map_err(|error| {
            TrainingError::Regex(format!("regex match failed during {phase}: {error}"))
        })?;
        if matched.start() != covered_until {
            return Err(TrainingError::Regex(format!(
                "regex coverage gap during {phase}: unmatched UTF-8 bytes {covered_until}..{}",
                matched.start()
            )));
        }
        visit(matched.as_str())?;
        covered_until = matched.end();
    }
    if covered_until != text.len() {
        return Err(TrainingError::Regex(format!(
            "regex coverage gap during {phase}: unmatched UTF-8 bytes {covered_until}..{}",
            text.len()
        )));
    }
    Ok(())
}

/// A Byte Pair Encoding tokenizer with the Qwen3 pretokenizer contract
#[pyclass]
pub struct Tokenizer {
    /// Maps pairs of token IDs to their merged token ID
    merges: StdHashMap<Pair, u32>,
    /// The regex pattern used for text splitting
    pattern: String,
    /// Compiled regex for efficiency
    compiled_pattern: Regex,
    /// Statistics from the most recent successful training.
    last_training_stats: TrainingStats,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

// ------------------------ internal helpers ------------------------

#[derive(Clone, Debug)]
struct Word {
    ids: Vec<u32>,
}

impl Word {
    #[inline]
    fn pairs(&self) -> impl Iterator<Item = Pair> + '_ {
        self.ids.windows(2).map(|w| (w[0], w[1]))
    }

    /// Merge all non-overlapping occurrences of pair -> new_id.
    /// Returns a small Vec of local pair-count deltas for THIS word only:
    ///   -1 for removed pairs, +1 for newly created pairs.
    ///
    /// NOTE: this version deliberately avoids a HashMap in the hot loop.
    fn merge_pair(&mut self, pair: Pair, new_id: u32) -> Vec<(Pair, i64)> {
        let (a, b) = pair;
        let n = self.ids.len();
        if n < 2 {
            return Vec::new();
        }

        let mut out: Vec<u32> = Vec::with_capacity(n);
        let mut deltas: Vec<(Pair, i64)> = Vec::with_capacity(6);

        let mut i = 0;
        while i < n {
            if i + 1 < n && self.ids[i] == a && self.ids[i + 1] == b {
                let left = out.last().copied();
                let right = if i + 2 < n {
                    Some(self.ids[i + 2])
                } else {
                    None
                };

                // remove old pairs
                if let Some(x) = left {
                    deltas.push(((x, a), -1));
                    deltas.push(((x, new_id), 1));
                }
                deltas.push(((a, b), -1));
                if let Some(y) = right {
                    deltas.push(((b, y), -1));
                    deltas.push(((new_id, y), 1));
                }

                // write merged token
                out.push(new_id);
                i += 2; // skip 'a' and 'b'
            } else {
                out.push(self.ids[i]);
                i += 1;
            }
        }

        self.ids = out;
        deltas
    }
}

#[derive(Debug, Eq)]
struct MergeJob {
    pair: Pair,
    count: u64,
}

impl PartialEq for MergeJob {
    fn eq(&self, other: &Self) -> bool {
        self.count == other.count && self.pair == other.pair
    }
}

impl PartialOrd for MergeJob {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeJob {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by count; tie-break to ascending pair order (deterministic)
        if self.count != other.count {
            self.count.cmp(&other.count)
        } else {
            // ascending order on the pair when counts tie
            other.pair.cmp(&self.pair)
        }
    }
}

#[inline]
fn count_pairs_parallel(
    words: &[Word],
    counts: &[u64],
    index_offset: usize,
) -> Result<(AHashMap<Pair, u64>, AHashMap<Pair, AHashSet<usize>>), TrainingError> {
    words
        .par_iter()
        .enumerate()
        .try_fold(
            || (AHashMap::<Pair, u64>::new(), AHashMap::<Pair, AHashSet<usize>>::new()),
            |(mut local_pc, mut local_wtu), (i, word)| -> Result<_, TrainingError> {
                if counts[i] != 0 {
                    for pair in word.pairs() {
                        checked_add_count(
                            local_pc.entry(pair).or_default(),
                            counts[i],
                            "counting adjacent pairs",
                        )?;
                        local_wtu.entry(pair).or_default().insert(index_offset + i);
                    }
                }
                Ok((local_pc, local_wtu))
            },
        )
        .try_reduce(
            || (AHashMap::new(), AHashMap::new()),
            |(mut acc_pc, mut acc_wtu), (pc, wtu)| -> Result<_, TrainingError> {
                for (k, v) in pc {
                    checked_add_count(
                        acc_pc.entry(k).or_default(),
                        v,
                        "reducing parallel pair counts",
                    )?;
                }
                for (k, s) in wtu {
                    acc_wtu.entry(k).or_default().extend(s);
                }
                Ok((acc_pc, acc_wtu))
            },
        )
}

fn apply_weighted_delta(
    pair_counts: &mut AHashMap<Pair, u64>,
    pair: Pair,
    delta: i64,
    weight: u64,
) -> Result<(), TrainingError> {
    if delta == 0 || weight == 0 {
        return Ok(());
    }
    let magnitude = delta
        .unsigned_abs()
        .checked_mul(weight)
        .ok_or(TrainingError::CountOverflow(
            "weighting an incremental pair-count delta",
        ))?;
    let current = pair_counts.get(&pair).copied().unwrap_or(0);
    if delta > 0 {
        let next = current
            .checked_add(magnitude)
            .ok_or(TrainingError::CountOverflow(
                "applying an incremental pair-count addition",
            ))?;
        pair_counts.insert(pair, next);
    } else {
        let next = current
            .checked_sub(magnitude)
            .ok_or(TrainingError::CountUnderflow {
                pair,
                current,
                decrement: magnitude,
            })?;
        if next == 0 {
            pair_counts.remove(&pair);
        } else {
            pair_counts.insert(pair, next);
        }
    }
    Ok(())
}

// ------------------------ END helpers ------------------------

impl Tokenizer {
    fn validated_token_bytes(&self) -> PyResult<Vec<Vec<u8>>> {
        let mut token_bytes: Vec<Vec<u8>> = (0..256_u32).map(|i| vec![i as u8]).collect();
        let mut sorted_merges: Vec<_> = self.merges.iter().collect();
        sorted_merges.sort_by_key(|&(_, &token_id)| token_id);

        for (merge_index, (&(left, right), &merged_id)) in sorted_merges.into_iter().enumerate() {
            let expected_id = 256_u32.checked_add(u32::try_from(merge_index).map_err(|_| {
                PyOverflowError::new_err("merge count does not fit in u32")
            })?).ok_or_else(|| PyOverflowError::new_err("merge id overflow"))?;
            if merged_id != expected_id {
                return Err(PyValueError::new_err(format!(
                    "invalid merge id sequence: expected {expected_id}, got {merged_id}"
                )));
            }
            if left >= merged_id || right >= merged_id {
                return Err(PyValueError::new_err(format!(
                    "invalid merge {merged_id}: parents ({left}, {right}) must be smaller than the merged id"
                )));
            }
            let mut merged_bytes = token_bytes.get(left as usize).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "invalid merge {merged_id}: missing left parent token {left}"
                ))
            })?.clone();
            let right_bytes = token_bytes.get(right as usize).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "invalid merge {merged_id}: missing right parent token {right}"
                ))
            })?;
            merged_bytes.extend(right_bytes);
            token_bytes.push(merged_bytes);
        }
        Ok(token_bytes)
    }

    fn encode_piece(&self, chunk: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = chunk.bytes().map(|byte| byte as u32).collect();
        if ids.len() < 2 || self.merges.is_empty() {
            return ids;
        }
        let count = ids.len();
        let mut previous: Vec<Option<usize>> = (0..count)
            .map(|index| index.checked_sub(1))
            .collect();
        let mut next: Vec<Option<usize>> = (0..count)
            .map(|index| (index + 1 < count).then_some(index + 1))
            .collect();
        let mut alive = vec![true; count];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();

        let push_candidate = |left: usize,
                              ids: &[u32],
                              next: &[Option<usize>],
                              alive: &[bool],
                              heap: &mut BinaryHeap<Reverse<(u32, usize)>>| {
            if !alive[left] {
                return;
            }
            let Some(right) = next[left] else {
                return;
            };
            if alive[right] {
                if let Some(&rank) = self.merges.get(&(ids[left], ids[right])) {
                    heap.push(Reverse((rank, left)));
                }
            }
        };

        for left in 0..count - 1 {
            push_candidate(left, &ids, &next, &alive, &mut heap);
        }
        while let Some(Reverse((queued_rank, left))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let Some(right) = next[left] else {
                continue;
            };
            if !alive[right] {
                continue;
            }
            let Some(&current_rank) = self.merges.get(&(ids[left], ids[right])) else {
                continue;
            };
            if current_rank != queued_rank {
                continue;
            }

            ids[left] = current_rank;
            alive[right] = false;
            let right_next = next[right];
            next[left] = right_next;
            if let Some(after) = right_next {
                previous[after] = Some(left);
            }
            if let Some(before) = previous[left] {
                push_candidate(before, &ids, &next, &alive, &mut heap);
            }
            push_candidate(left, &ids, &next, &alive, &mut heap);
        }

        ids.into_iter()
            .enumerate()
            .filter_map(|(index, token_id)| alive[index].then_some(token_id))
            .collect()
    }

    /// Core incremental BPE training given unique words and their counts.
    /// `words`: one entry per unique chunk (Vec<u32> of token-ids/bytes).
    /// `counts`: same length as `words`, count per chunk.
    fn train_core_incremental<F>(
        &mut self,
        mut words: Vec<Word>,
        counts: Vec<u64>,
        vocab_size: u32,
        memory_limit_bytes: Option<u64>,
        mut check_signals: F,
    ) -> PyResult<()>
    where
        F: FnMut() -> PyResult<()>,
    {
        if vocab_size < 256 {
            return Err(PyValueError::new_err(format!(
                "vocab_size must be at least 256, got {vocab_size}"
            )));
        }
        let num_merges = vocab_size - 256;
        self.last_training_stats.merges_requested = num_merges as u64;
        log::info!("Starting BPE training: {} merges to compute", num_merges);
        if num_merges == 0 {
            self.last_training_stats.merges_completed = 0;
            return Ok(());
        }

        // Fail before allocating the pair maps. The ingestion path already
        // records a conservative upper bound, but keep this core safe for Rust
        // callers and tests that invoke it directly.
        let mut projected_unique_pieces = self.last_training_stats.unique_pieces;
        let mut projected_unique_bytes = self.last_training_stats.unique_piece_bytes;
        let mut projected_pair_positions = self.last_training_stats.pair_position_upper_bound;
        if projected_unique_pieces == 0 && !words.is_empty() {
            projected_unique_pieces = words.len() as u64;
        }
        if projected_unique_bytes == 0 || projected_pair_positions == 0 {
            let mut materialized_ids = 0u64;
            let mut pair_positions = 0u64;
            for word in &words {
                checked_add_count(
                    &mut materialized_ids,
                    word.ids.len() as u64,
                    "counting materialized word ids",
                )
                .map_err(TrainingError::into_pyerr)?;
                checked_add_count(
                    &mut pair_positions,
                    word.ids.len().saturating_sub(1) as u64,
                    "counting materialized pair positions",
                )
                .map_err(TrainingError::into_pyerr)?;
            }
            projected_unique_bytes = projected_unique_bytes.max(materialized_ids);
            projected_pair_positions = projected_pair_positions.max(pair_positions);
        }
        self.last_training_stats.unique_pieces = projected_unique_pieces;
        self.last_training_stats.unique_piece_bytes = projected_unique_bytes;
        self.last_training_stats.pair_position_upper_bound = projected_pair_positions;
        let pair_preflight = estimate_training_memory(
            projected_unique_pieces,
            projected_unique_bytes,
            projected_pair_positions,
            projected_pair_positions.min(256 * 256),
            0,
            0,
            num_merges as u64,
        )
        .map_err(TrainingError::into_pyerr)?;
        enforce_memory_limit(
            &mut self.last_training_stats,
            memory_limit_bytes,
            pair_preflight,
            "initial pair structure preflight",
        )?;

        // ---- Initial pair counts and authoritative pair-to-word positions ----
        self.last_training_stats.rayon_threads = rayon::current_num_threads() as u64;
        log::info!(
            "Computing initial pair counts from {} unique sequences",
            words.len()
        );
        let pair_count_start = Instant::now();
        let mut pair_counts: AHashMap<Pair, u64> = AHashMap::new();
        let mut pair_positions: AHashMap<Pair, AHashSet<usize>> = AHashMap::new();
        for start in (0..words.len()).step_by(PAIR_COUNT_CHUNK_SIZE) {
            let end = (start + PAIR_COUNT_CHUNK_SIZE).min(words.len());
            let (partial_counts, partial_positions) =
                count_pairs_parallel(&words[start..end], &counts[start..end], start)
                    .map_err(TrainingError::into_pyerr)?;
            for (pair, count) in partial_counts {
                checked_add_count(
                    pair_counts.entry(pair).or_default(),
                    count,
                    "combining pair-count chunks",
                )
                .map_err(TrainingError::into_pyerr)?;
            }
            for (pair, positions) in partial_positions {
                pair_positions
                    .entry(pair)
                    .or_default()
                    .extend(positions);
            }
            check_signals()?;
        }
        self.last_training_stats.pair_count_ns =
            pair_count_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        let mut initial_pair_positions = 0u64;
        for positions in pair_positions.values() {
            checked_add_count(
                &mut initial_pair_positions,
                positions.len() as u64,
                "counting initial pair-position entries",
            )
            .map_err(TrainingError::into_pyerr)?;
        }
        self.last_training_stats.initial_pair_positions = initial_pair_positions;
        let initial_estimate = estimate_training_memory(
            self.last_training_stats.unique_pieces,
            self.last_training_stats.unique_piece_bytes,
            initial_pair_positions,
            pair_counts.len() as u64,
            0,
            0,
            num_merges as u64,
        )
        .map_err(TrainingError::into_pyerr)?;
        enforce_memory_limit(
            &mut self.last_training_stats,
            memory_limit_bytes,
            initial_estimate,
            "initial pair structure construction",
        )?;

        // ---- Build heap ----
        log::info!("Building heap with {} unique pairs", pair_counts.len());
        let mut heap = OctonaryHeap::with_capacity(pair_counts.len());
        for (&pair, &count) in &pair_counts {
            heap.push(MergeJob { pair, count });
        }
        let mut retained_position_entries = initial_pair_positions;

        // ---- Merge loop ----
        log::info!("Starting merge loop");
        let merge_start = Instant::now();
        let mut merges_done = 0u32;
        let mut last_log_percent = 0u32;
        let mut heap_pops_since_signal_check = 0u64;
        let mut final_merges = Vec::new();

        while merges_done < num_merges {
            let Some(top) = heap.pop() else {
                break;
            };
            heap_pops_since_signal_check = heap_pops_since_signal_check.saturating_add(1);
            if heap_pops_since_signal_check >= SIGNAL_CHECK_HEAP_INTERVAL {
                check_signals()?;
                heap_pops_since_signal_check = 0;
            }

            // Every count change queues a lightweight replacement job. Old jobs are
            // discarded here; their position sets live only in `pair_positions`.
            let Some(&current) = pair_counts.get(&top.pair) else {
                continue;
            };
            if top.count != current {
                continue;
            }

            // Record merge
            let new_id = 256 + merges_done;
            self.merges.insert(top.pair, new_id);
            if log::log_enabled!(log::Level::Info) && num_merges - merges_done <= 16 {
                final_merges.push((new_id, top.pair, top.count));
            }

            // Take the complete authoritative word set for the selected pair.
            // This avoids the old bug where multiple heap jobs each carried only a
            // fragment of the positions for the same pair.
            let positions = pair_positions.remove(&top.pair).unwrap_or_default();
            retained_position_entries = retained_position_entries
                .checked_sub(positions.len() as u64)
                .ok_or_else(|| {
                    PyRuntimeError::new_err("BPE pair-position accounting underflowed")
                })?;
            let mut positions: Vec<usize> = positions.into_iter().collect();
            positions.sort_unstable();

            let mut affected_pairs: AHashSet<Pair> = AHashSet::new();
            for (position_index, &word_idx) in positions.iter().enumerate() {
                if position_index > 0 && position_index % SIGNAL_CHECK_WORD_INTERVAL == 0 {
                    check_signals()?;
                }
                let old_pairs: AHashSet<Pair> = words[word_idx].pairs().collect();
                let changes = words[word_idx].merge_pair(top.pair, new_id);
                let new_pairs: AHashSet<Pair> = words[word_idx].pairs().collect();

                // Update weighted multiplicities.
                for (pair, delta) in changes {
                    apply_weighted_delta(&mut pair_counts, pair, delta, counts[word_idx])
                        .map_err(TrainingError::into_pyerr)?;
                    affected_pairs.insert(pair);
                }

                // Update unique word membership independently from multiplicity.
                for &pair in old_pairs.difference(&new_pairs) {
                    if pair == top.pair {
                        continue;
                    }
                    let mut remove_empty_entry = false;
                    if let Some(existing) = pair_positions.get_mut(&pair) {
                        if existing.remove(&word_idx) {
                            retained_position_entries = retained_position_entries
                                .checked_sub(1)
                                .ok_or_else(|| {
                                    PyRuntimeError::new_err(
                                        "BPE pair-position accounting underflowed",
                                    )
                                })?;
                        }
                        remove_empty_entry = existing.is_empty();
                    }
                    if remove_empty_entry {
                        pair_positions.remove(&pair);
                    }
                    affected_pairs.insert(pair);
                }
                for &pair in new_pairs.difference(&old_pairs) {
                    if pair_positions.entry(pair).or_default().insert(word_idx) {
                        checked_add_count(
                            &mut retained_position_entries,
                            1,
                            "accounting for a new pair-position membership",
                        )
                        .map_err(TrainingError::into_pyerr)?;
                    }
                    affected_pairs.insert(pair);
                }
            }
            if let Some(remaining) = pair_counts.remove(&top.pair).filter(|&count| count != 0) {
                return Err(PyRuntimeError::new_err(format!(
                    "BPE merged pair {:?} still had a positive count of {remaining}",
                    top.pair
                )));
            }
            affected_pairs.remove(&top.pair);

            // Queue one current-count job per affected pair. Stale jobs contain no
            // position vectors and are periodically compacted below.
            for pair in affected_pairs {
                if let Some(&count) = pair_counts.get(&pair) {
                    if !pair_positions.contains_key(&pair) {
                        return Err(PyRuntimeError::new_err(format!(
                            "BPE pair {pair:?} has count {count} but no word positions"
                        )));
                    }
                    heap.push(MergeJob { pair, count });
                }
            }

            // Bound stale-job retention. Rebuilding is infrequent and retains only
            // one lightweight job per active pair.
            let rebuild_threshold = pair_counts.len().saturating_mul(4).saturating_add(1_024);
            if heap.len() > rebuild_threshold {
                let mut compacted = OctonaryHeap::with_capacity(pair_counts.len());
                for (&pair, &count) in &pair_counts {
                    compacted.push(MergeJob { pair, count });
                }
                heap = compacted;
            }

            merges_done += 1;
            self.last_training_stats.merges_completed = merges_done as u64;
            check_signals()?;

            let merge_estimate = estimate_training_memory(
                self.last_training_stats.unique_pieces,
                self.last_training_stats.unique_piece_bytes,
                retained_position_entries,
                (pair_counts.len() + heap.len()) as u64,
                0,
                0,
                num_merges as u64,
            )
            .map_err(TrainingError::into_pyerr)?;
            enforce_memory_limit(
                &mut self.last_training_stats,
                memory_limit_bytes,
                merge_estimate,
                "incremental merge",
            )?;

            // Log progress every 1%
            let current_percent =
                (((merges_done as u64) * 100) / (num_merges as u64)) as u32;
            if current_percent > last_log_percent {
                log::info!(
                    "Progress: {}% ({}/{} merges) - Last merge: {:?} -> {} (frequency: {})",
                    current_percent,
                    merges_done,
                    num_merges,
                    top.pair,
                    new_id,
                    top.count
                );
                last_log_percent = current_percent;
            }
        }

        log::info!("Finished training: {} merges completed", merges_done);
        if merges_done != num_merges {
            return Err(PyValueError::new_err(format!(
                "BPE training could not reach the requested vocab size: requested={vocab_size}, actual={}; no mergeable pairs remain",
                256 + merges_done
            )));
        }
        self.last_training_stats.merge_loop_ns =
            merge_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        if !final_merges.is_empty() {
            let mut byte_lengths = vec![1usize; 256 + merges_done as usize];
            let mut ordered_pairs = vec![(0, 0); merges_done as usize];
            for (&pair, &id) in &self.merges {
                ordered_pairs[(id - 256) as usize] = pair;
            }
            for (index, (left, right)) in ordered_pairs.into_iter().enumerate() {
                byte_lengths[index + 256] =
                    byte_lengths[left as usize] + byte_lengths[right as usize];
            }
            for (id, pair, count) in final_merges {
                log::info!(
                    "Final BPE merge {}: {:?} -> {} (weighted adjacent frequency: {}, token bytes: {})",
                    id - 255, pair, id, count, byte_lengths[id as usize]
                );
            }
        }
        Ok(())
    }
}

/// Public methods for the Tokenizer class that will be exposed to Python.
#[pymethods]
impl Tokenizer {
    /// Create a new Tokenizer
    #[new]
    pub fn new() -> Self {
        Self {
            merges: StdHashMap::new(),
            pattern: String::new(),
            compiled_pattern: Regex::new("").expect("Empty regex should be valid"),
            last_training_stats: TrainingStats::default(),
        }
    }

    /// Train from a streaming iterator (parallel ingestion).
    /// We refill a Rust Vec<String> buffer under the GIL, then release the GIL for
    /// regex processing, pair counting, and the merge loop. `memory_limit_bytes`
    /// is a conservative guardrail; only None leaves it unlimited.
    #[pyo3(signature = (iterator, vocab_size, buffer_size=8192, pattern=None, memory_limit_bytes=None))]
    #[pyo3(text_signature = "(self, iterator, vocab_size, buffer_size=8192, pattern=None, memory_limit_bytes=None)")]
    pub fn train_from_iterator(
        &mut self,
        py: pyo3::Python<'_>,
        iterator: &pyo3::Bound<'_, pyo3::PyAny>,
        vocab_size: u32,
        buffer_size: usize,
        pattern: Option<String>,
        memory_limit_bytes: Option<u64>,
    ) -> PyResult<()> {
        if vocab_size < 256 {
            return Err(PyValueError::new_err(format!(
                "vocab_size must be at least 256, got {vocab_size}"
            )));
        }
        if buffer_size == 0 {
            return Err(PyValueError::new_err("buffer_size must be greater than 0"));
        }
        if memory_limit_bytes == Some(0) {
            return Err(PyValueError::new_err(
                "memory_limit_bytes must be greater than 0 or None",
            ));
        }
        let max_buffer_slots = (isize::MAX as usize) / std::mem::size_of::<String>();
        if buffer_size > max_buffer_slots {
            return Err(PyMemoryError::new_err(format!(
                "could not reserve buffer_size={buffer_size} input slots: requested capacity exceeds the platform allocation limit"
            )));
        }
        // Use provided pattern or default to the exact Qwen3 pattern. Compile into a
        // temporary first so an invalid pattern cannot leave pattern/compiled
        // state inconsistent.
        let pattern_str = pattern.unwrap_or_else(|| QWEN3_PATTERN.to_string());
        let compiled_pattern = Regex::new(&pattern_str)
            .map_err(|e| PyValueError::new_err(format!("Invalid regex pattern: {e}")))?;
        // Train transactionally. Move the previous tokenizer state aside
        // without cloning its potentially large merge table, and restore it
        // on *any* iterator, allocation, signal, regex, or merge failure.
        let previous_merges = std::mem::take(&mut self.merges);
        let previous_pattern = std::mem::replace(&mut self.pattern, pattern_str);
        let previous_compiled_pattern =
            std::mem::replace(&mut self.compiled_pattern, compiled_pattern);
        let previous_training_stats = std::mem::replace(&mut self.last_training_stats, TrainingStats {
            memory_limit_bytes: memory_limit_bytes.unwrap_or(0),
            merges_requested: (vocab_size - 256) as u64,
            ..TrainingStats::default()
        });

        let training_result = (|| -> PyResult<()> {

        // A byte-only vocabulary needs no corpus observations. Return before
        // obtaining or consuming the Python iterator and before reserving any
        // ingestion buffers.
        if vocab_size == 256 {
            return Ok(());
        }

        // Account for the Vec<String> capacity before reserving it. This makes
        // tiny budgets fail without consuming even the first Python item.
        let buffer_slots = u64::try_from(buffer_size).map_err(|_| {
            PyMemoryError::new_err(format!(
                "could not reserve buffer_size={buffer_size} input slots: capacity does not fit in u64"
            ))
        })?;
        let initial_buffer_estimate = estimate_training_memory(
            0,
            0,
            0,
            0,
            0,
            buffer_slots,
            (vocab_size - 256) as u64,
        )
        .map_err(TrainingError::into_pyerr)?;
        enforce_memory_limit(
            &mut self.last_training_stats,
            memory_limit_bytes,
            initial_buffer_estimate,
            "input buffer reservation",
        )?;

        // Prepare a true Python iterator object
        let py_iter: pyo3::Py<pyo3::PyAny> = unsafe {
            pyo3::Py::from_owned_ptr_or_err(py, pyo3::ffi::PyObject_GetIter(iterator.as_ptr()))?
        };

        // Global chunk counts
        let mut counts: AHashMap<CompactString, u64> = AHashMap::new();

        // Temporary buffer we refill under the GIL
        let mut buf: Vec<String> = Vec::new();
        buf.try_reserve(buffer_size).map_err(|error| {
            PyMemoryError::new_err(format!(
                "could not reserve buffer_size={buffer_size} input slots: {error}"
            ))
        })?;

        log::info!(
            "Processing sequences from iterator (buffer_size: {})",
            buffer_size
        );
        // Stream ingestion loop: refill under GIL, process without GIL (parallel)
        loop {
            let (exhausted, buffer_bytes) = pyo3::Python::attach(|py| -> PyResult<_> {
                buf.clear();
                let mut buffer_bytes = 0u64;
                let it = py_iter.bind(py);
                loop {
                    if buf.len() >= buffer_size {
                        return Ok((false, buffer_bytes));
                    }
                    let next_obj = unsafe {
                        pyo3::Bound::from_owned_ptr_or_opt(py, pyo3::ffi::PyIter_Next(it.as_ptr()))
                    };
                    match next_obj {
                        Some(obj) => {
                            let py_string = obj.cast::<PyString>().map_err(|error| {
                                PyTypeError::new_err(format!(
                                    "BPE input iterator items must be strings: {error}"
                                ))
                            })?;
                            let value = py_string.to_str()?;
                            let projected_buffer_bytes = buffer_bytes
                                .checked_add(value.len() as u64)
                                .ok_or(TrainingError::CountOverflow(
                                    "counting buffered UTF-8 bytes",
                                ))
                                .map_err(TrainingError::into_pyerr)?;
                            let projected_items = (buf.len() as u64)
                                .checked_add(1)
                                .ok_or(TrainingError::CountOverflow(
                                    "counting buffered strings",
                                ))
                                .map_err(TrainingError::into_pyerr)?;
                            let buffer_estimate = estimate_training_memory(
                                self.last_training_stats.unique_pieces,
                                self.last_training_stats.unique_piece_bytes,
                                self.last_training_stats.pair_position_upper_bound,
                                self.last_training_stats
                                    .pair_position_upper_bound
                                    .min(256 * 256),
                                projected_buffer_bytes,
                                projected_items,
                                (vocab_size - 256) as u64,
                            )
                            .map_err(TrainingError::into_pyerr)?;
                            enforce_memory_limit(
                                &mut self.last_training_stats,
                                memory_limit_bytes,
                                buffer_estimate,
                                "input buffer growth",
                            )?;
                            // Allocate the owned Rust string only after the
                            // projected batch fits the configured budget.
                            buf.push(value.to_owned());
                            buffer_bytes = projected_buffer_bytes;
                        }
                        None => {
                            if pyo3::PyErr::occurred(py) {
                                return Err(pyo3::PyErr::fetch(py));
                            }
                            return Ok((true, buffer_bytes));
                        }
                    }
                }
            })?;
            if buf.is_empty() && exhausted {
                break;
            }

            checked_add_count(
                &mut self.last_training_stats.total_sequences,
                buf.len() as u64,
                "counting input sequences",
            )
            .map_err(TrainingError::into_pyerr)?;

            // Before rayon creates thread-local hash maps, budget the worst
            // possible split: every input byte may become its own distinct
            // regex piece. This is intentionally conservative and happens
            // before any regex-piece map is allocated.
            let worst_case_new_pieces = buffer_bytes
                .checked_add(buf.len() as u64)
                .ok_or(TrainingError::CountOverflow(
                    "estimating regex pieces in an input buffer",
                ))
                .map_err(TrainingError::into_pyerr)?;
            let worst_case_unique_pieces = self
                .last_training_stats
                .unique_pieces
                .checked_add(worst_case_new_pieces)
                .ok_or(TrainingError::CountOverflow(
                    "estimating unique regex pieces",
                ))
                .map_err(TrainingError::into_pyerr)?;
            let worst_case_unique_bytes = self
                .last_training_stats
                .unique_piece_bytes
                .checked_add(buffer_bytes)
                .ok_or(TrainingError::CountOverflow(
                    "estimating unique regex-piece bytes",
                ))
                .map_err(TrainingError::into_pyerr)?;
            let worst_case_pair_positions = self
                .last_training_stats
                .pair_position_upper_bound
                .checked_add(buffer_bytes)
                .ok_or(TrainingError::CountOverflow(
                    "estimating regex-piece pair positions",
                ))
                .map_err(TrainingError::into_pyerr)?;
            let worst_case_transient_items = (buf.len() as u64)
                .checked_add(worst_case_new_pieces)
                .ok_or(TrainingError::CountOverflow(
                    "estimating transient regex-piece items",
                ))
                .map_err(TrainingError::into_pyerr)?;
            let batch_preflight = estimate_training_memory(
                worst_case_unique_pieces,
                worst_case_unique_bytes,
                worst_case_pair_positions,
                worst_case_pair_positions.min(256 * 256),
                buffer_bytes,
                worst_case_transient_items,
                (vocab_size - 256) as u64,
            )
            .map_err(TrainingError::into_pyerr)?;
            enforce_memory_limit(
                &mut self.last_training_stats,
                memory_limit_bytes,
                batch_preflight,
                "regex batch allocation preflight",
            )?;

            let pattern = self.compiled_pattern.clone();
            let local_result: Result<AHashMap<CompactString, u64>, TrainingError> = py.detach(|| {
                buf.par_iter()
                    .try_fold(AHashMap::new, |mut m: AHashMap<CompactString, u64>, s| {
                        for_each_regex_piece(&pattern, s, "BPE ingestion", |piece| {
                            if let Some(count) = m.get_mut(piece) {
                                return checked_add_count(
                                    count,
                                    1,
                                    "counting regex pieces in an input buffer",
                                );
                            }
                            checked_add_count(
                                m.entry(CompactString::from(piece)).or_default(),
                                1,
                                "counting regex pieces in an input buffer",
                            )
                        })?;
                        Ok(m)
                    })
                    .try_reduce(AHashMap::new, |mut a, b| -> Result<_, TrainingError> {
                        for (k, v) in b {
                            checked_add_count(
                                a.entry(k).or_default(),
                                v,
                                "reducing regex-piece counts",
                            )?;
                        }
                        Ok(a)
                    })
            });
            let local = local_result.map_err(TrainingError::into_pyerr)?;
            py.check_signals()?;

            let mut projected_unique_pieces = self.last_training_stats.unique_pieces;
            let mut projected_unique_bytes = self.last_training_stats.unique_piece_bytes;
            let mut projected_pair_positions =
                self.last_training_stats.pair_position_upper_bound;
            for piece in local.keys() {
                if !counts.contains_key(piece) {
                    checked_add_count(
                        &mut projected_unique_pieces,
                        1,
                        "counting unique regex pieces",
                    )
                    .map_err(TrainingError::into_pyerr)?;
                    checked_add_count(
                        &mut projected_unique_bytes,
                        piece.len() as u64,
                        "counting unique regex-piece bytes",
                    )
                    .map_err(TrainingError::into_pyerr)?;
                    checked_add_count(
                        &mut projected_pair_positions,
                        piece.len().saturating_sub(1) as u64,
                        "estimating initial pair-position entries",
                    )
                    .map_err(TrainingError::into_pyerr)?;
                }
            }

            let transient_items = (buf.len() as u64)
                .checked_add(local.len() as u64)
                .ok_or(TrainingError::CountOverflow(
                    "counting buffered and reduced items",
                ))
                .map_err(TrainingError::into_pyerr)?;
            self.last_training_stats.unique_pieces = projected_unique_pieces;
            self.last_training_stats.unique_piece_bytes = projected_unique_bytes;
            self.last_training_stats.pair_position_upper_bound = projected_pair_positions;
            let pair_entry_upper_bound = projected_pair_positions.min(256 * 256);
            let ingestion_estimate = estimate_training_memory(
                projected_unique_pieces,
                projected_unique_bytes,
                projected_pair_positions,
                pair_entry_upper_bound,
                buffer_bytes,
                transient_items,
                (vocab_size - 256) as u64,
            )
            .map_err(TrainingError::into_pyerr)?;
            enforce_memory_limit(
                &mut self.last_training_stats,
                memory_limit_bytes,
                ingestion_estimate,
                "unique-piece ingestion",
            )?;

            // Merge local into global (single-threaded)
            for (k, v) in local {
                checked_add_count(
                    counts.entry(k).or_default(),
                    v,
                    "merging global regex-piece counts",
                )
                .map_err(TrainingError::into_pyerr)?;
            }

            if exhausted {
                break;
            }
        }
        log::info!(
            "Processed {} sequences total, {} unique",
            self.last_training_stats.total_sequences,
            counts.len()
        );

        let materialization_estimate = estimate_training_memory(
            self.last_training_stats.unique_pieces,
            self.last_training_stats.unique_piece_bytes,
            self.last_training_stats.pair_position_upper_bound,
            self.last_training_stats
                .pair_position_upper_bound
                .min(256 * 256),
            0,
            0,
            (vocab_size - 256) as u64,
        )
        .map_err(TrainingError::into_pyerr)?;
        enforce_memory_limit(
            &mut self.last_training_stats,
            memory_limit_bytes,
            materialization_estimate,
            "word materialization preflight",
        )?;
        log::info!(
            "BPE memory preflight: estimated_peak={} bytes, limit={} bytes, unique_pieces={}, unique_piece_bytes={}, pair_position_upper_bound={}",
            self.last_training_stats.estimated_peak_bytes,
            self.last_training_stats.memory_limit_bytes,
            self.last_training_stats.unique_pieces,
            self.last_training_stats.unique_piece_bytes,
            self.last_training_stats.pair_position_upper_bound,
        );

        // Materialization can be large too, so keep it outside the GIL and
        // check Python signals between chunks before entering the merge core.
        py.detach(|| {
            let mut words = Vec::new();
            let mut cvec = Vec::new();
            words.try_reserve(counts.len()).map_err(|error| {
                PyMemoryError::new_err(format!(
                    "could not reserve {} materialized BPE words: {error}",
                    counts.len()
                ))
            })?;
            cvec.try_reserve(counts.len()).map_err(|error| {
                PyMemoryError::new_err(format!(
                    "could not reserve {} materialized BPE counts: {error}",
                    counts.len()
                ))
            })?;
            for (index, (chunk, count)) in counts.into_iter().enumerate() {
                if index > 0 && index % SIGNAL_CHECK_WORD_INTERVAL == 0 {
                    pyo3::Python::attach(|py| py.check_signals())?;
                }
                let mut ids = Vec::new();
                ids.try_reserve(chunk.len()).map_err(|error| {
                    PyMemoryError::new_err(format!(
                        "could not materialize a {}-byte BPE word: {error}",
                        chunk.len()
                    ))
                })?;
                ids.extend(chunk.as_bytes().iter().map(|&byte| byte as u32));
                words.push(Word { ids });
                cvec.push(count);
            }
            pyo3::Python::attach(|py| py.check_signals())?;
            self.train_core_incremental(
                words,
                cvec,
                vocab_size,
                memory_limit_bytes,
                || pyo3::Python::attach(|py| py.check_signals()),
            )
        })
        })();
        if training_result.is_err() {
            self.merges = previous_merges;
            self.pattern = previous_pattern;
            self.compiled_pattern = previous_compiled_pattern;
            self.last_training_stats = previous_training_stats;
        }
        training_result
    }

    /// Return the regex pattern
    pub fn get_pattern(&self) -> String {
        self.pattern.clone()
    }

    /// Statistics and conservative memory estimate from the latest successful training.
    pub fn get_last_training_stats(&self) -> StdHashMap<String, u64> {
        self.last_training_stats.as_map()
    }

    /// Return the vocabulary size (256 base bytes + number of merges)
    #[getter]
    pub fn vocab_size(&self) -> u32 {
        256 + self.merges.len() as u32
    }

    /// Return the mergeable ranks (token bytes -> token id / rank)
    pub fn get_mergeable_ranks(&self) -> PyResult<Vec<(Vec<u8>, u32)>> {
        Ok(self.validated_token_bytes()?
            .into_iter()
            .enumerate()
            .map(|(token_id, bytes)| (bytes, token_id as u32))
            .collect())
    }

    /// Expose exact Rust regex pieces for cross-engine contract tests.
    pub fn pretokenize(&self, text: &str) -> PyResult<Vec<String>> {
        let mut pieces = Vec::new();
        for_each_regex_piece(&self.compiled_pattern, text, "BPE pretokenization", |piece| {
            pieces.push(piece.to_owned());
            Ok(())
        })
        .map_err(TrainingError::into_pyerr)?;
        Ok(pieces)
    }

    /// Encode a string into token IDs. Regex errors and uncovered input are
    /// fatal because skipping either would silently delete source bytes.
    pub fn encode(&self, text: &str) -> PyResult<Vec<u32>> {
        let mut all_ids = Vec::new();

        for_each_regex_piece(&self.compiled_pattern, text, "BPE encoding", |chunk| {
            all_ids.extend(self.encode_piece(chunk));
            Ok(())
        })
        .map_err(TrainingError::into_pyerr)?;

        Ok(all_ids)
    }

    /// Decode token IDs back to a string
    pub fn decode(&self, ids: Vec<u32>) -> PyResult<String> {
        let vocab = self.validated_token_bytes()?;

        // Convert each token id to bytes and concatenate
        let mut bytes = Vec::new();
        for &id in &ids {
            let token_bytes = vocab.get(id as usize).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("Unknown token id: {}", id))
            })?;
            bytes.extend(token_bytes);
        }

        // Qwen3 declares `errors="replace"` for decoding. This also keeps the
        // direct Rust API consistent with the tiktoken inference runtime when a
        // caller decodes an individual UTF-8 fragment token.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Encode multiple texts in parallel using rayon.
    /// Returns a list of token ID vectors, one per input text.
    #[pyo3(signature = (texts))]
    #[pyo3(text_signature = "(self, texts)")]
    pub fn batch_encode(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<u32>>> {
        // Release Python GIL and encode in parallel using rayon
        py.detach(|| {
            texts
                .par_iter()
                .map(|text| self.encode(text))
                .collect::<PyResult<Vec<Vec<u32>>>>()
        })
    }
}

#[pymodule]
fn rustbpe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pyo3_log::init(); // forwards Rust `log` to Python's `logging`
    m.add_class::<Tokenizer>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_merges_match_full_recount() {
        let corpus = [("aaaaa", 4), ("ababab", 3), ("岚涵岚", 2), ("涵岚涵", 2)];
        let words: Vec<_> = corpus
            .iter()
            .map(|(text, _)| Word {
                ids: text.bytes().map(u32::from).collect(),
            })
            .collect();
        let weights: Vec<u64> = corpus.iter().map(|(_, weight)| *weight).collect();
        let mut reference: Vec<_> = words.iter().map(|word| word.ids.clone()).collect();
        let mut expected = StdHashMap::new();
        for id in 256..268 {
            let mut counts = StdHashMap::new();
            for (word, &weight) in reference.iter().zip(&weights) {
                for pair in word.windows(2) {
                    *counts.entry((pair[0], pair[1])).or_insert(0u64) += weight;
                }
            }
            let (pair, _) = counts
                .into_iter()
                .min_by_key(|&(pair, count)| (std::cmp::Reverse(count), pair))
                .expect("test corpus must have enough pairs");
            expected.insert(pair, id);
            for word in &mut reference {
                let mut native = Word { ids: word.clone() };
                let mut updated_counts = StdHashMap::new();
                for old_pair in native.pairs() {
                    *updated_counts.entry(old_pair).or_insert(0i64) += 1;
                }
                for (changed_pair, delta) in native.merge_pair(pair, id) {
                    *updated_counts.entry(changed_pair).or_insert(0) += delta;
                }
                updated_counts.retain(|_, count| *count != 0);
                let mut remaining = word.as_slice();
                let mut merged = Vec::new();
                while let [first, rest @ ..] = remaining {
                    if *first == pair.0 && rest.first() == Some(&pair.1) {
                        merged.push(id);
                        remaining = &rest[1..];
                    } else {
                        merged.push(*first);
                        remaining = rest;
                    }
                }
                assert_eq!(native.ids, merged, "token sequence at merge rank {id}");
                let mut recounted = StdHashMap::new();
                for adjacent in merged.windows(2) {
                    *recounted.entry((adjacent[0], adjacent[1])).or_insert(0i64) += 1;
                }
                assert_eq!(updated_counts, recounted, "pair counts at merge rank {id}");
                *word = merged;
            }
        }
        let mut tokenizer = Tokenizer::new();
        tokenizer
            .train_core_incremental(words, weights, 268, None, || Ok(()))
            .expect("native training must complete");
        for id in 256..268 {
            let expected_pair = expected.iter().find(|&(_, &rank)| rank == id).unwrap().0;
            assert_eq!(tokenizer.merges.get(expected_pair), Some(&id), "merge rank {id}");
        }
    }

    fn pretokenize(text: &str) -> Vec<String> {
        let pattern = Regex::new(QWEN3_PATTERN).expect("Qwen3 regex must compile");
        let mut pieces = Vec::new();
        for_each_regex_piece(&pattern, text, "unit test", |piece| {
            pieces.push(piece.to_string());
            Ok(())
        })
        .expect("Qwen3 regex must cover the complete input");
        pieces
    }

    #[test]
    fn qwen3_default_pattern_isolates_every_numeric_character() {
        assert_eq!(
            pretokenize("358+467"),
            vec!["3", "5", "8", "+", "4", "6", "7"]
        );
    }

    #[test]
    fn qwen3_default_pattern_preserves_unicode_and_newline_coverage() {
        let text = "你好🙂\r\nstate-of-the-art";
        assert_eq!(pretokenize(text).concat(), text);
    }

    #[test]
    fn qwen3_decode_replaces_invalid_utf8() {
        assert_eq!(String::from_utf8_lossy(&[0xE4, 0xB8]), "\u{FFFD}");
    }
}
