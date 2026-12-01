//! WI006: an **offline synthetic** recurrence/state-lifecycle fixture.
//! No GGUF/LLM code, FFI, filesystem, network, model, training or device backends.
//! This is NOT a numerically faithful Qwen3.5, DeltaNet, or attention implementation.
//! Rust is the canonical implementation; scripts/brc/wi006/reference_oracle.py
//! is an independent, non-authoritative mathematical reference.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const CORE_START: u8 = 12;
pub const CORE_END: u8 = 15;
pub const SYNTHETIC_WEIGHT_ID: &str = "brc-wi006-synthetic-w-v1";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gate { Disabled, Zero, Fixed(f64) }

// A controller label alone is not enough to protect recurrent state. This
// internal key also binds the precise controller mode and fixed scalar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateKey { Disabled, Zero, Fixed(u64) }

impl From<Gate> for GateKey {
    fn from(value: Gate) -> Self {
        match value {
            Gate::Disabled => GateKey::Disabled,
            Gate::Zero => GateKey::Zero,
            Gate::Fixed(scale) => GateKey::Fixed(scale.to_bits()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    None, AliasGdn, AliasKv, ShiftTokenPosition, CancelAfterPass(u8),
    ReuseFoldedActivation, CorruptState, UnsupportedBackend,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fail {
    BadPlan, InvalidInput, InvalidSequence, InvalidPosition,
    IdentityDrift, StaleHistory, AliasedState, FoldedActivationAlias,
    UnsupportedBackend, ResourceLimit, Cancelled, ProhibitedResource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind { GdnConv, GdnMatrix, AttentionK, AttentionV }

impl Kind {
    const ALL: [Kind; 4] = [Kind::GdnConv, Kind::GdnMatrix, Kind::AttentionK, Kind::AttentionV];
    const fn layer(self) -> u8 {
        match self { Kind::GdnConv | Kind::GdnMatrix => 12, Kind::AttentionK | Kind::AttentionV => 15 }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct StateKey {
    pub sequence: String,
    pub physical_layer: u8,
    pub pass: u8,
    pub kind: Kind,
}

#[derive(Debug, Clone, PartialEq)]
struct Sample { token_position: u32, value: f64 }

#[derive(Debug, Clone, PartialEq, Eq)]
struct SequenceRecord {
    next_position: u32,
    passes: u8,
    source_id: String,
    controller_id: String,
    gate_key: GateKey,
}

#[derive(Debug, Default, Clone, PartialEq)]
struct Store {
    history: BTreeMap<StateKey, Vec<Sample>>,
    sequences: BTreeMap<String, SequenceRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    pub max_logical_ops: usize,
    pub max_state_bytes_estimate: usize,
    /// Cooperative per-token deadline, not an OS-enforced timeout.
    pub max_wall_duration: Duration,
}
impl Default for Bounds {
    fn default() -> Self {
        Self { max_logical_ops: 64, max_state_bytes_estimate: 1_048_576, max_wall_duration: Duration::from_secs(60) }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub passes: u8,
    pub core_start: u8,
    pub core_end: u8,
    pub source_id: String,
    pub controller_id: String,
    pub gate: Gate,
    pub backend: &'static str,
    pub bounds: Bounds,
}

impl Plan {
    pub fn synthetic(passes: u8, gate: Gate) -> Self {
        Self {
            passes, core_start: CORE_START, core_end: CORE_END,
            source_id: "brc-fixture-source-v1".into(),
            controller_id: "brc-fixture-controller-v1".into(),
            gate, backend: "synthetic_cpu", bounds: Bounds::default(),
        }
    }
    fn validate(&self) -> Result<(), Fail> {
        if !(1..=3).contains(&self.passes)
            || self.core_start != CORE_START || self.core_end != CORE_END
            || self.source_id.is_empty() || self.controller_id.is_empty() {
            return Err(Fail::BadPlan);
        }
        if self.backend != "synthetic_cpu" { return Err(Fail::UnsupportedBackend); }
        if let Gate::Fixed(g) = self.gate {
            if !g.is_finite() { return Err(Fail::InvalidInput); }
        }
        if self.bounds.max_logical_ops < self.passes as usize * 4
            || self.bounds.max_wall_duration.is_zero() {
            return Err(Fail::ResourceLimit);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Trace {
    pub prelude_calls: u32,
    pub core_calls: u32,
    pub gate_calls: u32,
    pub coda_calls: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    pub logits: [f64; 2],
    pub each_pass: Vec<[f64; 2]>,
    pub trace: Trace,
}

#[derive(Debug, Clone)]
pub struct Step<'a> {
    pub sequence: &'a str,
    pub token_position: u32,
    pub token: [f64; 2],
    /// Presence of any path/resource handle is prohibited by this synthetic fixture.
    pub external_resource: Option<&'a str>,
}

impl<'a> Step<'a> {
    pub fn new(sequence: &'a str, token_position: u32, token: [f64; 2]) -> Self {
        Self { sequence, token_position, token, external_resource: None }
    }
}

#[derive(Debug, Clone)]
pub struct SyntheticEngine {
    // Every pass borrows the same immutable object: no per-pass weight clones.
    weights: Arc<[[f64; 2]; 2]>,
    store: Store,
}

impl Default for SyntheticEngine {
    fn default() -> Self { Self::new() }
}

impl SyntheticEngine {
    pub fn new() -> Self {
        Self { weights: Arc::new([[2.0, 0.0], [0.0, 2.0]]), store: Store::default() }
    }

    pub fn weight_identity(&self) -> (&'static str, *const [[f64; 2]; 2]) {
        (SYNTHETIC_WEIGHT_ID, Arc::as_ptr(&self.weights))
    }

    pub fn committed_samples(&self) -> usize {
        self.store.history.values().map(Vec::len).sum()
    }

    pub fn next_position(&self, seq: &str) -> Option<u32> {
        self.store.sequences.get(seq).map(|s| s.next_position)
    }

    pub fn state_value(&self, seq: &str, pass: u8, kind: Kind) -> Option<f64> {
        self.store.history.get(&StateKey {
            sequence: seq.to_owned(), physical_layer: kind.layer(), pass, kind
        }).and_then(|v| v.last()).map(|s| s.value)
    }

    pub fn run(&mut self, plan: &Plan, step: &Step<'_>) -> Result<StepReport, Fail> {
        self.run_with_fault(plan, step, Fault::None)
    }

    // Synthetic fault injection only. It MUST NOT be bound to a model runtime.
    pub fn run_with_fault(
        &mut self, plan: &Plan, step: &Step<'_>, fault: Fault,
    ) -> Result<StepReport, Fail> {
        plan.validate()?;
        let started = Instant::now();
        if step.external_resource.is_some() { return Err(Fail::ProhibitedResource); }
        if step.sequence.is_empty() || step.sequence.len() > 128 {
            return Err(Fail::InvalidSequence);
        }
        if step.token.iter().any(|v| !v.is_finite()) {
            return Err(Fail::InvalidInput);
        }
        if fault == Fault::UnsupportedBackend { return Err(Fail::UnsupportedBackend); }
        if fault == Fault::ShiftTokenPosition { return Err(Fail::InvalidPosition); }
        if fault == Fault::CorruptState { return Err(Fail::StaleHistory); }

        if let Some(meta) = self.store.sequences.get(step.sequence) {
            if meta.passes != plan.passes || meta.source_id != plan.source_id
                || meta.controller_id != plan.controller_id
                || meta.gate_key != GateKey::from(plan.gate) {
                return Err(Fail::IdentityDrift);
            }
            if meta.next_position != step.token_position {
                return Err(Fail::InvalidPosition);
            }
        } else if step.token_position != 0 {
            return Err(Fail::InvalidPosition);
        }

        // This is a deterministic *logical* bound, NOT measured RSS or wall time.
        let state_count = self.committed_samples()
            .checked_add(plan.passes as usize * Kind::ALL.len())
            .ok_or(Fail::ResourceLimit)?;
        let bytes_estimate = state_count
            .checked_mul(std::mem::size_of::<Sample>() + 128)
            .ok_or(Fail::ResourceLimit)?;
        if bytes_estimate > plan.bounds.max_state_bytes_estimate {
            return Err(Fail::ResourceLimit);
        }

        let h0 = [step.token[0] + 1.0, step.token[1] - 1.0];
        let mut trace = Trace { prelude_calls: 1, ..Trace::default() };
        let mut prior_message = [0.0, 0.0];
        let mut first_folded_input: Option<[f64; 2]> = None;
        let mut results = Vec::with_capacity(plan.passes as usize);
        let mut pending: Vec<(StateKey, Sample)> = Vec::with_capacity(4 * plan.passes as usize);
        let mut pending_keys = BTreeSet::<StateKey>::new();

        for pass in 0..plan.passes {
            if started.elapsed() >= plan.bounds.max_wall_duration {
                return Err(Fail::ResourceLimit);
            }
            // All four previous-token state types are validated before the core reads them.
            let previous = self.read_own_history(step.sequence, step.token_position, pass)?;
            let message = match plan.gate {
                Gate::Disabled => [0.0, 0.0],
                Gate::Zero => { trace.gate_calls += 1; [0.0, 0.0] },
                Gate::Fixed(scale) => {
                    trace.gate_calls += 1;
                    [prior_message[0] * scale, prior_message[1] * scale]
                }
            };
            let input = [h0[0] + message[0], h0[1] + message[1]];
            let folded = [(input[0] + input[1]) / 2.0,
                              (input[0] - input[1]) / 2.0];
            if let Some(first_input) = first_folded_input {
                if fault == Fault::ReuseFoldedActivation && input != first_input {
                    // Reject invalid cross-pass reuse before reading another pass's
                    // folded activation; no discarded assignment is required.
                    return Err(Fail::FoldedActivationAlias);
                }
            } else {
                first_folded_input = Some(input);
            }
            let history_bonus = previous.iter().copied().sum::<f64>() * 0.125;
            let output = [
                self.weights[0][0] * folded[0] + self.weights[0][1] * folded[1] + history_bonus,
                self.weights[1][0] * folded[0] + self.weights[1][1] * folded[1] + history_bonus,
            ];
            if output.iter().any(|x| !x.is_finite()) { return Err(Fail::InvalidInput); }
            trace.core_calls += 1;

            let updates = [output[0], output[1], output[0] + 0.25, output[1] - 0.25];
            for (kind, value) in Kind::ALL.into_iter().zip(updates) {
                let key_pass = match (fault, kind, pass) {
                    (Fault::AliasGdn, Kind::GdnConv, p) if p > 0 => 0,
                    (Fault::AliasKv, Kind::AttentionK, p) if p > 0 => 0,
                    _ => pass,
                };
                let key = StateKey {
                    sequence: step.sequence.to_owned(),
                    physical_layer: kind.layer(), pass: key_pass, kind,
                };
                if !pending_keys.insert(key.clone()) {
                    return Err(Fail::AliasedState);
                }
                pending.push((key, Sample { token_position: step.token_position, value }));
            }
            results.push(output);
            prior_message = output;
            if fault == Fault::CancelAfterPass(pass) { return Err(Fail::Cancelled); }
        }
        let last = *results.last().ok_or(Fail::BadPlan)?;
        let logits = [h0[0] + last[0], h0[1] + last[1]];
        if logits.iter().any(|x| !x.is_finite()) { return Err(Fail::InvalidInput); }
        trace.coda_calls = 1;

        // Atomic commit: all checked updates are assembled into a clone before publication.
        // Existing state is never touched on an error path or partial token.
        let mut candidate = self.store.clone();
        for (key, sample) in pending {
            let history = candidate.history.entry(key).or_default();
            if history.last().is_some_and(|s| s.token_position >= sample.token_position) {
                return Err(Fail::StaleHistory);
            }
            history.push(sample);
        }
        let next_position = step.token_position.checked_add(1).ok_or(Fail::InvalidPosition)?;
        candidate.sequences.insert(step.sequence.to_owned(), SequenceRecord {
            next_position, passes: plan.passes, source_id: plan.source_id.clone(),
            controller_id: plan.controller_id.clone(),
            gate_key: GateKey::from(plan.gate),
        });
        // Fail closed on a cooperative elapsed-time limit before publishing
        // the scratch transaction. This does not preempt a blocked operation.
        if started.elapsed() >= plan.bounds.max_wall_duration {
            return Err(Fail::ResourceLimit);
        }
        self.store = candidate;
        Ok(StepReport { logits, each_pass: results, trace })
    }

    fn read_own_history(
        &self, sequence: &str, position: u32, pass: u8,
    ) -> Result<[f64; 4], Fail> {
        let mut result = [0.0; 4];
        for (index, kind) in Kind::ALL.into_iter().enumerate() {
            let key = StateKey {
                sequence: sequence.to_owned(), physical_layer: kind.layer(), pass, kind,
            };
            match (position, self.store.history.get(&key)) {
                (0, None) => {},
                (0, Some(_)) => return Err(Fail::StaleHistory),
                (p, Some(history)) => {
                    let last = history.last().ok_or(Fail::StaleHistory)?;
                    if last.token_position != p - 1 || !last.value.is_finite() {
                        return Err(Fail::StaleHistory);
                    }
                    result[index] = last.value;
                }
                (_, None) => return Err(Fail::StaleHistory),
            }
        }
        Ok(result)
    }

    pub fn fork_sequence(&mut self, from: &str, to: &str) -> Result<(), Fail> {
        if from == to || to.is_empty() || to.len() > 128 || self.store.sequences.contains_key(to) {
            return Err(Fail::InvalidSequence);
        }
        let meta = self.store.sequences.get(from).ok_or(Fail::InvalidSequence)?.clone();
        let mut candidate = self.store.clone();
        candidate.sequences.insert(to.to_owned(), meta);
        for (key, values) in &self.store.history {
            if key.sequence == from {
                let mut fork_key = key.clone();
                fork_key.sequence = to.to_owned();
                candidate.history.insert(fork_key, values.clone()); // deep copy state
            }
        }
        self.store = candidate;
        Ok(())
    }

    pub fn rollback_from(&mut self, seq: &str, first_removed: u32) -> Result<(), Fail> {
        let meta = self.store.sequences.get(seq).ok_or(Fail::InvalidSequence)?;
        if first_removed > meta.next_position { return Err(Fail::InvalidPosition); }
        let mut candidate = self.store.clone();
        for (key, values) in candidate.history.iter_mut() {
            if key.sequence == seq {
                values.retain(|sample| sample.token_position < first_removed);
            }
        }
        candidate.history.retain(|_, values| !values.is_empty());
        if let Some(meta) = candidate.sequences.get_mut(seq) {
            meta.next_position = first_removed;
        }
        self.store = candidate;
        Ok(())
    }

    pub fn delete_sequence(&mut self, seq: &str) -> Result<(), Fail> {
        if self.store.sequences.remove(seq).is_none() {
            return Err(Fail::InvalidSequence);
        }
        self.store.history.retain(|key, _| key.sequence != seq);
        Ok(())
    }
}

/// Independent one-pass oracle: no recurrence state, no gate or stored weight handle.
/// This is intentionally not implemented by calling SyntheticEngine::run.
pub fn one_pass_oracle(token: [f64; 2]) -> [f64; 2] {
    let a = token[0] + 1.0;
    let b = token[1] - 1.0;
    let left = a + b;
    let right = a - b;
    [a + left, b + right]
}

/// Classification is deliberately separate from correctness claims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonClass { Identical, NumericalChangeOnly, StrictImprovement, Regression }
pub fn classify(
    baseline: [f64; 2], candidate: [f64; 2], baseline_correct: bool, candidate_correct: bool,
) -> ComparisonClass {
    match (baseline_correct, candidate_correct) {
        (false, true) => ComparisonClass::StrictImprovement,
        (true, false) => ComparisonClass::Regression,
        _ if baseline == candidate => ComparisonClass::Identical,
        _ => ComparisonClass::NumericalChangeOnly,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan(k: u8) -> Plan { Plan::synthetic(k, Gate::Fixed(0.5)) }
    fn step<'a>(seq: &'a str, pos: u32, a: f64, b: f64) -> Step<'a> {
        Step::new(seq, pos, [a, b])
    }
    fn assert_same_store(before: &SyntheticEngine, after: &SyntheticEngine) {
        assert_eq!(before.store, after.store);
    }
    #[test] fn brc_syn_001_k1_oracle_and_one_call_each() {
        let mut e = SyntheticEngine::new();
        let mut p = plan(1); p.gate = Gate::Disabled;
        let x = step("a", 0, 2.0, 1.0);
        let r = e.run(&p, &x).unwrap();
        assert_eq!(r.logits, one_pass_oracle(x.token));
        assert_eq!(r.trace, Trace { prelude_calls: 1, core_calls: 1, gate_calls: 0, coda_calls: 1 });
        assert_eq!(e.committed_samples(), 4);
    }
    #[test] fn brc_syn_002_two_and_three_analytic_passes() {
        for (k, expected, final_out) in [
            (2, [9.0, 3.0], [6.0, 3.0]),
            (3, [10.5, 4.5], [7.5, 4.5]),
        ] {
            let mut e = SyntheticEngine::new();
            let r = e.run(&plan(k), &step("a", 0, 2.0, 1.0)).unwrap();
            assert_eq!(r.logits, expected);
            assert_eq!(*r.each_pass.last().unwrap(), final_out);
            assert_eq!(r.trace.core_calls, k as u32);
            assert_eq!(e.committed_samples(), k as usize * 4);
        }
    }
    #[test] fn brc_syn_003_alias_gdn_fails_without_commit() {
        let mut e = SyntheticEngine::new(); let before = e.clone();
        assert_eq!(e.run_with_fault(&plan(2), &step("a",0,2.0,1.0),Fault::AliasGdn), Err(Fail::AliasedState));
        assert_same_store(&before,&e);
    }
    #[test] fn brc_syn_004_sequence_isolation() {
        let mut e = SyntheticEngine::new();
        e.run(&plan(3),&step("a",0,2.0,1.0)).unwrap();
        e.run(&plan(3),&step("b",0,3.0,5.0)).unwrap();
        let a = e.state_value("a",2,Kind::AttentionV);
        let b = e.state_value("b",2,Kind::AttentionV);
        assert_ne!(a,b);
        assert_eq!(e.next_position("a"),Some(1));
        assert_eq!(e.next_position("b"),Some(1));
    }
    #[test] fn brc_syn_005_kv_alias_fails_without_commit() {
        let mut e = SyntheticEngine::new(); let before = e.clone();
        assert_eq!(e.run_with_fault(&plan(2), &step("a",0,2.0,1.0),Fault::AliasKv), Err(Fail::AliasedState));
        assert_same_store(&before,&e);
    }
    #[test] fn brc_syn_006_inconsistent_recurrent_history_fails() {
        let mut e = SyntheticEngine::new();
        e.run(&plan(2), &step("a",0,2.0,1.0)).unwrap();
        let key = StateKey {sequence:"a".into(),physical_layer:12,pass:1,kind:Kind::GdnMatrix};
        e.store.history.remove(&key);
        let before = e.clone();
        assert_eq!(e.run(&plan(2),&step("a",1,1.0,2.0)),Err(Fail::StaleHistory));
        assert_same_store(&before,&e);
    }
    #[test] fn brc_syn_007_same_position_across_passes() {
        let mut e = SyntheticEngine::new();
        assert_eq!(e.run_with_fault(&plan(2),&step("a",0,2.0,1.0),Fault::ShiftTokenPosition),Err(Fail::InvalidPosition));
        e.run(&plan(2),&step("a",0,2.0,1.0)).unwrap();
        for (key, hist) in &e.store.history {
            assert_eq!(key.pass <= 1,true);
            assert_eq!(hist[0].token_position,0);
        }
    }
    #[test] fn brc_syn_008_cancel_and_exact_replay() {
        let mut e = SyntheticEngine::new(); let before = e.clone();
        assert_eq!(e.run_with_fault(&plan(3),&step("a",0,2.0,1.0),Fault::CancelAfterPass(1)),Err(Fail::Cancelled));
        assert_same_store(&before,&e);
        let replay = e.run(&plan(3),&step("a",0,2.0,1.0)).unwrap();
        let mut fresh = SyntheticEngine::new();
        assert_eq!(replay,fresh.run(&plan(3),&step("a",0,2.0,1.0)).unwrap());
    }
    #[test] fn brc_syn_009_fork_and_rollback_deep_copy() {
        let mut e = SyntheticEngine::new();
        e.run(&plan(2),&step("a",0,2.0,1.0)).unwrap();
        e.fork_sequence("a","b").unwrap();
        e.run(&plan(2),&step("b",1,4.0,2.0)).unwrap();
        assert_eq!(e.next_position("a"),Some(1));
        assert_eq!(e.next_position("b"),Some(2));
        e.rollback_from("b",1).unwrap();
        let rb = e.run(&plan(2),&step("b",1,1.0,4.0)).unwrap();
        assert!(rb.logits.iter().all(|x|x.is_finite()));
        e.delete_sequence("b").unwrap();
        assert_eq!(e.next_position("b"),None);
        assert_eq!(e.next_position("a"),Some(1));
    }
    #[test] fn brc_syn_010_bad_pass_count_and_layer() {
        let mut e = SyntheticEngine::new();
        for k in [0,4] {assert_eq!(e.run(&plan(k),&step("a",0,2.0,1.0)),Err(Fail::BadPlan));}
        let mut p = plan(2); p.core_end=32;
        assert_eq!(e.run(&p,&step("a",0,2.0,1.0)),Err(Fail::BadPlan));
        assert_eq!(e.committed_samples(),0);
    }
    #[test] fn brc_syn_011_source_controller_and_position_drift() {
        let mut e = SyntheticEngine::new();
        e.run(&plan(2),&step("a",0,2.0,1.0)).unwrap();
        let mut changed=plan(2); changed.source_id="new".into();
        assert_eq!(e.run(&changed,&step("a",1,2.0,1.0)),Err(Fail::IdentityDrift));
        changed=plan(2); changed.controller_id="new".into();
        assert_eq!(e.run(&changed,&step("a",1,2.0,1.0)),Err(Fail::IdentityDrift));
        // Reusing the same label with a changed gate must not reuse the
        // previous controller's GDN/KV-like histories.
        for alternative in [Gate::Fixed(0.75), Gate::Zero, Gate::Disabled] {
            changed=plan(2); changed.gate=alternative;
            let saved=e.clone();
            assert_eq!(e.run(&changed,&step("a",1,2.0,1.0)),Err(Fail::IdentityDrift));
            assert_same_store(&saved,&e);
        }
        assert_eq!(e.run(&plan(2),&step("a",2,2.0,1.0)),Err(Fail::InvalidPosition));
        assert_eq!(e.next_position("a"),Some(1));
    }
    #[test] fn brc_syn_012_non_finite_and_limits() {
        let mut e = SyntheticEngine::new();
        let before=e.clone();
        assert_eq!(e.run(&plan(2),&step("a",0,f64::NAN,1.0)),Err(Fail::InvalidInput));
        let mut p=plan(2);p.bounds.max_logical_ops=7;
        assert_eq!(e.run(&p,&step("a",0,2.0,1.0)),Err(Fail::ResourceLimit));
        p=plan(2);p.bounds.max_state_bytes_estimate=1;
        assert_eq!(e.run(&p,&step("a",0,2.0,1.0)),Err(Fail::ResourceLimit));
        p=plan(2);p.bounds.max_wall_duration=Duration::ZERO;
        assert_eq!(e.run(&p,&step("a",0,2.0,1.0)),Err(Fail::ResourceLimit));
        assert_same_store(&before,&e);
    }
    #[test] fn brc_syn_013_changed_logits_not_accuracy() {
        assert_eq!(classify([1.0,0.0],[1.1,0.0],false,false),ComparisonClass::NumericalChangeOnly);
        assert_eq!(classify([1.0,0.0],[1.1,0.0],false,true),ComparisonClass::StrictImprovement);
        assert_eq!(classify([1.0,0.0],[1.1,0.0],true,false),ComparisonClass::Regression);
    }
    #[test] fn brc_syn_014_prohibit_any_external_resource() {
        let mut e=SyntheticEngine::new();
        let mut s=step("a",0,2.0,1.0);
        s.external_resource=Some("D:/some-model.gguf");
        assert_eq!(e.run(&plan(2),&s),Err(Fail::ProhibitedResource));
        assert_eq!(e.committed_samples(),0);
    }
    #[test] fn brc_syn_015_fold_cache_is_pass_activation_specific() {
        let mut e=SyntheticEngine::new();let before=e.clone();
        assert_eq!(e.run_with_fault(&plan(3),&step("a",0,2.0,1.0),Fault::ReuseFoldedActivation),Err(Fail::FoldedActivationAlias));
        assert_same_store(&before,&e);
    }
    #[test] fn brc_syn_016_backend_must_support_state_ownership() {
        let mut e=SyntheticEngine::new();let mut p=plan(2);
        p.backend="unknown_gpu";
        assert_eq!(e.run(&p,&step("a",0,2.0,1.0)),Err(Fail::UnsupportedBackend));
        assert_eq!(e.run_with_fault(&plan(2),&step("a",0,2.0,1.0),Fault::UnsupportedBackend),Err(Fail::UnsupportedBackend));
    }
    #[test] fn zero_and_disabled_numerically_equal_but_distinct_traces() {
        let mut a=SyntheticEngine::new();let mut b=SyntheticEngine::new();
        let r=a.run(&Plan::synthetic(1,Gate::Disabled),&step("a",0,2.0,1.0)).unwrap();
        let s=b.run(&Plan::synthetic(1,Gate::Zero),&step("a",0,2.0,1.0)).unwrap();
        assert_eq!(r.logits,s.logits);
        assert_eq!(r.trace.gate_calls,0);
        assert_eq!(s.trace.gate_calls,1);
    }
    #[test] fn shared_weight_handle_across_passes_and_engine_clone() {
        let mut a=SyntheticEngine::new();
        let ptr=a.weight_identity().1;
        a.run(&plan(3),&step("a",0,2.0,1.0)).unwrap();
        assert_eq!(a.weight_identity().1,ptr);
        let b=a.clone();
        assert_eq!(b.weight_identity().1,ptr);
        assert_eq!(Arc::strong_count(&a.weights),2);
    }
    #[test] fn rollback_to_zero_resets_all_pass_histories() {
        let mut e=SyntheticEngine::new();
        e.run(&plan(3),&step("a",0,2.0,1.0)).unwrap();
        e.run(&plan(3),&step("a",1,1.0,2.0)).unwrap();
        e.rollback_from("a",0).unwrap();
        assert_eq!(e.next_position("a"),Some(0));
        assert_eq!(e.committed_samples(),0);
        let r=e.run(&plan(3),&step("a",0,2.0,1.0)).unwrap();
        assert_eq!(r.logits,[10.5,4.5]);
    }
    #[test] fn repeated_token_same_position_is_rejected() {
        let mut e=SyntheticEngine::new();
        e.run(&plan(1),&step("a",0,2.0,1.0)).unwrap();
        let saved=e.clone();
        assert_eq!(e.run(&plan(1),&step("a",0,2.0,1.0)),Err(Fail::InvalidPosition));
        assert_same_store(&saved,&e);
    }
}
