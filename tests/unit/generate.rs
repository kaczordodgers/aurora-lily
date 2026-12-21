use super::*;

#[test]
fn draft_budget_reserves_the_pending_draw_and_rechecks_after_acceptance() {
    let budget = DraftBudget { max_tokens: 12, greedy: true, can_trim: true };
    // Each case starts after the prefill or a resume. A full miss still
    // emits one draw before the queued proposals can be used.
    for (generated, current, queued) in
        [(1, 7, 7), (4, 7, 6), (8, 3, 2), (9, 2, 1), (10, 1, 0), (11, 0, 0), (12, 0, 0)]
    {
        assert_eq!(7.min(budget.allowance(generated)), current);
        assert_eq!(7.min(budget.queued_allowance(generated)), queued);
    }
    // Two accepted proposals plus the fresh draw leave one last draw.
    // The two proposals already in flight are now both unnecessary.
    let queued = budget.queued_allowance(8);
    assert_eq!(queued.min(budget.allowance(8 + 2 + 1)), 0);
}

#[test]
fn draft_budget_preserves_seeded_chains_and_fixed_verification_widths() {
    let fixed = DraftBudget { max_tokens: 5, greedy: true, can_trim: false };
    assert_eq!(3.min(fixed.allowance(4)), 3);
    assert_eq!(3.min(fixed.queued_allowance(3)), 3);
    assert_eq!(3.min(fixed.queued_allowance(4)), 0);
    for can_trim in [true, false] {
        let sampled = DraftBudget { max_tokens: 5, greedy: false, can_trim };
        for generated in 1..5 {
            assert_eq!(3.min(sampled.allowance(generated)), 3);
            assert_eq!(3.min(sampled.queued_allowance(generated)), 3);
        }
    }
}

#[test]
fn stop_token_at_the_generation_limit_still_counts_as_stopped() {
    assert!(ends_with_stop_token(&[10, 99], &[99, 100]));
    assert!(!ends_with_stop_token(&[10, 98], &[99, 100]));
    assert!(!ends_with_stop_token(&[], &[99, 100]));
}

/// What `on_token` saw, and a callback that asks to stop at `stop_at`.
fn recorder(
    stop_at: Option<u32>,
) -> (std::rc::Rc<RefCell<Vec<u32>>>, impl FnMut(u32) -> Result<bool>) {
    let seen = std::rc::Rc::new(RefCell::new(Vec::new()));
    let log = seen.clone();
    (seen, move |t| {
        log.borrow_mut().push(t);
        Ok(Some(t) != stop_at)
    })
}

#[test]
fn an_inserted_group_is_emitted_whole_even_when_the_callback_stops() {
    // A close in front of a draw: the close, then the draw.
    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end =
        emit_acted(Action::Before(vec![7, 8]), 9, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(end, None);
    assert_eq!(tokens, [1, 2, 7, 8, 9]);
    assert_eq!(*seen.borrow(), [7, 8, 9]);

    // A close after a draw, the callback stopping at the draw (a stop
    // string, a departed client, a preemption): the close still follows,
    // and the generation ends after it.
    let (seen, mut cb) = recorder(Some(9));
    let mut tokens = vec![1];
    let end =
        emit_acted(Action::After(vec![7, 8]), 9, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(end, Some(FinishReason::Callback));
    assert_eq!(tokens, [1, 9, 7, 8]);
    assert_eq!(*seen.borrow(), [9, 7, 8]);

    // Stopped inside the group: still whole.
    let (_, mut cb) = recorder(Some(7));
    let mut tokens = vec![];
    let end = push_group(&mut tokens, &[7, 8, 9], 100, &mut cb).unwrap();
    assert_eq!(
        (end, tokens.as_slice()),
        (Some(FinishReason::Callback), &[7, 8, 9][..])
    );

    assert!(emit_acted(Action::Keep, 9, &mut vec![], 100, &mut cb).is_err());
}

#[test]
fn only_the_length_cuts_an_inserted_group_short() {
    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end =
        emit_acted(Action::After(vec![7, 8, 9]), 5, &mut tokens, 4, &mut cb).unwrap();
    assert_eq!(end, Some(FinishReason::Length));
    assert_eq!(tokens, [1, 2, 5, 7]);
    assert_eq!(*seen.borrow(), [5, 7]);
    // Exactly at the length: the group fits and the generation ends.
    let (_, mut cb) = recorder(None);
    let mut tokens = vec![1];
    let end = push_group(&mut tokens, &[7, 8], 3, &mut cb).unwrap();
    assert_eq!((end, tokens.as_slice()), (Some(FinishReason::Length), &[1, 7, 8][..]));
    // A close in front of a draw that does not fit leaves the draw out.
    let (_, mut cb) = recorder(None);
    let mut tokens = vec![1];
    let end =
        emit_acted(Action::Before(vec![7, 8]), 9, &mut tokens, 3, &mut cb).unwrap();
    assert_eq!((end, tokens.as_slice()), (Some(FinishReason::Length), &[1, 7, 8][..]));
}

/// A stop token the control replaces: dropped, the close alone emitted and
/// the generation goes on; at the length it is cut like any group, and a
/// callback stop inside it waits for its end.
#[test]
fn a_replaced_stop_token_is_dropped_and_the_close_emitted_in_its_place() {
    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end =
        emit_acted(Action::Replace(vec![7, 8]), 99, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(end, None, "the generation goes on");
    assert_eq!(tokens, [1, 2, 7, 8]);
    assert_eq!(*seen.borrow(), [7, 8], "the stop token is never delivered");

    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end = emit_acted(Action::Replace(vec![7, 8, 9]), 99, &mut tokens, 4, &mut cb)
        .unwrap();
    assert_eq!(
        (end, tokens.as_slice()),
        (Some(FinishReason::Length), &[1, 2, 7, 8][..])
    );
    assert_eq!(*seen.borrow(), [7, 8]);

    let (seen, mut cb) = recorder(Some(7));
    let mut tokens = vec![1];
    let end =
        emit_acted(Action::Replace(vec![7, 8]), 99, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(
        (end, tokens.as_slice()),
        (Some(FinishReason::Callback), &[1, 7, 8][..])
    );
    assert_eq!(*seen.borrow(), [7, 8]);
}

/// The `max_tokens` boundary for every kind of insertion: one short of the
/// limit, at it, and already at it.
#[test]
fn every_insertion_stops_exactly_at_max_tokens() {
    let groups = [
        (Action::Before(vec![7, 8]), vec![7, 8, 9]),
        (Action::After(vec![7, 8]), vec![9, 7, 8]),
        (Action::Replace(vec![7, 8]), vec![7, 8]),
    ];
    for (action, whole) in groups {
        for room in 0..=whole.len() + 1 {
            let (seen, mut cb) = recorder(None);
            let mut tokens = vec![1];
            let max = 1 + room;
            let end = emit_acted(action.clone(), 9, &mut tokens, max, &mut cb).unwrap();
            let fits = room.min(whole.len());
            // `After` emits its draw whatever the room (its loop checked
            // the length before the draw was made).
            let fits =
                if matches!(action, Action::After(_)) { fits.max(1) } else { fits };
            assert_eq!(&tokens[1..], &whole[..fits], "{action:?} with room {room}");
            assert_eq!(*seen.borrow(), whole[..fits], "{action:?} with room {room}");
            let expected = (tokens.len() >= max).then_some(FinishReason::Length);
            assert_eq!(end, expected, "{action:?} with room {room}");
        }
    }
}

#[test]
fn ignore_eos_skips_model_stop_tokens_but_keeps_explicit_stops() {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {"a": 0, "<eos>": 99, "<custom>": 100},
            "unk_token": "a"
        }
    })
    .to_string();
    let inner = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let tokenizer =
        Tokenizer::new(inner, &serde_json::Value::Null, String::new()).unwrap();
    let generator = Generator { tokenizer, stop_tokens: vec![99] };
    let greedy = SamplingParams::greedy();

    let normal = GenerateOptions {
        max_tokens: 16,
        sampling: &greedy,
        stop_tokens: &[100],
        ignore_eos: false,
        drafts: 0,
        thinking: None,
    };
    assert!(generator.is_stop(99, &normal));
    assert!(generator.is_stop(100, &normal));
    assert!(!generator.is_stop(0, &normal));

    let ignored = GenerateOptions { ignore_eos: true, ..normal };
    assert!(!generator.is_stop(99, &ignored));
    assert!(generator.is_stop(100, &ignored));
    assert!(!generator.is_stop(0, &ignored));
}

#[test]
fn context_copy_bypass_matches_suffix_and_respects_hard_cap_7() {
    let max_copy = NARROW_COPY;

    // Build a prompt containing a 40-token block, then replay its first 12 tokens.
    let mut copy = ContextCopy::with_wide_window(true, false);
    let block: Vec<u32> = (100..140).collect();
    copy.ingest(&block);
    copy.ingest(&[999, 998, 997]);
    copy.ingest(&block[..12]);

    // Suffix match hits -> neural draft pass bypassed, capped at <= 7 drafts.
    let bypass = copy_suffix_bypass(&copy, max_copy, 64, false)
        .expect("12-token suffix match must trigger neural-draft bypass");
    assert_eq!(bypass, &block[12..19]);
    assert!(bypass.len() <= 7);

    // Remaining token allowance strictly trims copy drafts.
    let trimmed = copy_suffix_bypass(&copy, max_copy, 3, false)
        .expect("allowance=3 should still propose 3 copy drafts");
    assert_eq!(trimmed, &block[12..15]);
    assert!(copy_suffix_bypass(&copy, max_copy, 1, false).is_none());
    assert!(copy_suffix_bypass(&copy, max_copy, 0, false).is_none());

    // Checkpoint step disables bypass so the state rests cleanly before snapshotting.
    assert!(copy_suffix_bypass(&copy, max_copy, 64, true).is_none());

    // After a verbatim full-copy outcome, narrow-window copy stays at <= 7 drafts.
    copy.note_outcome_with_mtp(true, 7, 7, 0.7);
    copy.ingest(&block[12..20]);
    let next = copy_suffix_bypass(&copy, max_copy, 64, false)
        .expect("continued suffix match should bypass again");
    assert_eq!(next.len(), 7);
    assert_eq!(next, &block[20..27]);

    // A diverging edit ends the suffix match so neural drafting resumes.
    copy.ingest(&[42_000]);
    assert!(copy_suffix_bypass(&copy, max_copy, 64, false).is_none());
}

struct MockSnap(usize);

impl crate::engine::SnapshotApi for MockSnap {
    fn pos(&self) -> usize {
        self.0
    }
    fn bytes(&self) -> usize {
        0
    }
}

struct MockState {
    pos: usize,
    capacity: usize,
    pending_pos: usize,
}

impl DecodeStateApi for MockState {
    type Snapshot = MockSnap;
    fn pos(&self) -> usize {
        self.pos
    }
    fn advance(&mut self, n: usize) {
        self.pos += n;
    }
    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        Ok(())
    }
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn ensure_capacity(&mut self, _: &MetalContext, tokens: usize) -> Result<()> {
        self.capacity = self.capacity.max(tokens);
        Ok(())
    }
    fn bytes(&self) -> usize {
        0
    }
    fn snapshot(&self, _: &MetalContext) -> Result<MockSnap> {
        Ok(MockSnap(self.pos))
    }
    fn restore(&mut self, _: &MetalContext, snap: &MockSnap) -> Result<()> {
        self.pos = snap.0;
        Ok(())
    }
    fn copy_prefix_from(
        &mut self,
        _: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        self.pos = tokens.min(from.pos);
        Ok(())
    }
}

struct MockScratch {
    next: crate::tensor::Tensor,
    logits: crate::tensor::Tensor,
}

impl ScratchApi for MockScratch {
    fn next_token(&self) -> &crate::tensor::Tensor {
        &self.next
    }
    fn logits(&self) -> &crate::tensor::Tensor {
        &self.logits
    }
    fn begin_request(&self) {}
}

struct MockSpecModel {
    prompt_len: usize,
    script: Vec<u32>,
    neural_draft_token: u32,
    max_drafts_val: usize,
    max_copy_val: usize,
    self_gating: bool,
    plain_steps: bool,
    plain_fallback: bool,
    skip_draft_on_copy: bool,
    last_next_drafts: Cell<usize>,
    verified_calls: RefCell<Vec<(Vec<u32>, usize)>>,
    finish_propose_calls: RefCell<Vec<bool>>,
}

impl crate::engine::ModelState for MockSpecModel {
    type State = MockState;
    type Scratch = MockScratch;
}

impl crate::engine::MemoryPolicy for MockSpecModel {
    fn bytes_per_token(&self) -> usize {
        0
    }
}

impl crate::engine::Persistence for MockSpecModel {}

impl crate::engine::Prefill for MockSpecModel {
    fn prefill(
        &self,
        _: &MetalContext,
        state: &mut MockState,
        scratch: &mut MockScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        state.pos += tokens.len();
        if draw.is_some() {
            let first = self.script[0];
            scratch.next.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[first]))?;
        }
        Ok(())
    }
}

impl crate::engine::Scheduling for MockSpecModel {}

impl crate::engine::Speculation for MockSpecModel {
    fn max_drafts(&self) -> usize {
        self.max_drafts_val
    }
    fn max_copy_drafts(&self) -> usize {
        self.max_copy_val
    }
    fn self_gating_drafts(&self, _: &MockState, _: usize) -> bool {
        self.self_gating
    }
    fn verifies_plain_steps(&self) -> bool {
        self.plain_steps
    }
    fn plain_decode_fallback(&self, _: &MockState) -> bool {
        self.plain_fallback
    }
    fn skips_neural_draft_on_copy(&self, _: &MockState) -> bool {
        self.skip_draft_on_copy
    }
    fn draft_initial(
        &self,
        _: &MetalContext,
        _: &mut MockState,
        _: &mut MockScratch,
        _: u32,
        drafts: usize,
        _: &SamplingParams,
        _: usize,
    ) -> Result<Vec<u32>> {
        if drafts == 0 {
            return Ok(Vec::new());
        }
        Ok(vec![self.neural_draft_token; drafts.min(self.max_drafts_val)])
    }
    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut MockState,
        _: &mut MockScratch,
        _: u32,
        drafts: &[u32],
        _: &SamplingParams,
        _: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        self.verified_calls.borrow_mut().push((drafts.to_vec(), next_drafts));
        self.last_next_drafts.set(next_drafts);
        let rows = 1 + drafts.len();
        state.pending_pos = state.pos;
        state.pos += rows;
        let mut draws = Vec::with_capacity(rows);
        for r in 0..rows {
            let idx = (state.pending_pos - self.prompt_len) + r + 1;
            draws.push(self.script.get(idx).copied().unwrap_or(1));
        }
        Ok((draws, PendingPass::already_done(ctx)))
    }
    fn finish_speculation(
        &self,
        _: &MetalContext,
        state: &mut MockState,
        _: &mut MockScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        self.finish_propose_calls.borrow_mut().push(propose);
        state.pos = state.pending_pos + accepted + 1;
        let next_drafts = self.last_next_drafts.get();
        if propose && next_drafts > 0 {
            Ok(vec![self.neural_draft_token; next_drafts.min(self.max_drafts_val)])
        } else {
            Ok(Vec::new())
        }
    }
}

impl LanguageModel for MockSpecModel {
    const MODEL_ID: &'static str = "mock-spec";
    fn load(
        _: &MetalContext,
        _: &Path,
        _: &crate::engine::LoadOptions,
    ) -> Result<Self> {
        anyhow::bail!("unused")
    }
    fn max_position_embeddings(&self) -> usize {
        4096
    }
    fn eos_token_ids(&self) -> Vec<u32> {
        Vec::new()
    }
    fn vocab_size(&self) -> usize {
        100_000
    }
    fn new_state(&self, _: &MetalContext, capacity: usize) -> Result<MockState> {
        Ok(MockState { pos: 0, capacity, pending_pos: 0 })
    }
    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _: usize,
    ) -> Result<MockScratch> {
        Ok(MockScratch {
            next: crate::tensor::Tensor::zeros(ctx, &[2], crate::tensor::DType::U32)?,
            logits: crate::tensor::Tensor::zeros(
                ctx,
                &[16],
                crate::tensor::DType::F32,
            )?,
        })
    }
    fn prepare_step_inputs(
        &self,
        _: &mut MockState,
        _: &MockScratch,
        _: u32,
    ) -> Result<()> {
        Ok(())
    }
    fn encode_decode_step<'a>(
        &self,
        _: &'a MetalContext,
        _: &MockState,
        _: &MockScratch,
        _: usize,
        _: usize,
        _: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        anyhow::bail!("unused")
    }
}

fn dummy_generator() -> Generator {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {"a": 0},
            "unk_token": "a"
        }
    })
    .to_string();
    let inner = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let tokenizer =
        Tokenizer::new(inner, &serde_json::Value::Null, String::new()).unwrap();
    Generator { tokenizer, stop_tokens: Vec::new() }
}

#[test]
fn generate_checkpointed_with_history_seeds_context_copy_from_full_prompt() -> Result<()>
{
    if !context_copy_env() {
        return Ok(());
    }
    let ctx = MetalContext::new()?;
    let generator = dummy_generator();
    let block: Vec<u32> = (100..140).collect();
    let mut full_prompt = Vec::new();
    full_prompt.extend_from_slice(&block[..30]);
    full_prompt.extend_from_slice(&[900, 901, 902]);
    full_prompt.extend_from_slice(&block[..11]);
    let n = full_prompt.len();
    let script: Vec<u32> = block[11..35].to_vec();
    let greedy = SamplingParams::greedy();
    let options = GenerateOptions {
        max_tokens: 12,
        sampling: &greedy,
        stop_tokens: &[],
        ignore_eos: false,
        drafts: 5,
        thinking: None,
    };

    // With full prompt history: 1-token prompt_tail still seeds ContextCopy from
    // `full_prompt`, so the very first verify receives 7 copied tokens.
    let model_seeded = MockSpecModel {
        prompt_len: n,
        script: script.clone(),
        neural_draft_token: 99_999,
        max_drafts_val: 5,
        max_copy_val: NARROW_COPY,
        self_gating: true,
        plain_steps: false,
        plain_fallback: false,
        skip_draft_on_copy: true,
        last_next_drafts: Cell::new(0),
        verified_calls: RefCell::new(Vec::new()),
        finish_propose_calls: RefCell::new(Vec::new()),
    };
    let mut state = model_seeded.new_state(&ctx, 128)?;
    state.pos = n - 1;
    let mut scratch = model_seeded.new_scratch_with_capacity(&ctx, 128)?;
    let gen_seeded = generator.generate_checkpointed_with_history(
        &ctx,
        &model_seeded,
        &mut state,
        &mut scratch,
        &full_prompt[n - 1..],
        &full_prompt,
        &options,
        None,
        &mut |_| Ok(true),
    )?;
    assert_eq!(gen_seeded.tokens, &script[..12]);
    assert!(gen_seeded.accepted >= NARROW_COPY);
    assert_eq!(model_seeded.verified_calls.borrow()[0].0, block[12..19]);
    // Opt-in model skips neural drafting when ContextCopy matches the next step.
    assert!(!model_seeded.finish_propose_calls.borrow()[0]);

    // Mismatched `full_prompt` / `prompt_tail` is rejected immediately.
    let err = generator
        .generate_checkpointed_with_history(
            &ctx,
            &model_seeded,
            &mut state,
            &mut scratch,
            &[12_345],
            &full_prompt,
            &options,
            None,
            &mut |_| Ok(true),
        )
        .err()
        .expect("mismatched prompt_tail must fail");
    assert!(err.to_string().contains("prompt_tail"), "{err:#}");

    // Without full prompt history (old 1-token tail call): ContextCopy is blind.
    let model_blind = MockSpecModel {
        prompt_len: n,
        script: script.clone(),
        neural_draft_token: 99_999,
        max_drafts_val: 5,
        max_copy_val: NARROW_COPY,
        self_gating: true,
        plain_steps: false,
        plain_fallback: false,
        skip_draft_on_copy: false,
        last_next_drafts: Cell::new(0),
        verified_calls: RefCell::new(Vec::new()),
        finish_propose_calls: RefCell::new(Vec::new()),
    };
    let mut state = model_blind.new_state(&ctx, 128)?;
    state.pos = n - 1;
    let mut scratch = model_blind.new_scratch_with_capacity(&ctx, 128)?;
    let gen_blind = generator.generate_checkpointed(
        &ctx,
        &model_blind,
        &mut state,
        &mut scratch,
        &full_prompt[n - 1..],
        &options,
        None,
        &mut |_| Ok(true),
    )?;
    assert_eq!(gen_blind.tokens, &script[..12]);
    assert_eq!(gen_blind.accepted, 0);
    assert_eq!(model_blind.verified_calls.borrow()[0].0, vec![99_999; 5]);
    Ok(())
}

#[test]
fn self_gating_plain_decode_fallback_skips_drafts_then_probes() -> Result<()> {
    if !adaptive_depth_env() {
        return Ok(());
    }
    let ctx = MetalContext::new()?;
    let generator = dummy_generator();
    let prompt: Vec<u32> = (10..30).collect();
    let script: Vec<u32> = (500..540).collect();
    let greedy = SamplingParams::greedy();
    let options = GenerateOptions {
        max_tokens: 24,
        sampling: &greedy,
        stop_tokens: &[],
        ignore_eos: false,
        drafts: 5,
        thinking: None,
    };
    let model = MockSpecModel {
        prompt_len: prompt.len(),
        script: script.clone(),
        neural_draft_token: 99_999,
        max_drafts_val: 5,
        max_copy_val: NARROW_COPY,
        self_gating: true,
        plain_steps: true,
        plain_fallback: true,
        skip_draft_on_copy: true,
        last_next_drafts: Cell::new(0),
        verified_calls: RefCell::new(Vec::new()),
        finish_propose_calls: RefCell::new(Vec::new()),
    };
    let mut state = model.new_state(&ctx, 128)?;
    let mut scratch = model.new_scratch_with_capacity(&ctx, 128)?;
    let result = generator.generate_checkpointed_with_history(
        &ctx,
        &model,
        &mut state,
        &mut scratch,
        &prompt,
        &prompt,
        &options,
        None,
        &mut |_| Ok(true),
    )?;
    assert_eq!(result.tokens, &script[..24]);
    let calls = model.verified_calls.borrow();
    let proposes = model.finish_propose_calls.borrow();
    assert_eq!(calls.len(), 23);
    assert_eq!(proposes.len(), 23);
    // Initial 4 neural steps run with drafts; the 4th trips fallback and skips
    // proposing for the first cooldown step.
    for (drafts, next_k) in &calls[0..PlainDecodeFallback::MIN_STEPS] {
        assert_eq!(drafts.len(), 5);
        assert_eq!(*next_k, 5);
    }
    assert!(!proposes[PlainDecodeFallback::MIN_STEPS - 1]);
    // Next COOLDOWN_MIN (10) steps run plain 1-row decode with zero drafts.
    let c_start = PlainDecodeFallback::MIN_STEPS;
    let c_end = c_start + PlainDecodeFallback::COOLDOWN_MIN;
    for (drafts, next_k) in &calls[c_start..c_end] {
        assert!(drafts.is_empty(), "expected plain step, got drafts={drafts:?}");
        assert_eq!(*next_k, 0, "expected next_k=0 during plain cooldown");
    }
    // Followed by PROBE_STEPS (4) neural probe steps; the failed last probe
    // skips proposing for the next cooldown step.
    let p_end = c_end + PlainDecodeFallback::PROBE_STEPS;
    for (drafts, next_k) in &calls[c_end..p_end] {
        assert_eq!(drafts.len(), 5);
        assert_eq!(*next_k, 5);
    }
    assert!(!proposes[p_end - 1]);
    // Failed probe re-enters plain 1-row decode.
    for (drafts, next_k) in &calls[p_end..] {
        assert!(drafts.is_empty());
        assert_eq!(*next_k, 0);
    }

    // Models that do not opt into `plain_decode_fallback` stay on neural
    // drafting even with `verifies_plain_steps() == true`.
    let opt_out = MockSpecModel {
        prompt_len: prompt.len(),
        script: script.clone(),
        neural_draft_token: 99_999,
        max_drafts_val: 5,
        max_copy_val: NARROW_COPY,
        self_gating: true,
        plain_steps: true,
        plain_fallback: false,
        skip_draft_on_copy: false,
        last_next_drafts: Cell::new(0),
        verified_calls: RefCell::new(Vec::new()),
        finish_propose_calls: RefCell::new(Vec::new()),
    };
    let mut state = opt_out.new_state(&ctx, 128)?;
    let mut scratch = opt_out.new_scratch_with_capacity(&ctx, 128)?;
    let _ = generator.generate_checkpointed_with_history(
        &ctx,
        &opt_out,
        &mut state,
        &mut scratch,
        &prompt,
        &prompt,
        &options,
        None,
        &mut |_| Ok(true),
    )?;
    assert!(opt_out.verified_calls.borrow().iter().all(|(d, _)| d.len() == 5));
    Ok(())
}
