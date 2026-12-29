from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = set(config.eos) if isinstance(config.eos, list) else {config.eos}
        self.block_size = config.kvcache_block_size
        self.enable_mixed_batching = config.enable_mixed_batching
        self.prefill_chunk_size = config.prefill_chunk_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """The flag selects the varlen path (prefill or mixed) vs. pure decode."""
        if self.enable_mixed_batching:
            # 先为每条运行中的请求保留一个位置，剩余预算交给多个提示词。
            decode = self._schedule_decode(min(self.max_num_seqs, self.max_num_batched_tokens))
            prefill = self._schedule_prefill(
                self.max_num_seqs - len(decode), self.max_num_batched_tokens - len(decode),
            )
            if not decode and not prefill:
                raise RuntimeError("No runnable request. Check the KV cache capacity and request lengths.")
            return decode + prefill, bool(prefill)

        prefill = self._schedule_prefill(self.max_num_seqs, self.max_num_batched_tokens)
        if prefill:
            return prefill, True
        decode = self._schedule_decode(self.max_num_seqs)
        assert decode
        return decode, False

    def _schedule_prefill(self, limit: int, remaining: int) -> list[Sequence]:
        scheduled_seqs = []
        partial = []
        for _ in range(len(self.waiting)):
            if len(scheduled_seqs) >= limit or remaining <= 0:
                break
            seq = self.waiting[0]
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    if self.enable_mixed_batching:
                        # A preempted request may be ahead of a chunk that already owns pages.
                        partial.append(self.waiting.popleft())
                        continue
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if self.enable_mixed_batching:
                num_tokens = min(num_tokens, self.prefill_chunk_size)
            elif remaining < num_tokens and scheduled_seqs:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            remaining -= seq.num_scheduled_tokens
            self.waiting.popleft()
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)
            else:
                partial.append(seq)
            scheduled_seqs.append(seq)
        self.waiting.extendleft(reversed(partial))
        return scheduled_seqs

    def _schedule_decode(self, limit: int) -> list[Sequence]:
        scheduled_seqs = []
        while self.running and len(scheduled_seqs) < limit:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id in self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
