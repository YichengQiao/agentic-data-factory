"""Synchronous microbatch coordination for benign synthetic GRPO episodes.

All workers own independent simulator states. The *single* main thread calls
inference under one immutable policy snapshot. No remote endpoints or external
tool execution. Actual model tokens/behavior probabilities accompany each
public response and never enter an environment prompt. No optimizer update is
allowed until every episode in a group terminates.
"""
from __future__ import annotations
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Condition
import time
from typing import Any, Callable, Sequence

from .grpo_native import BehaviorEpisode, BehaviorTurn
from .model_runner import run_task
from .trajectory import TrajectoryError


@dataclass(frozen=True)
class BatchRequest:
    index: int
    messages: list[dict]
    tools: list[dict]


@dataclass(frozen=True)
class BatchAnswer:
    turn: BehaviorTurn | None
    response: dict | None = None
    error: Exception | None = None


def run_group_batches(task: dict, *, group_size: int, batch_size: int,
                      backend: Callable[[Sequence[BatchRequest]], Sequence[BatchAnswer]],
                      max_turns: int, max_tool_calls: int, deadline: float,
                      cancelled: Callable[[], bool] = lambda: False) -> tuple[list[BehaviorEpisode], dict]:
    """Schedule round barriers, then batch requests in deterministic index order.

    Independent episode threads only call the existing synthetic verifier.
    No tensor operations happen in episode threads. Deadline or infrastructure
    exceptions are surfaced as incomplete/failed groups, never fake rewards.
    """
    if task.get('split')!='train':
        raise ValueError('batched GRPO accepts train split only')
    if not 2<=group_size<=16 or not 1<=batch_size<=group_size:
        raise ValueError('invalid group or batch size')
    condition=Condition(); pending:dict[int,tuple[BatchRequest,Future]]={}; done:set[int]=set()
    stopped=False; rounds=0; batch_calls=0; widths=[];inflight=[]
    def expired():return cancelled() or time.monotonic()>=deadline
    def worker(index:int)->BehaviorEpisode:
        turns=[]
        def respond(messages,tools):
            nonlocal stopped
            future=Future()
            with condition:
                if stopped or expired():raise TrajectoryError('cooperative generation deadline')
                if index in pending:raise RuntimeError('duplicate pending request')
                pending[index]=(BatchRequest(index,messages,tools),future)
                condition.notify_all()
            answer=future.result(timeout=max(0.001,deadline-time.monotonic()+1.0))
            if answer.turn is not None:turns.append(answer.turn)
            if answer.error is not None:raise answer.error
            if not isinstance(answer.response,dict):raise RuntimeError('invalid batch response')
            return answer.response
        try:
            result=run_task(task,respond,max_turns=max_turns,max_tool_calls=max_tool_calls,deadline_monotonic=deadline)
            return BehaviorEpisode(result,tuple(turns))
        finally:
            with condition:done.add(index);condition.notify_all()
    with ThreadPoolExecutor(max_workers=group_size,thread_name_prefix='grpo-synthetic') as pool:
        jobs=[pool.submit(worker,i) for i in range(group_size)]
        try:
            while True:
                with condition:
                    if len(done)==group_size:break
                    while len(pending)+len(done)<group_size and not expired():
                        condition.wait(timeout=min(0.2,max(0.,deadline-time.monotonic())))
                    if expired():break
                    round_requests=[pending.pop(i) for i in sorted(pending)]
                    inflight=round_requests
                if not round_requests:continue
                rounds+=1
                for start in range(0,len(round_requests),batch_size):
                    chunk=round_requests[start:start+batch_size]
                    if expired():answers=[BatchAnswer(None,error=TrajectoryError('cooperative generation deadline')) for _ in chunk]
                    else:
                        batch_calls+=1;widths.append(len(chunk))
                        try:
                            answers=backend([x[0] for x in chunk])
                            if len(answers)!=len(chunk) or any(not isinstance(a,BatchAnswer) for a in answers):
                                raise RuntimeError('batch backend returned wrong cardinality/type')
                        except Exception as exc:
                            answers=[BatchAnswer(None,error=exc) for _ in chunk]
                    for (_,future),answer in zip(chunk,answers):
                        if not future.done():future.set_result(answer)
                inflight=[]
        finally:
            with condition:
                stopped=True
                for _,future in list(pending.values())+inflight:
                    if not future.done():future.set_result(BatchAnswer(None,error=TrajectoryError('cooperative generation deadline')))
                pending.clear();condition.notify_all()
        episodes=[job.result() for job in jobs]
    return episodes,{'rounds':rounds,'batch_calls':batch_calls,'request_widths':widths,'max_request_width':max(widths,default=0)}
