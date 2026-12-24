"""--subgoal-table, --end-episode-when-done and --defer-subgoal-until-release."""
from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from vlm_orchestrator.failure_handlers.base import HandlerResult
from vlm_orchestrator.proxy import OrchestratorProxy, ProxyConfig
from vlm_orchestrator.strategies.base import SessionState, StrategyContext
from vlm_orchestrator.strategies.passthrough import PassthroughStrategy
from vlm_orchestrator.strategies.subgoal import (
    _DECOMPOSE_FORMAT_SUFFIX,
    DECOMPOSE_SYSTEM_PROMPT,
    SubgoalConfig,
    SubgoalStrategy,
)

IMAGE = np.zeros((4, 4, 3), np.uint8)


def _strategy(reply, seen=None, **ctx):
    strategy = SubgoalStrategy(StrategyContext(vlm=None, **ctx), SubgoalConfig(vlm_base_url="http://127.0.0.1:1/v1", vlm_api_key="x"))

    def call(system_prompt, user_content, max_tokens=None):
        if seen is not None:
            seen.append(system_prompt)
        return json.dumps(reply)

    strategy._vlm_call = call
    return strategy


@pytest.mark.parametrize("table", [None, "Use only these:\n- Put the pink cube on the table.\n"])
def test_subgoal_table_goes_before_the_output_format(table):
    seen = []
    strategy = _strategy({"subgoals": ["a"], "ordered": False}, seen, subgoal_table=table)
    strategy._decompose_and_setup({"observation/exterior_image_1_left": IMAGE}, SessionState(), "task", IMAGE)
    inserted = f"\n\n{table.strip()}" if table else ""
    assert seen == [DECOMPOSE_SYSTEM_PROMPT.replace(_DECOMPOSE_FORMAT_SUFFIX, inserted + _DECOMPOSE_FORMAT_SUFFIX)]


@pytest.mark.parametrize("option, reply, ends", [
    (True, {"done": True}, True),
    (True, {"done": False, "subgoals": ["b"], "ordered": False}, False),
    (False, {"done": True}, False),
])
def test_episode_ends_when_the_vlm_says_the_task_is_done(option, reply, ends):
    strategy = _strategy(reply, end_episode_when_done=option)
    state = SessionState(subgoals=["a", "b"], current_subgoal_idx=1, original_instruction="task")
    strategy._execute_handler_result({"observation/exterior_image_1_left": IMAGE}, state, HandlerResult(status="complete", action="next"))
    assert state.episode_done is ends


class _Scripted(PassthroughStrategy):
    """Prompt "A" for two requests, then "B" and the task is done."""

    calls = 0

    def process(self, obs, state):
        self.calls += 1
        state.episode_done = self.calls > 2
        return {**obs, "prompt": "B" if self.calls > 2 else "A"}, state


class _Peer:
    """The client and the VLA server of one session."""

    def __init__(self, requests):
        self.requests, self.prompts, self.done = requests, [], []

    async def connect(self):
        return self

    async def recv_metadata(self):
        return {}

    async def send_metadata(self, metadata):
        pass

    async def recv_obs(self):
        return self.requests.pop(0) if self.requests else None

    async def infer(self, obs):
        assert not any(key.startswith("__") for key in obs)
        self.prompts.append(obs["prompt"])
        return {"actions": np.zeros((10, 8), np.float32)}

    async def send_action(self, response):
        self.done.append(response.get("__episode_done", False))

    async def close(self):
        pass


@pytest.mark.parametrize("defer_s, closed, at_rest, prompts, done", [
    (0.0, [0, 1, 1, 1], [1, 1, 1, 1], "AABB", [0, 0, 1, 1]),            # off by default
    (9.0, [0, 1, 1, 1, 0], [1, 1, 1, 1, 1], "AAAAB", [0, 0, 0, 0, 1]),  # both wait for the release
    (9.0, [0, 0, 0, 0], [1, 1, 0, 1], "AAAB", [0, 0, 1, 1]),            # the subgoal waits for the rest pose
    (1e-9, [0, 1, 1, 1], [1, 1, 1, 1], "AAAB", [0, 0, 0, 1]),           # at most this long
])
def test_hand_over_waits_for_the_release(tmp_path, defer_s, closed, at_rest, prompts, done):
    peer = _Peer([{"observation/exterior_image_1_left": IMAGE, "prompt": "task", "__step": 10 * i, "__gripper_closed": bool(c), "__arm_at_rest": bool(r)}
                  for i, (c, r) in enumerate(zip(closed, at_rest))])
    config = ProxyConfig(vla_host="x", vla_port=0, host="x", port=0, strategy=_Scripted(StrategyContext(vlm=None)), log_dir=str(tmp_path),
                         frontend=object(), backend=peer, defer_subgoal_until_release_s=defer_s)
    asyncio.run(OrchestratorProxy(config)._handle_session(peer))
    assert ("".join(peer.prompts), peer.done) == (prompts, [bool(d) for d in done])
