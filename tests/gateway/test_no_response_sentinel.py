"""Tests for the ``<no-response>`` sentinel that lets the agent stay silent.

Covered:

1. ``is_no_response`` matching rules.
2. Slack tags un-mentioned thread follow-ups with ``bot_addressed=False`` and
   a not-addressed channel prompt; mentions, DMs and top-level messages are
   left alone.
3. ``merge_pending_message_event`` promotes a merged turn to addressed when
   any part of it was addressed.
4. The base adapter never delivers a sentinel reply.
5. The busy ack is skipped for un-addressed messages.
"""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    NO_RESPONSE_SENTINEL,
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
    build_session_key,
    is_no_response,
    merge_pending_message_event,
)
from gateway.platforms.slack import SlackAdapter, _NOT_ADDRESSED_THREAD_PROMPT
from gateway.session import SessionSource


# ---------------------------------------------------------------------------
# is_no_response
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "<no-response>",
        "  <no-response>\n",
        "<NO-RESPONSE>",
        "They're talking to each other.\n\n<no-response>",
        "`<no-response>`",
    ],
)
def test_is_no_response_matches(text):
    assert is_no_response(text) is True


@pytest.mark.parametrize(
    "text",
    ["", None, "Sure, here's the policy link.", "no response needed", "<no response>", 42],
)
def test_is_no_response_ignores_normal_text(text):
    assert is_no_response(text) is False


# ---------------------------------------------------------------------------
# Slack tagging
# ---------------------------------------------------------------------------


@pytest.fixture
def slack_adapter():
    config = PlatformConfig(enabled=True, token="xoxb-fake-token")
    a = SlackAdapter(config)
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._bot_user_id = "U_BOT"
    a._running = True
    a.handle_message = AsyncMock()
    return a


@pytest.fixture(autouse=True)
def _redirect_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache"
    )


def _slack_event(text, ts, thread_ts=None, channel="C_CHAN", channel_type="channel"):
    event = {
        "channel": channel,
        "channel_type": channel_type,
        "user": "U_USER",
        "text": text,
        "ts": ts,
    }
    if thread_ts is not None:
        event["thread_ts"] = thread_ts
    return event


async def _dispatch(adapter, event):
    captured = []
    adapter.handle_message = AsyncMock(side_effect=lambda e: captured.append(e))
    with patch.object(adapter, "_resolve_user_name", new=AsyncMock(return_value="tester")), \
         patch.object(adapter, "_fetch_thread_context", new=AsyncMock(return_value="")), \
         patch.object(adapter, "_fetch_thread_parent_text", new=AsyncMock(return_value="")), \
         patch.object(adapter, "_has_active_session_for_thread", return_value=True):
        await adapter._handle_slack_message(event)
    return captured


@pytest.mark.asyncio
async def test_unmentioned_thread_reply_is_tagged_not_addressed(slack_adapter):
    captured = await _dispatch(
        slack_adapter,
        _slack_event("great, thanks!", ts="1700000000.000200", thread_ts="1700000000.000100"),
    )
    assert len(captured) == 1
    evt = captured[0]
    assert evt.bot_addressed is False
    assert _NOT_ADDRESSED_THREAD_PROMPT in (evt.channel_prompt or "")
    assert NO_RESPONSE_SENTINEL in evt.channel_prompt


@pytest.mark.asyncio
async def test_mention_of_another_user_is_humanized_and_not_addressed(slack_adapter):
    names = {"U_USER": "Andrew", "U0JAMES123": "James Day"}
    captured = []
    slack_adapter.handle_message = AsyncMock(side_effect=lambda e: captured.append(e))
    with patch.object(
        slack_adapter, "_resolve_user_name",
        new=AsyncMock(side_effect=lambda uid, chat_id="": names.get(uid, uid)),
    ), patch.object(slack_adapter, "_fetch_thread_context", new=AsyncMock(return_value="")), \
         patch.object(slack_adapter, "_fetch_thread_parent_text", new=AsyncMock(return_value="")), \
         patch.object(slack_adapter, "_has_active_session_for_thread", return_value=True):
        await slack_adapter._handle_slack_message(
            _slack_event(
                "<@U0JAMES123> - let me know if you can see this thread",
                ts="1700000000.000203", thread_ts="1700000000.000100",
            )
        )
    evt = captured[0]
    assert evt.text == "@James Day - let me know if you can see this thread"
    assert evt.bot_addressed is False


@pytest.mark.asyncio
async def test_humanize_uses_inline_label_and_leaves_plain_text(slack_adapter):
    resolve = AsyncMock(return_value="Resolved")
    with patch.object(slack_adapter, "_resolve_user_name", new=resolve):
        assert await slack_adapter._humanize_user_mentions("hi <@U1|sam> and <@U2>") == "hi @sam and @Resolved"
        assert await slack_adapter._humanize_user_mentions("no mentions here") == "no mentions here"
    resolve.assert_awaited_once()


@pytest.mark.asyncio
async def test_not_addressed_prompt_appends_to_existing_channel_prompt(slack_adapter):
    slack_adapter.config.extra["channel_prompts"] = {"C_CHAN": "Be extra brief here."}
    captured = await _dispatch(
        slack_adapter,
        _slack_event("lol", ts="1700000000.000201", thread_ts="1700000000.000100"),
    )
    prompt = captured[0].channel_prompt
    assert prompt.startswith("Be extra brief here.")
    assert _NOT_ADDRESSED_THREAD_PROMPT in prompt


@pytest.mark.asyncio
async def test_mentioned_thread_reply_is_not_tagged(slack_adapter):
    captured = await _dispatch(
        slack_adapter,
        _slack_event("<@U_BOT> what's the PTO policy?", ts="1700000000.000202", thread_ts="1700000000.000100"),
    )
    assert len(captured) == 1
    assert captured[0].bot_addressed is None
    assert _NOT_ADDRESSED_THREAD_PROMPT not in (captured[0].channel_prompt or "")


@pytest.mark.asyncio
async def test_top_level_mention_is_not_tagged(slack_adapter):
    captured = await _dispatch(
        slack_adapter, _slack_event("<@U_BOT> hello", ts="1700000000.000300"),
    )
    assert len(captured) == 1
    assert captured[0].bot_addressed is None


@pytest.mark.asyncio
async def test_dm_thread_reply_is_not_tagged(slack_adapter):
    captured = await _dispatch(
        slack_adapter,
        _slack_event(
            "thanks", ts="1700000000.000401", thread_ts="1700000000.000400",
            channel="D_DM", channel_type="im",
        ),
    )
    assert len(captured) == 1
    assert captured[0].bot_addressed is None
    assert _NOT_ADDRESSED_THREAD_PROMPT not in (captured[0].channel_prompt or "")


# ---------------------------------------------------------------------------
# Pending-message merge
# ---------------------------------------------------------------------------


def _event(text, *, addressed=None, prompt=None):
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.SLACK, chat_id="C1", user_id="u"),
        channel_prompt=prompt,
        bot_addressed=addressed,
    )


def test_merge_promotes_to_addressed_when_addressed_message_arrives():
    pending = {}
    merge_pending_message_event(
        pending, "k", _event("side chat", addressed=False, prompt=_NOT_ADDRESSED_THREAD_PROMPT),
        merge_text=True,
    )
    merge_pending_message_event(pending, "k", _event("@bot question"), merge_text=True)
    merged = pending["k"]
    assert merged.text == "side chat\n@bot question"
    assert merged.bot_addressed is None
    assert merged.channel_prompt is None


def test_merge_keeps_addressed_when_unaddressed_message_follows():
    pending = {}
    merge_pending_message_event(pending, "k", _event("@bot question"), merge_text=True)
    merge_pending_message_event(
        pending, "k", _event("thanks", addressed=False, prompt=_NOT_ADDRESSED_THREAD_PROMPT),
        merge_text=True,
    )
    merged = pending["k"]
    assert merged.bot_addressed is None
    assert merged.channel_prompt is None


# ---------------------------------------------------------------------------
# Base adapter delivery backstop
# ---------------------------------------------------------------------------


class _Adapter(BasePlatformAdapter):
    async def connect(self):
        pass

    async def disconnect(self):
        pass

    async def send(self, chat_id, content="", **kwargs):
        return SendResult(success=True, message_id="m-1")

    async def get_chat_info(self, chat_id):
        return {}


async def _run_background(reply):
    adapter = _Adapter(PlatformConfig(enabled=True, token="t"), Platform.SLACK)
    adapter._send_with_retry = AsyncMock(return_value=SendResult(success=True, message_id="s-1"))

    async def _handler(evt):
        return reply

    adapter.set_message_handler(_handler)
    event = MessageEvent(
        text="thanks!",
        message_id="msg-1",
        source=SessionSource(platform=Platform.SLACK, chat_id="C1", user_id="u-1"),
        message_type=MessageType.TEXT,
    )
    with patch.object(adapter, "_keep_typing", new=AsyncMock()):
        await adapter._process_message_background(event, "agent:main:slack:group:C1")
    return adapter._send_with_retry


@pytest.mark.asyncio
async def test_background_processing_drops_sentinel_reply():
    send = await _run_background("They're chatting with each other. <no-response>")
    send.assert_not_called()


@pytest.mark.asyncio
async def test_background_processing_still_sends_normal_reply():
    send = await _run_background("Here's the link.")
    send.assert_called_once()
    assert send.call_args.kwargs["content"] == "Here's the link."


# ---------------------------------------------------------------------------
# Busy ack
# ---------------------------------------------------------------------------


def _make_runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._busy_ack_ts = {}
    runner._draining = False
    runner._busy_text_mode = "interrupt"
    runner._busy_input_mode = "interrupt"
    runner.adapters = {}
    runner.config = MagicMock()
    runner.session_store = None
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    runner._is_user_authorized = lambda _source: True
    return runner


def _make_busy_adapter():
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter._text_debounce = {}
    adapter._busy_text_debounce_seconds = 0.6
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("addressed, expect_ack", [(False, False), (None, True)])
async def test_busy_ack_skipped_only_for_unaddressed(addressed, expect_ack):
    runner = _make_runner()
    adapter = _make_busy_adapter()
    event = MessageEvent(
        text="nice",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.SLACK, chat_id="C1", chat_type="group", user_id="u"),
        message_id="m1",
        bot_addressed=addressed,
    )
    sk = build_session_key(event.source)
    agent = MagicMock()
    agent.get_activity_summary.return_value = {"api_call_count": 1, "max_iterations": 90}
    runner._running_agents[sk] = agent
    runner._running_agents_ts[sk] = time.time()
    runner.adapters[event.source.platform] = adapter

    result = await runner._handle_active_session_busy_message(event, sk)

    assert result is True
    assert adapter._send_with_retry.called is expect_ack
    agent.interrupt.assert_called_once_with("nice")
