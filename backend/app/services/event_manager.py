import asyncio
import logging
from typing import Any, AsyncGenerator

logger = logging.getLogger(__name__)

TERMINAL_EVENTS: tuple[str, ...] = ("completed", "aborted", "failed", "expired")


class EventManager:
    """분석별 메모리 이벤트 큐 및 SSE 브로커 (SPEC 13, 13-1)."""

    def __init__(self) -> None:
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def has_subscribers(self, analysis_id: str) -> bool:
        """현재 해당 분석의 SSE를 구독 중인 클라이언트가 있는지 반환합니다."""
        return bool(self._subscribers.get(analysis_id))

    def publish(self, analysis_id: str, event: str, data: dict[str, Any]) -> None:
        payload = {"event": event, "data": data}
        if analysis_id not in self._history:
            self._history[analysis_id] = []
        self._history[analysis_id].append(payload)

        subs = list(self._subscribers.get(analysis_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, payload)
            except Exception as exc:
                logger.debug(f"Failed to push event to queue: {exc}")

    def register_queue(
        self, analysis_id: str
    ) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        entry = (loop, q)
        if analysis_id not in self._subscribers:
            self._subscribers[analysis_id] = []
        self._subscribers[analysis_id].append(entry)
        return entry

    def unregister_queue(
        self,
        analysis_id: str,
        entry: tuple[asyncio.AbstractEventLoop, asyncio.Queue],
    ) -> None:
        self._unsubscribe(analysis_id, entry)

    async def subscribe(self, analysis_id: str) -> AsyncGenerator[dict[str, Any], None]:
        """구독 시점 이후 발생하는 실시간 이벤트만 전달합니다(초기 상태는 DB snapshot 이벤트가 담당)."""
        entry = self.register_queue(analysis_id)
        _, q = entry
        try:
            while True:
                item = await q.get()
                yield item
                if item.get("event") in TERMINAL_EVENTS:
                    break
        finally:
            self._unsubscribe(analysis_id, entry)

    def _unsubscribe(self, analysis_id: str, entry: tuple[asyncio.AbstractEventLoop, asyncio.Queue]) -> None:
        if analysis_id in self._subscribers:
            if entry in self._subscribers[analysis_id]:
                self._subscribers[analysis_id].remove(entry)
            if not self._subscribers[analysis_id]:
                del self._subscribers[analysis_id]

    def get_history(self, analysis_id: str) -> list[dict[str, Any]]:
        return list(self._history.get(analysis_id, []))

    def clear(self, analysis_id: str | None = None) -> None:
        if analysis_id:
            self._history.pop(analysis_id, None)
            self._subscribers.pop(analysis_id, None)
        else:
            self._history.clear()
            self._subscribers.clear()


event_manager = EventManager()

