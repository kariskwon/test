"""Daily 08:30 KST publication scheduler for the Top 20 list.

Runs the full six-agent pipeline once per trading day before the market
open news cycle and refreshes `pipeline_cache`, so `/api/v1/krx/top20`
serves a pre-computed result instead of paying the full pipeline latency
on every request.
"""
from __future__ import annotations

import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.config import get_settings
from app.orchestration.pipeline_cache import pipeline_cache

logger = logging.getLogger("krx_multi_agent.scheduler")

_scheduler: AsyncIOScheduler | None = None


async def _scheduled_run() -> None:
    logger.info("Scheduled 08:30 KST Top20 publication run starting")
    try:
        await pipeline_cache.run_now()
        logger.info("Scheduled publication run complete")
    except Exception:
        logger.exception("Scheduled publication run failed; last cached result remains in place")


def start_scheduler() -> AsyncIOScheduler:
    global _scheduler
    if _scheduler is not None:
        return _scheduler

    settings = get_settings()
    scheduler = AsyncIOScheduler(timezone=settings.timezone)
    scheduler.add_job(
        _scheduled_run,
        trigger=CronTrigger(hour=settings.publish_hour_kst, minute=settings.publish_minute_kst),
        id="krx_top20_daily_publish",
        replace_existing=True,
        misfire_grace_time=3600,
    )
    scheduler.start()
    _scheduler = scheduler
    logger.info(
        "Scheduler started: daily publish at %02d:%02d %s",
        settings.publish_hour_kst,
        settings.publish_minute_kst,
        settings.timezone,
    )
    return scheduler


def get_scheduler() -> AsyncIOScheduler | None:
    return _scheduler


def next_run_time_str() -> str | None:
    if _scheduler is None:
        return None
    job = _scheduler.get_job("krx_top20_daily_publish")
    if job is None or job.next_run_time is None:
        return None
    return job.next_run_time.isoformat()


def shutdown_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None
