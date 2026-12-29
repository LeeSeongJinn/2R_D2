"""환자 상태에 따른 허용·거부. 모르면 거부한다. 문구는 legacy/leash_arm/patient.py에서 가져옴."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional


@dataclass(frozen=True)
class Card:
    patient: str
    npo: Optional[bool]
    swallow: Optional[str]
    head_up: Optional[bool]
    fluid_limit_ml: object            # 숫자, "unlimited", None
    allergies: Optional[tuple]
    updated_at: Optional[datetime]
    forbidden: tuple = ()             # 질환·약 때문에 금지된 성분


@dataclass(frozen=True)
class Item:
    label: str
    names: tuple
    intake: str                       # drink | food | none
    ml: float
    ingredients: Optional[tuple]      # None: 성분을 확인하지 않음


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reason: str = ""


def _no(reason: str) -> Verdict:
    return Verdict(False, reason)


def too_old(card: Card, now: datetime, max_age_h: Optional[float]) -> bool:
    return max_age_h is not None and now - card.updated_at > timedelta(hours=max_age_h)


def check_delivery(card: Optional[Card], item: Item, used_ml: Optional[float], now: datetime,
                   max_age_h: Optional[float] = 12) -> Verdict:
    """max_age_h: 이보다 오래된 카드는 거부. None이면 카드의 나이를 보지 않는다 (적은 시각이 없거나 앞날이면 그래도 거부)."""
    if card is None:
        return _no("환자 정보를 확인할 수 없어요")
    if card.updated_at is None or now - card.updated_at < timedelta(minutes=-5) or too_old(card, now, max_age_h):
        return _no("환자 정보가 오래됐어요")
    if item.intake != "none" and item.ingredients is None:
        return _no("물건의 성분이 확인되지 않았어요")
    if (item.intake != "none" or item.ingredients) and card.allergies is None:
        return _no("알레르기 정보가 입력되지 않았어요")
    if item.ingredients:
        if set(item.ingredients) & set(card.forbidden):
            return _no("질환이나 약 때문에 드시면 안 되는 성분이 들어 있어요")
        if set(item.ingredients) & set(card.allergies):
            return _no("알레르기가 있는 성분이 들어 있어요")
    if item.intake == "none":
        return Verdict(True)
    if item.intake not in ("drink", "food"):
        return _no("물건 정보가 잘못됐어요")
    if card.npo is True:
        return _no("지금은 금식 중이에요")
    if card.npo is not False:
        return _no("금식 여부가 입력되지 않았어요")
    if card.swallow == "impaired":
        return _no("삼키기 어려운 상태예요")
    if card.swallow != "normal":
        return _no("삼킴 상태가 입력되지 않았어요")
    if item.intake == "food":
        return Verdict(True) if card.head_up is True else _no("상체를 먼저 세워야 해요")
    limit = card.fluid_limit_ml
    if limit == "unlimited":
        return Verdict(True)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not limit >= 0:
        return _no("하루 수분 한도가 입력되지 않았어요")
    if used_ml is None:
        return _no("오늘 마신 양을 확인할 수 없어요")
    if used_ml + item.ml > limit:
        return _no(f"오늘 {used_ml:.0f}ml를 드셔서 하루 한도 {limit:.0f}ml를 넘게 돼요")
    return Verdict(True)
