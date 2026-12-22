from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ApiModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class JobRequest(ApiModel):
    command_id: str = Field(alias="commandId")
    parameters: dict[str, str | int | float | bool | list[str] | None] = Field(default_factory=dict)


class FactorReviewRequest(ApiModel):
    action: Literal["approve", "revise", "reject", "deprecate"]
    note: str = Field(min_length=3, max_length=2_000)


class SearchEntity(ApiModel):
    id: str
    kind: str
    label: str
    detail: str
    path: str
    status: str = "ready"
    source: str


class SearchGroup(ApiModel):
    type: str
    label: str
    items: list[SearchEntity] = Field(default_factory=list)


class GlobalSearchResult(ApiModel):
    query: str
    groups: list[SearchGroup] = Field(default_factory=list)


class CleanupRequest(ApiModel):
    candidate_ids: list[str] = Field(default_factory=list, alias="candidateIds")
    confirmation: str


class CouncilOverrideRequest(ApiModel):
    """A human overruling one council agent, with a durable reason.

    The reason is mandatory and length-checked: an override without a stated
    justification is indistinguishable from suppressing the finding.
    """

    subject_type: str = Field(alias="subjectType", pattern=r"^[a-z_]{3,32}$")
    subject_id: str = Field(alias="subjectId", min_length=1, max_length=128)
    subject_content_hash: str = Field(alias="subjectContentHash", pattern=r"^[0-9a-f]{64}$")
    candidate_id: str | None = Field(None, alias="candidateId", max_length=128)
    role_id: str = Field(alias="roleId", pattern=r"^[a-z_]{3,32}$")
    finding_hash: str = Field(alias="findingHash", pattern=r"^[0-9a-f]{64}$")
    original_verdict: Literal["pass", "warn", "blocked", "unknown"] = Field(alias="originalVerdict")
    verdict: Literal["pass", "warn", "blocked"]
    reason: str = Field(min_length=8, max_length=2_000)
    author: str = Field(min_length=1, max_length=120)
    protocol_version: int = Field(alias="protocolVersion", ge=2)
    policy_fingerprint: str = Field(alias="policyFingerprint", pattern=r"^[0-9a-f]{64}$")
