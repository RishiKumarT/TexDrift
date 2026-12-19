from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class ImportSpec(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    version: str = Field(min_length=1, max_length=80)
    source: HttpUrl
    license: str = Field(min_length=1, max_length=100)
    directory: str = Field(min_length=1, max_length=240)
    format: Literal["coco", "yolo-box", "yolo-polygon"]
    coco_files: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    groups_file: str | None = None
    archive: str | None = None
    seed: int = 42
    unlabeled_are_negative: bool = False
    min_class_groups: int = Field(default=2, ge=1)
