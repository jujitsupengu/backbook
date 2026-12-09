"""The company the leads are for: its name, its site, what it sells and how a first touch raises each product.

Read from config/vendor.json under EXPANSION_HOME. The example ships a fictional payments company, Acme Pay.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from expansion_signals.paths import config_dir

VENDOR_FILE = config_dir() / "vendor.json"


class ProductCopy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template: str = Field(min_length=1, description="What the first touch's three paragraphs say for this product: Problem, Outcome, the question")
    words: str | None = Field(default=None, description="What the product does, in plain words, for a reader who has not met its name")


class Vendor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    domain: str = Field(min_length=1, description="The company's own site; its coverage pages are read from www.<domain>")
    what_it_is: str = Field(min_length=1, description='Completes "an account manager at ...", such as "a payments company"')
    customer_team: str = Field(min_length=1, description='The team at the customer a first touch is addressed to, such as "payments team"')
    products: dict[str, ProductCopy] = Field(min_length=1)


def read_vendor() -> Vendor:
    return Vendor.model_validate_json(VENDOR_FILE.read_bytes())


VENDOR = read_vendor()
