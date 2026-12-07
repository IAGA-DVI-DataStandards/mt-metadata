import json
from typing import Annotated

from pydantic import Field, field_validator, model_validator

from mt_metadata.base import MetadataBase
from mt_metadata.common.enumerations import StrEnumerationBase


class PrewhiteningTypeEnum(StrEnumerationBase):
    none = ""
    first_difference = "first difference"
    arma = "ARMA"
    other = "other"


def map_legacy_applied_prewhitening_fields(values):
    """Map legacy flat applied-filter fields to nested prewhitening metadata."""
    if not isinstance(values, dict):
        return values

    values = values.copy()
    legacy_values = {
        "type": values.pop("prewhitening_type", None),
        "fit_domain": values.pop("prewhitening_fit_domain", None),
        "response_convention": values.pop("prewhitening_response_convention", None),
        "ar_coefficients": values.pop("prewhitening_ar_coefficients", None),
        "ma_coefficients": values.pop("prewhitening_ma_coefficients", None),
    }
    legacy_values = {
        key: value for key, value in legacy_values.items() if value is not None
    }
    if "ar_coefficients" in legacy_values and "ar_order" not in legacy_values:
        legacy_values["ar_order"] = len(legacy_values["ar_coefficients"])
    if "ma_coefficients" in legacy_values and "ma_order" not in legacy_values:
        legacy_values["ma_order"] = len(legacy_values["ma_coefficients"])

    if legacy_values:
        prewhitening = values.get("prewhitening")
        if prewhitening is None:
            prewhitening = {}
        elif isinstance(prewhitening, Prewhitening):
            prewhitening = prewhitening.model_dump()
        else:
            prewhitening = prewhitening.copy()
        prewhitening.update(legacy_values)
        values["prewhitening"] = prewhitening
    return values


class Prewhitening(MetadataBase):
    """Configuration and applied-filter metadata for prewhitening."""

    type: Annotated[
        PrewhiteningTypeEnum,
        Field(
            default=PrewhiteningTypeEnum.first_difference,
            description="Prewhitening method to be applied",
            alias=None,
            json_schema_extra={
                "units": None,
                "required": True,
                "examples": ["first difference"],
            },
        ),
    ]

    ar_order: Annotated[
        int,
        Field(
            default=0,
            ge=0,
            description="Order of the autoregressive prewhitening model",
            alias=None,
            json_schema_extra={
                "units": None,
                "required": True,
                "examples": [3],
            },
        ),
    ]

    ma_order: Annotated[
        int,
        Field(
            default=0,
            ge=0,
            description="Order of the moving-average prewhitening model",
            alias=None,
            json_schema_extra={
                "units": None,
                "required": True,
                "examples": [0],
            },
        ),
    ]

    fit_domain: Annotated[
        str,
        Field(
            default="",
            description="Time-series domain over which prewhitening was fit",
            alias=None,
            json_schema_extra={
                "units": None,
                "required": True,
                "examples": ["full run"],
            },
        ),
    ]

    response_convention: Annotated[
        str,
        Field(
            default="",
            description="Discrete-time transfer-function convention for prewhitening",
            alias=None,
            json_schema_extra={
                "units": None,
                "required": True,
                "examples": ["A(z) = 1 - sum(phi_k z^-k)"],
            },
        ),
    ]

    ar_coefficients: Annotated[
        list[float],
        Field(
            default_factory=list,
            description="Fitted autoregressive prewhitening coefficients",
            alias=None,
            json_schema_extra={
                "units": None,
                "required": True,
                "examples": [[0.8, -0.2]],
            },
        ),
    ]

    ma_coefficients: Annotated[
        list[float],
        Field(
            default_factory=list,
            description="Fitted moving-average prewhitening coefficients",
            alias=None,
            json_schema_extra={
                "units": None,
                "required": True,
                "examples": [[]],
            },
        ),
    ]

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type(cls, value):
        """Accept 'none' as an alias for the empty string."""
        if isinstance(value, str) and value.lower() == "none":
            return ""
        return value

    @field_validator("ar_order", "ma_order", mode="before")
    @classmethod
    def normalize_orders(cls, value):
        """Accept 'none' as an alias for 0."""
        if isinstance(value, str) and value.lower() == "none":
            return 0
        return value

    @field_validator("ar_coefficients", "ma_coefficients", mode="before")
    @classmethod
    def validate_coefficients(cls, value):
        """Deserialize coefficient lists read from HDF5 attributes."""
        if isinstance(value, str):
            if value.lower() == "none":
                return []
            return json.loads(value)
        return value

    @model_validator(mode="after")
    def validate_arma_constraints(self) -> "Prewhitening":
        """Validate ARMA-specific constraints.

        Only enforces ma_order == 0 at all times. The ar_order >= 1 requirement
        is a processing requirement, not a data constraint, and is validated
        separately via validate_for_processing().
        """
        if self.type == PrewhiteningTypeEnum.arma and self.ma_order != 0:
            msg = "ARMA prewhitening currently supports only ma_order == 0"
            raise NotImplementedError(msg)
        return self

    def validate_for_processing(self) -> None:
        """Validate that this configuration is ready for ARMA processing.

        Call this before using ARMA prewhitening to ensure ar_order >= 1.
        Raises ValueError if ar_order is insufficient.
        """
        if self.type == PrewhiteningTypeEnum.arma and self.ar_order < 1:
            msg = "ARMA prewhitening requires ar_order to be at least 1"
            raise ValueError(msg)
