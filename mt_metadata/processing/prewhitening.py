import json
from typing import Annotated, Any

from pydantic import Field, field_validator, model_validator, ValidationInfo

from mt_metadata.base import MetadataBase
from mt_metadata.common.enumerations import StrEnumerationBase


class PrewhiteningTypeEnum(StrEnumerationBase):
    none = ""
    first_difference = "first difference"
    arma = "ARMA"
    other = "other"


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
    def validate_arma_orders(self, info: ValidationInfo) -> "Prewhitening":
        """Validate ARMA type constraints.

        Only enforces ar_order >= 1 when explicitly provided during construction.
        During runtime attribute updates, allows intermediate states.
        """
        if self.type == PrewhiteningTypeEnum.arma:
            # Check if this is construction time (not an attribute assignment update)
            # At construction, all provided fields are in input_data
            # At runtime assignment, we're only updating one field at a time
            is_construction = info.context is None or not info.context.get(
                "_is_assignment", False
            )

            if self.ar_order < 1:
                if is_construction:
                    msg = "ARMA prewhitening requires ar_order to be at least 1"
                    raise ValueError(msg)
                # else: allow intermediate state during assignment

            if self.ma_order != 0:
                msg = "ARMA prewhitening currently supports only ma_order == 0"
                raise NotImplementedError(msg)
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        """Allow partial updates without full validation."""
        if name in ("type", "ar_order", "ma_order"):
            # For ARMA-related fields, bypass Pydantic validation
            # and set directly to allow intermediate states
            object.__setattr__(self, name, value)
            # Apply field-level normalization for consistency
            if name == "type" and isinstance(value, str):
                try:
                    object.__setattr__(self, name, PrewhiteningTypeEnum(value))
                except (ValueError, KeyError):
                    pass
        else:
            # For other fields, use normal Pydantic validation
            super().__setattr__(name, value)
