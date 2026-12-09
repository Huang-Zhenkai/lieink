import re
from typing import Annotated, Any, Literal, TypeAliasType, get_args, get_origin

import numpy as np
from beartype import beartype
from jaxtyping import AbstractArray, Bool, Num

# 实数标量类型注释
type RealScalar = float | int | np.floating[Any] | np.integer[Any]

# 矩阵类型注释
type NDArray = np.ndarray[Any, np.dtype[Any]]


type NDArrayBool = Bool[NDArray, "*"]
type NDArrayBool_1D = Bool[NDArray, "N"]
type NDArrayBool_2D = Bool[NDArray, "N M"]
type NDArrayBool_3D = Bool[NDArray, "N M K"]
type NDArrayBool_4D = Bool[NDArray, "N M K L"]

type NDArray_1D = Num[NDArray, "N"]
type NDArray_2D = Num[NDArray, "N M"]
type NDArray_3D = Num[NDArray, "N M K"]
type NDArray_4D = Num[NDArray, "N M K L"]

type NDArray_3_1 = Num[NDArray, "3 1"]
type NDArray_3 = Num[NDArray, "3"]
type NDArray_4_1 = Num[NDArray, "4 1"]
type NDArray_4 = Num[NDArray, "4"]
type NDArray_6_1 = Num[NDArray, "6 1"]
type NDArray_6 = Num[NDArray, "6"]

type NDArray_3_3 = Num[NDArray, "3 3"]
type NDArray_4_4 = Num[NDArray, "4 4"]
type NDArray_6_6 = Num[NDArray, "6 6"]

type NDArray_N_3_1 = Num[NDArray, "N 3 1"]
type NDArray_N_M_3_1 = Num[NDArray, "N M 3 1"]

type NDArray_N_3 = Num[NDArray, "N 3"]
type NDArray_N_M_3 = Num[NDArray, "N M 3"]

type NDArray_N_4_1 = Num[NDArray, "N 4 1"]
type NDArray_N_M_4_1 = Num[NDArray, "N M 4 1"]

type NDArray_N_4 = Num[NDArray, "N 4"]
type NDArray_N_M_4 = Num[NDArray, "N M 4"]

type NDArray_N_6_1 = Num[NDArray, "N 6 1"]
type NDArray_N_M_6_1 = Num[NDArray, "N M 6 1"]

type NDArray_N_6 = Num[NDArray, "N 6"]
type NDArray_N_M_6 = Num[NDArray, "N M 6"]

type NDArray_N_3_3 = Num[NDArray, "N 3 3"]
type NDArray_N_M_3_3 = Num[NDArray, "N M 3 3"]

type NDArray_N_4_4 = Num[NDArray, "N 4 4"]
type NDArray_N_M_4_4 = Num[NDArray, "N M 4 4"]

type NDArray_N_6_6 = Num[NDArray, "N 6 6"]
type NDArray_N_M_6_6 = Num[NDArray, "N M 6 6"]


type NDArray_3_N = Num[NDArray, "3 N"]
type NDArray_N_3_M = Num[NDArray, "N 3 M"]

type NDArray_4_N = Num[NDArray, "4 N"]
type NDArray_N_4_M = Num[NDArray, "N 4 M"]

type NDArray_6_N = Num[NDArray, "6 N"]
type NDArray_N_6_M = Num[NDArray, "N 6 M"]


def _unwrap_alias(type_hint: Any) -> Any:
    """递归展开 PEP 695 TypeAliasType。"""
    seen: set[int] = set()
    current = type_hint
    while isinstance(current, TypeAliasType) and id(current) not in seen:
        seen.add(id(current))
        current = current.__value__
    return current


def _extract_jaxtyping_meta(type_hint: Any) -> Any | None:
    """提取 jaxtyping 的维度/数组元数据对象（若存在）。"""
    unwrapped = _unwrap_alias(type_hint)
    if get_origin(unwrapped) is Annotated:
        for meta in get_args(unwrapped)[1:]:
            if isinstance(meta, AbstractArray):
                return meta
    return None


@beartype
def get_NDArrayAnnotation(array: NDArray) -> TypeAliasType:
    shape_str = " ".join(str(dim) for dim in array.shape)
    alias_name = (
        f"NDArrayBool_{shape_str.replace(' ', '_')}"
        if np.issubdtype(array.dtype, np.bool_)
        else f"NDArray_{shape_str.replace(' ', '_')}"
    )
    raw_hint = (
        Bool[NDArray, shape_str]
        if np.issubdtype(array.dtype, np.bool_)
        else Num[NDArray, shape_str]
    )
    return TypeAliasType(alias_name, raw_hint)  # type: ignore


def is_NDArrayAnnotation(type_hint: Any) -> Any | Literal[False]:
    if _extract_jaxtyping_meta(type_hint) is not None:
        return type_hint

    unwrapped = _unwrap_alias(type_hint)
    if "jaxtyping" in str(unwrapped):
        return type_hint
    return False


def get_NDArrayAnnotationShape(type_hint: Any) -> list[str | int]:
    if not is_NDArrayAnnotation(type_hint):
        raise TypeError("type_hint must be NDArrayAnnotations")

    unwrapped = _unwrap_alias(type_hint)
    hint_str = str(unwrapped)

    # jaxtyping 展开后的字符串通常形如: jaxtyping.Num[ndarray, 'N 3 1'] 或 ...["3 1"]
    match = re.search(r"\[[^,\[\]]+,\s*['\"]([^'\"]*)['\"]\]", hint_str)
    if match is None:
        raise TypeError(f"Cannot extract shape from type_hint: {type_hint!r}")

    raw_dims = match.group(1).strip()
    if not raw_dims:
        return []

    return [int(token) if token.isdigit() else token for token in raw_dims.split()]
