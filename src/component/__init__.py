import streamlit as st
from typing import TYPE_CHECKING, Any
from streamlit.delta_generator import DeltaGenerator

if TYPE_CHECKING:
    # Type-checking-only base keeps IDE/LSP completion for Streamlit APIs
    # while runtime still uses pure composition via `_dg`.
    from streamlit.delta_generator import DeltaGenerator as _ComponentBase
else:

    class _ComponentBase:
        pass


class Component(_ComponentBase):

    def __init__(self):
        self._dg: DeltaGenerator = st.container()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dg, name)

    def __enter__(self):
        return self._dg.__enter__()

    def __exit__(self, t, v, tb):
        return self._dg.__exit__(t, v, tb)
