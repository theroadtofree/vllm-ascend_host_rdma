# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""CPU-only tests for the payload scramble / descramble module.

The module is a pure leaf utility, so everything here runs without NPU and
without an edge-cloud deployment.  The cases mirror the v4 factor design
(``docs/design/LWD边云载荷加解扰：全动态因子方案.md`` in the vllm repo):
six factors, a built-in default custom factor, and a per-connection
(session, boot) generation registry
with a fail-loud gate.

Note what these do *not* cover: the NPU implementation of ``view(torch.int16)``
+ in-place ``bitwise_xor_``.  On CPU this exercises the semantics, not the
Ascend kernel.
"""

import ast
import dataclasses
import hashlib
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch
from vllm.distributed.lwd import lwd_payload_scrambler as ps

_FACTORS = {
    "custom_factor": "biz-2024-q3",
    "session_edge": "edge-session-01",
    "boot_cloud": "cloud-boot-0d",
    "channel": "lwd_up",
    "seqno": 7,
    "num_elements": 2048,
}

# The v4 KDF reference vector: any factor-set / order / domain change
# (including a default-constant change) breaks this on purpose.
_V4_REFERENCE_SEED = 0x7D46D5BBC19F1E71

_MODULE_PATH = Path(ps.__file__)


@dataclasses.dataclass(frozen=True)
class _Conn:
    """Structural stand-in for the data-plane ``LwdConnectionId``."""

    edge_id: int = 1
    cloud_id: int = 2
    dp_idx: int = 0


_CONNECTION = _Conn()


def _scrambler(custom_factor=None):
    scr = ps.LwdPayloadScrambler(
        custom_factor=(_FACTORS["custom_factor"] if custom_factor is None else custom_factor),
    )
    scr.register_peer(
        _CONNECTION,
        session_id=_FACTORS["session_edge"],
        boot_id=_FACTORS["boot_cloud"],
    )
    return scr


def _seed(**overrides):
    factors = {**_FACTORS, **overrides}
    scr = ps.LwdPayloadScrambler(custom_factor=factors["custom_factor"])
    scr.register_peer(
        _CONNECTION,
        session_id=factors["session_edge"],
        boot_id=factors["boot_cloud"],
    )
    return scr.seed_for(
        connection=_CONNECTION,
        channel=factors["channel"],
        seqno=factors["seqno"],
        num_elements=factors["num_elements"],
    )


# --------------------------------------------------------------------------
# seed derivation
# --------------------------------------------------------------------------


def test_seed_is_deterministic():
    assert _seed() == _seed()


def test_seed_for_matches_the_v4_kdf_reference_vector():
    assert _seed() == _V4_REFERENCE_SEED


def test_v4_seed_differs_from_the_v3_kdf():
    """The domain bump is what makes a mixed-version pair derive different
    seeds instead of silently agreeing on the wrong ones."""
    h = hashlib.blake2b(digest_size=8, person=b"ec-scr01")
    h.update(b"vllm-ascend/payload-scramble/v3")
    for part in ("ECPAIR-SN-8A3F91", "biz-2024-q3", "lwd_up", "7", "2048"):
        h.update(b"\x1f")
        h.update(part.encode("utf-8"))
    v3_seed = int.from_bytes(h.digest(), "big")
    assert _seed() != v3_seed


def test_seed_survives_hash_randomisation():
    """``hash()`` is salted per process; the KDF must not use it."""
    code = (
        "import sys, importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('ps', r'{_MODULE_PATH}')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "sys.modules['ps'] = m\n"
        "spec.loader.exec_module(m)\n"
        "c = type('C', (), {'edge_id': 1, 'cloud_id': 2, 'dp_idx': 0})()\n"
        "s = m.LwdPayloadScrambler(custom_factor='biz-2024-q3')\n"
        "s.register_peer(c, session_id='edge-session-01', boot_id='cloud-boot-0d')\n"
        "print(s.seed_for(connection=c, channel='lwd_up', seqno=7,"
        " num_elements=2048))\n"
    )
    seen = set()
    for hashseed in ("0", "1", "12345"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": hashseed},
        )
        assert result.returncode == 0, result.stderr
        seen.add(result.stdout.strip().splitlines()[-1])
    assert seen == {str(_seed())}


def test_seed_is_64_bit():
    assert 0 <= _seed() < 2**64


@pytest.mark.parametrize(
    "overrides",
    [
        {"custom_factor": "other"},
        {"session_edge": "edge-session-02"},
        {"boot_cloud": "cloud-boot-new"},
        {"channel": "lwd_down"},
        {"seqno": 8},
        {"num_elements": 4096},
    ],
)
def test_each_factor_contributes(overrides):
    assert _seed(**overrides) != _seed()


def test_whitespace_is_normalised():
    base = _seed()
    assert _seed(session_edge="  edge-session-01  ", boot_cloud="\tcloud-boot-0d\n") == base
    assert (
        _scrambler(custom_factor="  biz-2024-q3 \t").seed_for(
            connection=_CONNECTION,
            channel="  lwd_up  ",
            seqno=7,
            num_elements=2048,
        )
        == base
    )


# --------------------------------------------------------------------------
# the generation registry
# --------------------------------------------------------------------------


def test_unregistered_connection_is_rejected():
    """A flight before handshake-side registration is a wiring bug: the
    gate fails loudly instead of deriving a seed from missing factors."""
    scr = ps.LwdPayloadScrambler(custom_factor="biz-2024-q3")
    with pytest.raises(ps.LwdScramblePeerUnregisteredError, match="generation"):
        scr.seed_for(connection=_CONNECTION, channel="lwd_up", seqno=1, num_elements=8)


def test_repeated_registration_is_silent_and_rotation_changes_the_seed():
    scr = _scrambler()
    base = scr.seed_for(connection=_CONNECTION, channel="lwd_up", seqno=7, num_elements=2048)
    # Same pair again (every heartbeat sends one): idempotent.
    scr.register_peer(
        _CONNECTION,
        session_id=_FACTORS["session_edge"],
        boot_id=_FACTORS["boot_cloud"],
    )
    assert scr.seed_for(connection=_CONNECTION, channel="lwd_up", seqno=7, num_elements=2048) == base
    # Cloud restart -> rotated boot id -> new seed on the same channel.
    scr.register_peer(
        _CONNECTION,
        session_id=_FACTORS["session_edge"],
        boot_id="cloud-boot-NEW",
    )
    assert scr.seed_for(connection=_CONNECTION, channel="lwd_up", seqno=7, num_elements=2048) != base


def test_connections_isolate_and_align_by_generation_pair():
    """Two connections of one instance share every factor except the pair:
    different pairs -> different seeds; the same pair -> the same seed."""
    scr = ps.LwdPayloadScrambler(custom_factor="biz-2024-q3")
    edge_a, edge_b, cloud_a = _Conn(1, 2, 0), _Conn(3, 2, 0), _Conn(1, 4, 0)
    scr.register_peer(edge_a, session_id="s", boot_id="b")
    scr.register_peer(edge_b, session_id="s", boot_id="b")
    seed_a = scr.seed_for(connection=edge_a, channel="lwd_up", seqno=7, num_elements=2048)
    seed_b = scr.seed_for(connection=edge_b, channel="lwd_up", seqno=7, num_elements=2048)
    assert seed_a == seed_b  # same generation pair, different triple
    scr.register_peer(cloud_a, session_id="s2", boot_id="b")
    seed_c = scr.seed_for(connection=cloud_a, channel="lwd_up", seqno=7, num_elements=2048)
    assert seed_c != seed_a  # different session -> different pair


def test_concurrent_registration_and_seed_for():
    """The registry is written from control-plane threads and read from the
    data plane; the lock keeps both safe."""
    scr = _scrambler()
    errors: list[Exception] = []

    def churn(worker: int) -> None:
        try:
            conn = _Conn(worker, 9, 0)
            for round_ in range(200):
                scr.register_peer(conn, session_id="s", boot_id=f"boot-{round_ % 2}")
                seed = scr.seed_for(
                    connection=conn,
                    channel="lwd_up",
                    seqno=round_,
                    num_elements=8,
                )
                assert 0 <= seed < 2**64
        except Exception as exc:  # noqa: BLE001 - collected for assertion
            errors.append(exc)

    threads = [threading.Thread(target=churn, args=(worker,)) for worker in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


# --------------------------------------------------------------------------
# the default custom factor
# --------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   ", "\t\n"])
def test_unset_custom_factor_falls_back_to_the_default_constant(raw):
    """No fail-fast: unset means "align on the built-in default", so a
    deployment enables the feature with zero configuration."""
    scr = ps.LwdPayloadScrambler(custom_factor=raw)
    assert scr.custom_factor == ps._LWD_DEFAULT_CUSTOM_FACTOR


def test_default_constant_contributes_identity_not_uniqueness():
    """With the default, two deployments running the same channel state
    derive the same seed; the generations, not this factor, carry the
    per-pair uniqueness."""
    seeds = []
    for custom in (None, "lwd-dft01"):
        scr = ps.LwdPayloadScrambler(custom_factor=custom)
        scr.register_peer(
            _CONNECTION,
            session_id=_FACTORS["session_edge"],
            boot_id=_FACTORS["boot_cloud"],
        )
        seeds.append(
            scr.seed_for(
                connection=_CONNECTION,
                channel="lwd_up",
                seqno=7,
                num_elements=2048,
            )
        )
    assert seeds[0] == seeds[1]


# --------------------------------------------------------------------------
# canonicalisation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (5, 5),
        (0, 0),
        (None, -1),
        (-3, -1),
        ("7", 7),
        ("x", -1),
        (2.9, 2),
        (2**63, 2**63),
        (float("inf"), -1),
        (float("nan"), -1),
    ],
)
def test_canonical_nonneg_int(raw, expected):
    assert ps._lwd_canonical_nonneg_int(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), [(None, ""), ("", ""), ("  a \n", "a")])
def test_canonical_str(raw, expected):
    assert ps._lwd_canonical_str(raw) == expected


# --------------------------------------------------------------------------
# the operator
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0x0001, 0x3D0F, 0x55AA, 0x7FFF, 0x8000, 0xFFFF])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_exhaustive_16_bit_round_trip(seed, dtype):
    """All 65536 bit patterns survive a round trip, bit for bit."""
    patterns = torch.arange(-32768, 32768, dtype=torch.int16)
    tensor = patterns.view(dtype).clone()
    scr = _scrambler()
    scr.scramble(tensor, seed=seed)
    assert not torch.equal(tensor.view(torch.int16), patterns)
    scr.descramble(tensor, seed=seed)
    assert torch.equal(tensor.view(torch.int16), patterns)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_special_values_round_trip(dtype):
    tensor = torch.tensor(
        [0.0, -0.0, float("nan"), float("inf"), float("-inf"), 1e-30, 65504.0],
        dtype=dtype,
    )
    reference = tensor.view(torch.int16).clone()
    scr = _scrambler()
    scr.scramble(tensor, seed=0xBEEF)
    scr.descramble(tensor, seed=0xBEEF)
    assert torch.equal(tensor.view(torch.int16), reference)


@pytest.mark.parametrize("shape", [(3, 8), (2, 4, 8)])
def test_2d_and_3d_tensors(shape):
    tensor = torch.randn(*shape, dtype=torch.bfloat16)
    reference = tensor.view(torch.int16).clone()
    scr = _scrambler()
    scr.scramble(tensor, seed=0x1234)
    scr.descramble(tensor, seed=0x1234)
    assert torch.equal(tensor.view(torch.int16), reference)


def test_scramble_is_in_place_and_returns_the_same_tensor():
    tensor = torch.randn(4, 8, dtype=torch.bfloat16)
    returned = _scrambler().scramble(tensor, seed=1)
    assert returned is tensor


def test_two_scrambles_need_two_descrambles():
    tensor = torch.randn(4, 8, dtype=torch.bfloat16)
    reference = tensor.view(torch.int16).clone()
    scr = _scrambler()
    scr.scramble(tensor, seed=0x1234)
    scr.scramble(tensor, seed=0x1234)
    scr.descramble(tensor, seed=0x1234)
    assert not torch.equal(tensor.view(torch.int16), reference)
    scr.descramble(tensor, seed=0x1234)
    assert torch.equal(tensor.view(torch.int16), reference)


# --------------------------------------------------------------------------
# validation (fail fast)
# --------------------------------------------------------------------------


def test_static_factors_are_keyword_only():
    with pytest.raises(TypeError):
        ps.LwdPayloadScrambler("a")


def test_dynamic_factors_and_seed_are_keyword_only():
    scr = _scrambler()
    with pytest.raises(TypeError):
        scr.seed_for(_CONNECTION, "lwd_up", 1, 2)
    with pytest.raises(TypeError):
        scr.scramble(torch.zeros(4, dtype=torch.bfloat16), 1)


@pytest.mark.parametrize("bad", [None, "1", 1.5, True])
def test_non_int_seed_is_rejected(bad):
    with pytest.raises(ValueError, match="seed"):
        _scrambler().scramble(torch.zeros(4, dtype=torch.bfloat16), seed=bad)


@pytest.mark.parametrize("bad", [torch.randn(4, 8), torch.arange(4)])
def test_non_16_bit_dtype_is_rejected(bad):
    with pytest.raises(ValueError, match="16-bit"):
        _scrambler().scramble(bad, seed=1)


def test_non_contiguous_tensor_is_rejected():
    non_contiguous = torch.randn(8, 4, dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match=r"\.contiguous\(\)"):
        _scrambler().scramble(non_contiguous, seed=1)


# --------------------------------------------------------------------------
# instance semantics and purity
# --------------------------------------------------------------------------


def test_instance_is_immutable():
    scr = _scrambler()
    with pytest.raises(dataclasses.FrozenInstanceError):
        scr.custom_factor = "other"
    assert hash(scr) == hash(_scrambler())


def test_repr_hides_factor_values():
    text = repr(_scrambler())
    assert _FACTORS["custom_factor"] not in text
    assert _FACTORS["session_edge"] not in text
    assert "user" in text
    assert "default" in repr(ps.LwdPayloadScrambler(custom_factor=None))


def test_seed_is_a_pure_function_of_the_runtime_factors():
    """Same instance, four different factor sets -> four different seeds."""
    scr = _scrambler()
    seeds = {
        scr.seed_for(connection=_CONNECTION, channel="lwd_up", seqno=7, num_elements=2048),
        scr.seed_for(connection=_CONNECTION, channel="lwd_down", seqno=7, num_elements=2048),
        scr.seed_for(connection=_CONNECTION, channel="lwd_up", seqno=8, num_elements=2048),
        scr.seed_for(connection=_CONNECTION, channel="lwd_up", seqno=9, num_elements=2048),
    }
    assert len(seeds) == 4


def test_seed_for_works_without_torch():
    """Only the operators need torch."""
    code = (
        "import sys, importlib.util\n"
        "sys.modules['torch'] = None\n"
        f"spec = importlib.util.spec_from_file_location('ps', r'{_MODULE_PATH}')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "sys.modules['ps'] = m\n"
        "spec.loader.exec_module(m)\n"
        "c = type('C', (), {'edge_id': 1, 'cloud_id': 2, 'dp_idx': 0})()\n"
        "s = m.LwdPayloadScrambler(custom_factor='b')\n"
        "s.register_peer(c, session_id='s', boot_id='b')\n"
        "print(s.seed_for(connection=c, channel='lwd_up', seqno=1, num_elements=2))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() != ""


# --------------------------------------------------------------------------
# the process-wide factory and the registration entry point
# --------------------------------------------------------------------------


def test_factory_requires_an_explicit_first_call(monkeypatch):
    monkeypatch.setattr(ps, "_LWD_PROCESS_SCRAMBLER", None)
    with pytest.raises(ValueError, match="first call"):
        ps.lwd_get_payload_scrambler()


def test_factory_binds_once_and_rejects_a_different_factor(monkeypatch):
    monkeypatch.setattr(ps, "_LWD_PROCESS_SCRAMBLER", None)
    scr = ps.lwd_get_payload_scrambler(custom_factor="biz-2024-q3")
    assert ps.lwd_payload_scrambler_initialized()
    # A query with no arguments returns the bound instance...
    assert ps.lwd_get_payload_scrambler() is scr
    # ...as does re-asserting the same factor...
    assert ps.lwd_get_payload_scrambler(custom_factor="biz-2024-q3") is scr
    # ...but a different factor is a configuration conflict.
    with pytest.raises(ValueError, match="different custom_factor"):
        ps.lwd_get_payload_scrambler(custom_factor="other")


def test_register_is_a_noop_while_uninitialised(monkeypatch):
    """Scramble disabled -> the callers must not have to know."""
    monkeypatch.setattr(ps, "_LWD_PROCESS_SCRAMBLER", None)
    ps.lwd_register_scramble_peer(_CONNECTION, session_id="s", boot_id="b")


def test_process_registration_reaches_the_bound_instance(monkeypatch):
    monkeypatch.setattr(ps, "_LWD_PROCESS_SCRAMBLER", None)
    ps.lwd_get_payload_scrambler(custom_factor="biz-2024-q3")
    ps.lwd_register_scramble_peer(
        _CONNECTION,
        session_id=_FACTORS["session_edge"],
        boot_id=_FACTORS["boot_cloud"],
    )
    assert (
        ps.lwd_get_payload_scrambler().seed_for(
            connection=_CONNECTION,
            channel=_FACTORS["channel"],
            seqno=_FACTORS["seqno"],
            num_elements=_FACTORS["num_elements"],
        )
        == _seed()
    )


# --------------------------------------------------------------------------
# public surface and purity
# --------------------------------------------------------------------------


def test_public_surface_is_the_class_plus_the_factory_and_registry():
    """One class, the process-wide accessor and the registration entry."""
    assert ps.__all__ == [
        "LwdPayloadScrambler",
        "LwdScramblePeerKey",
        "LwdScramblePeerUnregisteredError",
        "lwd_get_payload_scrambler",
        "lwd_payload_scrambler_initialized",
        "lwd_register_scramble_peer",
    ]
    public_methods = {name for name in dir(ps.LwdPayloadScrambler) if not name.startswith("_")}
    assert {"seed_for", "scramble", "descramble", "register_peer"} <= public_methods
    operators = {name for name in public_methods if "scramble" in name}
    assert operators == {"scramble", "descramble"}


def test_module_is_a_leaf():
    """stdlib only at module scope; torch only as a TYPE_CHECKING annotation."""
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {
        "__future__",
        "hashlib",
        "logging",
        "threading",
        "dataclasses",
        "typing",
        # Annotation-only: `from torch import Tensor` sits under
        # `if TYPE_CHECKING:` and is never executed at import time, so the
        # module does not actually import torch.
        "torch",
    }, imported


def test_no_nondeterminism_sources():
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))
    banned = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name in {"hash", "id", "random", "time", "monotonic"}:
                banned.append(name)
    assert not banned, banned
